//! Muse Glimmer 1.5 DFlash2 drafter.
//!
//! The drafter fills in a block of `block_size` rows (the anchor token followed
//! by mask tokens) in one bidirectional pass through five decoder layers. Its
//! attention reads a sliding ring of context K/V projected from the target's
//! hidden features, and each layer wraps attention and MLP in a grouped dynamic
//! convolution along the block. The target head proposes the top candidates of
//! every row, and a low-rank selector scores each candidate after each
//! possible predecessor. The draft is the tree of that lattice's likeliest
//! paths.
//!
//! Semantics follow vLLM `qwen3_dflash2.py` / `dflash2/speculator.py` and
//! llama.cpp `models/dflash2.cpp`: block tokens embed through the target's raw
//! token table (without the target's embedding norm), and context rows go
//! through `fc` and `hidden_norm` straight into each layer's K/V projection.

mod lattice;

use crate::sampling::Sampler;
use crate::{
    cache::Rows,
    checkpoint::Checkpoint,
    gpu::{Buffer, Gpu, Projection, TreeRows, f32_bf16},
    model::{Format, MEDIA_HEADROOM, Matrix, Model},
    speculative::{BLOCK, Tree},
};
use anyhow::{Context, Result, bail, ensure};
use lattice::{Codebook, Lattice};
use serde::Deserialize;
use std::{
    ffi::{CStr, c_char, c_void},
    fs::File,
    path::Path,
};

unsafe extern "C" {
    fn gl_error() -> *const c_char;
    fn dr_kv(p: *const Projection, count: i32, x: *const c_void, n: i32) -> i32;
    fn dr_gemm4(
        w: *const c_void,
        scales: *const c_void,
        global: f32,
        x: *const c_void,
        out: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
        float_out: i32,
    ) -> i32;
    fn dr_conv(
        x: *const c_void,
        coeff: *const c_void,
        base: *const c_void,
        out: *mut c_void,
        rows: i32,
        side: i32,
    ) -> i32;
    fn dr_attention_workspace(kvheads: i32, window: i32, rows: i32) -> usize;
    fn dr_attention(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        kc: *const c_void,
        vc: *const c_void,
        out: *mut c_void,
        workspace: *mut c_void,
        pos: i32,
        rows: i32,
        capacity: i32,
        window: i32,
        first: i32,
        qheads: i32,
        kvheads: i32,
        dim: i32,
    ) -> i32;
    fn dr_lowbit_bytes(bits: i32, rows: i32, k: i32) -> usize;
    fn dr_lowbit_fit(
        bits: i32,
        w: *const c_void,
        scales: *const c_void,
        global: f32,
        records: *mut c_void,
        rows: i32,
        k: i32,
    ) -> i32;
    fn dr_lowbit_operand_bytes(k: i32) -> usize;
    fn dr_lowbit_multiply(
        bits: i32,
        terms: *const LowbitTerm,
        count: i32,
        x: *const c_void,
        operands: *mut c_void,
        columns: i32,
        k: i32,
    ) -> i32;
    fn dr_screen_workspace(columns: i32) -> usize;
    fn dr_screen_topk(
        screen: *const c_void,
        w: *const c_void,
        scales: *const c_void,
        global: f32,
        x: *const c_void,
        columns: i32,
        rows: i32,
        vocab: i32,
        top_k: i32,
        scores: *mut c_void,
        workspace: *mut c_void,
        values: *mut c_void,
        indices: *mut c_void,
    ) -> i32;
}
fn check(code: i32) -> Result<()> {
    if code != 0 {
        bail!(
            "{}",
            unsafe { CStr::from_ptr(gl_error()) }.to_string_lossy()
        );
    }
    Ok(())
}

#[derive(Deserialize)]
struct Config {
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    rms_norm_eps: f32,
    rope_parameters: RopeConfig,
    vocab_size: usize,
    sliding_window: usize,
    is_causal: bool,
    layer_types: Vec<String>,
    dflash_config: DFlashConfig,
}
#[derive(Deserialize)]
struct RopeConfig {
    rope_theta: f32,
}
#[derive(Deserialize)]
struct DFlashConfig {
    block_size: usize,
    mask_token_id: u32,
    target_layer_ids: Vec<usize>,
    conv_kernel_size: usize,
    conv_group_size: usize,
    selector_rank: usize,
    selector_top_k: usize,
}

/// Code widths of the copies that stand in for the drafter's matrices. On
/// recorded replies 4 bits everywhere draft as far as the originals, and 3 bits
/// in the MLP lose 0.6% of the accepted drafts for a quarter less to read.
const HEAD_BITS: i32 = 1;
const MLP_BITS: i32 = 3;
const PROJECTION_BITS: i32 = 4;

/// Copy of a matrix with a few bits a weight.
struct Lowbit {
    records: Buffer,
    bits: i32,
    rows: usize,
    cols: usize,
}
#[repr(C)]
struct LowbitTerm {
    records: *const c_void,
    out: *mut c_void,
    rows: i32,
}
impl Lowbit {
    fn bytes(m: &Matrix, bits: i32) -> usize {
        unsafe { dr_lowbit_bytes(bits, m.rows as _, m.cols as _) }
    }
    fn fit(m: &Matrix, bits: i32) -> Result<Self> {
        ensure!(
            m.format != Format::Mxfp8,
            "no low-bit copy of MXFP8 weights"
        );
        let records = Buffer::new(Self::bytes(m, bits))?;
        let scales = m.scales.as_ref().map_or(std::ptr::null_mut(), Buffer::p);
        check(unsafe {
            dr_lowbit_fit(
                bits,
                m.weight.p(),
                scales,
                m.global,
                records.p(),
                m.rows as _,
                m.cols as _,
            )
        })?;
        Ok(Self {
            records,
            bits,
            rows: m.rows,
            cols: m.cols,
        })
    }
}

/// Grouped dynamic convolution: `base` is [2 sides, taps, hidden] and the
/// projection yields per-row deltas [2 sides, taps, groups].
struct Conv {
    base: Buffer,
    projection: Lowbit,
}
struct Layer {
    input_norm: Buffer,
    post_attn_norm: Buffer,
    attn_conv: Conv,
    mlp_conv: Conv,
    q: Lowbit,
    k: Lowbit,
    v: Lowbit,
    o: Lowbit,
    context_k: Matrix,
    context_v: Matrix,
    q_norm: Buffer,
    k_norm: Buffer,
    gate: Lowbit,
    up: Lowbit,
    down: Lowbit,
    kc: Buffer,
    vc: Buffer,
}
/// Activations of one draft block.
struct Block {
    tokens: Buffer,
    x: Buffer,
    normalized: Buffer,
    convolved: Buffer,
    coeff: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    attn: Buffer,
    attn_workspace: Buffer,
    projected: Buffer,
    gate: Buffer,
    up: Buffer,
    product: Buffer,
    operands: Buffer,
    screen_scores: Buffer,
    screen_workspace: Buffer,
    candidate_scores: Buffer,
    candidates: Buffer,
    selector_hidden: Buffer,
}
/// Activations of the context rows that a verify pass kept.
struct ContextRows {
    hidden: Buffer,
    kv: Vec<(Buffer, Buffer)>,
}

pub struct Draft {
    config: Config,
    fc: Matrix,
    hidden_norm: Buffer,
    norm: Buffer,
    selector_projection: Matrix,
    /// The target head's low-bit copy, when memory allowed one.
    head_screen: Option<Lowbit>,
    predecessor: Codebook,
    successor: Codebook,
    layers: Vec<Layer>,
    block: Block,
    context: ContextRows,
    capacity: usize,
    vocab: usize,
    /// Positions `first..observed` hold target context in the K/V ring.
    first: usize,
    observed: usize,
}

fn vector(ck: &mut Checkpoint, name: &str, shape: &[usize]) -> Result<Buffer> {
    let info = ck.info(name)?;
    ensure!(
        info.dtype == "BF16" && info.shape == shape,
        "draft tensor {name} must be BF16 {shape:?}, found {} {:?}",
        info.dtype,
        info.shape
    );
    Buffer::upload(&ck.read(name)?)
}
fn matrix(
    ck: &mut Checkpoint,
    gpu: &Gpu,
    name: &str,
    format: Format,
    rows: usize,
    cols: usize,
) -> Result<Matrix> {
    let m = Matrix::load(ck, gpu, name)?;
    ensure!(
        m.format == format && m.input_scale.is_none() && m.rows == rows && m.cols == cols,
        "draft matrix {name} has an unexpected format or shape {}x{}",
        m.rows,
        m.cols
    );
    Ok(m)
}

fn projection(m: &Matrix, out: &Buffer) -> Projection {
    Projection {
        weight: m.weight.p(),
        scales: m.scales.as_ref().unwrap().p(),
        global: m.global,
        out: out.p(),
    }
}

/// FP32 W4A16 product of up to 64 rows.
pub(crate) fn gemm4_float(m: &Matrix, x: &Buffer, out: &Buffer, n: usize) -> Result<()> {
    ensure!(
        m.format == Format::Nvfp4
            && m.input_scale.is_none()
            && x.byte_len() >= n * m.cols * 2
            && out.byte_len() >= n * m.rows * 4,
        "invalid scoring GEMM"
    );
    let p = projection(m, out);
    check(unsafe {
        dr_gemm4(
            p.weight,
            p.scales,
            p.global,
            x.p(),
            p.out,
            m.rows as _,
            n as _,
            m.cols as _,
            1,
        )
    })
}

impl Draft {
    pub fn load(root: &Path, model: &Model) -> Result<Self> {
        let c: Config = serde_json::from_reader(File::open(root.join("config.json"))?)
            .context("reading DFlash2 config")?;
        let d = &c.dflash_config;
        let hidden = c.hidden_size;
        ensure!(
            hidden == 6656
                && hidden == model.config.hidden_size
                && d.target_layer_ids == crate::model::TAPS
                && c.vocab_size == model.config.vocab_size
                && c.num_hidden_layers == 5
                && c.num_attention_heads == 32
                && c.num_key_value_heads == 8
                && c.sliding_window == 2048
                && d.conv_group_size == 16
                && d.conv_kernel_size == 2
                && d.selector_rank == 256
                && c.head_dim == 128
                && !c.is_causal
                && c.layer_types.len() == c.num_hidden_layers
                && c.layer_types.iter().all(|t| t == "sliding_attention")
                && d.block_size == BLOCK
                && d.selector_top_k == 16
                && hidden.is_multiple_of(d.conv_group_size)
                && (d.target_layer_ids.len() * hidden).is_multiple_of(64)
                && c.num_attention_heads * d.block_size <= 64 * c.num_key_value_heads,
            "unsupported DFlash2 drafter configuration"
        );
        let groups = hidden / d.conv_group_size;
        let head = &model.head;
        ensure!(
            head.format == Format::Nvfp4
                && head.input_scale.is_none()
                && head.cols == hidden
                && model.embed.format == Format::Nvfp4
                && model.embed.input_scale.is_none(),
            "DFlash2 needs the target's W4A16 token embedding and output head"
        );
        let vocab = c.vocab_size.min(head.rows);
        ensure!(
            (d.mask_token_id as usize) < model.config.vocab_size,
            "mask token outside the target vocabulary"
        );
        let g = &model.gpu;
        let mut ck = Checkpoint::open(root)?;
        let features = d.target_layer_ids.len() * hidden;
        let fc =
            matrix(&mut ck, g, "fc", Format::Nvfp4, hidden, features)?.with_swizzled_scales(g)?;
        let hidden_norm = vector(&mut ck, "hidden_norm.weight", &[hidden])?;
        let norm = vector(&mut ck, "norm.weight", &[hidden])?;
        let selector_projection = matrix(
            &mut ck,
            g,
            "candidate_selector.hidden_projection",
            Format::Bf16,
            d.selector_rank,
            hidden,
        )?;
        let shape_of = [c.vocab_size, d.selector_rank];
        let mut codebook = |name: &str| -> Result<Codebook> {
            let info = ck.info(name)?;
            ensure!(
                info.dtype == "BF16" && info.shape == shape_of,
                "draft tensor {name} must be BF16 {shape_of:?}"
            );
            Ok(Codebook::new(ck.read(name)?, d.selector_rank))
        };
        let predecessor = codebook("candidate_selector.predecessor_codebook")?;
        let successor = codebook("candidate_selector.successor_codebook")?;
        let (qh, kvh, dim) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let inter = c.intermediate_size;
        let taps = d.conv_kernel_size;
        let capacity = model.ring_slots.max(c.sliding_window);
        let mut layers = Vec::new();
        for i in 0..c.num_hidden_layers {
            let base = format!("layers.{i}");
            let mut conv = |name: &str| -> Result<Conv> {
                Ok(Conv {
                    base: vector(
                        &mut ck,
                        &format!("{base}.{name}.base_kernel"),
                        &[2, taps, hidden],
                    )?,
                    projection: Lowbit::fit(
                        &matrix(
                            &mut ck,
                            g,
                            &format!("{base}.{name}.kernel_projection"),
                            Format::Bf16,
                            2 * taps * groups,
                            hidden,
                        )?,
                        PROJECTION_BITS,
                    )?,
                })
            };
            let attn_conv = conv("attention_conv")?;
            let mlp_conv = conv("mlp_conv")?;
            let mut nvfp4 = |name: &str, rows: usize, cols: usize| {
                matrix(
                    &mut ck,
                    g,
                    &format!("{base}.{name}"),
                    Format::Nvfp4,
                    rows,
                    cols,
                )
            };
            let context_k =
                nvfp4("self_attn.k_proj", kvh * dim, hidden)?.with_swizzled_scales(g)?;
            let context_v =
                nvfp4("self_attn.v_proj", kvh * dim, hidden)?.with_swizzled_scales(g)?;
            let mut copy =
                |name: &str, bits, rows, cols| Lowbit::fit(&nvfp4(name, rows, cols)?, bits);
            let q = copy("self_attn.q_proj", PROJECTION_BITS, qh * dim, hidden)?;
            let o = copy("self_attn.o_proj", PROJECTION_BITS, hidden, qh * dim)?;
            let gate = copy("mlp.gate_proj", MLP_BITS, inter, hidden)?;
            let up = copy("mlp.up_proj", MLP_BITS, inter, hidden)?;
            let down = copy("mlp.down_proj", MLP_BITS, hidden, inter)?;
            layers.push(Layer {
                input_norm: vector(
                    &mut ck,
                    &format!("{base}.input_layernorm.weight"),
                    &[hidden],
                )?,
                post_attn_norm: vector(
                    &mut ck,
                    &format!("{base}.post_attention_layernorm.weight"),
                    &[hidden],
                )?,
                attn_conv,
                mlp_conv,
                q,
                k: Lowbit::fit(&context_k, PROJECTION_BITS)?,
                v: Lowbit::fit(&context_v, PROJECTION_BITS)?,
                o,
                context_k,
                context_v,
                q_norm: vector(&mut ck, &format!("{base}.self_attn.q_norm.weight"), &[dim])?,
                k_norm: vector(&mut ck, &format!("{base}.self_attn.k_norm.weight"), &[dim])?,
                gate,
                up,
                down,
                kc: Buffer::zeros(capacity * kvh * dim)?,
                vc: Buffer::zeros(capacity * kvh * dim)?,
            });
        }
        let rows = d.block_size;
        let top_k = d.selector_top_k;
        let block = Block {
            tokens: Buffer::new(rows * 4)?,
            x: Buffer::zeros(rows * hidden)?,
            normalized: Buffer::zeros(rows * hidden)?,
            convolved: Buffer::zeros(rows * hidden)?,
            coeff: Buffer::zeros(rows * 2 * taps * groups)?,
            q: Buffer::zeros(rows * qh * dim)?,
            k: Buffer::zeros(rows * kvh * dim)?,
            v: Buffer::zeros(rows * kvh * dim)?,
            attn: Buffer::zeros(rows * qh * dim)?,
            attn_workspace: Buffer::new(unsafe {
                dr_attention_workspace(kvh as _, c.sliding_window as _, rows as _)
            })?,
            projected: Buffer::zeros(rows * hidden)?,
            gate: Buffer::zeros(rows * inter)?,
            up: Buffer::zeros(rows * inter)?,
            product: Buffer::zeros(rows * inter)?,
            operands: Buffer::new(unsafe { dr_lowbit_operand_bytes(inter as _) })?,
            screen_scores: Buffer::new(rows * head.rows * 4)?,
            screen_workspace: Buffer::new(unsafe { dr_screen_workspace(rows as _) })?,
            candidate_scores: Buffer::new(rows * top_k * 4)?,
            candidates: Buffer::new(rows * top_k * 4)?,
            selector_hidden: Buffer::zeros(rows * d.selector_rank)?,
        };
        let context = ContextRows {
            hidden: Buffer::zeros(rows * hidden)?,
            kv: (0..layers.len())
                .map(|_| {
                    let size = rows * kvh * dim;
                    Ok((Buffer::zeros(size)?, Buffer::zeros(size)?))
                })
                .collect::<Result<_>>()?,
        };
        g.sync()?;
        tracing::info!(
            layers = layers.len(),
            block = rows,
            top_k,
            "DFlash2 drafter loaded"
        );
        Ok(Self {
            config: c,
            fc,
            hidden_norm,
            norm,
            selector_projection,
            head_screen: None,
            predecessor,
            successor,
            layers,
            block,
            context,
            capacity,
            vocab,
            first: 0,
            observed: 0,
        })
    }

    /// Fits the low-bit copy of the target's head that `propose` lists its
    /// candidates from, if media keep their room. Everything else that stays
    /// on the GPU must be loaded by now.
    pub fn screen_head(&mut self, model: &Model) -> Result<()> {
        let head = &model.head;
        let bytes = Lowbit::bytes(head, HEAD_BITS);
        if model.gpu.free_bytes()? < bytes + MEDIA_HEADROOM {
            tracing::info!(bytes, "no room for the head screen");
            return Ok(());
        }
        self.head_screen = Some(Lowbit::fit(head, HEAD_BITS)?);
        tracing::info!(bytes, "fitted the head screen");
        Ok(())
    }

    /// Projects the first `rows` rows of the model's last chunk of target
    /// features, at positions `model.position - rows..model.position`, into
    /// every layer's context K/V. Earlier positions the drafter never saw stay
    /// out of its context.
    pub fn observe(&mut self, model: &Model, rows: usize) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let start = model
            .position
            .checked_sub(rows)
            .context("observed rows precede the sequence")?;
        let c = &self.config;
        let g = &model.gpu;
        let hidden = c.hidden_size;
        let (kvh, dim) = (c.num_key_value_heads, c.head_dim);
        let d = &c.dflash_config;
        let width = self.fc.cols;
        let (features, available) = model.draft_features();
        ensure!(
            rows <= available && features.byte_len() >= available * width * 2,
            "observed rows exceed the target features"
        );
        let normalize = |x: &Buffer| {
            g.norm(
                x,
                Some(&self.hidden_norm),
                None,
                x,
                rows,
                hidden,
                c.rms_norm_eps,
                0,
            )
        };
        let store = |l: &Layer, k: &Buffer, v: &Buffer| {
            let theta = c.rope_parameters.rope_theta;
            g.norm(
                k,
                Some(&l.k_norm),
                None,
                k,
                rows * kvh,
                dim,
                c.rms_norm_eps,
                0,
            )?;
            g.rope_rows(k, rows, kvh, dim, start, theta, 1.)?;
            g.cache_rows(k, v, &l.kc, &l.vc, start, rows, self.capacity, kvh * dim)
        };
        if rows > d.block_size {
            let t = model.idle();
            t.terms.encode(g, features, rows, width)?;
            t.terms.multiply(g, [(&self.fc, t.hidden)], rows)?;
            normalize(t.hidden)?;
            t.terms.encode(g, t.hidden, rows, hidden)?;
            for l in &self.layers {
                t.terms
                    .multiply(g, [(&l.context_k, t.k), (&l.context_v, t.v)], rows)?;
                store(l, t.k, t.v)?;
            }
        } else {
            let t = &self.context;
            self.nvfp4(&self.fc, Buffer::p(features), &t.hidden, rows)?;
            normalize(&t.hidden)?;
            let matrices: [Projection; 10] = std::array::from_fn(|i| {
                let l = &self.layers[i / 2];
                let (k, v) = &t.kv[i / 2];
                if i % 2 == 0 {
                    projection(&l.context_k, k)
                } else {
                    projection(&l.context_v, v)
                }
            });
            check(unsafe { dr_kv(matrices.as_ptr(), 10, Buffer::p(&t.hidden), rows as _) })?;
            for (l, (k, v)) in self.layers.iter().zip(&t.kv) {
                store(l, k, v)?;
            }
        }
        self.first = self.oldest_context(start);
        self.observed = start + rows;
        Ok(())
    }
    /// Observes a chunk of a prompt of `end` tokens unless its rows leave the
    /// drafter's window before the prompt ends.
    pub fn observe_prompt(&mut self, model: &Model, rows: usize, end: usize) -> Result<()> {
        if model.position + 2 * self.config.sliding_window <= end {
            return Ok(());
        }
        self.observe(model, rows)
    }
    /// Oldest position in the context of a sequence that continues at
    /// `position`.
    pub fn oldest_context(&self, position: usize) -> usize {
        if position > self.observed {
            return position;
        }
        self.first
            .max(self.observed.saturating_sub(self.capacity))
            .min(position)
    }
    pub(crate) fn context_kv(&self) -> impl Iterator<Item = Rows<'_>> {
        let c = &self.config;
        let width = c.num_key_value_heads * c.head_dim;
        self.layers
            .iter()
            .flat_map(|l| [&l.kc, &l.vc])
            .map(move |buffer| Rows {
                buffer,
                slots: self.capacity,
                width,
            })
    }
    /// The model continues at `position`. What it reads from there may never
    /// reach the drafter, whose later rows belong to another continuation.
    pub(crate) fn rewind(&mut self, position: usize) {
        if position < self.observed {
            self.first = self.oldest_context(position);
            self.observed = position;
        }
    }
    pub(crate) fn resume_from(&mut self, position: usize, first: usize) {
        self.observed = position;
        self.first = first.min(position);
    }

    /// Drafts continuations of `token`, which sits at `model.position` right
    /// after the observed context. The tree fits the context limit and leans
    /// to the tokens that the noise of the sampler's next draws favors.
    pub fn propose(&mut self, model: &Model, token: u32, sampler: &Sampler) -> Result<Tree> {
        let pos = model.position;
        ensure!(
            pos == self.observed,
            "draft context ends at {} but the model is at {pos}",
            self.observed
        );
        let c = &self.config;
        let d = &c.dflash_config;
        let rows = d.block_size;
        // The tree fills a verify pass, which must fit the context.
        let pass = TreeRows::ROWS.min(model.max_context.saturating_sub(pos));
        let steps = (rows - 1).min(pass.saturating_sub(1));
        if steps == 0 {
            return Ok(Tree::new(token));
        }
        let g = &model.gpu;
        let b = &self.block;
        let (hidden, inter) = (c.hidden_size, c.intermediate_size);
        let (qh, kvh, dim) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let eps = c.rms_norm_eps;
        let theta = c.rope_parameters.rope_theta;
        let ids: Vec<u8> = std::iter::once(token)
            .chain(std::iter::repeat_n(d.mask_token_id, rows - 1))
            .flat_map(u32::to_le_bytes)
            .collect();
        b.tokens.write(&ids)?;
        let embed = &model.embed;
        g.embed_rows(
            &embed.weight,
            embed.scales.as_ref().unwrap(),
            embed.global,
            &b.x,
            &b.tokens,
            rows,
            hidden,
        )?;
        for l in &self.layers {
            g.norm(
                &b.x,
                Some(&l.input_norm),
                None,
                &b.normalized,
                rows,
                hidden,
                eps,
                0,
            )?;
            self.conv_in(&l.attn_conv, &b.normalized, rows)?;
            self.multiply(
                &b.convolved,
                [(&l.q, &b.q), (&l.k, &b.k), (&l.v, &b.v)],
                rows,
            )?;
            g.norm(&b.q, Some(&l.q_norm), None, &b.q, rows * qh, dim, eps, 0)?;
            g.norm(&b.k, Some(&l.k_norm), None, &b.k, rows * kvh, dim, eps, 0)?;
            g.rope_rows(&b.q, rows, qh, dim, pos, theta, 1.)?;
            g.rope_rows(&b.k, rows, kvh, dim, pos, theta, 1.)?;
            let p = Buffer::p;
            check(unsafe {
                dr_attention(
                    p(&b.q),
                    p(&b.k),
                    p(&b.v),
                    p(&l.kc),
                    p(&l.vc),
                    p(&b.attn),
                    p(&b.attn_workspace),
                    pos as _,
                    rows as _,
                    self.capacity as _,
                    c.sliding_window as _,
                    self.first as _,
                    qh as _,
                    kvh as _,
                    dim as _,
                )
            })?;
            self.multiply(&b.attn, [(&l.o, &b.projected)], rows)?;
            self.conv_out(&l.attn_conv, &b.projected, rows)?;
            g.norm(
                &b.x,
                Some(&l.post_attn_norm),
                None,
                &b.normalized,
                rows,
                hidden,
                eps,
                0,
            )?;
            self.conv_in(&l.mlp_conv, &b.normalized, rows)?;
            self.multiply(&b.convolved, [(&l.gate, &b.gate), (&l.up, &b.up)], rows)?;
            g.element(&b.gate, Some(&b.up), &b.product, rows * inter, 1, 1.)?;
            self.multiply(&b.product, [(&l.down, &b.projected)], rows)?;
            self.conv_out(&l.mlp_conv, &b.projected, rows)?;
        }
        g.norm(
            &b.x,
            Some(&self.norm),
            None,
            &b.normalized,
            rows,
            hidden,
            eps,
            0,
        )?;
        // Row 0 is the anchor; rows 1..=steps predict the drafted tokens.
        let p = Buffer::p;
        let drafted = unsafe { p(&b.normalized).byte_add(hidden * 2) };
        let head = &model.head;
        let top_k = d.selector_top_k;
        check(unsafe {
            dr_screen_topk(
                self.head_screen
                    .as_ref()
                    .map_or(std::ptr::null(), |s| p(&s.records).cast_const()),
                p(&head.weight),
                p(head.scales.as_ref().unwrap()),
                head.global,
                drafted,
                steps as _,
                head.rows as _,
                self.vocab as _,
                top_k as _,
                p(&b.screen_scores),
                p(&b.screen_workspace),
                p(&b.candidate_scores),
                p(&b.candidates),
            )
        })?;
        let rank = d.selector_rank;
        g.matmul16(
            &self.selector_projection.weight,
            &b.normalized,
            &b.selector_hidden,
            rank,
            rows,
            hidden,
        )?;
        let candidates = b.candidates.read(steps * top_k * 4)?;
        let unary = b.candidate_scores.read(steps * top_k * 4)?;
        let hidden = b.selector_hidden.read((steps + 1) * rank * 2)?;
        fn words<T>(bytes: &[u8], word: fn([u8; 4]) -> T) -> Vec<T> {
            bytes.as_chunks().0.iter().copied().map(word).collect()
        }
        Ok(Lattice {
            candidates: &words(&candidates, u32::from_le_bytes),
            unary: &words(&unary, f32::from_le_bytes),
            hidden: &hidden[rank * 2..]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f32_bf16(u16::from_le_bytes(*b)))
                .collect::<Vec<_>>(),
            top_k,
            predecessor: &self.predecessor,
            successor: &self.successor,
        }
        .grow(token, pass, |step, token| sampler.noise(step, token)))
    }

    /// Products of `n` BF16 rows at `x` with copies of one width and code size.
    fn multiply<const N: usize>(
        &self,
        x: &Buffer,
        copies: [(&Lowbit, &Buffer); N],
        n: usize,
    ) -> Result<()> {
        let (bits, cols) = (copies[0].0.bits, copies[0].0.cols);
        ensure!(
            x.byte_len() >= n * cols * 2
                && copies.iter().all(|(m, out)| {
                    (m.bits, m.cols) == (bits, cols) && out.byte_len() >= n * m.rows * 2
                }),
            "invalid low-bit product"
        );
        let terms = copies.map(|(m, out)| LowbitTerm {
            records: m.records.p(),
            out: out.p(),
            rows: m.rows as _,
        });
        check(unsafe {
            dr_lowbit_multiply(
                bits,
                terms.as_ptr(),
                N as _,
                x.p(),
                self.block.operands.p(),
                n as _,
                cols as _,
            )
        })
    }

    /// W4A16 product of `n` BF16 rows at `x` into `out`.
    fn nvfp4(&self, m: &Matrix, x: *mut c_void, out: &Buffer, n: usize) -> Result<()> {
        ensure!(
            m.format == Format::Nvfp4 && m.input_scale.is_none(),
            "draft GEMM requires W4A16 weights"
        );
        ensure!(
            out.byte_len() >= n * m.rows * 2,
            "draft GEMM output exceeds buffer"
        );
        let scales = m.scales.as_ref().unwrap();
        check(unsafe {
            dr_gemm4(
                Buffer::p(&m.weight),
                Buffer::p(scales),
                m.global,
                x,
                Buffer::p(out),
                m.rows as _,
                n as _,
                m.cols as _,
                0,
            )
        })
    }

    /// Projects the convolution deltas from `x` and convolves it into
    /// `block.convolved`; the deltas stay in `block.coeff` for `conv_out`.
    fn conv_in(&self, conv: &Conv, x: &Buffer, rows: usize) -> Result<()> {
        let b = &self.block;
        self.multiply(x, [(&conv.projection, &b.coeff)], rows)?;
        self.convolve(conv, x, &b.convolved, rows, 0)
    }
    fn conv_out(&self, conv: &Conv, x: &Buffer, rows: usize) -> Result<()> {
        self.convolve(conv, x, &self.block.x, rows, 1)
    }
    fn convolve(
        &self,
        conv: &Conv,
        x: &Buffer,
        out: &Buffer,
        rows: usize,
        side: i32,
    ) -> Result<()> {
        let p = Buffer::p;
        check(unsafe {
            dr_conv(
                p(x),
                p(&self.block.coeff),
                p(&conv.base),
                p(out),
                rows as _,
                side,
            )
        })
    }
}

/// GPU tests: `cargo test --release draft -- --ignored --test-threads=1`.
#[cfg(test)]
mod tests {
    use super::*;

    const CHUNK: usize = 400;

    fn load() -> Result<(Model, Draft)> {
        let root = Path::new("models/Muse-Glimmer-1.5-30B-NVFP4");
        let mut model = Model::load(root, 4096, CHUNK)?;
        model.enable_dflash()?;
        let assistant = Path::new("models/Muse-Glimmer-1.5-30B-NVFP4-assistant");
        let draft = Draft::load(assistant, &model)?;
        Ok((model, draft))
    }

    /// How far `actual` is from `expected`, as a share of its size.
    fn error(expected: &[f32], actual: &[f32]) -> f32 {
        let power = |x: &mut dyn Iterator<Item = f32>| x.map(|x| x * x).sum::<f32>();
        let error = power(&mut expected.iter().zip(actual).map(|(a, b)| a - b));
        (error / power(&mut expected.iter().copied())).sqrt()
    }

    #[test]
    #[ignore = "requires both checkpoints and exclusive GPU access"]
    fn a_prompt_chunk_fills_the_context_as_single_blocks_do() -> Result<()> {
        let (mut model, mut draft) = load()?;
        let block = draft.config.dflash_config.block_size;
        let ids: Vec<u32> = (1000..1000 + CHUNK as u32).collect();
        model.prefill(&ids, &vec![None; CHUNK], || false)?;

        let mut first_rows = |rows: usize| -> Result<Vec<Vec<f32>>> {
            for r in draft.context_kv() {
                r.buffer.write(&vec![0; block * r.width * 2])?;
            }
            model.position = rows;
            draft.observe(&model, rows)?;
            draft
                .context_kv()
                .map(|r| r.buffer.to_floats(block * r.width))
                .collect()
        };
        let (blocks, chunk) = (first_rows(block)?, first_rows(CHUNK)?);
        for (i, (expected, actual)) in blocks.iter().zip(&chunk).enumerate() {
            let error = error(expected, actual);
            assert!(error < 0.03, "matrix {i} differs by {error}");
        }
        Ok(())
    }

    /// Rounds that keep more rows than a block, a whole chain or the part
    /// before a rejected copy, must leave the context that reading the kept
    /// tokens as prompts of as many rows leaves.
    #[test]
    #[ignore = "requires both checkpoints and exclusive GPU access"]
    fn kept_rows_of_long_chains_fill_the_context_as_prompts_do() -> Result<()> {
        const PROMPT: usize = 100;
        /// Rows that each round verifies and keeps.
        const ROUNDS: [(usize, usize); 3] = [(32, 32), (32, 20), (16, 16)];
        let (mut model, mut draft) = load()?;
        let kept: usize = ROUNDS.iter().map(|round| round.1).sum();
        let ids: Vec<u32> = (1000..(1000 + PROMPT + kept) as u32).collect();
        let read = |model: &mut Model, draft: &mut Draft, ids: &[u32]| {
            let observe = |m: &Model, rows| draft.observe(m, rows);
            model.prefill_observed(ids, &vec![None; ids.len()], || false, observe)
        };
        // The context of the kept rows, which it then clears.
        let context = |draft: &Draft| -> Result<Vec<Vec<f32>>> {
            let rows = |r: Rows| {
                let (first, all) = (PROMPT * r.width, ids.len() * r.width);
                let rows = r.buffer.to_floats(all)?.split_off(first);
                r.buffer.write_at(first * 2, &vec![0; rows.len() * 2])?;
                Ok(rows)
            };
            draft.context_kv().map(rows).collect()
        };
        read(&mut model, &mut draft, &ids[..PROMPT])?;
        let mut next = PROMPT;
        for (rows, kept) in ROUNDS {
            let rejected = std::iter::repeat_n(7, rows - kept);
            let drafts = ids[next + 1..next + kept].iter().copied().chain(rejected);
            model.verify(&Tree::chain(ids[next], &drafts.collect::<Vec<_>>()))?;
            model.keep(&(0..kept).collect::<Vec<_>>())?;
            draft.observe(&model, kept)?;
            next += kept;
        }
        let rounds = context(&draft)?;
        model.resume_from(PROMPT, 0);
        draft.rewind(PROMPT);
        let mut next = PROMPT;
        for (_, kept) in ROUNDS {
            read(&mut model, &mut draft, &ids[next..next + kept])?;
            next += kept;
        }
        for (i, (expected, actual)) in context(&draft)?.iter().zip(&rounds).enumerate() {
            let error = error(expected, actual);
            assert!(error < 0.03, "matrix {i} differs by {error}");
        }
        Ok(())
    }

    /// Trees drafted through the head's low-bit copy must follow a text as far
    /// as those drafted through the head.
    #[test]
    #[ignore = "requires both checkpoints and exclusive GPU access"]
    fn the_screened_head_drafts_as_far_as_the_head() -> Result<()> {
        const PROMPT: usize = 96;
        const ANCHORS: usize = 240;
        let (mut model, mut draft) = load()?;
        let block = draft.config.dflash_config.block_size;
        let prompt = crate::prompt::Prompt::load(Path::new("models/Muse-Glimmer-1.5-30B-NVFP4"))?;
        let ids = prompt.encode(include_str!("../kernels/engine.cu"))?;
        let observe = |m: &Model, rows| draft.observe(m, rows);
        model.prefill_observed(&ids[..PROMPT], &vec![None; PROMPT], || false, observe)?;
        draft.screen_head(&model)?;
        let mut screen = draft.head_screen.take();
        ensure!(screen.is_some(), "no room for the head screen");
        let sampler = Sampler::new(0., 1., 1, 1);
        // Drafts that follow the text, by the head and by its copy.
        let mut followed = [0; 2];
        for anchor in (PROMPT..).step_by(block).take(ANCHORS) {
            for followed in &mut followed {
                let tree = draft.propose(&model, ids[anchor], &sampler)?;
                let mut next = anchor;
                let walk = tree.walk(|_| {
                    next += 1;
                    Ok(ids[next])
                })?;
                *followed += walk.path.len() - 1;
                std::mem::swap(&mut screen, &mut draft.head_screen);
            }
            model.verify(&Tree::chain(ids[anchor], &ids[anchor + 1..anchor + block]))?;
            model.keep(&(0..block).collect::<Vec<_>>())?;
            draft.observe(&model, block)?;
        }
        let [head, copy] = followed;
        println!(
            "{ANCHORS} anchors: {head} drafts follow the text by the head, {copy} by its copy"
        );
        assert!(copy * 100 >= head * 99);
        Ok(())
    }
}

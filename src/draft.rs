//! Muse Glimmer 1.5 DFlash2 drafter.
//!
//! The drafter fills in a block of `block_size` rows (the anchor token followed
//! by mask tokens) in one bidirectional pass through five decoder layers. Its
//! attention reads a sliding ring of context K/V projected from the target's
//! hidden features, and each layer wraps attention and MLP in a grouped dynamic
//! convolution along the block. The target head proposes the top candidates of
//! every row, and a low-rank selector picks the draft by walking the lattice of
//! candidate-to-candidate transition scores greedily.
//!
//! Semantics follow vLLM `qwen3_dflash2.py` / `dflash2/speculator.py` and
//! llama.cpp `models/dflash2.cpp`: block tokens embed through the target's raw
//! token table (without the target's embedding norm), and context rows go
//! through `fc` and `hidden_norm` straight into each layer's K/V projection.

use crate::{
    checkpoint::Checkpoint,
    gpu::{Buffer, Gpu, Projection, Storage},
    model::{Format, Matrix, Model},
};
use anyhow::{Context, Result, bail, ensure};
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
        qheads: i32,
        kvheads: i32,
        dim: i32,
    ) -> i32;
    fn dr_topk_workspace(rows: i32, top_k: i32) -> usize;
    fn dr_topk(
        logits: *const c_void,
        stride: usize,
        rows: i32,
        vocab: i32,
        top_k: i32,
        workspace: *mut c_void,
        values: *mut c_void,
        indices: *mut c_void,
    ) -> i32;
    fn dr_select(
        hidden: *const c_void,
        candidates: *const c_void,
        unary: *const c_void,
        predecessor: *const c_void,
        successor: *const c_void,
        anchor: i32,
        steps: i32,
        top_k: i32,
        rank: i32,
        tokens: *mut c_void,
        workspace: *mut c_void,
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

/// Context rows projected per pass when observing target features.
const OBSERVE_TILE: usize = 64;

/// Grouped dynamic convolution: `base` is [2 sides, taps, hidden] and the
/// projection yields per-row deltas [2 sides, taps, groups].
struct Conv {
    base: Buffer,
    projection: Matrix,
}
struct Layer {
    input_norm: Buffer,
    post_attn_norm: Buffer,
    attn_conv: Conv,
    mlp_conv: Conv,
    q: Matrix,
    k: Matrix,
    v: Matrix,
    o: Matrix,
    q_norm: Buffer,
    k_norm: Buffer,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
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
    logits: Buffer,
    topk_workspace: Buffer,
    candidate_scores: Buffer,
    candidates: Buffer,
    selector_hidden: Buffer,
    draft: Buffer,
}
/// Activations of one tile of observed context rows.
struct ContextTile {
    hidden: Buffer,
    kv: Vec<(Buffer, Buffer)>,
}

pub struct Draft {
    config: Config,
    fc: Matrix,
    hidden_norm: Buffer,
    norm: Buffer,
    selector_projection: Matrix,
    predecessor: Buffer,
    successor: Buffer,
    layers: Vec<Layer>,
    block: Block,
    context: ContextTile,
    capacity: usize,
    vocab: usize,
    /// Positions `0..observed` hold target context in the K/V ring.
    observed: usize,
}

fn vector(ck: &mut Checkpoint, name: &str, shape: &[usize]) -> Result<Buffer> {
    vector_in(ck, name, shape, crate::gpu::Storage::Device)
}
fn vector_in(
    ck: &mut Checkpoint,
    name: &str,
    shape: &[usize],
    storage: crate::gpu::Storage,
) -> Result<Buffer> {
    let info = ck.info(name)?;
    ensure!(
        info.dtype == "BF16" && info.shape == shape,
        "draft tensor {name} must be BF16 {shape:?}, found {} {:?}",
        info.dtype,
        info.shape
    );
    Buffer::upload_in(&ck.read(name)?, storage)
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

/// Only the sliding layers overwrite earlier positions during generation.
/// Keep the full-attention prefix in place and snapshot both models' rings.
#[derive(Default)]
pub(crate) struct DraftPrefix {
    tokens: Vec<u32>,
    rings: Option<Buffer>,
}

impl DraftPrefix {
    pub fn invalidate(&mut self) {
        self.tokens.clear();
    }

    fn buffers<'a>(model: &'a Model, draft: &'a Draft) -> impl Iterator<Item = &'a Buffer> {
        model
            .ring_buffers()
            .chain(draft.layers.iter().flat_map(|l| [&l.kc, &l.vc]))
    }

    fn save(&mut self, model: &Model, draft: &Draft, ids: &[u32]) -> Result<()> {
        if self.rings.is_none() {
            let bytes = Self::buffers(model, draft).map(Buffer::byte_len).sum();
            self.rings = Some(Buffer::allocate(bytes, model.gpu.lookup_storage)?);
        }
        let dst = self.rings.as_ref().unwrap();
        let mut offset = 0;
        for src in Self::buffers(model, draft) {
            let n = src.byte_len() / 2;
            model.gpu.copy(src, 0, dst, offset, n)?;
            offset += n;
        }
        self.tokens.clear();
        self.tokens.extend_from_slice(&ids[..model.position]);
        Ok(())
    }

    pub fn restore(&self, model: &Model, draft: &mut Draft, ids: &[u32]) -> Result<usize> {
        let n = self.tokens.len();
        if n == 0 || n >= ids.len() || !ids.starts_with(&self.tokens) {
            return Ok(0);
        }
        let src = self.rings.as_ref().unwrap();
        let mut offset = 0;
        for dst in Self::buffers(model, draft) {
            let len = dst.byte_len() / 2;
            model.gpu.copy(src, offset, dst, 0, len)?;
            offset += len;
        }
        draft.observed = n;
        Ok(n)
    }

    pub fn prefill(
        &mut self,
        model: &mut Model,
        draft: &mut Draft,
        ids: &[u32],
        media: &[Option<&[f32]>],
        cancelled: impl Fn() -> bool,
    ) -> Result<Vec<f32>> {
        // Leave one chunk for logits and preserve the original GEMM shapes.
        let boundary = model.prefix_boundary(ids.len());
        if model.position == 0 {
            self.invalidate();
        }
        model.prefill_observed(&ids[model.position..], media, cancelled, |model, rows| {
            draft.observe(model, rows)?;
            if model.position == boundary {
                self.save(model, draft, ids)?;
            }
            Ok(())
        })
    }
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
                && d.block_size == 16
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
        let fc = matrix(&mut ck, g, "fc", Format::Nvfp4, hidden, features)?;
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
        let predecessor = vector_in(
            &mut ck,
            "candidate_selector.predecessor_codebook",
            &[c.vocab_size, d.selector_rank],
            g.lookup_storage,
        )?;
        let successor = vector_in(
            &mut ck,
            "candidate_selector.successor_codebook",
            &[c.vocab_size, d.selector_rank],
            g.lookup_storage,
        )?;
        let (qh, kvh, dim) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let inter = c.intermediate_size;
        let taps = d.conv_kernel_size;
        let capacity = c.sliding_window;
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
                    projection: matrix(
                        &mut ck,
                        g,
                        &format!("{base}.{name}.kernel_projection"),
                        Format::Bf16,
                        2 * taps * groups,
                        hidden,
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
            let q = nvfp4("self_attn.q_proj", qh * dim, hidden)?;
            let k = nvfp4("self_attn.k_proj", kvh * dim, hidden)?;
            let v = nvfp4("self_attn.v_proj", kvh * dim, hidden)?;
            let o = nvfp4("self_attn.o_proj", hidden, qh * dim)?;
            let gate = nvfp4("mlp.gate_proj", inter, hidden)?;
            let up = nvfp4("mlp.up_proj", inter, hidden)?;
            let down = nvfp4("mlp.down_proj", hidden, inter)?;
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
                k,
                v,
                o,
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
                dr_attention_workspace(kvh as _, capacity as _, rows as _)
            })?,
            projected: Buffer::zeros(rows * hidden)?,
            gate: Buffer::zeros(rows * inter)?,
            up: Buffer::zeros(rows * inter)?,
            product: Buffer::zeros(rows * inter)?,
            logits: Buffer::new(rows * head.rows * 4)?,
            topk_workspace: Buffer::new(unsafe { dr_topk_workspace(rows as _, top_k as _) })?,
            candidate_scores: Buffer::new(rows * top_k * 4)?,
            candidates: Buffer::new(rows * top_k * 4)?,
            selector_hidden: Buffer::zeros(rows * d.selector_rank)?,
            draft: Buffer::new(rows * 4)?,
        };
        let context = ContextTile {
            hidden: Buffer::zeros(OBSERVE_TILE * hidden)?,
            kv: (0..layers.len())
                .map(|_| {
                    let size = OBSERVE_TILE * kvh * dim;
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
            predecessor,
            successor,
            layers,
            block,
            context,
            capacity,
            vocab,
            observed: 0,
        })
    }

    /// Projects the first `rows` rows of the model's last chunk of target
    /// features, at positions `model.position - rows..model.position`, into
    /// every layer's context K/V. Observing from position 0 starts a new
    /// sequence.
    pub fn observe(&mut self, model: &Model, rows: usize) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let start = model
            .position
            .checked_sub(rows)
            .context("observed rows precede the sequence")?;
        ensure!(start <= self.observed, "draft context would skip positions");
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
        let features = Buffer::p(features);
        let t = &self.context;
        for first in (0..rows).step_by(OBSERVE_TILE) {
            let n = OBSERVE_TILE.min(rows - first);
            let pos = start + first;
            let x = unsafe { features.byte_add(first * width * 2) };
            self.nvfp4(&self.fc, x, &t.hidden, n, false)?;
            g.norm(
                &t.hidden,
                Some(&self.hidden_norm),
                None,
                &t.hidden,
                n,
                hidden,
                c.rms_norm_eps,
                0,
            )?;
            let x = Buffer::p(&t.hidden);
            if n <= d.block_size {
                let matrices: [Projection; 10] = std::array::from_fn(|i| {
                    let l = &self.layers[i / 2];
                    let (k, v) = &t.kv[i / 2];
                    if i % 2 == 0 {
                        projection(&l.k, k)
                    } else {
                        projection(&l.v, v)
                    }
                });
                check(unsafe { dr_kv(matrices.as_ptr(), 10, x, n as _) })?;
            }
            for (l, (k, v)) in self.layers.iter().zip(&t.kv) {
                if n > d.block_size {
                    self.nvfp4(&l.k, x, k, n, false)?;
                    self.nvfp4(&l.v, x, v, n, false)?;
                }
                g.norm(k, Some(&l.k_norm), None, k, n * kvh, dim, c.rms_norm_eps, 0)?;
                g.rope_rows(k, n, kvh, dim, pos, c.rope_parameters.rope_theta, 1.)?;
                g.cache_rows(k, v, &l.kc, &l.vc, pos, n, self.capacity, kvh * dim)?;
            }
        }
        self.observed = start + rows;
        Ok(())
    }

    /// Drafts the tokens that follow `token`, which sits at `model.position`
    /// right after the observed context.
    pub fn propose(&mut self, model: &Model, token: u32) -> Result<Vec<u32>> {
        let pos = model.position;
        ensure!(
            pos == self.observed,
            "draft context ends at {} but the model is at {pos}",
            self.observed
        );
        let c = &self.config;
        let d = &c.dflash_config;
        let rows = d.block_size;
        let steps = (rows - 1).min(model.max_context.saturating_sub(pos + 1));
        if steps == 0 {
            return Ok(Vec::new());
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
            self.conv_in(g, &l.attn_conv, &b.normalized, rows)?;
            let x = Buffer::p(&b.convolved);
            self.nvfp4(&l.q, x, &b.q, rows, false)?;
            let kv = [projection(&l.k, &b.k), projection(&l.v, &b.v)];
            check(unsafe { dr_kv(kv.as_ptr(), 2, x, rows as _) })?;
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
                    qh as _,
                    kvh as _,
                    dim as _,
                )
            })?;
            self.nvfp4(&l.o, p(&b.attn), &b.projected, rows, false)?;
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
            self.conv_in(g, &l.mlp_conv, &b.normalized, rows)?;
            let x = p(&b.convolved);
            self.nvfp4(&l.gate, x, &b.gate, rows, false)?;
            self.nvfp4(&l.up, x, &b.up, rows, false)?;
            g.element(&b.gate, Some(&b.up), &b.product, rows * inter, 1, 1.)?;
            self.nvfp4(&l.down, p(&b.product), &b.projected, rows, false)?;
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
        self.nvfp4(&model.head, drafted, &b.logits, steps, true)?;
        let top_k = d.selector_top_k;
        check(unsafe {
            dr_topk(
                p(&b.logits),
                model.head.rows,
                steps as _,
                self.vocab as _,
                top_k as _,
                p(&b.topk_workspace),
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
        let anchor = (token as usize).min(c.vocab_size - 1);
        check(unsafe {
            dr_select(
                p(&b.selector_hidden).byte_add(rank * 2),
                p(&b.candidates),
                p(&b.candidate_scores),
                p(&self.predecessor),
                p(&self.successor),
                anchor as _,
                steps as _,
                top_k as _,
                rank as _,
                p(&b.draft),
                // The parallel walk reads every predecessor. Avoid those
                // extra PCIe reads when the codebooks live in host memory.
                match g.lookup_storage {
                    Storage::Device => p(&b.topk_workspace),
                    Storage::Mapped => std::ptr::null_mut(),
                },
            )
        })?;
        Ok(b.draft
            .read(steps * 4)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect())
    }

    /// W4A16 product of `n` BF16 rows at `x` into `out`.
    fn nvfp4(
        &self,
        m: &Matrix,
        x: *mut c_void,
        out: &Buffer,
        n: usize,
        float_out: bool,
    ) -> Result<()> {
        ensure!(
            m.format == Format::Nvfp4 && m.input_scale.is_none(),
            "draft GEMM requires W4A16 weights"
        );
        let element = if float_out { 4 } else { 2 };
        ensure!(
            out.byte_len() >= n * m.rows * element,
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
                float_out as _,
            )
        })
    }

    /// Projects the convolution deltas from `x` and convolves it into
    /// `block.convolved`; the deltas stay in `block.coeff` for `conv_out`.
    fn conv_in(&self, g: &Gpu, conv: &Conv, x: &Buffer, rows: usize) -> Result<()> {
        let b = &self.block;
        let hidden = self.config.hidden_size;
        g.matmul16(
            &conv.projection.weight,
            x,
            &b.coeff,
            conv.projection.rows,
            rows,
            hidden,
        )?;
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

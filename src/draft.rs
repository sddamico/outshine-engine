//! Muse Glimmer 1.5 `DFlash2` drafter.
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
    checkpoint::{self, Checkpoint},
    gpu::{Buffer, Gpu, Projection, TreeRows, check, fits_nvfp4, int},
    lowbit::{HeadCopy, Lowbit, ScreenedHead},
    model::{Format, Matrix, Model, TextConfig, VERIFY_ROWS},
    speculative::{BLOCK, Tree},
};
use anyhow::{Context as _, Result, ensure};
use lattice::Lattice;
use serde::Deserialize;
use std::{ffi::c_void, path::Path};

// `safe` are those that only compute a size.
unsafe extern "C" {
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
    safe fn dr_attention_workspace(kvheads: i32, window: i32, rows: i32) -> usize;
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
    fn dr_transitions(
        predecessor: *const c_void,
        successor: *const c_void,
        vocab: i32,
        rank: i32,
        hidden: *const c_void,
        candidates: *const c_void,
        top_k: i32,
        steps: i32,
        anchor: i32,
        transitions: *mut c_void,
    ) -> i32;
    safe fn dr_screen_workspace(columns: i32) -> usize;
    fn dr_screen_topk(
        head: *const ScreenedHead<'_>,
        x: *const c_void,
        columns: i32,
        top_k: i32,
        scores: *mut c_void,
        workspace: *mut c_void,
        values: *mut c_void,
        indices: *mut c_void,
    ) -> i32;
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
    #[serde(rename = "dflash_config")]
    dflash: DFlashConfig,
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

impl Config {
    /// Only the shapes that the kernels are written for, and that fit the target.
    fn check(&self, target: &TextConfig) -> Result<()> {
        let d = &self.dflash;
        let hidden = self.hidden_size;
        ensure!(
            hidden == 6656
                && hidden == target.hidden_size
                && d.target_layer_ids == crate::model::TAPS
                && self.vocab_size == target.vocab_size
                && self.num_hidden_layers == 5
                && self.num_attention_heads == 32
                && self.num_key_value_heads == 8
                && self.sliding_window == 2048
                && d.conv_group_size == 16
                && d.conv_kernel_size == 2
                && d.selector_rank == 256
                && self.head_dim == 128
                && !self.is_causal
                && self.layer_types.len() == self.num_hidden_layers
                && self.layer_types.iter().all(|t| t == "sliding_attention")
                && d.block_size == BLOCK
                && d.selector_top_k == 16
                && hidden.is_multiple_of(d.conv_group_size)
                && (d.target_layer_ids.len() * hidden).is_multiple_of(64)
                && self.num_attention_heads * d.block_size <= 64 * self.num_key_value_heads,
            "unsupported DFlash2 drafter configuration"
        );
        ensure!(
            (d.mask_token_id as usize) < target.vocab_size,
            "mask token outside the target vocabulary"
        );
        Ok(())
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
}
/// Draft blocks that one pass fills in. The low-bit products of two take little
/// longer than those of one.
const PASS_BLOCKS: usize = 2;
/// Blocks that wait for the host at most.
const LANES: usize = VERIFY_ROWS / TreeRows::ROWS;

/// Activations of a pass over up to `PASS_BLOCKS` draft blocks.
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
    /// The best tokens after each row but the first, and their scores.
    top_ids: Buffer,
    top_scores: Buffer,
    /// The selector's hidden state `[rows, rank]`.
    selector_hidden: Buffer,
    /// What the host reads of each of `LANES` blocks: the candidates
    /// `[BLOCK, top_k]`, their scores and what each adds after every candidate of the
    /// step before, `[BLOCK, top_k, top_k]`.
    lattices: Buffer,
}
impl Block {
    /// `head_rows` is what the target's head has.
    fn new(c: &Config, head_rows: usize) -> Result<Self> {
        let (qh, kvh, dim) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let (hidden, inter) = (c.hidden_size, c.intermediate_size);
        let d = &c.dflash;
        let (taps, groups) = (d.conv_kernel_size, hidden / d.conv_group_size);
        let rows = PASS_BLOCKS * BLOCK;
        let top_k = d.selector_top_k;
        let (heads, window) = (int(kvh)?, int(c.sliding_window)?);
        let attn_workspace = dr_attention_workspace(heads, window, int(BLOCK)?);
        let screen_workspace = dr_screen_workspace(int(rows)?);
        Ok(Self {
            tokens: Buffer::new(rows * 4)?,
            x: Buffer::zeros(rows * hidden)?,
            normalized: Buffer::zeros(rows * hidden)?,
            convolved: Buffer::zeros(rows * hidden)?,
            coeff: Buffer::zeros(rows * 2 * taps * groups)?,
            q: Buffer::zeros(rows * qh * dim)?,
            k: Buffer::zeros(rows * kvh * dim)?,
            v: Buffer::zeros(rows * kvh * dim)?,
            attn: Buffer::zeros(rows * qh * dim)?,
            attn_workspace: Buffer::new(attn_workspace)?,
            projected: Buffer::zeros(rows * hidden)?,
            gate: Buffer::zeros(rows * inter)?,
            up: Buffer::zeros(rows * inter)?,
            product: Buffer::zeros(rows * inter)?,
            operands: Buffer::new(Lowbit::operand_bytes(rows, inter))?,
            screen_scores: Buffer::new(rows * head_rows * 4)?,
            screen_workspace: Buffer::new(screen_workspace)?,
            top_ids: Buffer::new(rows * top_k * 4)?,
            top_scores: Buffer::new(rows * top_k * 4)?,
            selector_hidden: Buffer::zeros(rows * d.selector_rank)?,
            lattices: Buffer::new(LANES * BLOCK * top_k * (2 + top_k) * 4)?,
        })
    }
}
/// The last emitted token of a conversation, whose drafts it needs.
pub struct Anchor<'a> {
    pub context: &'a Context,
    /// Right after the observed context.
    pub position: usize,
    pub token: u32,
    pub sampler: &'a Sampler,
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
    head_screen: Option<HeadCopy>,
    /// The selector's rows of a token as the one before and as the candidate.
    predecessor: Buffer,
    successor: Buffer,
    layers: Vec<Layer>,
    block: Block,
    context: ContextRows,
    capacity: usize,
    vocab: usize,
}

/// What the drafter knows of one conversation: the K/V of the target's features,
/// in a ring for each layer.
pub struct Context {
    kv: Vec<[Buffer; 2]>,
    capacity: usize,
    width: usize,
    /// Positions `first..observed` hold target context.
    first: usize,
    observed: usize,
}
impl Context {
    /// Oldest position in the context of a sequence that continues at
    /// `position`.
    pub fn oldest(&self, position: usize) -> usize {
        if position > self.observed {
            return position;
        }
        self.first
            .max(self.observed.saturating_sub(self.capacity))
            .min(position)
    }
    pub(crate) fn ring_kv(&self) -> impl Iterator<Item = Rows<'_>> {
        self.kv.iter().flatten().map(|buffer| Rows {
            buffer,
            slots: self.capacity,
            width: self.width,
        })
    }
    /// The model continues at `position`. What it reads from there may never
    /// reach the drafter, whose later rows belong to another continuation.
    pub(crate) fn rewind(&mut self, position: usize) {
        if position < self.observed {
            self.first = self.oldest(position);
            self.observed = position;
        }
    }
    /// Takes over what `other` knows of the first `tokens` tokens.
    pub(crate) fn copy_from(&mut self, gpu: &Gpu, other: &Self, tokens: usize) -> Result<()> {
        for (to, from) in self.ring_kv().zip(other.ring_kv()) {
            gpu.copy(from.buffer, 0, to.buffer, 0, from.slots * from.width)?;
        }
        (self.first, self.observed) = (other.first, other.observed);
        self.rewind(tokens);
        Ok(())
    }
    pub(crate) fn resume_from(&mut self, position: usize, first: usize) {
        self.observed = position;
        self.first = first.min(position);
    }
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

/// A W4A16 matrix and where its product with `n` BF16 rows goes.
fn projection(m: &Matrix, out: &Buffer, n: usize) -> Result<Projection> {
    let scales = m.scales()?;
    ensure!(
        m.format == Format::Nvfp4 && m.input_scale.is_none(),
        "expected a W4A16 matrix"
    );
    fits_nvfp4(&m.weight, scales, m.rows * m.cols)?;
    Ok(Projection {
        weight: m.weight.p(),
        scales: scales.p(),
        global: m.global,
        out: out.at(0, n * m.rows)?,
    })
}

impl Layer {
    fn load(ck: &mut Checkpoint, g: &Gpu, c: &Config, i: usize) -> Result<Self> {
        let (qh, kvh, dim) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let (hidden, inter) = (c.hidden_size, c.intermediate_size);
        let d = &c.dflash;
        let (taps, groups) = (d.conv_kernel_size, hidden / d.conv_group_size);
        let base = format!("layers.{i}");
        let mut conv = |name: &str| -> Result<Conv> {
            Ok(Conv {
                base: vector(
                    ck,
                    &format!("{base}.{name}.base_kernel"),
                    &[2, taps, hidden],
                )?,
                projection: Lowbit::fit(
                    &matrix(
                        ck,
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
            matrix(ck, g, &format!("{base}.{name}"), Format::Nvfp4, rows, cols)
        };
        let context_k = nvfp4("self_attn.k_proj", kvh * dim, hidden)?.with_swizzled_scales(g)?;
        let context_v = nvfp4("self_attn.v_proj", kvh * dim, hidden)?.with_swizzled_scales(g)?;
        let mut copy = |name: &str, bits, rows, cols| Lowbit::fit(&nvfp4(name, rows, cols)?, bits);
        let q = copy("self_attn.q_proj", PROJECTION_BITS, qh * dim, hidden)?;
        let o = copy("self_attn.o_proj", PROJECTION_BITS, hidden, qh * dim)?;
        let gate = copy("mlp.gate_proj", MLP_BITS, inter, hidden)?;
        let up = copy("mlp.up_proj", MLP_BITS, inter, hidden)?;
        let down = copy("mlp.down_proj", MLP_BITS, hidden, inter)?;
        Ok(Self {
            input_norm: vector(ck, &format!("{base}.input_layernorm.weight"), &[hidden])?,
            post_attn_norm: vector(
                ck,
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
            q_norm: vector(ck, &format!("{base}.self_attn.q_norm.weight"), &[dim])?,
            k_norm: vector(ck, &format!("{base}.self_attn.k_norm.weight"), &[dim])?,
            gate,
            up,
            down,
        })
    }
}

/// FP32 product of `n` BF16 rows with a W4A16 matrix.
pub fn gemm4_float(m: &Matrix, x: &Buffer, out: &Buffer, n: usize) -> Result<()> {
    // A float takes the room of two BF16 values.
    let p = projection(m, out, 2 * n)?;
    let x = x.at(0, n * m.cols)?;
    let (rows, n, cols) = (int(m.rows)?, int(n)?, int(m.cols)?);
    // SAFETY: `projection` checked the matrix and the output, `at` the rows of `x`.
    check(unsafe { dr_gemm4(p.weight, p.scales, p.global, x, p.out, rows, n, cols, 1) })
}

fn words<T>(bytes: &[u8], word: fn([u8; 4]) -> T) -> Vec<T> {
    bytes.as_chunks().0.iter().copied().map(word).collect()
}

impl Draft {
    pub fn load(root: &Path, model: &Model) -> Result<Self> {
        let c: Config = checkpoint::json(&root.join("config.json"))?;
        let d = &c.dflash;
        let hidden = c.hidden_size;
        c.check(&model.config)?;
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
        let mut codebook = |name: &str| -> Result<Buffer> {
            let info = ck.info(name)?;
            ensure!(
                info.dtype == "BF16" && info.shape == shape_of,
                "draft tensor {name} must be BF16 {shape_of:?}"
            );
            Buffer::upload_in(&ck.read(name)?, g.lookup_storage)
        };
        let predecessor = codebook("candidate_selector.predecessor_codebook")?;
        let successor = codebook("candidate_selector.successor_codebook")?;
        let capacity = model.ring_slots.max(c.sliding_window);
        let mut layers = Vec::new();
        for i in 0..c.num_hidden_layers {
            layers.push(Layer::load(&mut ck, g, &c, i)?);
        }
        let block = Block::new(&c, head.rows)?;
        let rows = BLOCK;
        let context = ContextRows {
            hidden: Buffer::zeros(rows * hidden)?,
            kv: (0..layers.len())
                .map(|_| {
                    let size = rows * c.num_key_value_heads * c.head_dim;
                    Ok((Buffer::zeros(size)?, Buffer::zeros(size)?))
                })
                .collect::<Result<_>>()?,
        };
        g.sync()?;
        tracing::info!(
            layers = layers.len(),
            block = BLOCK,
            top_k = d.selector_top_k,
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
        })
    }

    /// Fits the low-bit copy of the target's head that `propose` lists its
    /// candidates from, if media keep their room. Everything else that stays
    /// on the GPU, but for the target's own copy, must be loaded by now.
    /// Returns whether there is a copy.
    pub fn screen_head(&mut self, model: &Model) -> Result<bool> {
        if self.head_screen.is_none() {
            self.head_screen = HeadCopy::fit(&model.gpu, &model.head, HEAD_BITS)?;
        }
        Ok(self.head_screen.is_some())
    }

    /// Empty GPU memory for a conversation.
    pub fn context(&self) -> Result<Context> {
        let c = &self.config;
        let width = c.num_key_value_heads * c.head_dim;
        let ring = || Buffer::zeros(self.capacity * width);
        let kv = self.layers.iter().map(|_| Ok([ring()?, ring()?]));
        Ok(Context {
            kv: kv.collect::<Result<_>>()?,
            capacity: self.capacity,
            width,
            first: 0,
            observed: 0,
        })
    }

    /// Projects `rows` rows of the target features of the model's last pass, from
    /// row `first_row` on, into every layer's context K/V. They are the last tokens
    /// of a sequence of `position`. Earlier positions the drafter never saw stay out
    /// of its context.
    pub fn observe(
        &self,
        context: &mut Context,
        model: &Model,
        position: usize,
        first_row: usize,
        rows: usize,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let start = position
            .checked_sub(rows)
            .context("observed rows precede the sequence")?;
        let c = &self.config;
        let g = &model.gpu;
        let hidden = c.hidden_size;
        let (kvh, dim) = (c.num_key_value_heads, c.head_dim);
        let d = &c.dflash;
        let width = self.fc.cols;
        let (features, available) = model.draft_features()?;
        ensure!(
            first_row + rows <= available,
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
        let store = |(l, [kc, vc]): (&Layer, &[Buffer; 2]), k: &Buffer, v: &Buffer| {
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
            g.rope_rows(k, 0, rows, kvh, dim, start, theta, 1.)?;
            g.cache_rows(k, v, kc, vc, start, rows, self.capacity, kvh * dim)
        };
        if rows > d.block_size {
            let t = model.idle()?;
            t.terms.encode(g, features, first_row, rows, width)?;
            t.terms.multiply(g, [(&self.fc, t.hidden)], rows)?;
            normalize(t.hidden)?;
            t.terms.encode(g, t.hidden, 0, rows, hidden)?;
            for (l, ring) in self.layers.iter().zip(&context.kv) {
                t.terms
                    .multiply(g, [(&l.context_k, t.k), (&l.context_v, t.v)], rows)?;
                store((l, ring), t.k, t.v)?;
            }
        } else {
            let t = &self.context;
            let features = features.at(first_row * width, rows * width)?;
            let fc = projection(&self.fc, &t.hidden, rows)?;
            let (n, count) = (int(rows)?, int(2 * self.layers.len())?);
            let (m, k) = (int(self.fc.rows)?, int(width)?);
            // SAFETY: `projection` checked the matrix and the output, `at` the rows of
            // features.
            check(unsafe {
                dr_gemm4(
                    fc.weight, fc.scales, fc.global, features, fc.out, m, n, k, 0,
                )
            })?;
            normalize(&t.hidden)?;
            let layers = self.layers.iter().zip(&t.kv);
            let matrices = layers.flat_map(|(l, (k, v))| [(&l.context_k, k), (&l.context_v, v)]);
            let matrices: Vec<_> = matrices
                .map(|(m, out)| projection(m, out, rows))
                .collect::<Result<_>>()?;
            let hidden = t.hidden.at(0, rows * hidden)?;
            // SAFETY: `load` made all these matrices for rows of `hidden` and for the 1,024
            // outputs that the kernel writes. `projection` and `at` checked the buffers.
            check(unsafe { dr_kv(matrices.as_ptr(), count, hidden, n) })?;
            let layers = self.layers.iter().zip(&context.kv);
            for (layer, (k, v)) in layers.zip(&t.kv) {
                store(layer, k, v)?;
            }
        }
        context.first = context.oldest(start);
        context.observed = start + rows;
        Ok(())
    }
    /// Observes a chunk of a prompt of `end` tokens unless its rows leave the
    /// drafter's window before the prompt ends.
    pub fn observe_prompt(
        &self,
        context: &mut Context,
        model: &Model,
        position: usize,
        rows: usize,
        end: usize,
    ) -> Result<()> {
        if position + 2 * self.config.sliding_window <= end {
            return Ok(());
        }
        self.observe(context, model, position, 0, rows)
    }
    /// Drafts a tree of continuations of each anchor. The trees fit the context limit
    /// and lean to the tokens that the noise of the samplers' next draws favors.
    pub fn propose(&self, model: &Model, anchors: &[Anchor<'_>]) -> Result<Vec<Tree>> {
        ensure!(anchors.len() <= LANES, "too many draft trees");
        let top_k = self.config.dflash.selector_top_k;
        for (i, anchors) in anchors.chunks(PASS_BLOCKS).enumerate() {
            self.fill_blocks(model, anchors, i * PASS_BLOCKS)?;
        }
        let (listed, size) = (BLOCK * top_k, BLOCK * top_k * (2 + top_k));
        let read = self.block.lattices.read(anchors.len() * size * 4)?;
        let lattices = anchors.iter().zip(read.chunks_exact(size * 4));
        let trees = lattices.map(|(anchor, lattice)| {
            // The tree fills its part of a verify pass, which must fit the context.
            let pass = TreeRows::ROWS.min(model.max_context.saturating_sub(anchor.position));
            let steps = (BLOCK - 1).min(pass.saturating_sub(1));
            if steps == 0 {
                return Tree::new(anchor.token);
            }
            let (ids, scores) = lattice.split_at(listed * 4);
            let scores = words(scores, f32::from_le_bytes);
            let (unary, transitions) = scores.split_at(listed);
            Lattice {
                candidates: &words(&ids[..steps * top_k * 4], u32::from_le_bytes),
                unary: &unary[..steps * top_k],
                transitions: &transitions[..steps * top_k * top_k],
                top_k,
            }
            .grow(anchor.token, pass, |step, token| {
                anchor.sampler.noise(step, token)
            })
        });
        Ok(trees.collect())
    }
    /// One pass over the blocks of up to `PASS_BLOCKS` anchors, whose lattices go to
    /// `lattices` from number `first` on.
    fn fill_blocks(&self, model: &Model, anchors: &[Anchor<'_>], first: usize) -> Result<()> {
        for Anchor {
            context, position, ..
        } in anchors
        {
            ensure!(
                *position == context.observed,
                "draft context ends at {} but the model is at {position}",
                context.observed
            );
        }
        let c = &self.config;
        let d = &c.dflash;
        let rows = anchors.len() * BLOCK;
        let g = &model.gpu;
        let b = &self.block;
        let (hidden, inter) = (c.hidden_size, c.intermediate_size);
        let (qh, kvh, dim) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let eps = c.rms_norm_eps;
        let ids: Vec<u8> = anchors
            .iter()
            .flat_map(|a| {
                std::iter::once(a.token).chain(std::iter::repeat_n(d.mask_token_id, BLOCK - 1))
            })
            .flat_map(u32::to_le_bytes)
            .collect();
        b.tokens.write(&ids)?;
        let embed = &model.embed;
        g.embed_rows(
            &embed.weight,
            embed.scales()?,
            embed.global,
            &b.x,
            &b.tokens,
            rows,
            hidden,
        )?;
        for (i, l) in self.layers.iter().enumerate() {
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
            for (block, anchor) in anchors.iter().enumerate() {
                self.attend(g, block * BLOCK, anchor, i)?;
            }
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
        self.select(model, anchors, first)
    }

    /// Attention of the block of `anchor`, whose rows start at `row`, in layer `i`.
    fn attend(&self, g: &Gpu, row: usize, anchor: &Anchor<'_>, i: usize) -> Result<()> {
        let c = &self.config;
        let b = &self.block;
        let (qh, kvh, dim) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let theta = c.rope_parameters.rope_theta;
        let pos = anchor.position;
        g.rope_rows(&b.q, row, BLOCK, qh, dim, pos, theta, 1.)?;
        g.rope_rows(&b.k, row, BLOCK, kvh, dim, pos, theta, 1.)?;
        let rows = |x: &Buffer, heads| x.at(row * heads * dim, BLOCK * heads * dim);
        let (q, out) = (rows(&b.q, qh)?, rows(&b.attn, qh)?);
        let (k, v) = (rows(&b.k, kvh)?, rows(&b.v, kvh)?);
        let [kc, vc] = &anchor.context.kv[i];
        let ring = self.capacity * kvh * dim;
        let (kc, vc) = (kc.at(0, ring)?, vc.at(0, ring)?);
        let (pos, rows, capacity) = (int(pos)?, int(BLOCK)?, int(self.capacity)?);
        let (window, low) = (int(c.sliding_window)?, int(anchor.context.first)?);
        let (qh, kvh, dim) = (int(qh)?, int(kvh)?, int(dim)?);
        let workspace = b.attn_workspace.p();
        // SAFETY: `at` checked the rows of the block and both rings. The workspace was made
        // for these heads, this window and as many rows.
        check(unsafe {
            dr_attention(
                q, k, v, kc, vc, out, workspace, pos, rows, capacity, window, low, qh, kvh, dim,
            )
        })
    }

    /// Lists the candidates for every row and scores each after each of the step before.
    fn select(&self, model: &Model, anchors: &[Anchor<'_>], first: usize) -> Result<()> {
        let c = &self.config;
        let d = &c.dflash;
        let b = &self.block;
        let g = &model.gpu;
        let hidden = c.hidden_size;
        let rows = anchors.len() * BLOCK;
        let (top_k, rank) = (d.selector_top_k, d.selector_rank);
        g.matmul16(
            &self.selector_projection.weight,
            &b.normalized,
            &b.selector_hidden,
            rank,
            rows,
            hidden,
        )?;
        // A block's first row is the anchor; the others predict the drafted tokens.
        // The rows from the first block's second on are listed in one go.
        let listed = rows - 1;
        let drafted = b.normalized.at(hidden, listed * hidden)?;
        let screened = ScreenedHead::new(&model.head, self.head_screen.as_ref(), self.vocab)?;
        // A score and an id take the room of two BF16 values.
        let all = b.screen_scores.at(0, 2 * listed * model.head.rows)?;
        let scores = b.top_scores.at(0, 2 * listed * top_k)?;
        let ids = b.top_ids.at(0, 2 * listed * top_k)?;
        let (columns, keep) = (int(listed)?, int(top_k)?);
        let workspace = b.screen_workspace.p();
        // SAFETY: `at` checked the rows and the outputs. The workspace was made for the
        // rows of `PASS_BLOCKS` blocks, which `b.normalized` holds at most.
        check(unsafe {
            dr_screen_topk(
                &raw const screened,
                drafted,
                columns,
                keep,
                all,
                workspace,
                scores,
                ids,
            )
        })?;
        let (listed, steps) = (BLOCK * top_k, BLOCK - 1);
        let codebook = c.vocab_size * rank;
        let predecessor = self.predecessor.at(0, codebook)?;
        let successor = self.successor.at(0, codebook)?;
        for (block, anchor) in anchors.iter().enumerate() {
            let row = block * BLOCK;
            // Counted in values of two bytes, as buffers are.
            let lattice = (first + block) * listed * (2 + top_k) * 2;
            let (from, len) = (row * top_k * 2, steps * top_k * 2);
            g.copy(&b.top_ids, from, &b.lattices, lattice, len)?;
            g.copy(&b.top_scores, from, &b.lattices, lattice + listed * 2, len)?;
            let hidden = b.selector_hidden.at((row + 1) * rank, steps * rank)?;
            let candidates = b.top_ids.at(from, len)?;
            let transitions = b.lattices.at(lattice + listed * 4, len * top_k)?;
            let (vocab, rank) = (int(c.vocab_size)?, int(rank)?);
            let (top_k, steps) = (int(top_k)?, int(steps)?);
            let anchor = i32::try_from(anchor.token)?;
            // SAFETY: `at` checked every operand. The kernel keeps candidates and the
            // anchor within the codebooks.
            check(unsafe {
                dr_transitions(
                    predecessor,
                    successor,
                    vocab,
                    rank,
                    hidden,
                    candidates,
                    top_k,
                    steps,
                    anchor,
                    transitions,
                )
            })?;
        }
        Ok(())
    }

    /// Products of `n` BF16 rows at `x` with copies of one width and code size.
    fn multiply<const N: usize>(
        &self,
        x: &Buffer,
        copies: [(&Lowbit, &Buffer); N],
        n: usize,
    ) -> Result<()> {
        Lowbit::multiply(copies, x, &self.block.operands, n)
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
        let c = &self.config;
        let d = &c.dflash;
        let (n, taps) = (rows * c.hidden_size, 2 * d.conv_kernel_size);
        let coeff = self.block.coeff.at(0, taps * n / d.conv_group_size)?;
        let base = conv.base.at(0, taps * c.hidden_size)?;
        let (x, out, rows) = (x.at(0, n)?, out.at(0, n)?, int(rows)?);
        // SAFETY: `at` checked the rows, the deltas and the kernel of both sides.
        check(unsafe { dr_conv(x, coeff, base, out, rows, side) })
    }
}

/// GPU tests: `cargo test --release draft -- --ignored --test-threads=1`.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{gpu::PagePool, model::Sequence};

    const CHUNK: usize = 400;

    fn load() -> Result<(Model, Draft, Sequence, Context)> {
        let root = Path::new("models/Muse-Glimmer-1.5-30B-NVFP4");
        let mut model = Model::load(root, 4096, CHUNK)?;
        model.enable_dflash()?;
        let assistant = Path::new("models/Muse-Glimmer-1.5-30B-NVFP4-assistant");
        let draft = Draft::load(assistant, &model)?;
        let sequence = model.sequence(&PagePool::new(4096)?)?;
        let context = draft.context()?;
        Ok((model, draft, sequence, context))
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
        let (mut model, draft, mut s, mut c) = load()?;
        let block = draft.config.dflash.block_size;
        let ids: Vec<u32> = (1000..).take(CHUNK).collect();
        model.prefill(&mut s, &ids, &vec![None; CHUNK], || false)?;

        let mut first_rows = |rows: usize| -> Result<Vec<Vec<f32>>> {
            for r in c.ring_kv() {
                r.buffer.write(&vec![0; block * r.width * 2])?;
            }
            draft.observe(&mut c, &model, rows, 0, rows)?;
            c.ring_kv()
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
        let (mut model, draft, mut s, mut c) = load()?;
        let kept: usize = ROUNDS.iter().map(|round| round.1).sum();
        let ids: Vec<u32> = (1000..).take(PROMPT + kept).collect();
        let read = |model: &mut Model, s: &mut Sequence, c: &mut Context, ids: &[u32]| {
            let observe = |m: &Model, s: &Sequence, rows| draft.observe(c, m, s.position, 0, rows);
            model.prefill_observed(s, ids, &vec![None; ids.len()], || false, observe)
        };
        // The context of the kept rows, which it then clears.
        let context = |c: &Context| -> Result<Vec<Vec<f32>>> {
            let rows = |r: Rows<'_>| {
                let (first, all) = (PROMPT * r.width, ids.len() * r.width);
                let rows = r.buffer.to_floats(all)?.split_off(first);
                r.buffer.write_at(first * 2, &vec![0; rows.len() * 2])?;
                Ok(rows)
            };
            c.ring_kv().map(rows).collect()
        };
        read(&mut model, &mut s, &mut c, &ids[..PROMPT])?;
        let mut next = PROMPT;
        for (rows, kept) in ROUNDS {
            let rejected = std::iter::repeat_n(7, rows - kept);
            let drafts = ids[next + 1..next + kept].iter().copied().chain(rejected);
            model.verify(&mut s, &Tree::chain(ids[next], &drafts.collect::<Vec<_>>()))?;
            model.keep(&mut s, 0, &(0..kept).collect::<Vec<_>>())?;
            draft.observe(&mut c, &model, s.position, 0, kept)?;
            next += kept;
        }
        let rounds = context(&c)?;
        s.resume_from(PROMPT, 0, 0);
        c.rewind(PROMPT);
        let mut next = PROMPT;
        for (_, kept) in ROUNDS {
            read(&mut model, &mut s, &mut c, &ids[next..next + kept])?;
            next += kept;
        }
        for (i, (expected, actual)) in context(&c)?.iter().zip(&rounds).enumerate() {
            let error = error(expected, actual);
            assert!(error < 0.03, "matrix {i} differs by {error}");
        }
        Ok(())
    }

    /// A conversation's drafts must not depend on whose blocks share the pass, nor
    /// on their place in it.
    #[test]
    #[ignore = "requires both checkpoints and exclusive GPU access"]
    fn conversations_draft_together_as_alone() -> Result<()> {
        // Unlike lengths, so that a block read at another's position would show.
        const PROMPTS: [(usize, usize); 3] = [(0, 700), (900, 350), (1500, 90)];
        let (mut model, mut draft, ..) = load()?;
        draft.screen_head(&model)?;
        let prompt = crate::prompt::Prompt::load(Path::new("models/Muse-Glimmer-1.5-30B-NVFP4"))?;
        let ids = prompt.encode(include_str!("../kernels/engine.cu"))?;
        let pool = PagePool::new(3 * 4096)?;
        let mut contexts = Vec::new();
        for (first, tokens) in PROMPTS {
            let (mut s, mut c) = (model.sequence(&pool)?, draft.context()?);
            let ids = &ids[first..first + tokens];
            let observe =
                |m: &Model, s: &Sequence, rows| draft.observe(&mut c, m, s.position, 0, rows);
            model.prefill_observed(&mut s, ids, &vec![None; tokens], || false, observe)?;
            contexts.push((c, tokens, ids[tokens - 1]));
        }
        let sampler = Sampler::new(0., 1., 1, 1);
        let anchors = |order: &[usize]| -> Vec<Anchor<'_>> {
            let anchor = |&i: &usize| {
                let (context, position, token) = &contexts[i];
                Anchor {
                    context,
                    position: *position,
                    token: *token,
                    sampler: &sampler,
                }
            };
            order.iter().map(anchor).collect()
        };
        let mut alone = Vec::new();
        for i in 0..PROMPTS.len() {
            alone.extend(draft.propose(&model, &anchors(&[i]))?);
        }
        assert!(alone[0] != alone[1] && alone[1] != alone[2]);
        for order in [[0, 1, 2], [2, 0, 1], [1, 2, 0]] {
            let together = draft.propose(&model, &anchors(&order))?;
            for (tree, i) in together.iter().zip(order) {
                assert_eq!(*tree, alone[i], "conversation {i} of {order:?}");
            }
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
        let (mut model, mut draft, mut s, mut c) = load()?;
        let block = draft.config.dflash.block_size;
        let prompt = crate::prompt::Prompt::load(Path::new("models/Muse-Glimmer-1.5-30B-NVFP4"))?;
        draft.screen_head(&model)?;
        let mut screen = draft.head_screen.take();
        ensure!(screen.is_some(), "no room for the head screen");
        let sampler = Sampler::new(0., 1., 1, 1);
        // Drafts that follow the text, by the head and by its copy.
        let mut followed = [0; 2];
        let texts = [
            include_str!("../kernels/engine.cu"),
            include_str!("gpu.rs"),
            include_str!("model.rs"),
        ];
        for text in texts {
            let ids = prompt.encode(text)?;
            s.position = 0;
            c.rewind(0);
            let observe =
                |m: &Model, s: &Sequence, rows| draft.observe(&mut c, m, s.position, 0, rows);
            model.prefill_observed(
                &mut s,
                &ids[..PROMPT],
                &vec![None; PROMPT],
                || false,
                observe,
            )?;
            for anchor in (PROMPT..).step_by(block).take(ANCHORS) {
                for followed in &mut followed {
                    let mut trees = draft.propose(
                        &model,
                        &[Anchor {
                            context: &c,
                            position: s.position,
                            token: ids[anchor],
                            sampler: &sampler,
                        }],
                    )?;
                    let tree = trees.remove(0);
                    let mut next = anchor;
                    let walk = tree.walk(|_| {
                        next += 1;
                        Ok(ids[next])
                    })?;
                    *followed += walk.path.len() - 1;
                    std::mem::swap(&mut screen, &mut draft.head_screen);
                }
                model.verify(
                    &mut s,
                    &Tree::chain(ids[anchor], &ids[anchor + 1..anchor + block]),
                )?;
                model.keep(&mut s, 0, &(0..block).collect::<Vec<_>>())?;
                draft.observe(&mut c, &model, s.position, 0, block)?;
            }
        }
        let [head, copy] = followed;
        println!(
            "{ANCHORS} anchors in each text: {head} drafts follow the text by the head, {copy} by its copy"
        );
        assert!(copy * 100 >= head * 99);
        Ok(())
    }
}

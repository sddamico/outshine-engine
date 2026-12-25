use crate::{
    checkpoint::{self, Checkpoint},
    gpu::{
        AttentionLane, Buffer, CompressedHeadScales, Gpu, NibbleScales, PackedScales, PagePool,
        RadixWeights, Storage, TiledDown, TreeRows, UpPrefetch, is_tiled,
    },
};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::path::Path;

#[derive(Debug, Clone, Copy)]
pub enum MemoryMode {
    Device,
    MappedEmbeddings,
    LowVram,
}

impl TextConfig {
    fn softcap(&self, logit: f32) -> f32 {
        self.final_logit_softcapping
            * (logit * self.output_multiplier / self.final_logit_softcapping).tanh()
    }
}

mod dflash;
mod sequence;
pub use dflash::TAPS;
pub use dflash::{Draws, VERIFY_ROWS};
pub use sequence::Sequence;

#[derive(Clone, Deserialize, Debug)]
pub struct TextConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub sliding_window: usize,
    pub rms_norm_eps: f32,
    pub post_norm_eps: f32,
    pub qk_scale_factor: f32,
    pub output_multiplier: f32,
    pub final_logit_softcapping: f32,
    pub layer_types: Vec<String>,
    pub layer_rope_theta: Vec<f32>,
    pub max_position_embeddings: usize,
}
#[derive(Deserialize)]
pub struct Config {
    pub text_config: TextConfig,
}

pub struct Matrix {
    pub weight: Buffer,
    pub scales: Option<Buffer>,
    pub swizzled: Option<Buffer>,
    pub packed_scales: Option<PackedScales>,
    pub global: f32,
    pub input_scale: Option<f32>,
    pub rows: usize,
    pub cols: usize,
    pub format: Format,
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Nvfp4,
    Mxfp8,
    Bf16,
}
impl Matrix {
    pub fn load(ck: &mut Checkpoint, gpu: &Gpu, name: &str) -> Result<Self> {
        Self::load_in(ck, gpu, name, Storage::Device)
    }
    pub(crate) fn load_in(
        ck: &mut Checkpoint,
        gpu: &Gpu,
        name: &str,
        storage: Storage,
    ) -> Result<Self> {
        let info = ck.info(&format!("{name}.weight"))?.clone();
        ensure!(info.shape.len() == 2, "matrix {name} must be 2D");
        let rows = info.shape[0];
        let format = match info.dtype.as_str() {
            "U8" => Format::Nvfp4,
            "F8_E4M3" => Format::Mxfp8,
            "BF16" => Format::Bf16,
            x => anyhow::bail!("unsupported matrix dtype {x}"),
        };
        let cols = info.shape[1] * if format == Format::Nvfp4 { 2 } else { 1 };
        let weight = Buffer::upload_in(&ck.read(&format!("{name}.weight"))?, storage)?;
        let scales = match format {
            Format::Nvfp4 => Some("weight_scale"),
            Format::Mxfp8 => Some("weight_scale_inv"),
            Format::Bf16 => None,
        };
        let scales = scales
            .map(|scales| Buffer::upload_in(&ck.read(&format!("{name}.{scales}"))?, storage))
            .transpose()?;
        let global = if format == Format::Nvfp4 {
            ck.scalar(&format!("{name}.weight_scale_2"))?
        } else {
            1.
        };
        let input_scale = if ck.has(&format!("{name}.input_scale")) {
            Some(ck.scalar(&format!("{name}.input_scale"))?)
        } else {
            None
        };
        let attention = matches!((rows, cols), (4096 | 256, 6656) | (6656, 4096));
        let swizzled = if input_scale.is_some()
            || (format == Format::Nvfp4 && attention && gpu.lookup_storage == Storage::Device)
        {
            let scales = scales.as_ref().context("an input scale without NVFP4")?;
            Some(gpu.swizzle(scales, rows, cols)?)
        } else {
            None
        };
        let packed_scales = if gpu.lookup_storage == Storage::Device
            && input_scale.is_some()
            && matches!((rows, cols), (19968, 6656) | (6656, 19968))
        {
            let scales = scales.as_ref().context("an input scale without NVFP4")?;
            Some(gpu.pack_scales5(scales, rows, cols)?)
        } else {
            None
        };
        let scales = scales.filter(|_| input_scale.is_none());
        Ok(Self {
            weight,
            scales,
            swizzled,
            packed_scales,
            global,
            input_scale,
            rows,
            cols,
            format,
        })
    }
    /// The scales of a W4A16 or MXFP8 matrix, as the checkpoint stores them.
    pub fn scales(&self) -> Result<&Buffer> {
        self.scales.as_ref().context("the matrix has no scales")
    }
    /// The scales in the order that the tiled products read.
    pub fn swizzled(&self) -> Result<&Buffer> {
        let scales = self.swizzled.as_ref();
        scales.context("the matrix has no swizzled scales")
    }
    pub fn forward(&self, gpu: &Gpu, x: &Buffer, out: &Buffer, scratch: &Scratch) -> Result<()> {
        if let Some(input) = self.input_scale {
            gpu.quant4(
                x,
                None,
                &scratch.packed,
                &scratch.scales,
                1,
                self.cols,
                input,
            )?;
            gpu.matmul4(
                &self.weight,
                self.swizzled()?,
                &scratch.packed,
                &scratch.scales,
                out,
                self.rows,
                1,
                self.cols,
                self.global * input,
            )
        } else {
            match self.format {
                Format::Nvfp4 => gpu.gemv4(
                    &self.weight,
                    self.scales()?,
                    self.global,
                    x,
                    out,
                    self.rows,
                    self.cols,
                ),
                Format::Bf16 => gpu.matmul16(&self.weight, x, out, self.rows, 1, self.cols),
                Format::Mxfp8 => anyhow::bail!("MXFP8 linear requires vision execution"),
            }
        }
    }
    /// Multiplies `n` activation rows. W4A16 matrices are expanded into `dense`
    /// with the same BF16 rounding as the decode GEMV, then multiplied in one
    /// BF16 GEMM.
    fn forward_rows(
        &self,
        gpu: &Gpu,
        x: &Buffer,
        out: &Buffer,
        n: usize,
        scratch: &Scratch,
        dense: &Buffer,
    ) -> Result<()> {
        if let Some(input) = self.input_scale {
            let padded = n.next_multiple_of(16);
            gpu.quant4(
                x,
                None,
                &scratch.packed,
                &scratch.scales,
                padded,
                self.cols,
                input,
            )?;
            return gpu.matmul4(
                &self.weight,
                self.swizzled()?,
                &scratch.packed,
                &scratch.scales,
                out,
                self.rows,
                padded,
                self.cols,
                self.global * input,
            );
        }
        if self.multiplies_packed(n) {
            return gpu.gemm4_rows(
                x,
                &self.weight,
                self.scales()?,
                self.global,
                out,
                [self.rows, n, self.cols],
            );
        }
        let weight = match self.format {
            Format::Bf16 => &self.weight,
            Format::Nvfp4 => {
                self.dense_into(gpu, dense)?;
                dense
            }
            Format::Mxfp8 => anyhow::bail!("MXFP8 linear requires vision execution"),
        };
        gpu.matmul16(weight, x, out, self.rows, n, self.cols)
    }
    /// Prepares a W4A16 matrix for `gpu.multiply_terms`.
    pub(crate) fn with_swizzled_scales(mut self, gpu: &Gpu) -> Result<Self> {
        let scales = self.scales.as_ref().context("expected a W4A16 matrix")?;
        self.swizzled = Some(gpu.swizzle(scales, self.rows, self.cols)?);
        Ok(self)
    }
    const fn multiplies_terms(&self, n: usize) -> bool {
        n > 16 && self.input_scale.is_none() && self.swizzled.is_some()
    }
    fn multiplies_packed(&self, n: usize) -> bool {
        n <= 16 && self.input_scale.is_none() && self.format == Format::Nvfp4
    }
    fn dense_into(&self, gpu: &Gpu, out: &Buffer) -> Result<()> {
        self.expand(gpu, &self.weight, self.scales()?, out)
    }
    /// `dense_into` by way of `staging` for a matrix in pinned host memory.
    pub(crate) fn dense_through(&self, gpu: &Gpu, staging: &Scratch, out: &Buffer) -> Result<()> {
        let (weight, scales) = (&self.weight, self.scales()?);
        if weight.is_on_gpu() {
            return self.dense_into(gpu, out);
        }
        gpu.copy(weight, 0, &staging.packed, 0, weight.byte_len() / 2)?;
        gpu.copy(scales, 0, &staging.scales, 0, scales.byte_len() / 2)?;
        self.expand(gpu, &staging.packed, &staging.scales, out)
    }
    fn expand(&self, gpu: &Gpu, weight: &Buffer, scales: &Buffer, out: &Buffer) -> Result<()> {
        ensure!(self.format != Format::Bf16, "matrix is already dense");
        gpu.dequant(
            weight,
            scales,
            out,
            self.rows * self.cols,
            i32::from(self.format != Format::Nvfp4),
            self.global,
        )
    }
}
fn vector(ck: &mut Checkpoint, name: &str) -> Result<Buffer> {
    ensure!(
        ck.info(name)?.dtype == "BF16",
        "expected BF16 vector {name}"
    );
    Buffer::upload(&ck.read(name)?)
}
struct Layer {
    q: Matrix,
    k: Matrix,
    v: Matrix,
    gate: Matrix,
    o: Matrix,
    up: Matrix,
    mlp_gate: Matrix,
    down: Matrix,
    tiled_down: Option<TiledDown>,
    /// Up then gate.
    gate_up_nibble: Option<[NibbleScales; 2]>,
    gate_up_radix: Option<RadixWeights>,
    input_norm: Buffer,
    post_attn_norm: Buffer,
    pre_ffn_norm: Buffer,
    post_ffn_norm: Buffer,
}
impl Layer {
    fn load(ck: &mut Checkpoint, gpu: &Gpu, i: usize) -> Result<Self> {
        let base = format!("model.language_model.layers.{i}");
        let q = Matrix::load(ck, gpu, &format!("{base}.self_attn.q_proj"))?;
        let k = Matrix::load(ck, gpu, &format!("{base}.self_attn.k_proj"))?;
        let v = Matrix::load(ck, gpu, &format!("{base}.self_attn.v_proj"))?;
        let gate = Matrix::load(ck, gpu, &format!("{base}.self_attn.gate_proj"))?;
        let o = Matrix::load(ck, gpu, &format!("{base}.self_attn.o_proj"))?;
        let up = Matrix::load(ck, gpu, &format!("{base}.mlp.up_proj"))?;
        let mlp_gate = Matrix::load(ck, gpu, &format!("{base}.mlp.gate_proj"))?;
        ensure!(
            up.input_scale.is_some()
                && up.input_scale == mlp_gate.input_scale
                && up.rows == mlp_gate.rows
                && up.cols == mlp_gate.cols,
            "expected shared NVFP4 gate and up activation scale at layer {i}"
        );
        let down = Matrix::load(ck, gpu, &format!("{base}.mlp.down_proj"))?;
        let input_norm = vector(ck, &format!("{base}.input_layernorm.weight"))?;
        let post_attn_norm = vector(ck, &format!("{base}.post_attention_layernorm.weight"))?;
        let pre_ffn_norm = vector(ck, &format!("{base}.pre_feedforward_layernorm.weight"))?;
        let post_ffn_norm = vector(ck, &format!("{base}.post_feedforward_layernorm.weight"))?;

        Ok(Self {
            q,
            k,
            v,
            gate,
            o,
            up,
            mlp_gate,
            down,
            tiled_down: None,
            gate_up_nibble: None,
            gate_up_radix: None,
            input_norm,
            post_attn_norm,
            pre_ffn_norm,
            post_ffn_norm,
        })
    }
    /// `gate_up` and `down` for more than `STAGED_MLP_ROWS` rows, which never writes
    /// what up and gate put out. Their buffers hold the encoded product instead.
    fn prefill_mlp(&self, gpu: &Gpu, a: &Chunk, rows: usize) -> Result<()> {
        let (up, gate, down) = (&self.up, &self.mlp_gate, &self.down);
        let input = up.input_scale.context("expected an NVFP4 matrix")?;
        let product = down
            .input_scale
            .context("expected NVFP4 down activation scale")?;
        let encoded = [&a.up, &a.mlp_gate];
        gpu.quant4(
            &a.normalized,
            None,
            &a.scratch.packed,
            &a.scratch.scales,
            rows,
            up.cols,
            input,
        )?;
        gpu.prefill_gate_up(
            [
                (&up.weight, up.swizzled()?, up.global * input),
                (&gate.weight, gate.swizzled()?, gate.global * input),
            ],
            [&a.scratch.packed, &a.scratch.scales],
            encoded,
            product,
            up.rows,
            rows,
            up.cols,
        )?;
        gpu.mark("gate_up")?;
        gpu.prefill_down(
            (&down.weight, down.swizzled()?, down.global * product),
            encoded,
            &a.projected,
            down.rows,
            rows,
            down.cols,
        )
    }
    fn down(
        &self,
        gpu: &Gpu,
        [gate, up]: [&Buffer; 2],
        next_q: Option<&Buffer>,
        out: &Buffer,
        rows: usize,
        scratch: &Scratch,
    ) -> Result<()> {
        let m = &self.down;
        let input = m
            .input_scale
            .context("expected NVFP4 down activation scale")?;
        if is_tiled(rows) {
            gpu.quant4_tiled(
                gate,
                Some(up),
                &scratch.packed,
                &scratch.scales,
                rows,
                m.cols,
                input,
            )?;
            gpu.mark("swiglu")?;
            return gpu.mlp_down_rows(
                &m.weight,
                m.swizzled()?,
                m.packed_scales.as_ref(),
                &scratch.packed,
                &scratch.scales,
                out,
                rows,
                m.global * input,
            );
        }
        gpu.quant4(
            gate,
            Some((up, self.tiled_down.as_ref().filter(|_| rows == 1))),
            &scratch.packed,
            &scratch.scales,
            rows,
            m.cols,
            input,
        )?;
        gpu.mark("swiglu")?;
        if rows == 1
            && let Some(packed) = &m.packed_scales
        {
            return gpu.matmul4_packed(
                &m.weight,
                self.tiled_down.as_ref(),
                next_q,
                packed,
                m.swizzled()?,
                &scratch.packed,
                &scratch.scales,
                out,
                m.rows,
                m.cols,
                m.global * input,
            );
        }
        gpu.matmul4(
            &m.weight,
            m.swizzled()?,
            &scratch.packed,
            &scratch.scales,
            out,
            m.rows,
            rows,
            m.cols,
            m.global * input,
        )
    }
    fn gate_up(
        &self,
        gpu: &Gpu,
        x: &Buffer,
        up: &Buffer,
        gate: &Buffer,
        rows: usize,
        scratch: &Scratch,
    ) -> Result<()> {
        let input = self.up.input_scale.context("expected an NVFP4 matrix")?;
        let packed_scales = self
            .up
            .packed_scales
            .as_ref()
            .zip(self.mlp_gate.packed_scales.as_ref())
            .filter(|_| rows == 1 || is_tiled(rows));
        if rows > 1 && packed_scales.is_some() {
            gpu.quant4_tiled(
                x,
                None,
                &scratch.packed,
                &scratch.scales,
                rows,
                self.up.cols,
                input,
            )?;
        } else {
            gpu.quant4(
                x,
                None,
                &scratch.packed,
                &scratch.scales,
                rows,
                self.up.cols,
                input,
            )?;
        }
        if rows == 1
            && let Some([up_nibble, gate_nibble]) = &self.gate_up_nibble
        {
            return gpu.mlp_gate_up_nibble(
                [
                    (
                        &self.up.weight,
                        up_nibble,
                        self.up.swizzled()?,
                        up,
                        self.up.global * input,
                    ),
                    (
                        &self.mlp_gate.weight,
                        gate_nibble,
                        self.mlp_gate.swizzled()?,
                        gate,
                        self.mlp_gate.global * input,
                    ),
                ],
                self.gate_up_radix.as_ref(),
                &scratch.packed,
                &scratch.scales,
            );
        }
        if let Some((up_packed, gate_packed)) = packed_scales {
            return gpu.mlp_gate_up_packed(
                [
                    (
                        &self.up.weight,
                        up_packed,
                        self.up.swizzled()?,
                        up,
                        self.up.global * input,
                    ),
                    (
                        &self.mlp_gate.weight,
                        gate_packed,
                        self.mlp_gate.swizzled()?,
                        gate,
                        self.mlp_gate.global * input,
                    ),
                ],
                &scratch.packed,
                &scratch.scales,
                self.up.rows,
                rows,
                self.up.cols,
            );
        }
        for (matrix, out) in [(&self.up, up), (&self.mlp_gate, gate)] {
            gpu.matmul4(
                &matrix.weight,
                matrix.swizzled()?,
                &scratch.packed,
                &scratch.scales,
                out,
                matrix.rows,
                rows,
                matrix.cols,
                matrix.global * input,
            )?;
        }
        Ok(())
    }
}
/// The longest pass that multiplies with up and gate one by one. In longer ones
/// `Layer::prefill_mlp` takes less energy, by 3 to 7%.
const STAGED_MLP_ROWS: usize = 1024;
pub struct Scratch {
    pub(crate) packed: Buffer,
    pub(crate) scales: Buffer,
}
struct Activations {
    x: Buffer,
    normalized: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    gate: Buffer,
    attn: Buffer,
    attn_partials: Buffer,
    projected: Buffer,
    up: Buffer,
    mlp_gate: Buffer,
    logits: Buffer,
    greedy_id: Buffer,
    scratch: Scratch,
}
impl Activations {
    fn new(c: &TextConfig) -> Result<Self> {
        let hidden = c.hidden_size;
        let inter = c.intermediate_size;
        let attn = c.num_attention_heads * c.head_dim;
        let kv = c.num_key_value_heads * c.head_dim;
        Ok(Self {
            x: Buffer::zeros(hidden)?,
            normalized: Buffer::zeros(hidden)?,
            q: Buffer::zeros(attn)?,
            k: Buffer::zeros(kv)?,
            v: Buffer::zeros(kv)?,
            gate: Buffer::zeros(attn)?,
            attn: Buffer::zeros(attn)?,
            attn_partials: Buffer::new(Gpu::attention_workspace(c.num_attention_heads))?,
            projected: Buffer::zeros(hidden)?,
            up: Buffer::zeros(inter)?,
            mlp_gate: Buffer::zeros(inter)?,
            logits: Buffer::zeros(c.vocab_size)?,
            greedy_id: Buffer::new(4)?,
            scratch: Scratch {
                packed: Buffer::new(inter / 2)?,
                scales: Buffer::new(128 * (inter / 16))?,
            },
        })
    }
}
/// What a pass over prompt tokens is followed by.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Next {
    /// The next tokens of the prompt, which need only the keys and values of this
    /// pass and its taps.
    Tokens,
    /// Logits after any of its rows.
    Logits,
}
/// Activations for a chunk of prompt rows processed together.
struct Chunk {
    rows: usize,
    tokens: Buffer,
    x: Buffer,
    /// What the last pass prepared for. `x` holds the output of the last layer only
    /// before logits.
    next: Next,
    normalized: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    gate: Buffer,
    attn: Buffer,
    projected: Buffer,
    up: Buffer,
    mlp_gate: Buffer,
    dense: Buffer,
    scratch: Scratch,
    /// Scales of the rows in a two-term product.
    inverse: Buffer,
}
impl Chunk {
    fn new(c: &TextConfig, rows: usize, dense: usize) -> Result<Self> {
        let padded = rows.next_multiple_of(16);
        let attn = c.num_attention_heads * c.head_dim;
        let kv = c.num_key_value_heads * c.head_dim;
        let widest = c.hidden_size.max(c.intermediate_size);
        Ok(Self {
            rows,
            tokens: Buffer::new(rows * 4)?,
            x: Buffer::zeros(padded * c.hidden_size)?,
            next: Next::Tokens,
            normalized: Buffer::zeros(padded * c.hidden_size)?,
            q: Buffer::zeros(padded * attn)?,
            k: Buffer::zeros(padded * kv)?,
            v: Buffer::zeros(padded * kv)?,
            gate: Buffer::zeros(padded * attn)?,
            attn: Buffer::zeros(padded * attn)?,
            projected: Buffer::zeros(padded * c.hidden_size)?,
            // The drafter encodes its features here, in blocks of 128 rows.
            up: Buffer::zeros(rows.next_multiple_of(128) * c.intermediate_size)?,
            mlp_gate: Buffer::zeros(padded * c.intermediate_size)?,
            dense: Buffer::zeros(dense)?,
            inverse: Buffer::new(padded * 4)?,
            scratch: Scratch {
                packed: Buffer::new(rows.next_multiple_of(128) * widest / 2)?,
                scales: Buffer::new(
                    padded.div_ceil(128) * 128 * (widest / 16).next_multiple_of(4),
                )?,
            },
        })
    }
    /// Outputs of the last layer for the rows of the last pass.
    fn hidden(&self) -> Result<&Buffer> {
        ensure!(self.next == Next::Logits, "the pass skipped its outputs");
        Ok(&self.x)
    }
    /// Multiplies `n` normalized rows with W4A16 matrices of their width.
    fn project<const N: usize>(
        &self,
        gpu: &Gpu,
        m: [(&Matrix, &Buffer); N],
        n: usize,
    ) -> Result<()> {
        if m.iter().all(|(m, _)| m.multiplies_terms(n)) {
            return self.multiply_terms(gpu, m, &self.normalized, n);
        }
        for (m, out) in m {
            m.forward_rows(gpu, &self.normalized, out, n, &self.scratch, &self.dense)?;
        }
        Ok(())
    }
    /// Multiplies `n` BF16 rows with W4A16 matrices of the same width, as two
    /// NVFP4 terms.
    fn multiply_terms<const N: usize>(
        &self,
        gpu: &Gpu,
        m: [(&Matrix, &Buffer); N],
        x: &Buffer,
        n: usize,
    ) -> Result<()> {
        let Scratch { packed, scales } = &self.scratch;
        let terms = Terms {
            packed,
            scales,
            inverse: &self.inverse,
        };
        terms.encode(gpu, x, 0, n, m[0].0.cols)?;
        terms.multiply(gpu, m, n)
    }
}
fn try_map<T, U, const N: usize>(items: [T; N], f: impl FnMut(T) -> Result<U>) -> Result<[U; N]> {
    let items: Vec<U> = items.into_iter().map(f).collect::<Result<_>>()?;
    items.try_into().ok().context("a list changed its length")
}

/// Buffers for BF16 rows encoded as two NVFP4 terms.
pub struct Terms<'a> {
    packed: &'a Buffer,
    scales: &'a Buffer,
    inverse: &'a Buffer,
}
impl Terms<'_> {
    /// Encodes `n` rows of `x` from row `first` on.
    pub fn encode(&self, gpu: &Gpu, x: &Buffer, first: usize, n: usize, cols: usize) -> Result<()> {
        gpu.quant4_terms(x, first, self.packed, self.scales, self.inverse, n, cols)
    }
    /// Multiplies the `n` encoded rows with W4A16 matrices of their width.
    pub fn multiply<const N: usize>(
        &self,
        gpu: &Gpu,
        m: [(&Matrix, &Buffer); N],
        n: usize,
    ) -> Result<()> {
        let cols = m[0].0.cols;
        let parts = try_map(m, |(m, out)| {
            Ok((&m.weight, m.swizzled()?, m.global, m.rows, out))
        })?;
        gpu.multiply_terms(parts, self.packed, self.scales, self.inverse, n, cols)
    }
}
#[derive(Clone, Copy)]
enum StepToken {
    Known(u32),
    Selected,
}

pub struct Model {
    pub gpu: Gpu,
    pub config: TextConfig,
    pub(crate) embed: Matrix,
    pub(crate) head: Matrix,
    compressed_head: Option<CompressedHeadScales>,
    final_norm: Buffer,
    layers: Vec<Layer>,
    a: Activations,
    chunk: Option<Chunk>,
    dflash: Option<dflash::Target>,
    /// Positions that each ring of a conversation holds.
    pub(crate) ring_slots: usize,
    pub max_context: usize,
}
/// Free VRAM that optional decode caches leave for lazy CUDA allocations
/// after warmup.
const DECODE_CACHE_HEADROOM: usize = 1 << 30;
/// Free VRAM that the low-bit copies of the head and the layers of the vision encoder
/// leave. The largest image takes 1.4 GiB of it, with the parts of the encoder that are
/// always on the GPU.
pub const MEDIA_HEADROOM: usize = 1792 << 20;
/// Negative log-likelihood of `next[i]` and the likeliest token for each row
/// `i` of `width` raw logits.
fn score_rows(
    c: &TextConfig,
    logits: &[f32],
    width: usize,
    next: &[u32],
) -> Result<Vec<(f64, usize)>> {
    let row = |logits: &[f32], next: u32| {
        let (mut best, mut top) = (f64::NEG_INFINITY, 0);
        let (mut total, mut wanted) = (0., 0.);
        for (id, &logit) in logits[..c.vocab_size].iter().enumerate() {
            let value = f64::from(c.softcap(logit));
            if value > best {
                (best, top) = (value, id);
            }
            if id == next as usize {
                wanted = value;
            }
            total += value.exp();
        }
        (total.ln() - wanted, top)
    };
    let row = &row;
    let scores: Vec<_> = std::thread::scope(|scope| {
        logits
            .chunks(width)
            .zip(next)
            .map(|(logits, &next)| scope.spawn(move || row(logits, next)))
            .collect::<Vec<_>>()
            .into_iter()
            .map(|worker| worker.join().ok().context("a scoring thread panicked"))
            .collect::<Result<_>>()
    })?;
    ensure!(
        scores.iter().all(|(nll, _)| nll.is_finite()),
        "non-finite score"
    );
    Ok(scores)
}

/// What a batched pass computes for one conversation.
struct Part<'a> {
    sequence: &'a mut Sequence,
    /// Where its rows start in the pass.
    first_row: usize,
    ids: &'a [u32],
    /// As many as `ids`, or none.
    media: &'a [Option<&'a [f32]>],
    /// Set where the rows are not consecutive tokens.
    tree: Option<TreeRows>,
}

impl Model {
    /// Shortens the rings so that those of `conversations` take no more room than two
    /// of full length. Each can then step back less far.
    pub fn share_rings(&mut self, conversations: usize) {
        let least = self.config.sliding_window + self.pass_rows().max(2 << 10);
        let slots = 2 * self.ring_slots / conversations;
        self.ring_slots = self.ring_slots.min(slots.max(least));
    }
    /// Empty GPU memory for a conversation, with pages from `pool`.
    pub fn sequence(&self, pool: &PagePool) -> Result<Sequence> {
        let (slots, rows) = (self.ring_slots, self.pass_rows());
        Sequence::new(&self.config, pool, self.max_context, slots, rows)
    }
    /// Loads what speeds up decoding without a drafter. The gate and up weights are
    /// the largest and save the least, so they go last. A long context, whose codes
    /// save the most, leaves no room for them.
    pub fn cache_decode_weights(&mut self) -> Result<()> {
        self.cache_down_weights()?;
        self.cache_gate_up_scales()?;
        self.cache_head_scales()?;
        self.cache_gate_up_weights()
    }

    fn cache_down_weights(&mut self) -> Result<()> {
        let bytes = self
            .layers
            .iter()
            .map(|l| l.down.weight.byte_len())
            .sum::<usize>();
        if self
            .layers
            .iter()
            .any(|l| (l.down.rows, l.down.cols) != (6656, 19968) || l.down.packed_scales.is_none())
            || self.gpu.free_bytes()? < bytes + DECODE_CACHE_HEADROOM
        {
            return Ok(());
        }
        let invalid = Buffer::upload(&[0; 4])?;
        for layer in &mut self.layers {
            layer.tiled_down = Some(self.gpu.pack_down_radix15(&layer.down.weight, &invalid)?);
        }
        if invalid.read(4)? == [0; 4] {
            tracing::info!(bytes = bytes / 64 * 63, "cached radix-15 down weights");
            return Ok(());
        }
        for layer in &mut self.layers {
            layer.tiled_down = None;
            layer.tiled_down = Some(self.gpu.tile_down(&layer.down.weight)?);
        }
        tracing::info!(bytes, "cached tiled decode weights");
        Ok(())
    }

    fn cache_gate_up_scales(&mut self) -> Result<()> {
        let matrices = || self.layers.iter().flat_map(|l| [&l.up, &l.mlp_gate]);
        let bytes = matrices()
            .map(|m| NibbleScales::bytes(m.rows))
            .sum::<usize>();
        if matrices().any(|m| (m.rows, m.cols) != (19968, NibbleScales::K) || m.swizzled.is_none())
            || self.gpu.free_bytes()? < bytes + DECODE_CACHE_HEADROOM
        {
            return Ok(());
        }
        for layer in &mut self.layers {
            let scales = try_map([&layer.up, &layer.mlp_gate], |m| {
                self.gpu.pack_nibble_scales(m.swizzled()?, m.rows)
            })?;
            layer.gate_up_nibble = Some(scales);
        }
        tracing::info!(bytes, "cached nibble gate/up scales");
        Ok(())
    }

    fn cache_gate_up_weights(&mut self) -> Result<()> {
        let bytes = self.layers.len() * RadixWeights::BYTES;
        if self.layers.iter().any(|l| l.gate_up_nibble.is_none())
            || self.gpu.free_bytes()? < bytes + DECODE_CACHE_HEADROOM
        {
            return Ok(());
        }
        // One check after packing all layers avoids synchronizing per matrix.
        let invalid = Buffer::upload(&[0; 4])?;
        for layer in &mut self.layers {
            layer.gate_up_radix = Some(
                self.gpu
                    .pack_radix15([&layer.up.weight, &layer.mlp_gate.weight], &invalid)?,
            );
        }
        if invalid.read(4)? != [0; 4] || self.gpu.free_bytes()? < DECODE_CACHE_HEADROOM {
            for layer in &mut self.layers {
                layer.gate_up_radix = None;
            }
            tracing::info!("retained checkpoint gate/up weights for decode");
            return Ok(());
        }
        tracing::info!(bytes, "cached radix-15 gate/up weights");
        Ok(())
    }

    fn cache_head_scales(&mut self) -> Result<()> {
        let head = &self.head;
        let Some(scales) = &head.scales else {
            return Ok(());
        };
        if head.format != Format::Nvfp4
            || head.cols != CompressedHeadScales::K
            || head.rows < CompressedHeadScales::MIN_ROWS
            || self.gpu.free_bytes()?
                < CompressedHeadScales::packing_bytes(head.rows) + DECODE_CACHE_HEADROOM
        {
            return Ok(());
        }
        let compressed = self.gpu.pack_head_scales(scales, head.rows)?;
        // The packer discovers the exception table size on the GPU.
        if self.gpu.free_bytes()? < DECODE_CACHE_HEADROOM {
            return Ok(());
        }
        tracing::info!(
            bytes = compressed.bytes(),
            exception_lanes = compressed.exception_lanes,
            "cached compressed head scales"
        );
        self.compressed_head = Some(compressed);
        Ok(())
    }

    /// Make room for the vision encoder before its first use.
    pub fn release_decode_caches(&mut self) {
        for layer in &mut self.layers {
            layer.tiled_down = None;
            layer.gate_up_nibble = None;
            layer.gate_up_radix = None;
        }
        self.compressed_head = None;
    }

    /// `prefill_chunk` is the number of prompt tokens processed per batched
    /// pass; 1 selects token-by-token prefill through the decode path.
    pub fn load(root: &Path, max_context: usize, prefill_chunk: usize) -> Result<Self> {
        Self::load_with_storage(root, max_context, prefill_chunk, MemoryMode::Device)
    }
    pub fn load_with_storage(
        root: &Path,
        max_context: usize,
        prefill_chunk: usize,
        mode: MemoryMode,
    ) -> Result<Self> {
        let config: Config = checkpoint::json(&root.join("config.json"))?;
        let c = config.text_config;
        ensure!(
            max_context > 0 && max_context <= c.max_position_embeddings,
            "a context of {max_context} tokens is outside the model's limit of {}",
            c.max_position_embeddings
        );
        ensure!(prefill_chunk > 0, "prefill chunk must be positive");
        ensure!(
            (c.hidden_size, c.intermediate_size) == (6656, 19968)
                && c.head_dim == 128
                && c.num_hidden_layers == c.layer_types.len()
                && c.layer_types.len() == c.layer_rope_theta.len()
                && (c.num_attention_heads, c.num_key_value_heads) == (32, 2),
            "unsupported architecture"
        );
        let mut gpu = Gpu::new()?;
        let storage = match mode {
            MemoryMode::Device => Storage::Device,
            MemoryMode::MappedEmbeddings => Storage::Mapped,
            MemoryMode::LowVram => {
                gpu.lookup_storage = Storage::Mapped;
                Storage::Mapped
            }
        };
        // How far a conversation can step back, and more than a prefill chunk.
        let slack = match mode {
            MemoryMode::Device => 14 << 10,
            MemoryMode::MappedEmbeddings | MemoryMode::LowVram => 2 << 10,
        }
        .max(prefill_chunk);
        let ring_slots = max_context.min(c.sliding_window + slack);
        let mut ck = Checkpoint::open(root)?;
        let weights = ck.bytes("model.language_model.layers.")? + ck.bytes("lm_head.")?;
        let free = gpu.free_bytes()? as u64;
        ensure!(
            weights < free,
            "the weights take {} MiB of GPU memory, and {} MiB are free. Do other programs use the GPU?",
            weights >> 20,
            free >> 20
        );
        let embed = Matrix::load_in(&mut ck, &gpu, "model.language_model.embed_tokens", storage)?;
        ensure!(
            embed.rows >= c.vocab_size && embed.cols == c.hidden_size,
            "the token embedding is smaller than the vocabulary"
        );
        let head = Matrix::load(&mut ck, &gpu, "lm_head")?;
        let final_norm = vector(&mut ck, "model.language_model.norm.weight")?;

        let mut layers = Vec::new();
        for i in 0..c.num_hidden_layers {
            layers.push(Layer::load(&mut ck, &gpu, i)?);
            if (i + 1) % 8 == 0 {
                tracing::info!(
                    loaded = i + 1,
                    total = c.num_hidden_layers,
                    "loading decoder"
                );
            }
        }

        let a = Activations::new(&c)?;
        let chunk = if prefill_chunk > 1 {
            let dense = layers
                .iter()
                .flat_map(|l| [&l.q, &l.k, &l.v, &l.gate, &l.o])
                .filter(|m| m.input_scale.is_none() && m.format == Format::Nvfp4)
                .map(|m| m.rows * m.cols)
                .max()
                .unwrap_or(1);
            Some(Chunk::new(&c, prefill_chunk.min(max_context), dense)?)
        } else {
            None
        };
        gpu.sync()?;
        Ok(Self {
            gpu,
            config: c,
            embed,
            head,
            compressed_head: None,
            final_norm,
            layers,
            a,
            chunk,
            dflash: None,
            ring_slots,
            max_context,
        })
    }
    pub fn step(
        &self,
        s: &mut Sequence,
        token: u32,
        feature: Option<&[f32]>,
        logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        ensure!(
            (token as usize) < self.config.vocab_size,
            "token out of range"
        );
        self.forward_token(s, StepToken::Known(token), feature)?;
        logits.then(|| self.logits()).transpose()
    }
    #[expect(clippy::too_many_lines, reason = "one pass, in the order it runs")]
    fn forward_token(
        &self,
        s: &mut Sequence,
        token: StepToken,
        feature: Option<&[f32]>,
    ) -> Result<()> {
        let c = &self.config;
        let a = &self.a;
        let g = &self.gpu;
        let pos = s.position;
        ensure!(pos < self.max_context, "context limit reached");
        s.reserve(g, pos + 1)?;
        g.begin_pass()?;
        if let Some(feature) = feature {
            ensure!(feature.len() == c.hidden_size, "invalid media embedding");
            a.x.write(
                &feature
                    .iter()
                    .flat_map(|x| crate::gpu::bf16(*x).to_le_bytes())
                    .collect::<Vec<_>>(),
            )?;
        } else {
            let scales = self.embed.scales()?;
            match token {
                StepToken::Known(id) => g.embed(
                    &self.embed.weight,
                    scales,
                    self.embed.global,
                    &a.x,
                    id as usize,
                    c.hidden_size,
                )?,
                StepToken::Selected => g.embed_rows(
                    &self.embed.weight,
                    scales,
                    self.embed.global,
                    &a.x,
                    &a.greedy_id,
                    1,
                    c.hidden_size,
                )?,
            }
            g.norm(&a.x, None, None, &a.x, 1, c.hidden_size, c.rms_norm_eps, 0)?;
        }
        g.norm(
            &a.x,
            Some(&self.layers[0].input_norm),
            None,
            &a.normalized,
            1,
            c.hidden_size,
            c.rms_norm_eps,
            1,
        )?;
        for (i, (l, kv)) in self.layers.iter().zip(&s.caches).enumerate() {
            g.project_attention(
                &a.normalized,
                try_map(
                    [(&l.q, &a.q), (&l.gate, &a.gate), (&l.k, &a.k), (&l.v, &a.v)],
                    |(m, out)| Ok((&m.weight, m.scales()?, out, m.global)),
                )?,
            )?;
            let (qh, kvh, dim) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
            let (eps, theta, scale) = (c.rms_norm_eps, c.layer_rope_theta[i], c.qk_scale_factor);
            if kv.is_paged() {
                g.prepare_qk(
                    &a.q, &a.k, &a.v, kv, 1, qh, kvh, dim, pos, eps, theta, scale, None,
                )?;
                g.prefill_attention(
                    &a.q, &a.k, &a.v, kv, &a.attn, pos, 1, qh, kvh, dim, &a.gate, None,
                )?;
            } else {
                g.decode_attention(
                    &a.q,
                    &a.k,
                    &a.v,
                    kv,
                    &a.attn,
                    &a.attn_partials,
                    &a.gate,
                    pos,
                    qh,
                    kvh,
                    dim,
                    eps,
                    theta,
                    scale,
                )?;
            }
            let gate_up = l
                .gate_up_radix
                .as_ref()
                .map_or([&l.up.weight, &l.mlp_gate.weight], RadixWeights::buffers);
            if let Some(scales) = &l.o.scales
                && l.o.format == Format::Nvfp4
                && l.up.packed_scales.is_some()
            {
                g.decode_output(
                    &a.attn,
                    &l.o.weight,
                    scales,
                    l.o.global,
                    &a.projected,
                    gate_up,
                )?;
            } else {
                l.o.forward(g, &a.attn, &a.projected, &a.scratch)?;
            }
            g.post_norm(
                &a.projected,
                &l.post_attn_norm,
                &a.x,
                Some(&l.pre_ffn_norm),
                &a.normalized,
                c.rms_norm_eps,
                1,
                c.hidden_size,
                c.post_norm_eps,
                l.gate_up_nibble
                    .as_ref()
                    .map(|_| UpPrefetch::BeforeMlp(gate_up[0])),
            )?;
            l.gate_up(g, &a.normalized, &a.up, &a.mlp_gate, 1, &a.scratch)?;
            let next = self.layers.get(i + 1);
            l.down(
                g,
                [&a.mlp_gate, &a.up],
                next.map(|l| &l.q.weight),
                &a.projected,
                1,
                &a.scratch,
            )?;
            g.post_norm(
                &a.projected,
                &l.post_ffn_norm,
                &a.x,
                next.map(|l| &l.input_norm),
                &a.normalized,
                c.rms_norm_eps,
                1,
                c.hidden_size,
                c.post_norm_eps,
                next.and_then(|l| l.gate_up_radix.as_ref())
                    .map(|weights| UpPrefetch::BeforeAttention(weights.buffers()[0])),
            )?;
        }
        s.advance(1);
        Ok(())
    }
    fn project_logits(&self) -> Result<()> {
        let c = &self.config;
        let a = &self.a;
        let g = &self.gpu;
        g.norm(
            &a.x,
            Some(&self.final_norm),
            None,
            &a.normalized,
            1,
            c.hidden_size,
            c.rms_norm_eps,
            0,
        )?;
        let head = &self.head;
        if let Some(scales) = &self.compressed_head {
            return g.head_f4e(&head.weight, scales, head.global, &a.normalized, &a.logits);
        }
        head.forward(g, &a.normalized, &a.logits, &a.scratch)
    }
    fn queue_greedy(&self, s: &mut Sequence, token: StepToken, step: usize) -> Result<()> {
        self.forward_token(s, token, None)?;
        self.project_logits()?;
        self.gpu.queue_argmax(
            &self.a.logits,
            &self.a.greedy_id,
            self.config.vocab_size,
            step,
        )
    }
    /// The prompt supplies the first id. Queue the next embedding from the
    /// device id before the CPU waits on the current result. On early stop
    /// the last emitted token can already be in KV, reflected in position.
    pub fn greedy_tokens(
        &mut self,
        s: &mut Sequence,
        first: u32,
        limit: usize,
    ) -> impl Iterator<Item = Result<u32>> {
        (0..limit).map(move |step| {
            if step == 0 {
                ensure!(
                    (first as usize) < self.config.vocab_size,
                    "token out of range"
                );
                return Ok(first);
            }
            if step == 1 {
                self.queue_greedy(s, StepToken::Known(first), step)?;
            }
            if step + 1 < limit {
                self.queue_greedy(s, StepToken::Selected, step + 1)?;
            }
            self.gpu.wait_argmax(step, self.config.vocab_size)
        })
    }
    fn logits(&self) -> Result<Vec<f32>> {
        self.project_logits()?;
        let c = &self.config;
        let mut values = self.a.logits.to_floats(c.vocab_size)?;
        for value in &mut values {
            *value = c.softcap(*value);
        }
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "non-finite model logits"
        );
        Ok(values)
    }
    /// Processes prompt tokens from the current position and returns the logits
    /// after the last one. `media` holds a vision embedding for each placeholder
    /// token and `None` elsewhere. `cancelled` is checked between chunks.
    pub fn prefill(
        &mut self,
        s: &mut Sequence,
        ids: &[u32],
        media: &[Option<&[f32]>],
        cancelled: impl Fn() -> bool,
    ) -> Result<Vec<f32>> {
        self.prefill_observed(s, ids, media, cancelled, |_, _, _| Ok(()))
    }
    fn chunk(&self) -> Result<&Chunk> {
        self.chunk.as_ref().context("no batched passes")
    }
    /// Most tokens of a prompt that one pass reads.
    pub(crate) fn pass_rows(&self) -> usize {
        self.chunk.as_ref().map_or(1, |c| c.rows)
    }
    /// `prefill` that calls `observe` with the row count of each pass once it is
    /// queued. `draft_features` holds the taps of a batched pass until the next.
    pub fn prefill_observed(
        &mut self,
        s: &mut Sequence,
        ids: &[u32],
        media: &[Option<&[f32]>],
        cancelled: impl Fn() -> bool,
        mut observe: impl FnMut(&Self, &Sequence, usize) -> Result<()>,
    ) -> Result<Vec<f32>> {
        ensure!(!ids.is_empty(), "empty prompt");
        ensure!(media.len() == ids.len(), "media does not match prompt");
        ensure!(
            s.position + ids.len() <= self.max_context,
            "prompt exceeds context"
        );
        let rows = self.pass_rows();
        let last = ids.len().div_ceil(rows) - 1;
        for (i, (tokens, features)) in ids.chunks(rows).zip(media.chunks(rows)).enumerate() {
            ensure!(!cancelled(), "client disconnected");
            let next = if i == last {
                Next::Logits
            } else {
                Next::Tokens
            };
            self.read(s, tokens, features, next)?;
            observe(self, s, tokens.len())?;
        }
        self.last_logits((ids.len() - 1) % rows + 1)
    }
    /// Reads up to `pass_rows` prompt tokens in one pass.
    pub(crate) fn read(
        &mut self,
        s: &mut Sequence,
        ids: &[u32],
        media: &[Option<&[f32]>],
        next: Next,
    ) -> Result<()> {
        if let (None, &[id]) = (&self.chunk, ids) {
            return self.step(s, id, media[0], false).map(drop);
        }
        let part = Part {
            sequence: s,
            first_row: 0,
            ids,
            media,
            tree: None,
        };
        self.forward(&mut [part], next)
    }
    /// The logits after a pass of `rows` prompt tokens.
    pub(crate) fn last_logits(&self, rows: usize) -> Result<Vec<f32>> {
        if let Some(c) = &self.chunk {
            let hidden = self.config.hidden_size;
            self.gpu
                .copy(c.hidden()?, (rows - 1) * hidden, &self.a.x, 0, hidden)?;
        }
        self.logits()
    }
    /// Negative log-likelihood of the next token and the model's own choice at
    /// every `stride`th row of `ids`, whose last token is only predicted.
    pub fn score(
        &mut self,
        s: &mut Sequence,
        ids: &[u32],
        stride: usize,
    ) -> Result<Vec<(f64, usize)>> {
        const ROWS: usize = 64;
        let c = self.config.clone();
        let rows = self.chunk()?.rows;
        let gathered = Buffer::zeros(ROWS * c.hidden_size)?;
        let logits = Buffer::new(ROWS * self.head.rows * 4)?;
        let mut scores = Vec::new();
        for (index, tokens) in ids[..ids.len() - 1].chunks(rows).enumerate() {
            let base = index * rows;
            self.read(s, tokens, &vec![None; tokens.len()], Next::Logits)?;
            let chunk = self.chunk()?;
            self.gpu.norm(
                chunk.hidden()?,
                Some(&self.final_norm),
                None,
                &chunk.normalized,
                tokens.len(),
                c.hidden_size,
                c.rms_norm_eps,
                0,
            )?;
            for first in (0..tokens.len()).step_by(ROWS * stride) {
                let n = (tokens.len() - first).div_ceil(stride).min(ROWS);
                self.gpu.copy_strided(
                    &chunk.normalized,
                    first * c.hidden_size,
                    stride * c.hidden_size,
                    &gathered,
                    0,
                    c.hidden_size,
                    c.hidden_size,
                    n,
                )?;
                crate::draft::gemm4_float(&self.head, &gathered, &logits, n)?;
                let bytes = logits.read(n * self.head.rows * 4)?;
                let next: Vec<_> = (0..n).map(|i| ids[base + first + i * stride + 1]).collect();
                let values: Vec<_> = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect();
                let scored = score_rows(&c, &values, self.head.rows, &next)?;
                scores.extend(scored);
            }
        }
        Ok(scores)
    }
    /// Has `layer`, the last, keep the keys and values of `part` for later passes.
    /// The rest of the layer only computes outputs.
    fn store_kv(&self, part: &Part<'_>, layer: &Layer, index: usize) -> Result<()> {
        let (c, g, a) = (&self.config, &self.gpu, self.chunk()?);
        let (kvh, dim, n) = (c.num_key_value_heads, c.head_dim, part.ids.len());
        let (kv, pos) = (&part.sequence.caches[index], part.sequence.position);
        a.project(g, [(&layer.k, &a.k), (&layer.v, &a.v)], n)?;
        g.prepare_qk(
            &a.q,
            &a.k,
            &a.v,
            kv,
            n,
            0,
            kvh,
            dim,
            pos,
            c.rms_norm_eps,
            c.layer_rope_theta[index],
            c.qk_scale_factor,
            None,
        )?;
        g.encode_history(&a.k, &a.v, kv, pos, n, kvh * dim)?;
        g.mark("last_kv")
    }
    /// One batched pass over the rows of all `parts`, one after the other.
    #[expect(clippy::too_many_lines, reason = "one pass, in the order it runs")]
    fn forward(&mut self, parts: &mut [Part<'_>], next: Next) -> Result<()> {
        for p in parts.iter_mut() {
            let end = p.sequence.position + p.ids.len();
            p.sequence.reserve(&self.gpu, end)?;
        }
        let c = &self.config;
        let a = self.chunk()?;
        let g = &self.gpu;
        let ids: Vec<u32> = parts.iter().flat_map(|p| p.ids).copied().collect();
        let media = parts.iter().flat_map(|p| p.media.iter().zip(p.first_row..));
        let n = ids.len();
        let padded = n.next_multiple_of(16);
        let hidden = c.hidden_size;
        let (qh, kvh, dim) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        ensure!(n > 0 && n <= a.rows, "invalid prefill chunk");
        g.begin_pass()?;
        ensure!(
            ids.iter().all(|&t| (t as usize) < c.vocab_size),
            "token out of range"
        );
        a.tokens
            .write(&ids.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<_>>())?;
        g.embed_rows(
            &self.embed.weight,
            self.embed.scales()?,
            self.embed.global,
            &a.x,
            &a.tokens,
            n,
            hidden,
        )?;
        g.norm(&a.x, None, None, &a.x, n, hidden, c.rms_norm_eps, 0)?;
        for (feature, row) in media {
            if let Some(feature) = feature {
                ensure!(feature.len() == hidden, "invalid media embedding");
                a.x.write_at(
                    row * hidden * 2,
                    &feature
                        .iter()
                        .flat_map(|x| crate::gpu::bf16(*x).to_le_bytes())
                        .collect::<Vec<_>>(),
                )?;
            }
        }
        g.norm(
            &a.x,
            Some(&self.layers[0].input_norm),
            None,
            &a.normalized,
            n,
            hidden,
            c.rms_norm_eps,
            1,
        )?;
        g.mark("embed")?;
        for (i, l) in self.layers.iter().enumerate() {
            if i + 1 == self.layers.len()
                && next == Next::Tokens
                && let [p] = &*parts
            {
                self.store_kv(p, l, i)?;
                break;
            }
            let qkvg = [(&l.q, &a.q), (&l.gate, &a.gate), (&l.k, &a.k), (&l.v, &a.v)];
            if qkvg.iter().all(|(m, _)| m.multiplies_packed(n)) {
                g.project_attention_rows(
                    &a.normalized,
                    try_map(qkvg, |(m, out)| Ok((&m.weight, m.scales()?, out, m.global)))?,
                    n,
                )?;
            } else {
                a.project(g, qkvg, n)?;
            }
            g.mark("qkvg")?;
            let (eps, theta, scale) = (c.rms_norm_eps, c.layer_rope_theta[i], c.qk_scale_factor);
            if let [p] = &*parts {
                let (kv, pos) = (&p.sequence.caches[i], p.sequence.position);
                let tree = p.tree.as_ref();
                g.prepare_qk(
                    &a.q, &a.k, &a.v, kv, n, qh, kvh, dim, pos, eps, theta, scale, tree,
                )?;
                g.mark("rope")?;
                g.prefill_attention(
                    &a.q, &a.k, &a.v, kv, &a.attn, pos, n, qh, kvh, dim, &a.gate, tree,
                )?;
            } else {
                let lanes = parts.iter().map(|p| AttentionLane {
                    cache: &p.sequence.caches[i],
                    pos: p.sequence.position,
                    rows: p.ids.len(),
                    tree: p.tree.as_ref(),
                });
                let lanes: Vec<_> = lanes.collect();
                g.attend_lanes(
                    [&a.q, &a.k, &a.v],
                    &a.gate,
                    &a.attn,
                    &lanes,
                    (qh, kvh, dim),
                    (eps, theta, scale),
                )?;
            }
            g.mark(if parts[0].sequence.caches[i].is_paged() {
                "attention_global"
            } else {
                "attention_local"
            })?;
            if l.o.multiplies_terms(n) {
                a.multiply_terms(g, [(&l.o, &a.projected)], &a.attn, n)?;
            } else {
                l.o.forward_rows(g, &a.attn, &a.projected, n, &a.scratch, &a.dense)?;
            }
            g.mark("o")?;
            g.post_norm(
                &a.projected,
                &l.post_attn_norm,
                &a.x,
                Some(&l.pre_ffn_norm),
                &a.normalized,
                c.rms_norm_eps,
                n,
                hidden,
                c.post_norm_eps,
                None,
            )?;
            g.mark("norm")?;
            if padded > STAGED_MLP_ROWS {
                l.prefill_mlp(g, a, padded)?;
            } else {
                l.gate_up(g, &a.normalized, &a.up, &a.mlp_gate, padded, &a.scratch)?;
                g.mark("gate_up")?;
                l.down(
                    g,
                    [&a.mlp_gate, &a.up],
                    None,
                    &a.projected,
                    padded,
                    &a.scratch,
                )?;
            }
            g.mark("down")?;
            g.post_norm(
                &a.projected,
                &l.post_ffn_norm,
                &a.x,
                self.layers.get(i + 1).map(|l| &l.input_norm),
                &a.normalized,
                c.rms_norm_eps,
                n,
                hidden,
                c.post_norm_eps,
                None,
            )?;
            if let Some(d) = &self.dflash {
                d.capture(g, i, &a.x, n, hidden)?;
            }
            g.mark("norm")?;
        }
        for p in parts {
            p.sequence.advance(p.ids.len());
        }
        if let Some(d) = &mut self.dflash {
            d.rows = n;
        }
        if let Some(chunk) = &mut self.chunk {
            chunk.next = next;
        }
        Ok(())
    }
}

#[cfg(test)]
mod decode_cache_test;

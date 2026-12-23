use crate::{
    cache::Rows,
    checkpoint::Checkpoint,
    gpu::{
        Access, Buffer, CompressedHeadScales, Gpu, KvCache, NibbleScales, PackedScales,
        RadixWeights, Ring, Storage, TiledDown, UpPrefetch, is_tiled,
    },
};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{fs::File, path::Path};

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
pub(crate) use dflash::TAPS;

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
    pub vision_config: serde_json::Value,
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
#[derive(PartialEq)]
pub enum Format {
    Nvfp4,
    Mxfp8,
    Bf16,
}
impl Matrix {
    pub fn load(ck: &mut Checkpoint, gpu: &Gpu, name: &str) -> Result<Self> {
        Self::load_in(ck, gpu, name, Storage::Device)
    }
    fn load_in(ck: &mut Checkpoint, gpu: &Gpu, name: &str, storage: Storage) -> Result<Self> {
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
        let scales = if format != Format::Bf16 {
            Some(Buffer::upload_in(
                &ck.read(&format!(
                    "{name}.{}",
                    if format == Format::Nvfp4 {
                        "weight_scale"
                    } else {
                        "weight_scale_inv"
                    }
                ))?,
                storage,
            )?)
        } else {
            None
        };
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
            Some(gpu.swizzle(scales.as_ref().unwrap(), rows, cols)?)
        } else {
            None
        };
        let packed_scales = if gpu.lookup_storage == Storage::Device
            && input_scale.is_some()
            && matches!((rows, cols), (19968, 6656) | (6656, 19968))
        {
            Some(gpu.pack_scales5(scales.as_ref().unwrap(), rows, cols)?)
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
                self.swizzled.as_ref().unwrap(),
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
                    self.scales.as_ref().unwrap(),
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
                self.swizzled.as_ref().unwrap(),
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
                self.scales.as_ref().unwrap(),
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
    fn multiplies_terms(&self, n: usize) -> bool {
        n > 16 && self.input_scale.is_none() && self.swizzled.is_some()
    }
    fn multiplies_packed(&self, n: usize) -> bool {
        n <= 16 && self.input_scale.is_none() && self.format == Format::Nvfp4
    }
    pub fn dense(&self, gpu: &Gpu) -> Result<Buffer> {
        let out = Buffer::zeros(self.rows * self.cols)?;
        self.dense_into(gpu, &out)?;
        Ok(out)
    }
    fn dense_into(&self, gpu: &Gpu, out: &Buffer) -> Result<()> {
        ensure!(self.format != Format::Bf16, "matrix is already dense");
        gpu.dequant(
            &self.weight,
            self.scales.as_ref().unwrap(),
            out,
            self.rows * self.cols,
            self.cols,
            if self.format == Format::Nvfp4 { 0 } else { 1 },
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
    kv: KvCache,
}
impl Layer {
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
                m.swizzled.as_ref().unwrap(),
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
                m.swizzled.as_ref().unwrap(),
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
            m.swizzled.as_ref().unwrap(),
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
        let input = self.up.input_scale.unwrap();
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
                        self.up.swizzled.as_ref().unwrap(),
                        up,
                        self.up.global * input,
                    ),
                    (
                        &self.mlp_gate.weight,
                        gate_nibble,
                        self.mlp_gate.swizzled.as_ref().unwrap(),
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
                        self.up.swizzled.as_ref().unwrap(),
                        up,
                        self.up.global * input,
                    ),
                    (
                        &self.mlp_gate.weight,
                        gate_packed,
                        self.mlp_gate.swizzled.as_ref().unwrap(),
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
                matrix.swizzled.as_ref().unwrap(),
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
pub struct Scratch {
    packed: Buffer,
    scales: Buffer,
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
/// Activations for a chunk of prompt rows processed together.
struct Chunk {
    rows: usize,
    tokens: Buffer,
    x: Buffer,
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
            normalized: Buffer::zeros(padded * c.hidden_size)?,
            q: Buffer::zeros(padded * attn)?,
            k: Buffer::zeros(padded * kv)?,
            v: Buffer::zeros(padded * kv)?,
            gate: Buffer::zeros(padded * attn)?,
            attn: Buffer::zeros(padded * attn)?,
            projected: Buffer::zeros(padded * c.hidden_size)?,
            up: Buffer::zeros(padded * c.intermediate_size)?,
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
        terms.encode(gpu, x, n, m[0].0.cols)?;
        terms.multiply(gpu, m, n)
    }
}
/// Buffers for BF16 rows encoded as two NVFP4 terms.
pub(crate) struct Terms<'a> {
    packed: &'a Buffer,
    scales: &'a Buffer,
    inverse: &'a Buffer,
}
impl Terms<'_> {
    pub fn encode(&self, gpu: &Gpu, x: &Buffer, n: usize, cols: usize) -> Result<()> {
        gpu.quant4_terms(x, self.packed, self.scales, self.inverse, n, cols)
    }
    /// Multiplies the `n` encoded rows with W4A16 matrices of their width.
    pub fn multiply<const N: usize>(
        &self,
        gpu: &Gpu,
        m: [(&Matrix, &Buffer); N],
        n: usize,
    ) -> Result<()> {
        let cols = m[0].0.cols;
        let parts = m.map(|(m, out)| {
            let scales = m.swizzled.as_ref().unwrap();
            (&m.weight, scales, m.global, m.rows, out)
        });
        gpu.multiply_terms(parts, self.packed, self.scales, self.inverse, n, cols)
    }
}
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
    /// Tokens in the KV cache.
    pub position: usize,
    /// KV slots of a sliding layer.
    pub(crate) ring_slots: usize,
    /// Older positions have left the sliding layers' rings.
    evicted: usize,
    pub max_context: usize,
}
/// Free VRAM that optional decode caches leave for lazy CUDA allocations
/// after warmup.
const DECODE_CACHE_HEADROOM: usize = 1 << 30;
/// Free VRAM that the history codes and the low-bit copies of the head leave. The
/// vision encoder takes 1.7 GiB, its workspace for the largest image 2.2 GiB
/// and that of long prompts 192 MiB.
pub(crate) const MEDIA_HEADROOM: usize = 6 << 30;
/// Tokens from which a decode step reads the kept codes of a longer window
/// instead of its BF16 keys and values.
const CODED_DECODE: usize = 8192;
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
            .map(|worker| worker.join().expect("scoring thread"))
            .collect()
    });
    ensure!(
        scores.iter().all(|(nll, _)| nll.is_finite()),
        "non-finite score"
    );
    Ok(scores)
}

impl Model {
    fn advance(&mut self, rows: usize) {
        if self.position == 0 {
            self.evicted = 0;
        }
        self.position += rows;
        self.evicted = self
            .evicted
            .max(self.position.saturating_sub(self.ring_slots));
    }
    fn kv(&self, sliding: bool, access: Access) -> impl Iterator<Item = Rows<'_>> {
        let c = &self.config;
        let width = c.num_key_value_heads * c.head_dim;
        self.layers
            .iter()
            .filter(move |l| (l.kv.ring().window < self.max_context) == sliding)
            .flat_map(move |l| {
                l.kv.buffers(access).map(|buffer| Rows {
                    buffer,
                    slots: l.kv.ring().slots,
                    width,
                })
            })
    }
    pub(crate) fn global_kv(&self, access: Access) -> impl Iterator<Item = Rows<'_>> {
        self.kv(false, access)
    }
    pub(crate) fn sliding_kv(&self, access: Access) -> impl Iterator<Item = Rows<'_>> {
        self.kv(true, access)
    }
    pub(crate) fn oldest_ring_token(&self) -> usize {
        self.evicted
    }
    /// The caches hold a sequence of `position` tokens whose sliding layers
    /// start at `oldest`.
    pub(crate) fn resume_from(&mut self, position: usize, oldest: usize) {
        self.position = position;
        self.evicted = oldest;
    }
    /// The next token at `position` can still read its whole sliding window.
    pub fn can_resume(&self, position: usize) -> bool {
        position <= self.position
            && (position + 1).saturating_sub(self.config.sliding_window) >= self.evicted
    }
    /// Loads what speeds up decoding without a drafter. The gate and up weights are
    /// the largest and save the least, so they go last. A long context, whose codes
    /// save the most, leaves no room for them.
    pub fn cache_decode_weights(&mut self) -> Result<()> {
        let released = self.gpu.free_bytes()?;
        self.cache_down_weights()?;
        self.cache_gate_up_scales()?;
        self.cache_head_scales()?;
        self.keep_codes_within(released)?;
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
        if invalid.read(4)? != [0; 4] {
            for layer in &mut self.layers {
                layer.tiled_down = None;
                layer.tiled_down = Some(self.gpu.tile_down(&layer.down.weight)?);
            }
            tracing::info!(bytes, "cached tiled decode weights");
        } else {
            tracing::info!(bytes = bytes / 64 * 63, "cached radix-15 down weights");
        }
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
            let [up, gate] = [&layer.up, &layer.mlp_gate].map(|m| {
                self.gpu
                    .pack_nibble_scales(m.swizzled.as_ref().unwrap(), m.rows)
            });
            layer.gate_up_nibble = Some([up?, gate?]);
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

    /// Keeps the bytes in which batched attention reads the KV cache, so that a pass
    /// encodes only the positions since the last one. Everything else that stays
    /// on the GPU must be loaded by now.
    pub fn keep_history_codes(&mut self) -> Result<()> {
        self.keep_codes_within(self.gpu.free_bytes()?)
    }
    /// `released` bytes are free once media has displaced the decode caches.
    fn keep_codes_within(&mut self, released: usize) -> Result<()> {
        let rows = self.pass_rows();
        let bytes = self
            .layers
            .iter()
            .map(|l| l.kv.code_bytes(rows))
            .sum::<usize>();
        if released < bytes + MEDIA_HEADROOM
            || self.gpu.free_bytes()? < bytes + DECODE_CACHE_HEADROOM
        {
            tracing::info!(bytes, "no room for history codes");
            return Ok(());
        }
        for layer in &mut self.layers {
            layer.kv.keep_codes(rows)?;
        }
        tracing::info!(bytes, "kept history codes");
        Ok(())
    }
    /// Runs `pass` as a model that keeps no history codes.
    #[cfg(test)]
    pub(crate) fn without_history_codes<T>(&mut self, pass: impl FnOnce(&mut Self) -> T) -> T {
        let kept: Vec<_> = self.layers.iter_mut().map(|l| l.kv.codes.take()).collect();
        let result = pass(self);
        for (layer, codes) in self.layers.iter_mut().zip(kept) {
            layer.kv.codes = codes;
        }
        result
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
        let config: Config = serde_json::from_reader(File::open(root.join("config.json"))?)?;
        let c = config.text_config;
        ensure!(
            max_context > 0 && max_context <= c.max_position_embeddings,
            "context outside model limits"
        );
        ensure!(
            c.head_dim == 128
                && c.num_hidden_layers == c.layer_types.len()
                && c.layer_types.len() == c.layer_rope_theta.len(),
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
        let embed = Matrix::load_in(&mut ck, &gpu, "model.language_model.embed_tokens", storage)?;
        let head = Matrix::load(&mut ck, &gpu, "lm_head")?;
        let final_norm = vector(&mut ck, "model.language_model.norm.weight")?;
        let mut layers = Vec::new();
        for i in 0..c.num_hidden_layers {
            let base = format!("model.language_model.layers.{i}");
            let q = Matrix::load(&mut ck, &gpu, &format!("{base}.self_attn.q_proj"))?;
            let k = Matrix::load(&mut ck, &gpu, &format!("{base}.self_attn.k_proj"))?;
            let v = Matrix::load(&mut ck, &gpu, &format!("{base}.self_attn.v_proj"))?;
            let gate = Matrix::load(&mut ck, &gpu, &format!("{base}.self_attn.gate_proj"))?;
            let o = Matrix::load(&mut ck, &gpu, &format!("{base}.self_attn.o_proj"))?;
            let up = Matrix::load(&mut ck, &gpu, &format!("{base}.mlp.up_proj"))?;
            let mlp_gate = Matrix::load(&mut ck, &gpu, &format!("{base}.mlp.gate_proj"))?;
            ensure!(
                up.input_scale.is_some()
                    && up.input_scale == mlp_gate.input_scale
                    && up.rows == mlp_gate.rows
                    && up.cols == mlp_gate.cols,
                "expected shared NVFP4 gate and up activation scale at layer {i}"
            );
            let down = Matrix::load(&mut ck, &gpu, &format!("{base}.mlp.down_proj"))?;
            let input_norm = vector(&mut ck, &format!("{base}.input_layernorm.weight"))?;
            let post_attn_norm =
                vector(&mut ck, &format!("{base}.post_attention_layernorm.weight"))?;
            let pre_ffn_norm =
                vector(&mut ck, &format!("{base}.pre_feedforward_layernorm.weight"))?;
            let post_ffn_norm = vector(
                &mut ck,
                &format!("{base}.post_feedforward_layernorm.weight"),
            )?;
            let ring = if c.layer_types[i] == "sliding_attention" {
                Ring {
                    slots: ring_slots,
                    window: max_context.min(c.sliding_window),
                }
            } else {
                Ring {
                    slots: max_context,
                    window: max_context,
                }
            };
            let kv = KvCache::new(ring, c.num_key_value_heads * c.head_dim)?;
            layers.push(Layer {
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
                kv,
            });
            if (i + 1) % 8 == 0 {
                tracing::info!(
                    loaded = i + 1,
                    total = c.num_hidden_layers,
                    "loading decoder"
                );
            }
        }
        let hidden = c.hidden_size;
        let inter = c.intermediate_size;
        let attn = c.num_attention_heads * c.head_dim;
        let kv = c.num_key_value_heads * c.head_dim;
        let a = Activations {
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
        };
        ensure!(prefill_chunk > 0, "prefill chunk must be positive");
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
            position: 0,
            ring_slots,
            evicted: 0,
            max_context,
        })
    }
    pub fn step(
        &mut self,
        token: u32,
        feature: Option<&[f32]>,
        logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        ensure!(
            (token as usize) < self.config.vocab_size,
            "token out of range"
        );
        self.forward_token(StepToken::Known(token), feature)?;
        logits.then(|| self.logits()).transpose()
    }
    fn forward_token(&mut self, token: StepToken, feature: Option<&[f32]>) -> Result<()> {
        let c = &self.config;
        let a = &self.a;
        let g = &self.gpu;
        let pos = self.position;
        ensure!(pos < self.max_context, "context limit reached");
        g.wait_aside()?;
        if let Some(feature) = feature {
            ensure!(feature.len() == c.hidden_size, "invalid media embedding");
            a.x.write(
                &feature
                    .iter()
                    .flat_map(|x| crate::gpu::bf16(*x).to_le_bytes())
                    .collect::<Vec<_>>(),
            )?;
        } else {
            let scales = self.embed.scales.as_ref().unwrap();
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
        for (i, l) in self.layers.iter().enumerate() {
            g.project_attention(
                &a.normalized,
                [(&l.q, &a.q), (&l.gate, &a.gate), (&l.k, &a.k), (&l.v, &a.v)]
                    .map(|(m, out)| (&m.weight, m.scales.as_ref().unwrap(), out, m.global)),
            )?;
            let (qh, kvh, dim) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
            let (eps, theta, scale) = (c.rms_norm_eps, c.layer_rope_theta[i], c.qk_scale_factor);
            if l.kv.keeps_codes() && pos.min(l.kv.ring().window) >= CODED_DECODE {
                g.prepare_qk(
                    &a.q, &a.k, &a.v, &l.kv, 1, qh, kvh, dim, pos, eps, theta, scale, None,
                )?;
                g.prefill_attention(
                    &a.q, &a.k, &a.v, &l.kv, &a.attn, pos, 1, qh, kvh, dim, &a.gate, None,
                )?;
            } else {
                g.decode_attention(
                    &a.q,
                    &a.k,
                    &a.v,
                    &l.kv,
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
        self.advance(1);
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
        match &self.compressed_head {
            Some(scales) => g.head_f4e(
                &self.head.weight,
                scales,
                self.head.global,
                &a.normalized,
                &a.logits,
            ),
            None => self.head.forward(g, &a.normalized, &a.logits, &a.scratch),
        }
    }
    fn queue_greedy(&mut self, token: StepToken, step: usize) -> Result<()> {
        self.forward_token(token, None)?;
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
    pub fn greedy_tokens(&mut self, first: u32, limit: usize) -> impl Iterator<Item = Result<u32>> {
        (0..limit).map(move |step| {
            if step == 0 {
                ensure!(
                    (first as usize) < self.config.vocab_size,
                    "token out of range"
                );
                return Ok(first);
            }
            if step == 1 {
                self.queue_greedy(StepToken::Known(first), step)?;
            }
            if step + 1 < limit {
                self.queue_greedy(StepToken::Selected, step + 1)?;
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
        ids: &[u32],
        media: &[Option<&[f32]>],
        cancelled: impl Fn() -> bool,
    ) -> Result<Vec<f32>> {
        self.prefill_observed(ids, media, cancelled, |_, _| Ok(()))
    }
    /// Most tokens of a prompt that one pass reads.
    pub(crate) fn pass_rows(&self) -> usize {
        self.chunk.as_ref().map_or(1, |c| c.rows)
    }
    /// `prefill` that calls `observe` with the row count of each pass once it is
    /// queued. `draft_features` holds the taps of a batched pass until the next.
    pub fn prefill_observed(
        &mut self,
        ids: &[u32],
        media: &[Option<&[f32]>],
        cancelled: impl Fn() -> bool,
        mut observe: impl FnMut(&Model, usize) -> Result<()>,
    ) -> Result<Vec<f32>> {
        ensure!(!ids.is_empty(), "empty prompt");
        ensure!(media.len() == ids.len(), "media does not match prompt");
        ensure!(
            self.position + ids.len() <= self.max_context,
            "prompt exceeds context"
        );
        let Some(rows) = self.chunk.as_ref().map(|c| c.rows) else {
            let mut result = None;
            for (i, (&id, feature)) in ids.iter().zip(media).enumerate() {
                ensure!(!cancelled(), "client disconnected");
                result = self.step(id, *feature, i + 1 == ids.len())?;
                observe(self, 1)?;
            }
            return result.context("missing prefill logits");
        };
        let started = std::time::Instant::now();
        let mut done = 0;
        for (tokens, features) in ids.chunks(rows).zip(media.chunks(rows)) {
            ensure!(!cancelled(), "client disconnected");
            self.forward_chunk(tokens, features, None)?;
            observe(self, tokens.len())?;
            done += tokens.len();
            tracing::debug!(tokens = done, total = ids.len(), "prefill");
        }
        let c = self.chunk.as_ref().unwrap();
        let last = (ids.len() - 1) % rows;
        let hidden = self.config.hidden_size;
        self.gpu.copy(&c.x, last * hidden, &self.a.x, 0, hidden)?;
        let logits = self.logits()?;
        tracing::info!(
            tokens = ids.len(),
            chunk = rows,
            seconds = started.elapsed().as_secs_f64(),
            "prefill"
        );
        Ok(logits)
    }
    /// Negative log-likelihood of the next token and the model's own choice at
    /// every `stride`th row of `ids`, whose last token is only predicted.
    pub fn score(&mut self, ids: &[u32], stride: usize) -> Result<Vec<(f64, usize)>> {
        const ROWS: usize = 64;
        let c = self.config.clone();
        let rows = self.chunk.as_ref().context("scoring needs batches")?.rows;
        let gathered = Buffer::zeros(ROWS * c.hidden_size)?;
        let logits = Buffer::new(ROWS * self.head.rows * 4)?;
        let mut scores = Vec::new();
        for (index, tokens) in ids[..ids.len() - 1].chunks(rows).enumerate() {
            let base = index * rows;
            self.forward_chunk(tokens, &vec![None; tokens.len()], None)?;
            let chunk = self.chunk.as_ref().unwrap();
            self.gpu.norm(
                &chunk.x,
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
    /// One batched pass over consecutive tokens, or over the rows of `tree`.
    fn forward_chunk(
        &mut self,
        ids: &[u32],
        media: &[Option<&[f32]>],
        tree: Option<&crate::gpu::TreeRows>,
    ) -> Result<()> {
        let c = &self.config;
        let a = self.chunk.as_ref().unwrap();
        let g = &self.gpu;
        let n = ids.len();
        let pos = self.position;
        let padded = n.next_multiple_of(16);
        let hidden = c.hidden_size;
        let (qh, kvh, dim) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        ensure!(n > 0 && n <= a.rows, "invalid prefill chunk");
        g.wait_aside()?;
        ensure!(
            ids.iter().all(|&t| (t as usize) < c.vocab_size),
            "token out of range"
        );
        a.tokens
            .write(&ids.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<_>>())?;
        g.embed_rows(
            &self.embed.weight,
            self.embed.scales.as_ref().unwrap(),
            self.embed.global,
            &a.x,
            &a.tokens,
            n,
            hidden,
        )?;
        g.norm(&a.x, None, None, &a.x, n, hidden, c.rms_norm_eps, 0)?;
        for (row, feature) in media.iter().enumerate() {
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
            let qkvg = [(&l.q, &a.q), (&l.gate, &a.gate), (&l.k, &a.k), (&l.v, &a.v)];
            if qkvg.iter().all(|(m, _)| m.multiplies_packed(n)) {
                g.project_attention_rows(
                    &a.normalized,
                    qkvg.map(|(m, out)| (&m.weight, m.scales.as_ref().unwrap(), out, m.global)),
                    n,
                )?;
            } else if qkvg.iter().all(|(m, _)| m.multiplies_terms(n)) {
                a.multiply_terms(g, qkvg, &a.normalized, n)?;
            } else {
                for (m, out) in qkvg {
                    m.forward_rows(g, &a.normalized, out, n, &a.scratch, &a.dense)?;
                }
            }
            g.mark("qkvg")?;
            g.prepare_qk(
                &a.q,
                &a.k,
                &a.v,
                &l.kv,
                n,
                qh,
                kvh,
                dim,
                pos,
                c.rms_norm_eps,
                c.layer_rope_theta[i],
                c.qk_scale_factor,
                tree,
            )?;
            g.mark("rope")?;
            g.prefill_attention(
                &a.q, &a.k, &a.v, &l.kv, &a.attn, pos, n, qh, kvh, dim, &a.gate, tree,
            )?;
            g.mark(if l.kv.ring().window == self.max_context {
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
        self.advance(n);
        if let Some(d) = &mut self.dflash {
            d.rows = n;
        }
        Ok(())
    }
}

#[cfg(test)]
mod decode_cache_test;

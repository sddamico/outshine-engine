use crate::{
    checkpoint::Checkpoint,
    gpu::{Buffer, Gpu},
};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{fs::File, path::Path};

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
        let weight = Buffer::upload(&ck.read(&format!("{name}.weight"))?)?;
        let scales = if format != Format::Bf16 {
            Some(Buffer::upload(&ck.read(&format!(
                "{name}.{}",
                if format == Format::Nvfp4 {
                    "weight_scale"
                } else {
                    "weight_scale_inv"
                }
            ))?)?)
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
        let swizzled = if input_scale.is_some() {
            Some(gpu.swizzle(scales.as_ref().unwrap(), rows, cols)?)
        } else {
            None
        };
        let scales = if swizzled.is_some() { None } else { scales };
        Ok(Self {
            weight,
            scales,
            swizzled,
            global,
            input_scale,
            rows,
            cols,
            format,
        })
    }
    pub fn forward(&self, gpu: &Gpu, x: &Buffer, out: &Buffer, scratch: &Scratch) -> Result<()> {
        if let Some(input) = self.input_scale {
            gpu.quant4(x, &scratch.packed, &scratch.scales, 16, self.cols, input)?;
            gpu.matmul4(
                &self.weight,
                self.swizzled.as_ref().unwrap(),
                &scratch.packed,
                &scratch.scales,
                out,
                self.rows,
                16,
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
    pub fn dense(&self, gpu: &Gpu) -> Result<Buffer> {
        ensure!(self.format != Format::Bf16, "matrix is already dense");
        let out = Buffer::zeros(self.rows * self.cols)?;
        gpu.dequant(
            &self.weight,
            self.scales.as_ref().unwrap(),
            &out,
            self.rows * self.cols,
            self.cols,
            if self.format == Format::Nvfp4 { 0 } else { 1 },
            self.global,
        )?;
        Ok(out)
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
    input_norm: Buffer,
    post_attn_norm: Buffer,
    pre_ffn_norm: Buffer,
    post_ffn_norm: Buffer,
    kc: Buffer,
    vc: Buffer,
    capacity: usize,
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
    product: Buffer,
    logits: Buffer,
    scratch: Scratch,
}
pub struct Model {
    pub gpu: Gpu,
    pub config: TextConfig,
    embed: Matrix,
    head: Matrix,
    final_norm: Buffer,
    layers: Vec<Layer>,
    a: Activations,
    pub position: usize,
    pub max_context: usize,
}
impl Model {
    pub fn load(root: &Path, max_context: usize) -> Result<Self> {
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
        let gpu = Gpu::new()?;
        let mut ck = Checkpoint::open(root)?;
        let embed = Matrix::load(&mut ck, &gpu, "model.language_model.embed_tokens")?;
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
            let capacity = if c.layer_types[i] == "sliding_attention" {
                max_context.min(c.sliding_window)
            } else {
                max_context
            };
            let kc = Buffer::zeros(capacity * c.num_key_value_heads * c.head_dim)?;
            let vc = Buffer::zeros(capacity * c.num_key_value_heads * c.head_dim)?;
            layers.push(Layer {
                q,
                k,
                v,
                gate,
                o,
                up,
                mlp_gate,
                down,
                input_norm,
                post_attn_norm,
                pre_ffn_norm,
                post_ffn_norm,
                kc,
                vc,
                capacity,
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
            x: Buffer::zeros(hidden * 16)?,
            normalized: Buffer::zeros(hidden * 16)?,
            q: Buffer::zeros(attn)?,
            k: Buffer::zeros(kv)?,
            v: Buffer::zeros(kv)?,
            gate: Buffer::zeros(attn)?,
            attn: Buffer::zeros(attn * 16)?,
            attn_partials: Buffer::new(Gpu::attention_workspace(c.num_attention_heads))?,
            projected: Buffer::zeros(hidden * 16)?,
            up: Buffer::zeros(inter * 16)?,
            mlp_gate: Buffer::zeros(inter * 16)?,
            product: Buffer::zeros(inter * 16)?,
            logits: Buffer::zeros(c.vocab_size)?,
            scratch: Scratch {
                packed: Buffer::new(16 * inter / 2)?,
                scales: Buffer::new(128 * (inter / 16))?,
            },
        };
        gpu.sync()?;
        Ok(Self {
            gpu,
            config: c,
            embed,
            head,
            final_norm,
            layers,
            a,
            position: 0,
            max_context,
        })
    }
    pub fn step(
        &mut self,
        token: u32,
        feature: Option<&[f32]>,
        logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        let c = &self.config;
        let a = &self.a;
        let g = &self.gpu;
        let pos = self.position;
        ensure!(pos < self.max_context, "context limit reached");
        ensure!((token as usize) < c.vocab_size, "token out of range");
        if let Some(feature) = feature {
            ensure!(feature.len() == c.hidden_size, "invalid media embedding");
            a.x.write(
                &feature
                    .iter()
                    .flat_map(|x| crate::gpu::bf16(*x).to_le_bytes())
                    .collect::<Vec<_>>(),
            )?;
        } else {
            g.embed(
                &self.embed.weight,
                self.embed.scales.as_ref().unwrap(),
                self.embed.global,
                &a.x,
                token as usize,
                c.hidden_size,
            )?;
            g.norm(&a.x, None, None, &a.x, 1, c.hidden_size, c.rms_norm_eps, 0)?;
        }
        for (i, l) in self.layers.iter().enumerate() {
            g.norm(
                &a.x,
                Some(&l.input_norm),
                None,
                &a.normalized,
                1,
                c.hidden_size,
                c.rms_norm_eps,
                1,
            )?;
            l.q.forward(g, &a.normalized, &a.q, &a.scratch)?;
            l.k.forward(g, &a.normalized, &a.k, &a.scratch)?;
            l.v.forward(g, &a.normalized, &a.v, &a.scratch)?;
            l.gate.forward(g, &a.normalized, &a.gate, &a.scratch)?;
            g.norm(
                &a.q,
                None,
                None,
                &a.q,
                c.num_attention_heads,
                c.head_dim,
                c.rms_norm_eps,
                0,
            )?;
            g.norm(
                &a.k,
                None,
                None,
                &a.k,
                c.num_key_value_heads,
                c.head_dim,
                c.rms_norm_eps,
                0,
            )?;
            g.rope(
                &a.q,
                c.num_attention_heads,
                c.head_dim,
                pos,
                c.layer_rope_theta[i],
                c.qk_scale_factor,
            )?;
            g.rope(
                &a.k,
                c.num_key_value_heads,
                c.head_dim,
                pos,
                c.layer_rope_theta[i],
                1.,
            )?;
            g.cache(
                &a.k,
                &a.v,
                &l.kc,
                &l.vc,
                pos,
                l.capacity,
                c.num_key_value_heads * c.head_dim,
            )?;
            g.attention(
                &a.q,
                &l.kc,
                &l.vc,
                &a.attn,
                &a.attn_partials,
                pos,
                l.capacity,
                c.num_attention_heads,
                c.num_key_value_heads,
                c.head_dim,
            )?;
            g.element(
                &a.attn,
                Some(&a.gate),
                &a.attn,
                c.num_attention_heads * c.head_dim,
                2,
                1.,
            )?;
            l.o.forward(g, &a.attn, &a.projected, &a.scratch)?;
            g.norm(
                &a.projected,
                Some(&l.post_attn_norm),
                None,
                &a.projected,
                1,
                c.hidden_size,
                c.post_norm_eps,
                1,
            )?;
            g.element(&a.x, Some(&a.projected), &a.x, c.hidden_size, 0, 1.)?;
            g.norm(
                &a.x,
                Some(&l.pre_ffn_norm),
                None,
                &a.normalized,
                1,
                c.hidden_size,
                c.rms_norm_eps,
                1,
            )?;
            l.up.forward(g, &a.normalized, &a.up, &a.scratch)?;
            l.mlp_gate
                .forward(g, &a.normalized, &a.mlp_gate, &a.scratch)?;
            g.element(
                &a.mlp_gate,
                Some(&a.up),
                &a.product,
                c.intermediate_size,
                1,
                1.,
            )?;
            l.down.forward(g, &a.product, &a.projected, &a.scratch)?;
            g.norm(
                &a.projected,
                Some(&l.post_ffn_norm),
                None,
                &a.projected,
                1,
                c.hidden_size,
                c.post_norm_eps,
                1,
            )?;
            g.element(&a.x, Some(&a.projected), &a.x, c.hidden_size, 0, 1.)?;
        }
        self.position += 1;
        if !logits {
            return Ok(None);
        }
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
        self.head.forward(g, &a.normalized, &a.logits, &a.scratch)?;
        let mut values = a.logits.to_floats(c.vocab_size)?;
        for value in &mut values {
            *value = c.final_logit_softcapping
                * (*value * c.output_multiplier / c.final_logit_softcapping).tanh();
        }
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "non-finite model logits"
        );
        Ok(Some(values))
    }
    pub fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        ensure!(!ids.is_empty(), "empty prompt");
        ensure!(ids.len() < self.max_context, "prompt exceeds context");
        let mut result = None;
        for (i, &id) in ids.iter().enumerate() {
            result = self.step(id, None, i + 1 == ids.len())?;
            if (i + 1) % 32 == 0 {
                tracing::info!(tokens = i + 1, total = ids.len(), "prefill");
            }
        }
        result.context("missing prefill logits")
    }
}

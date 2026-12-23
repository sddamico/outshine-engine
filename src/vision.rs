use crate::{
    checkpoint::Checkpoint,
    gpu::{Buffer, Gpu, f32_bf16},
    model::{Format, Matrix},
};
use anyhow::{Result, ensure};
use image::{
    RgbImage,
    imageops::{FilterType, resize},
};
use std::path::Path;

/// Patches whose attention is scored at a time. All 16,384 of the largest image at once
/// would take 1.5 GiB.
const ATTENTION_ROWS: usize = 4096;

struct Linear {
    matrix: Matrix,
    bias: Option<Buffer>,
}
impl Linear {
    fn load(ck: &mut Checkpoint, gpu: &Gpu, name: &str) -> Result<Self> {
        let matrix = Matrix::load(ck, gpu, name)?;
        let bias = if ck.has(&format!("{name}.bias")) {
            Some(Buffer::upload(&ck.read(&format!("{name}.bias"))?)?)
        } else {
            None
        };
        Ok(Self { matrix, bias })
    }
    fn forward(&self, g: &Gpu, x: &Buffer, out: &Buffer, tokens: usize) -> Result<()> {
        let dense;
        let w = if self.matrix.format == Format::Bf16 {
            &self.matrix.weight
        } else {
            dense = self.matrix.dense(g)?;
            &dense
        };
        if let Some(b) = &self.bias {
            g.matmul16_bias(w, x, b, out, self.matrix.rows, tokens, self.matrix.cols)?;
        } else {
            g.matmul16(w, x, out, self.matrix.rows, tokens, self.matrix.cols)?;
        }
        Ok(())
    }
}
struct Norm {
    w: Buffer,
    b: Buffer,
}
impl Norm {
    fn load(ck: &mut Checkpoint, name: &str) -> Result<Self> {
        Ok(Self {
            w: Buffer::upload(&ck.read(&format!("{name}.weight"))?)?,
            b: Buffer::upload(&ck.read(&format!("{name}.bias"))?)?,
        })
    }
    fn forward(
        &self,
        g: &Gpu,
        x: &Buffer,
        out: &Buffer,
        tokens: usize,
        width: usize,
    ) -> Result<()> {
        g.norm(x, Some(&self.w), Some(&self.b), out, tokens, width, 1e-5, 3)
    }
}
struct Layer {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    fc1: Linear,
    fc2: Linear,
    n1: Norm,
    n2: Norm,
    window: bool,
}
pub struct Vision {
    patch: Linear,
    positions: Vec<f32>,
    pre: Norm,
    post: Norm,
    layers: Vec<Layer>,
    fc1: Linear,
    fc2: Linear,
    projection: Linear,
    width: usize,
    heads: usize,
    inter: usize,
}

pub struct MediaFeatures {
    pub replacement: String,
    pub embeddings: Vec<Vec<f32>>,
    pub token: u32,
}
impl Vision {
    pub fn load(root: &Path, g: &Gpu) -> Result<Self> {
        let mut ck = Checkpoint::open(root)?;
        let config: crate::model::Config =
            serde_json::from_reader(std::fs::File::open(root.join("config.json"))?)?;
        let c = config.vision_config;
        let width = c["hidden_size"].as_u64().unwrap() as usize;
        let heads = c["num_attention_heads"].as_u64().unwrap() as usize;
        let inter = c["intermediate_size"].as_u64().unwrap() as usize;
        ensure!(
            width == 1536 && heads == 16 && c["patch_size"] == 14 && c["merge_size"] == 2,
            "unsupported vision architecture"
        );
        let prefix = "model.vision_tower";
        let patch = Linear::load(
            &mut ck,
            g,
            &format!("{prefix}.patch_embedder.patch_embedding"),
        )?;
        let positions = ck
            .read(&format!(
                "{prefix}.patch_embedder.position_embedding_table.weight"
            ))?
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f32_bf16(u16::from_le_bytes([b[0], b[1]])))
            .collect();
        let pre = Norm::load(&mut ck, &format!("{prefix}.ln_pre"))?;
        let post = Norm::load(&mut ck, &format!("{prefix}.ln_post"))?;
        let mut layers = Vec::new();
        for (i, kind) in c["layer_types"].as_array().unwrap().iter().enumerate() {
            let p = format!("{prefix}.layers.{i}");
            layers.push(Layer {
                q: Linear::load(&mut ck, g, &format!("{p}.attn.q_proj"))?,
                k: Linear::load(&mut ck, g, &format!("{p}.attn.k_proj"))?,
                v: Linear::load(&mut ck, g, &format!("{p}.attn.v_proj"))?,
                o: Linear::load(&mut ck, g, &format!("{p}.attn.proj"))?,
                fc1: Linear::load(&mut ck, g, &format!("{p}.mlp.fc1"))?,
                fc2: Linear::load(&mut ck, g, &format!("{p}.mlp.fc2"))?,
                n1: Norm::load(&mut ck, &format!("{p}.norm1"))?,
                n2: Norm::load(&mut ck, &format!("{p}.norm2"))?,
                window: kind == "window_attention",
            });
        }
        let fc1 = Linear::load(&mut ck, g, "model.vision_adapter.fc1")?;
        let fc2 = Linear::load(&mut ck, g, "model.vision_adapter.fc2")?;
        let projection = Linear::load(&mut ck, g, "model.vision_projection")?;
        Ok(Self {
            patch,
            positions,
            pre,
            post,
            layers,
            fc1,
            fc2,
            projection,
            width,
            heads,
            inter,
        })
    }
    pub fn image(&self, g: &Gpu, bytes: &[u8]) -> Result<MediaFeatures> {
        let img = image::load_from_memory(bytes)?.to_rgb8();
        let features = self.frame_pair(g, &img, &img, 4096)?;
        Ok(MediaFeatures {
            replacement: format!(
                "<|image_start|>{}<|image_end|>",
                "<|patch|>".repeat(features.len())
            ),
            embeddings: features,
            token: 200092,
        })
    }
    pub fn frame_pair(
        &self,
        g: &Gpu,
        first: &RgbImage,
        second: &RgbImage,
        max_tokens: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let (height, width) =
            smart_resize(first.height() as usize, first.width() as usize, max_tokens)?;
        let frames = [
            resize(first, width as _, height as _, FilterType::Lanczos3),
            resize(second, width as _, height as _, FilterType::Lanczos3),
        ];
        let (gh, gw) = (height / 14, width / 14);
        let tokens = gh * gw;
        let dim = self.width;
        let mut patches = Vec::with_capacity(tokens * 1176);
        for y in 0..gh {
            for x in 0..gw {
                for frame in &frames {
                    for c in 0..3 {
                        for py in 0..14 {
                            for px in 0..14 {
                                patches.push(
                                    frame.get_pixel((x * 14 + px) as _, (y * 14 + py) as _).0[c]
                                        as f32
                                        / 127.5
                                        - 1.,
                                );
                            }
                        }
                    }
                }
            }
        }
        let pixels = Buffer::floats(&patches)?;
        let x = Buffer::zeros(tokens * dim)?;
        let normal = Buffer::zeros(tokens * dim)?;
        let q = Buffer::zeros(tokens * dim)?;
        let k = Buffer::zeros(tokens * dim)?;
        let v = Buffer::zeros(tokens * dim)?;
        let attended = Buffer::zeros(tokens * dim)?;
        let projected = Buffer::zeros(tokens * dim)?;
        let intermediate = Buffer::zeros(tokens * self.inter)?;
        let rows = tokens.min(ATTENTION_ROWS);
        let scores = Buffer::new(rows * tokens * 4)?;
        let probabilities = Buffer::zeros(rows * tokens)?;
        self.patch.forward(g, &pixels, &x, tokens)?;
        let mut positional = vec![0f32; tokens * dim];
        for i in 0..tokens {
            let sy = ((i / gh) as f32 + 0.5) * 32. / gw as f32 - 0.5;
            let sx = ((i % gh) as f32 + 0.5) * 32. / gh as f32 - 0.5;
            let (y0, x0) = (sy.floor() as i32, sx.floor() as i32);
            for dy in 0..2 {
                for dx in 0..2 {
                    let (y, x) = (y0 + dy, x0 + dx);
                    if !(0..32).contains(&x) || !(0..32).contains(&y) {
                        continue;
                    }
                    let weight = (if dy == 0 {
                        1. - (sy - y0 as f32)
                    } else {
                        sy - y0 as f32
                    }) * (if dx == 0 {
                        1. - (sx - x0 as f32)
                    } else {
                        sx - x0 as f32
                    });
                    for c in 0..dim {
                        positional[i * dim + c] +=
                            self.positions[(y as usize * 32 + x as usize) * dim + c] * weight;
                    }
                }
            }
        }
        let pos = Buffer::floats(&positional)?;
        g.element(&x, Some(&pos), &x, tokens * dim, 0, 1.)?;
        self.pre.forward(g, &x, &x, tokens, dim)?;
        for layer in &self.layers {
            layer.n1.forward(g, &x, &normal, tokens, dim)?;
            layer.q.forward(g, &normal, &q, tokens)?;
            layer.k.forward(g, &normal, &k, tokens)?;
            layer.v.forward(g, &normal, &v, tokens)?;
            g.vision_rope(&q, tokens, self.heads, dim / self.heads, gw)?;
            g.vision_rope(&k, tokens, self.heads, dim / self.heads, gw)?;
            g.vision_attention(
                &q,
                &k,
                &v,
                &attended,
                &scores,
                &probabilities,
                rows,
                tokens,
                self.heads,
                dim / self.heads,
                gw,
                layer.window,
            )?;
            layer.o.forward(g, &attended, &projected, tokens)?;
            g.element(&x, Some(&projected), &x, tokens * dim, 0, 1.)?;
            layer.n2.forward(g, &x, &normal, tokens, dim)?;
            layer.fc1.forward(g, &normal, &intermediate, tokens)?;
            g.element(
                &intermediate,
                None,
                &intermediate,
                tokens * self.inter,
                3,
                1.,
            )?;
            layer.fc2.forward(g, &intermediate, &projected, tokens)?;
            g.element(&x, Some(&projected), &x, tokens * dim, 0, 1.)?;
        }
        self.post.forward(g, &x, &x, tokens, dim)?;
        let values = x.to_floats(tokens * dim)?;
        let mut merged = Vec::with_capacity(tokens * dim);
        for y in (0..gh).step_by(2) {
            for x in (0..gw).step_by(2) {
                for c in 0..dim {
                    for dy in 0..2 {
                        for dx in 0..2 {
                            merged.push(values[((y + dy) * gw + x + dx) * dim + c]);
                        }
                    }
                }
            }
        }
        let count = tokens / 4;
        let merged = Buffer::floats(&merged)?;
        let adapted = Buffer::zeros(count * 4096)?;
        let adapted2 = Buffer::zeros(count * 4096)?;
        let out = Buffer::zeros(count * self.projection.matrix.rows)?;
        self.fc1.forward(g, &merged, &adapted, count)?;
        g.element(&adapted, None, &adapted, count * 4096, 3, 1.)?;
        self.fc2.forward(g, &adapted, &adapted2, count)?;
        g.element(&adapted2, None, &adapted2, count * 4096, 3, 1.)?;
        self.projection.forward(g, &adapted2, &out, count)?;
        g.norm(
            &out,
            None,
            None,
            &out,
            count,
            self.projection.matrix.rows,
            1e-5,
            0,
        )?;
        Ok(out
            .to_floats(count * self.projection.matrix.rows)?
            .chunks_exact(self.projection.matrix.rows)
            .map(|v| v.to_vec())
            .collect())
    }
}

pub fn smart_resize(h: usize, w: usize, max_tokens: usize) -> Result<(usize, usize)> {
    ensure!(h > 0 && w > 0 && max_tokens > 0, "invalid image dimensions");
    let mut ih = h as f64 / 28.;
    let mut iw = w as f64 / 28.;
    if ih * iw > max_tokens as f64 {
        ih = (max_tokens as f64 / (w as f64 / h as f64)).sqrt();
        iw = ih * w as f64 / h as f64;
    }
    let mut candidates = Vec::new();
    for y in [ih.floor() as usize, ih.ceil() as usize] {
        for x in [iw.floor() as usize, iw.ceil() as usize] {
            if y > 0 && x > 0 && y * x <= max_tokens {
                candidates.push((y, x));
            }
        }
    }
    let (y, x) = candidates
        .into_iter()
        .min_by(|a, b| {
            (a.0 as f64 / a.1 as f64 - h as f64 / w as f64)
                .abs()
                .total_cmp(&(b.0 as f64 / b.1 as f64 - h as f64 / w as f64).abs())
        })
        .unwrap_or((ih.round().max(1.) as usize, iw.round().max(1.) as usize));
    ensure!(
        y * x <= max_tokens,
        "image aspect ratio exceeds patch budget"
    );
    Ok((y * 28, x * 28))
}

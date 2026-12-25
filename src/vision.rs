use crate::{
    checkpoint::{self, Checkpoint},
    gpu::{Buffer, Gpu, Storage, f32_bf16},
    model::{Format, MEDIA_HEADROOM, Matrix, Scratch},
};
use anyhow::{Context, Result, ensure};
use image::{
    RgbImage,
    imageops::{FilterType, resize},
};
use serde::Deserialize;
use std::path::Path;

/// Patches whose attention is scored at a time. All 16,384 of the largest image at once
/// would take 1.5 GiB.
const ATTENTION_ROWS: usize = 4096;
/// Pixels along each side of a patch.
pub const PATCH: usize = 14;
/// Patches along each side of the square that one embedding covers.
const MERGE: usize = 2;
/// Entries along each side of the learned position table.
const SIDE: usize = 32;
const EPSILON: f32 = 1e-5;
const TOWER: &str = "model.vision_tower";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Media {
    Image,
    Video,
}
impl Media {
    /// The placeholder of one embedding in a prompt.
    pub const fn token(self) -> &'static str {
        match self {
            Self::Image => "<|patch|>",
            Self::Video => "<|video|>",
        }
    }
    /// Embeddings that an image, or a pair of video frames, can take.
    pub const fn max_tokens(self) -> usize {
        match self {
            Self::Image => 4096,
            Self::Video => 256,
        }
    }
    /// Patches along each side of the square that is averaged before patches are merged.
    const fn pool(self) -> usize {
        match self {
            Self::Image => 1,
            Self::Video => 2,
        }
    }
    /// Pixels along each side of the square that one embedding covers.
    const fn token_side(self) -> usize {
        PATCH * MERGE * self.pool()
    }
    /// Embeddings of an image of this size, or of a pair of frames.
    pub const fn tokens(self, height: u32, width: u32) -> usize {
        let side = self.token_side();
        (height as usize / side) * (width as usize / side)
    }
}

#[derive(Deserialize)]
struct Config {
    hidden_size: usize,
    num_attention_heads: usize,
    intermediate_size: usize,
    patch_size: usize,
    merge_size: usize,
    pos_emb_height: usize,
    pos_emb_width: usize,
    use_ij_pos_encoding: bool,
    video_compression_ratio: usize,
    layer_types: Vec<String>,
}
impl Config {
    fn supported(&self) -> bool {
        self.hidden_size == 1536
            && self.num_attention_heads == 16
            && self.patch_size == PATCH
            && self.merge_size == MERGE
            && [self.pos_emb_height, self.pos_emb_width] == [SIDE; 2]
            && self.use_ij_pos_encoding
            && self.video_compression_ratio == Media::Video.pool().pow(2)
    }
}

struct Linear {
    matrix: Matrix,
    bias: Option<Buffer>,
}
impl Linear {
    fn load(ck: &mut Checkpoint, gpu: &Gpu, name: &str, storage: Storage) -> Result<Self> {
        let matrix = Matrix::load_in(ck, gpu, name, storage)?;
        let bias = if ck.has(&format!("{name}.bias")) {
            Some(Buffer::upload(&ck.read(&format!("{name}.bias"))?)?)
        } else {
            None
        };
        Ok(Self { matrix, bias })
    }
    fn forward(
        &self,
        g: &Gpu,
        x: &Buffer,
        out: &Buffer,
        tokens: usize,
        room: &Weights,
    ) -> Result<()> {
        let w = if self.matrix.format == Format::Bf16 {
            &self.matrix.weight
        } else {
            self.matrix.dense_through(g, &room.staging, &room.dense)?;
            &room.dense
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
        g.norm(
            x,
            Some(&self.w),
            Some(&self.b),
            out,
            tokens,
            width,
            EPSILON,
            3,
        )
    }
}
/// Room for the matrix that is multiplied with.
struct Weights {
    /// For one that comes from host memory.
    staging: Scratch,
    dense: Buffer,
}
impl Weights {
    /// For matrices of up to `values` weights.
    fn new(values: usize) -> Result<Self> {
        Ok(Self {
            staging: Scratch {
                packed: Buffer::new(values)?,
                scales: Buffer::new(values / 16)?,
            },
            dense: Buffer::zeros(values)?,
        })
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
impl Layer {
    fn load(
        ck: &mut Checkpoint,
        g: &Gpu,
        i: usize,
        window: bool,
        storage: Storage,
    ) -> Result<Self> {
        let p = format!("{TOWER}.layers.{i}");
        let mut linear = |name| Linear::load(ck, g, &format!("{p}.{name}"), storage);
        Ok(Self {
            q: linear("attn.q_proj")?,
            k: linear("attn.k_proj")?,
            v: linear("attn.v_proj")?,
            o: linear("attn.proj")?,
            fc1: linear("mlp.fc1")?,
            fc2: linear("mlp.fc2")?,
            n1: Norm::load(ck, &format!("{p}.norm1"))?,
            n2: Norm::load(ck, &format!("{p}.norm2"))?,
            window,
        })
    }
}
pub struct Vision {
    ck: Checkpoint,
    /// Whether each layer attends within windows only.
    windows: Vec<bool>,
    patch: Linear,
    positions: Vec<f32>,
    pre: Norm,
    post: Norm,
    /// Those that a pass has reached so far. Loading all at once would take seconds.
    layers: Vec<Layer>,
    fc1: Linear,
    fc2: Linear,
    projection: Linear,
    width: usize,
    heads: usize,
    inter: usize,
}

/// A pair of frames on its way through the layers.
pub struct Pass {
    media: Media,
    rows: usize,
    columns: usize,
    /// The next layer.
    layer: usize,
    x: Buffer,
    normal: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    attended: Buffer,
    projected: Buffer,
    intermediate: Buffer,
    scores: Buffer,
    probabilities: Buffer,
    weights: Weights,
}
impl Pass {
    const fn tokens(&self) -> usize {
        self.rows * self.columns
    }
    /// Where the weights of another layer go: to the GPU if that leaves room for the
    /// largest image, else to host memory, from where each pass reads them.
    fn storage_of_layer(&self, g: &Gpu) -> Result<Storage> {
        /// 30 MiB of weights, and what CUDA adds.
        const LAYER: usize = 40 << 20;
        let free = g.free_bytes()? + self.bytes();
        Ok(if free >= LAYER + MEDIA_HEADROOM {
            Storage::Device
        } else {
            Storage::Pinned
        })
    }
    /// GPU memory that it gives back at its end.
    fn bytes(&self) -> usize {
        let buffers = [
            &self.x,
            &self.normal,
            &self.q,
            &self.k,
            &self.v,
            &self.attended,
            &self.projected,
            &self.intermediate,
            &self.scores,
            &self.probabilities,
        ];
        buffers.iter().map(|buffer| buffer.byte_len()).sum()
    }
}
impl Vision {
    pub fn load(root: &Path, g: &Gpu) -> Result<Self> {
        let mut ck = Checkpoint::open(root)?;
        let config: serde_json::Value = checkpoint::json(&root.join("config.json"))?;
        let config = Config::deserialize(&config["vision_config"]).context("vision config")?;
        ensure!(config.supported(), "unsupported vision architecture");
        let patch = Linear::load(
            &mut ck,
            g,
            &format!("{TOWER}.patch_embedder.patch_embedding"),
            Storage::Device,
        )?;
        let positions = ck
            .read(&format!(
                "{TOWER}.patch_embedder.position_embedding_table.weight"
            ))?
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f32_bf16(u16::from_le_bytes([b[0], b[1]])))
            .collect();
        let windows = config.layer_types.iter();
        Ok(Self {
            patch,
            positions,
            pre: Norm::load(&mut ck, &format!("{TOWER}.ln_pre"))?,
            post: Norm::load(&mut ck, &format!("{TOWER}.ln_post"))?,
            layers: Vec::new(),
            fc1: Linear::load(&mut ck, g, "model.vision_adapter.fc1", Storage::Device)?,
            fc2: Linear::load(&mut ck, g, "model.vision_adapter.fc2", Storage::Device)?,
            projection: Linear::load(&mut ck, g, "model.vision_projection", Storage::Device)?,
            windows: windows.map(|kind| kind == "window_attention").collect(),
            width: config.hidden_size,
            heads: config.num_attention_heads,
            inter: config.intermediate_size,
            ck,
        })
    }
    pub fn start(&self, g: &Gpu, patches: &Patches, media: Media) -> Result<Pass> {
        let (gh, gw) = (patches.rows, patches.columns);
        let tokens = gh * gw;
        let dim = self.width;
        let pixels = Buffer::floats(&patches.pixels)?;
        let zeros = || Buffer::zeros(tokens * dim);
        let rows = tokens.min(ATTENTION_ROWS);
        let pass = Pass {
            media,
            rows: gh,
            columns: gw,
            layer: 0,
            x: zeros()?,
            normal: zeros()?,
            q: zeros()?,
            k: zeros()?,
            v: zeros()?,
            attended: zeros()?,
            projected: zeros()?,
            intermediate: Buffer::zeros(tokens * self.inter)?,
            scores: Buffer::new(rows * tokens * 4)?,
            probabilities: Buffer::zeros(rows * tokens)?,
            weights: Weights::new(dim * self.inter)?,
        };
        let x = &pass.x;
        self.patch.forward(g, &pixels, x, tokens, &pass.weights)?;
        let pos = Buffer::floats(&position_embeddings(&self.positions, gh, gw, dim))?;
        g.element(x, Some(&pos), x, tokens * dim, 0, 1.)?;
        self.pre.forward(g, x, x, tokens, dim)?;
        Ok(pass)
    }
    /// Runs the next layer. False if there is none.
    pub fn run_layer(&mut self, g: &Gpu, pass: &mut Pass) -> Result<bool> {
        let Some(&window) = self.windows.get(pass.layer) else {
            return Ok(false);
        };
        if self.layers.len() == pass.layer {
            let storage = pass.storage_of_layer(g)?;
            let layer = Layer::load(&mut self.ck, g, pass.layer, window, storage)?;
            self.layers.push(layer);
        }
        let layer = &self.layers[pass.layer];
        pass.layer += 1;
        let (tokens, gw) = (pass.tokens(), pass.columns);
        let (dim, head) = (self.width, self.width / self.heads);
        let Pass {
            x,
            normal,
            q,
            k,
            v,
            attended,
            projected,
            intermediate,
            scores,
            probabilities,
            weights,
            ..
        } = pass;
        layer.n1.forward(g, x, normal, tokens, dim)?;
        layer.q.forward(g, normal, q, tokens, weights)?;
        layer.k.forward(g, normal, k, tokens, weights)?;
        layer.v.forward(g, normal, v, tokens, weights)?;
        g.vision_rope(q, tokens, self.heads, head, gw)?;
        g.vision_rope(k, tokens, self.heads, head, gw)?;
        g.vision_attention(
            q,
            k,
            v,
            attended,
            scores,
            probabilities,
            tokens.min(ATTENTION_ROWS),
            tokens,
            self.heads,
            head,
            gw,
            layer.window,
        )?;
        layer.o.forward(g, attended, projected, tokens, weights)?;
        g.element(x, Some(projected), x, tokens * dim, 0, 1.)?;
        layer.n2.forward(g, x, normal, tokens, dim)?;
        layer
            .fc1
            .forward(g, normal, intermediate, tokens, weights)?;
        let inner = tokens * self.inter;
        g.element(intermediate, None, intermediate, inner, 3, 1.)?;
        layer
            .fc2
            .forward(g, intermediate, projected, tokens, weights)?;
        g.element(x, Some(projected), x, tokens * dim, 0, 1.)?;
        Ok(true)
    }
    /// The embeddings, once all layers have run.
    pub fn finish(&self, g: &Gpu, pass: &Pass) -> Result<Vec<Vec<f32>>> {
        let (x, tokens, dim) = (&pass.x, pass.tokens(), self.width);
        self.post.forward(g, x, x, tokens, dim)?;
        let merged = merge(
            &x.to_floats(tokens * dim)?,
            pass.rows,
            pass.columns,
            dim,
            pass.media.pool(),
        );
        let count = merged.len() / (MERGE * MERGE * dim);
        let merged = Buffer::floats(&merged)?;
        let adapted = Buffer::zeros(count * 4096)?;
        let adapted2 = Buffer::zeros(count * 4096)?;
        let width = self.projection.matrix.rows;
        let out = Buffer::zeros(count * width)?;
        self.fc1
            .forward(g, &merged, &adapted, count, &pass.weights)?;
        g.element(&adapted, None, &adapted, count * 4096, 3, 1.)?;
        self.fc2
            .forward(g, &adapted, &adapted2, count, &pass.weights)?;
        g.element(&adapted2, None, &adapted2, count * 4096, 3, 1.)?;
        self.projection
            .forward(g, &adapted2, &out, count, &pass.weights)?;
        g.norm(&out, None, None, &out, count, width, EPSILON, 0)?;
        let embeddings = out.to_floats(count * width)?;
        Ok(embeddings
            .chunks_exact(width)
            .map(<[f32]>::to_vec)
            .collect())
    }
}

pub fn decode(image: &[u8]) -> Result<RgbImage> {
    Ok(image::load_from_memory(image)?.to_rgb8())
}

/// The image at the size that the encoder takes.
pub fn fit(image: &RgbImage, media: Media) -> Result<RgbImage> {
    let (height, width) = smart_resize(image.height(), image.width(), media)?;
    Ok(resize(image, width, height, FilterType::Lanczos3))
}

/// A pair of frames, or an image twice, as the encoder reads them.
pub struct Patches {
    /// Normalized, by patch, frame, channel, row and column.
    pub pixels: Vec<f32>,
    pub rows: usize,
    pub columns: usize,
}
impl Patches {
    /// Of two frames of one size, a multiple of `PATCH`.
    pub fn of(frames: [&RgbImage; 2]) -> Self {
        let (width, height) = frames[0].dimensions();
        let (rows, columns) = (height as usize / PATCH, width as usize / PATCH);
        Self {
            pixels: normalized(frames, rows, columns),
            rows,
            columns,
        }
    }
}
fn normalized(frames: [&RgbImage; 2], gh: usize, gw: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(gh * gw * 2 * 3 * PATCH * PATCH);
    for y in 0..gh {
        for x in 0..gw {
            for frame in frames {
                let row = |py| {
                    let at = ((y * PATCH + py) * gw + x) * PATCH * 3;
                    &frame.as_raw()[at..at + PATCH * 3]
                };
                for c in 0..3 {
                    for py in 0..PATCH {
                        let channel = row(py).iter().skip(c).step_by(3);
                        out.extend(channel.map(|&v| f32::from(v) / 127.5 - 1.));
                    }
                }
            }
        }
    }
    out
}

/// The learned position table resized to `gh` rows and `gw` columns of patches. Beyond its
/// edges the table is zero.
fn position_embeddings(table: &[f32], gh: usize, gw: usize, dim: usize) -> Vec<f32> {
    let mut out = vec![0.; gh * gw * dim];
    let columns: Vec<_> = (0..gw).map(|x| neighbours(x, gw)).collect();
    for (i, out) in out.chunks_exact_mut(dim).enumerate() {
        for (y, y_weight) in neighbours(i / gw, gh).into_iter().flatten() {
            for (x, x_weight) in columns[i % gw].into_iter().flatten() {
                let entry = &table[(y * SIDE + x) * dim..][..dim];
                for (out, value) in out.iter_mut().zip(entry) {
                    *out += value * (y_weight * x_weight);
                }
            }
        }
    }
    out
}

/// The entries of the position table on both sides of patch `i` of `patches`, with their
/// weights.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the range check leaves small whole numbers"
)]
fn neighbours(i: usize, patches: usize) -> [Option<(usize, f32)>; 2] {
    let at = (i as f32 + 0.5) * SIDE as f32 / patches as f32 - 0.5;
    let low = at.floor();
    [(low, 1. - (at - low)), (low + 1., at - low)].map(|(entry, weight)| {
        (0. ..SIDE as f32)
            .contains(&entry)
            .then_some((entry as usize, weight))
    })
}

/// Averages squares of `pool` by `pool` patches, then puts the channels of each square of
/// `MERGE` by `MERGE` next to each other.
fn merge(values: &[f32], gh: usize, gw: usize, dim: usize, pool: usize) -> Vec<f32> {
    let side = MERGE * pool;
    let mut out = Vec::with_capacity(values.len() / (pool * pool));
    let within = |side: usize| (0..side).flat_map(move |y| (0..side).map(move |x| (y, x)));
    for y in (0..gh).step_by(side) {
        for x in (0..gw).step_by(side) {
            for c in 0..dim {
                for (my, mx) in within(MERGE) {
                    let (y, x) = (y + my * pool, x + mx * pool);
                    let sum: f32 = within(pool)
                        .map(|(py, px)| values[((y + py) * gw + x + px) * dim + c])
                        .sum();
                    out.push(sum / (pool * pool) as f32);
                }
            }
        }
    }
    out
}

/// Height and width in pixels that keep the aspect ratio of `h` by `w` best within the tokens
/// that `media` can take. Ported from Transformers' `image_processing_muse_glimmer.py`
/// (Apache-2.0).
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a side of a u32 image, counted in tokens, fits and is not negative"
)]
pub fn smart_resize(h: u32, w: u32, media: Media) -> Result<(u32, u32)> {
    let side = media.token_side() as u32;
    let max_tokens = media.max_tokens() as u32;
    ensure!(h > 0 && w > 0, "invalid image dimensions");
    let aspect = f64::from(h) / f64::from(w);
    let mut ih = f64::from(h) / f64::from(side);
    let mut iw = f64::from(w) / f64::from(side);
    if ih * iw > f64::from(max_tokens) {
        let ratio = iw / ih;
        ih = (f64::from(max_tokens) / ratio).sqrt();
        iw = ih * ratio;
    }
    let fits = |&(y, x): &(u32, u32)| y > 0 && x > 0 && y.saturating_mul(x) <= max_tokens;
    let error = |(y, x): (u32, u32)| (f64::from(y) / f64::from(x) - aspect).abs();
    let (y, x) = [ih.floor() as u32, ih.ceil() as u32]
        .into_iter()
        .flat_map(|y| [(y, iw.floor() as u32), (y, iw.ceil() as u32)])
        .filter(fits)
        .min_by(|&a, &b| error(a).total_cmp(&error(b)))
        .unwrap_or_else(|| (ih.round().max(1.) as u32, iw.round().max(1.) as u32));
    ensure!(
        fits(&(y, x)),
        "image aspect ratio exceeds the budget of {max_tokens} tokens"
    );
    Ok((y * side, x * side))
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        /// An image too narrow for the budget is refused.
        #[test]
        fn a_resized_image_fits_the_grid_and_the_budget(
            h in 1..100_000u32, w in 1..100_000u32, video in any::<bool>(),
        ) {
            let (media, side, budget) =
                if video { (Media::Video, 56, 256) } else { (Media::Image, 28, 4096) };
            match smart_resize(h, w, media) {
                Ok((y, x)) => {
                    prop_assert_eq!([y % side, x % side], [0, 0]);
                    let tokens = (y / side) * (x / side);
                    prop_assert!((1..=budget).contains(&tokens));
                }
                Err(_) => prop_assert!(h.max(w) / h.min(w) >= budget / 2),
            }
        }
    }

    /// Sizes from the reference, where the order of the divisions decides the first two.
    #[test]
    fn large_images_get_the_size_of_the_reference() {
        for (size, resized) in [
            ((3042, 4608), (1428, 2184)),
            ((4410, 1440), (3108, 1008)),
            ((1080, 1920), (1092, 1932)),
        ] {
            assert_eq!(smart_resize(size.0, size.1, Media::Image).unwrap(), resized);
        }
    }

    /// A table whose entries hold their row and column.
    fn table() -> Vec<f32> {
        (0..SIDE * SIDE)
            .flat_map(|i| [(i / SIDE) as f32, (i % SIDE) as f32])
            .collect()
    }

    #[test]
    #[ignore = "requires the checkpoint and exclusive GPU access"]
    fn the_largest_image_fits_and_encodes_the_same_with_layers_on_the_host() -> Result<()> {
        let gpu = Gpu::new()?;
        let side = 128 * 14;
        let image = RgbImage::from_fn(side, side, |x, y| {
            image::Rgb([x / 7, y / 7, x * y / 991].map(|v| v.to_le_bytes()[0]))
        });
        let patches = Patches::of([&image, &image]);
        assert_eq!(
            patches.rows * patches.columns,
            4 * Media::Image.max_tokens()
        );
        let encode = |vision: &mut Vision| {
            let mut pass = vision.start(&gpu, &patches, Media::Image)?;
            while vision.run_layer(&gpu, &mut pass)? {}
            vision.finish(&gpu, &pass)
        };
        let on_gpu = |vision: &Vision| {
            let layers = vision.layers.iter();
            layers.filter(|l| l.q.matrix.weight.is_on_gpu()).count()
        };
        let root = Path::new("models/Muse-Glimmer-1.5-30B-NVFP4");

        let full = Buffer::new(gpu.free_bytes()? - MEDIA_HEADROOM)?;
        let mut vision = Vision::load(root, &gpu)?;
        let streamed = encode(&mut vision)?;
        assert_eq!(on_gpu(&vision), 0);
        drop((full, vision));

        let mut vision = Vision::load(root, &gpu)?;
        let resident = encode(&mut vision)?;
        assert_eq!(on_gpu(&vision), vision.layers.len());
        assert!(streamed == resident, "the features differ");
        Ok(())
    }
    #[test]
    fn positions_follow_the_rows_and_columns_of_a_wide_image() {
        let (gh, gw) = (SIDE, 2 * SIDE);
        let resized = position_embeddings(&table(), gh, gw, 2);
        // Away from the edges, where the table fades to zero.
        for (y, x) in [(1, 2), (5, 40), (30, 61)] {
            let at = (y * gw + x) * 2;
            assert_eq!(resized[at..at + 2], [y as f32, (x as f32 - 0.5) / 2.]);
        }
    }

    #[test]
    fn video_patches_are_averaged_before_they_merge() {
        let patches: Vec<f32> = (0..4 * 8).map(|i| i as f32).collect();
        let mean = |y: usize, x: usize| (y * 8 + x) as f32 + 4.5;
        assert_eq!(
            merge(&patches, 4, 8, 1, 2),
            [
                (0, 0),
                (0, 2),
                (2, 0),
                (2, 2),
                (0, 4),
                (0, 6),
                (2, 4),
                (2, 6)
            ]
            .map(|(y, x)| mean(y, x))
        );
        assert_eq!(merge(&patches, 4, 8, 1, 1)[..4], [0., 1., 8., 9.]);
    }
}

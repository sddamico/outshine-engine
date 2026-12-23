use crate::sampling::{Candidate, VERIFY_TOP_K};
use anyhow::{Result, bail, ensure};
use std::{
    cell::{Cell, RefCell},
    collections::BTreeMap,
    ffi::{CStr, c_char, c_void},
    marker::PhantomData,
    ptr::NonNull,
    rc::Rc,
    time::Instant,
};

mod kv_cache;
use kv_cache::HistoryCodes;
pub use kv_cache::{Access, KvCache, PAGE_BYTES, PAGE_LAYERS, PAGE_TOKENS, PagePool, Pages};

#[repr(C)]
pub(crate) struct Projection {
    pub weight: *const c_void,
    pub scales: *const c_void,
    pub out: *mut c_void,
    pub global: f32,
}
#[repr(C)]
struct PackedMlp {
    weight: *const c_void,
    packed_scales: *const c_void,
    scale_bases: *const c_void,
    swizzled_scales: *const c_void,
    out: *mut c_void,
    alpha: f32,
}
unsafe extern "C" {
    fn gl_project_attention(x: *const c_void, p: *const Projection) -> i32;
    fn gl_pack_scales5(
        src: *const c_void,
        packed: *mut c_void,
        bases: *mut c_void,
        rows: i32,
        k: i32,
    ) -> i32;
    fn gl_matmul4_packed(
        p: *const PackedMlp,
        x: *const c_void,
        xs: *const c_void,
        m: i32,
        k: i32,
    ) -> i32;
    fn gl_mlp_down_rows(
        w: *const c_void,
        ws: *const c_void,
        packed: *const c_void,
        bases: *const c_void,
        x: *const c_void,
        xs: *const c_void,
        out: *mut c_void,
        n: i32,
        alpha: f32,
    ) -> i32;
    fn gl_mlp_gate_up_packed(
        p: *const PackedMlp,
        x: *const c_void,
        xs: *const c_void,
        m: i32,
        n: i32,
        k: i32,
    ) -> i32;
    fn gl_matmul16_bias(
        ctx: *mut c_void,
        w: *const c_void,
        x: *const c_void,
        bias: *const c_void,
        out: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
    ) -> i32;
    fn gl_vision_rope(
        x: *mut c_void,
        tokens: i32,
        heads: i32,
        dim: i32,
        grid_w: i32,
        theta: f32,
    ) -> i32;
    fn gl_vision_attention(
        ctx: *mut c_void,
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out: *mut c_void,
        scores: *mut c_void,
        prob: *mut c_void,
        rows: i32,
        tokens: i32,
        heads: i32,
        dim: i32,
        grid_w: i32,
        window: i32,
    ) -> i32;
    fn gl_error() -> *const c_char;
    fn gl_init(ctx: *mut *mut c_void) -> i32;
    fn gl_destroy(ctx: *mut c_void);
    fn gl_alloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
    fn gl_free(ptr: *mut c_void);
    fn gl_alloc_mapped(ptr: *mut *mut c_void, bytes: usize) -> i32;
    fn gl_free_mapped(ptr: *mut c_void);
    fn gl_alloc_pinned(ptr: *mut *mut c_void, bytes: usize) -> i32;
    fn gl_free_pinned(ptr: *mut c_void);
    fn gl_upload(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    fn gl_download(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    fn gl_sync() -> i32;
    fn gl_swizzle(src: *const c_void, dst: *mut c_void, rows: i32, blocks: i32) -> i32;
    fn gl_embed(
        w: *const c_void,
        scales: *const c_void,
        global: f32,
        out: *mut c_void,
        token: i32,
        width: i32,
    ) -> i32;
    fn gl_decode_output(
        x: *const c_void,
        projection: *const Projection,
        up: *const c_void,
        gate: *const c_void,
    ) -> i32;
    fn gl_gemv4(
        w: *const c_void,
        scales: *const c_void,
        global: f32,
        x: *const c_void,
        out: *mut c_void,
        rows: i32,
        width: i32,
    ) -> i32;
    fn gl_quant4_tiled(
        x: *const c_void,
        up: *const c_void,
        packed: *mut c_void,
        scales: *mut c_void,
        rows: i32,
        width: i32,
        global: f32,
    ) -> i32;
    fn gl_quant4_terms(
        x: *const c_void,
        packed: *mut c_void,
        scales: *mut c_void,
        inverse: *mut c_void,
        rows: i32,
        width: i32,
    ) -> i32;
    fn gl_multiply_terms(
        ctx: *mut c_void,
        w: *const *const c_void,
        ws: *const *const c_void,
        alpha: *const f32,
        rows: *const i32,
        out: *const *mut c_void,
        parts: i32,
        x: *const c_void,
        xs: *const c_void,
        inverse: *const c_void,
        n: i32,
        k: i32,
    ) -> i32;
    fn gl_quant4(
        x: *const c_void,
        packed: *mut c_void,
        scales: *mut c_void,
        rows: i32,
        width: i32,
        global: f32,
        up: *const c_void,
        tiled_down: *const c_void,
    ) -> i32;
    fn gl_matmul4(
        ctx: *mut c_void,
        w: *const c_void,
        ws: *const c_void,
        x: *const c_void,
        xs: *const c_void,
        out: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
    ) -> i32;
    fn gl_residual_norm(
        x: *const c_void,
        w: *const c_void,
        residual: *mut c_void,
        rows: i32,
        eps: f32,
        next_w: *const c_void,
        next: *mut c_void,
        next_eps: f32,
        up: *const c_void,
        before_attention: bool,
    ) -> i32;
    fn gl_post_norm(
        x: *const c_void,
        w: *const c_void,
        residual: *mut c_void,
        rows: i32,
        eps: f32,
    ) -> i32;
    fn gl_norm(
        x: *const c_void,
        w: *const c_void,
        bias: *const c_void,
        out: *mut c_void,
        rows: i32,
        width: i32,
        eps: f32,
        mode: i32,
    ) -> i32;
    fn gl_element(
        a: *const c_void,
        b: *const c_void,
        out: *mut c_void,
        count: i32,
        mode: i32,
        scale: f32,
    ) -> i32;
    fn gl_prepare_tree_qk(
        q: *mut c_void,
        k: *mut c_void,
        v: *const c_void,
        kc: *mut c_void,
        vc: *mut c_void,
        rows: i32,
        qh: i32,
        kvh: i32,
        pos: i32,
        capacity: i32,
        eps: f32,
        theta: f32,
        multiplier: f32,
        tree: *const TreeRows,
    ) -> i32;
    fn gl_attention_workspace(qheads: i32) -> usize;
    fn gl_decode_attention(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        kc: *mut c_void,
        vc: *mut c_void,
        out: *mut c_void,
        workspace: *mut c_void,
        gate: *const c_void,
        pos: i32,
        capacity: i32,
        window: i32,
        qheads: i32,
        kvheads: i32,
        dim: i32,
        eps: f32,
        theta: f32,
        multiplier: f32,
    ) -> i32;
    fn gl_dequant(
        w: *const c_void,
        scales: *const c_void,
        out: *mut c_void,
        count: usize,
        width: i32,
        mode: i32,
        global: f32,
    ) -> i32;
    fn gl_copy(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    fn gl_open_aside() -> i32;
    fn gl_copy_aside(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    fn gl_wait_aside() -> i32;
    fn gl_embed_rows(
        w: *const c_void,
        scales: *const c_void,
        global: f32,
        out: *mut c_void,
        tokens: *const c_void,
        rows: i32,
        width: i32,
    ) -> i32;
    fn gl_rope_rows(
        x: *mut c_void,
        rows: i32,
        heads: i32,
        dim: i32,
        pos: i32,
        theta: f32,
        multiplier: f32,
    ) -> i32;
    fn gl_cache_rows(
        k: *const c_void,
        v: *const c_void,
        kc: *mut c_void,
        vc: *mut c_void,
        pos: i32,
        rows: i32,
        capacity: i32,
        width: i32,
    ) -> i32;
    fn gl_tree_attention(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        kc: *const c_void,
        vc: *const c_void,
        out: *mut c_void,
        pos: i32,
        rows: i32,
        capacity: i32,
        window: i32,
        qheads: i32,
        kvheads: i32,
        dim: i32,
        ctx: *mut c_void,
        gate: *const c_void,
        tree: *const TreeRows,
        codes: *mut HistoryCodes,
    ) -> i32;
    fn gl_lane_attention(
        ctx: *mut c_void,
        q: *mut c_void,
        k: *mut c_void,
        v: *const c_void,
        gate: *const c_void,
        out: *mut c_void,
        lanes: *const RawLane,
        count: i32,
        eps: f32,
        theta: f32,
        multiplier: f32,
    ) -> i32;
    fn gl_history_codes(codes: *mut HistoryCodes, positions: i32) -> usize;
    fn gl_keep_rows(
        buffers: *const *mut c_void,
        slots: *const i32,
        count: i32,
        pos: i32,
        width: i32,
        kept: *const u8,
        rows: i32,
    ) -> i32;
    fn gl_argmax(
        ctx: *mut c_void,
        logits: *const std::ffi::c_void,
        id: *mut std::ffi::c_void,
        width: i32,
        slot: i32,
    ) -> i32;
    fn gl_wait_argmax(ctx: *mut c_void, slot: i32, id: *mut u32) -> i32;
    fn gl_top64(
        ctx: *mut c_void,
        logits: *const c_void,
        vocab: i32,
        rows: i32,
        host: *mut Candidate,
    ) -> i32;
    fn gl_head_rows(
        w: *const c_void,
        scales: *const c_void,
        global: f32,
        x: *const c_void,
        logits: *mut c_void,
        rows: i32,
        width: i32,
        n: i32,
    ) -> i32;
    fn gl_copy_strided(
        dst: *mut c_void,
        dst_pitch: usize,
        src: *const c_void,
        src_pitch: usize,
        bytes: usize,
        rows: usize,
    ) -> i32;
    fn gl_matmul16(
        ctx: *mut c_void,
        w: *const c_void,
        x: *const c_void,
        out: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
    ) -> i32;
    fn gl_project_attention_rows(x: *const c_void, p: *const Projection, n: i32) -> i32;
    fn gl_gemm4_rows(p: *const Projection, x: *const c_void, m: i32, n: i32, k: i32) -> i32;
}
/// Second terms start at a multiple of 128 rows, where a block of scales does.
fn fits_terms(packed: &Buffer, scales: &Buffer, n: usize, k: usize) -> Result<()> {
    let second = n.next_multiple_of(128);
    ensure!(
        packed.bytes >= (second + n) * k / 2 && scales.bytes >= 2 * second * k / 16,
        "activation term buffers too small"
    );
    Ok(())
}
pub fn check(code: i32) -> Result<()> {
    if code != 0 {
        bail!(
            "{}",
            unsafe { CStr::from_ptr(gl_error()) }.to_string_lossy()
        );
    }
    Ok(())
}
pub fn bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    ((bits.wrapping_add(0x7fff + ((bits >> 16) & 1))) >> 16) as u16
}
pub fn f32_bf16(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Storage {
    Device,
    /// Host memory that kernels read.
    Mapped,
    /// Host memory that only copies touch. It takes less time to allocate.
    Pinned,
}

pub struct Buffer {
    storage: Storage,
    ptr: NonNull<c_void>,
    bytes: usize,
    _thread: PhantomData<Rc<()>>,
}
impl Buffer {
    pub fn new(bytes: usize) -> Result<Self> {
        Self::allocate(bytes, Storage::Device)
    }
    pub(crate) fn allocate(bytes: usize, storage: Storage) -> Result<Self> {
        ensure!(bytes > 0, "empty GPU allocation");
        let mut p = std::ptr::null_mut();
        check(unsafe {
            match storage {
                Storage::Device => gl_alloc(&mut p, bytes),
                Storage::Mapped => gl_alloc_mapped(&mut p, bytes),
                Storage::Pinned => gl_alloc_pinned(&mut p, bytes),
            }
        })?;
        Ok(Self {
            storage,
            ptr: NonNull::new(p).unwrap(),
            bytes,
            _thread: PhantomData,
        })
    }
    pub fn zeros(elements: usize) -> Result<Self> {
        Self::new(elements * 2)
    }
    pub fn upload(data: &[u8]) -> Result<Self> {
        Self::upload_in(data, Storage::Device)
    }
    pub fn upload_in(data: &[u8], storage: Storage) -> Result<Self> {
        let out = Self::allocate(data.len(), storage)?;
        out.write(data)?;
        Ok(out)
    }
    pub fn floats(data: &[f32]) -> Result<Self> {
        Self::upload(
            &data
                .iter()
                .flat_map(|x| bf16(*x).to_le_bytes())
                .collect::<Vec<_>>(),
        )
    }
    pub fn write(&self, data: &[u8]) -> Result<()> {
        self.write_at(0, data)
    }
    pub fn write_at(&self, offset: usize, data: &[u8]) -> Result<()> {
        ensure!(
            offset + data.len() <= self.bytes,
            "GPU upload exceeds buffer"
        );
        check(unsafe { gl_upload(self.p().byte_add(offset), data.as_ptr().cast(), data.len()) })
    }
    pub fn read(&self, bytes: usize) -> Result<Vec<u8>> {
        ensure!(bytes <= self.bytes, "GPU read exceeds buffer");
        let mut data = vec![0; bytes];
        check(unsafe { gl_download(data.as_mut_ptr().cast(), self.p(), bytes) })?;
        Ok(data)
    }
    pub fn to_floats(&self, n: usize) -> Result<Vec<f32>> {
        Ok(self
            .read(n * 2)?
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f32_bf16(u16::from_le_bytes([c[0], c[1]])))
            .collect())
    }
    pub(crate) fn byte_len(&self) -> usize {
        self.bytes
    }
    /// Pinned memory. No copy may still be running.
    pub(crate) fn host(&self) -> &[u8] {
        assert!(matches!(self.storage, Storage::Pinned));
        unsafe { std::slice::from_raw_parts(self.p().cast(), self.bytes) }
    }
    pub(crate) fn host_mut(&mut self) -> &mut [u8] {
        assert!(matches!(self.storage, Storage::Pinned));
        unsafe { std::slice::from_raw_parts_mut(self.p().cast(), self.bytes) }
    }
    pub(crate) fn p(&self) -> *mut c_void {
        self.ptr.as_ptr()
    }
    fn fits(&self, n: usize) -> Result<()> {
        ensure!(n * 2 <= self.bytes, "GPU operation exceeds buffer");
        Ok(())
    }
}
impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe {
            match self.storage {
                Storage::Device => gl_free(self.p()),
                Storage::Mapped => gl_free_mapped(self.p()),
                Storage::Pinned => gl_free_pinned(self.p()),
            }
        }
    }
}
fn ptr(x: Option<&Buffer>) -> *const c_void {
    x.map_or(std::ptr::null(), |b| b.p())
}

unsafe extern "C" {
    fn gl_free_bytes(available: *mut usize) -> i32;
    fn gl_tiled_down(
        p: *const PackedMlp,
        x: *const c_void,
        xs: *const c_void,
        next_q: *const c_void,
    ) -> i32;
    fn gl_tile_down(w: *const c_void, out: *mut c_void) -> i32;
    fn gl_pack_down_radix15(w: *const c_void, out: *mut c_void, invalid: *mut c_void) -> i32;
    fn gl_swiglu_radix15(
        gate: *const c_void,
        up: *const c_void,
        packed: *mut c_void,
        scales: *mut c_void,
        global: f32,
        down: *const c_void,
    ) -> i32;
    fn gl_down_radix15(
        p: *const PackedMlp,
        x: *const c_void,
        xs: *const c_void,
        next_q: *const c_void,
    ) -> i32;
}

pub enum UpPrefetch<'a> {
    BeforeAttention(&'a Buffer),
    BeforeMlp(&'a Buffer),
}

pub enum TiledDown {
    Plain(Buffer),
    Radix15(Buffer),
}
impl TiledDown {
    pub fn weights(&self) -> &Buffer {
        match self {
            Self::Plain(w) | Self::Radix15(w) => w,
        }
    }
    fn validate(&self) -> Result<()> {
        let bytes = match self {
            Self::Plain(_) => RadixWeights::RAW,
            Self::Radix15(_) => RadixWeights::PACKED,
        };
        ensure!(
            self.weights().bytes == bytes,
            "invalid down projection layout"
        );
        Ok(())
    }
}

/// Whether the MLP kernels that read tiles of 16 activation rows take `n` rows.
pub fn is_tiled(n: usize) -> bool {
    matches!(n, 16 | 32 | 48)
}

impl Gpu {
    pub fn free_bytes(&self) -> Result<usize> {
        let mut bytes = 0;
        check(unsafe { gl_free_bytes(&mut bytes) })?;
        Ok(bytes)
    }

    pub fn pack_down_radix15(&self, w: &Buffer, invalid: &Buffer) -> Result<TiledDown> {
        ensure!(
            w.bytes == RadixWeights::RAW && invalid.bytes == 4,
            "invalid down pack buffers"
        );
        let out = Buffer::new(RadixWeights::PACKED)?;
        check(unsafe { gl_pack_down_radix15(w.p(), out.p(), invalid.p()) })?;
        Ok(TiledDown::Radix15(out))
    }

    pub fn tile_down(&self, w: &Buffer) -> Result<TiledDown> {
        ensure!(w.bytes == RadixWeights::RAW, "invalid down projection size");
        let out = Buffer::new(w.bytes)?;
        check(unsafe { gl_tile_down(w.p(), out.p()) })?;
        Ok(TiledDown::Plain(out))
    }
}
pub struct PackedScales {
    pub data: Buffer,
    pub bases: Buffer,
}

#[repr(C)]
struct NibbleMlp {
    weight: *const c_void,
    body: *const c_void,
    side: *const c_void,
    swizzled_scales: *const c_void,
    out: *mut c_void,
    alpha: f32,
}
unsafe extern "C" {
    fn gl_pack_radix15(w: *const c_void, out: *mut c_void, invalid: *mut c_void) -> i32;
    fn gl_mlp_gate_up_radix15(p: *const NibbleMlp, x: *const c_void, xs: *const c_void) -> i32;
    fn gl_pack_nibble_scales(
        swizzled: *const c_void,
        body: *mut c_void,
        side: *mut c_void,
        rows: i32,
    ) -> i32;
    fn gl_mlp_gate_up_nibble(
        p: *const NibbleMlp,
        x: *const c_void,
        xs: *const c_void,
        rows: i32,
    ) -> i32;
}
/// Second layout of a gate or up matrix's NVFP4 scales for `n=1` decode,
/// described in `kernels/mlp_nibble.cuh`. The swizzled scales stay the
/// authority for outliers.
pub struct NibbleScales {
    rows: usize,
    body: Buffer,
    side: Buffer,
}
impl NibbleScales {
    pub const K: usize = 6656;
    const SIDE_BYTES: usize = 64;

    fn body_bytes(rows: usize) -> usize {
        rows * (Self::K / 64) * 2
    }
    fn side_bytes(rows: usize) -> usize {
        rows / 8 * Self::SIDE_BYTES
    }
    pub fn bytes(rows: usize) -> usize {
        Self::body_bytes(rows) + Self::side_bytes(rows)
    }
}
/// The two single-token MLP weight streams in up, gate order. An encoded
/// pair always has the fixed shape consumed by the radix-15 kernel.
pub struct RadixWeights([Buffer; 2]);

impl RadixWeights {
    const ROWS: usize = 19968;
    const RAW: usize = Self::ROWS * NibbleScales::K / 2;
    const PACKED: usize = Self::RAW / 64 * 63;
    pub const BYTES: usize = 2 * Self::PACKED;

    pub fn buffers(&self) -> [&Buffer; 2] {
        [&self.0[0], &self.0[1]]
    }

    fn valid_prefetch(bytes: usize) -> bool {
        matches!(bytes, Self::RAW | Self::PACKED)
    }
}

impl Gpu {
    pub fn pack_radix15(&self, weights: [&Buffer; 2], invalid: &Buffer) -> Result<RadixWeights> {
        ensure!(invalid.bytes == 4, "invalid radix-15 flag");
        let [up, gate] = weights.map(|w| -> Result<Buffer> {
            ensure!(
                w.bytes == RadixWeights::RAW,
                "invalid gate/up projection size"
            );
            let packed = Buffer::new(RadixWeights::PACKED)?;
            check(unsafe { gl_pack_radix15(w.p(), packed.p(), invalid.p()) })?;
            Ok(packed)
        });
        Ok(RadixWeights([up?, gate?]))
    }

    pub fn pack_nibble_scales(&self, swizzled: &Buffer, rows: usize) -> Result<NibbleScales> {
        ensure!(
            rows > 0 && rows.is_multiple_of(8),
            "invalid nibble scale rows {rows}"
        );
        ensure!(
            swizzled.bytes >= rows.div_ceil(128) * 128 * (NibbleScales::K / 16),
            "NVFP4 scales exceed buffer"
        );
        let body = Buffer::new(NibbleScales::body_bytes(rows))?;
        let side = Buffer::new(NibbleScales::side_bytes(rows))?;
        check(unsafe { gl_pack_nibble_scales(swizzled.p(), body.p(), side.p(), rows as _) })?;
        Ok(NibbleScales { rows, body, side })
    }
    /// Single-token gate and up products. Bit-identical to
    /// `mlp_gate_up_packed` with `n=1`.
    pub fn mlp_gate_up_nibble(
        &self,
        matrices: [(&Buffer, &NibbleScales, &Buffer, &Buffer, f32); 2],
        radix: Option<&RadixWeights>,
        x: &Buffer,
        xs: &Buffer,
    ) -> Result<()> {
        let k = NibbleScales::K;
        let rows = matrices[0].1.rows;
        ensure!(
            x.bytes >= k / 2 && xs.bytes >= 128 * (k / 16),
            "invalid FP4 activation buffers"
        );
        for (w, scales, swizzled, out, _) in &matrices {
            out.fits(rows)?;
            ensure!(
                scales.rows == rows
                    && w.bytes >= rows * k / 2
                    && swizzled.bytes >= rows.div_ceil(128) * 128 * (k / 16),
                "invalid nibble gate/up buffers"
            );
        }
        let mut projs = matrices.map(|(w, scales, swizzled, out, alpha)| NibbleMlp {
            weight: w.p(),
            body: scales.body.p(),
            side: scales.side.p(),
            swizzled_scales: swizzled.p(),
            out: out.p(),
            alpha,
        });
        if let Some(pair) = radix {
            ensure!(rows == RadixWeights::ROWS, "invalid radix-15 row count");
            for (proj, weight) in projs.iter_mut().zip(pair.buffers()) {
                proj.weight = weight.p();
            }
            return check(unsafe { gl_mlp_gate_up_radix15(projs.as_ptr(), x.p(), xs.p()) });
        }
        check(unsafe { gl_mlp_gate_up_nibble(projs.as_ptr(), x.p(), xs.p(), rows as _) })
    }
}

unsafe extern "C" {
    fn gl_pack_head_scales(
        raw: *const c_void,
        words: *mut c_void,
        counts: *mut c_void,
        rows: i32,
        exceptions: *mut u32,
    ) -> i32;
    fn gl_fill_head_exceptions(
        raw: *const c_void,
        words: *mut c_void,
        offsets: *const c_void,
        table: *mut c_void,
        rows: i32,
    ) -> i32;
    fn gl_head_f4e(
        w: *const c_void,
        words: *const c_void,
        table: *const c_void,
        global: f32,
        x: *const c_void,
        out: *mut c_void,
        rows: i32,
    ) -> i32;
}
/// F4E layout of the vocabulary head's E4M3 scales for `n=1` decode,
/// described in `kernels/head_f4e.cuh`.
pub struct CompressedHeadScales {
    rows: usize,
    words: Buffer,
    table: Buffer,
    pub exception_lanes: usize,
}
impl CompressedHeadScales {
    pub const K: usize = 6656;
    /// `gl_gemv4` takes the two-row warp kernel this layout reproduces from
    /// here up.
    pub const MIN_ROWS: usize = 32768;
    const EXCEPTION_BYTES: usize = 16;

    fn word_bytes(rows: usize) -> usize {
        rows * 32 * 8
    }
    /// Peak bytes while packing, before the exception table.
    pub fn packing_bytes(rows: usize) -> usize {
        Self::word_bytes(rows) + (rows + 1) * 4
    }
    pub fn bytes(&self) -> usize {
        self.words.bytes + self.table.bytes
    }
}
impl Gpu {
    pub fn pack_head_scales(&self, raw: &Buffer, rows: usize) -> Result<CompressedHeadScales> {
        let k = CompressedHeadScales::K;
        ensure!(
            rows >= CompressedHeadScales::MIN_ROWS && raw.bytes >= rows * (k / 16),
            "invalid head scales for {rows} rows"
        );
        let words = Buffer::new(CompressedHeadScales::word_bytes(rows))?;
        let offsets = Buffer::new((rows + 1) * 4)?;
        let mut exceptions = 0u32;
        check(unsafe {
            gl_pack_head_scales(raw.p(), words.p(), offsets.p(), rows as _, &mut exceptions)
        })?;
        let exception_lanes = exceptions as usize;
        let table = Buffer::new(exception_lanes.max(1) * CompressedHeadScales::EXCEPTION_BYTES)?;
        check(unsafe {
            gl_fill_head_exceptions(raw.p(), words.p(), offsets.p(), table.p(), rows as _)
        })?;
        Ok(CompressedHeadScales {
            rows,
            words,
            table,
            exception_lanes,
        })
    }
    /// Single-token vocabulary head. Bit-identical to `gemv4` on the raw
    /// scales.
    pub fn head_f4e(
        &self,
        w: &Buffer,
        scales: &CompressedHeadScales,
        global: f32,
        x: &Buffer,
        out: &Buffer,
    ) -> Result<()> {
        let (rows, k) = (scales.rows, CompressedHeadScales::K);
        x.fits(k)?;
        out.fits(rows)?;
        ensure!(w.bytes >= rows * k / 2, "invalid NVFP4 head");
        check(unsafe {
            gl_head_f4e(
                w.p(),
                scales.words.p(),
                scales.table.p(),
                global,
                x.p(),
                out.p(),
                rows as _,
            )
        })
    }
}

/// The rows of a conversation in a pass that several share.
pub struct AttentionLane<'a> {
    pub cache: &'a KvCache,
    pub pos: usize,
    pub rows: usize,
    pub tree: Option<&'a TreeRows>,
}
/// As the kernels declare it.
#[repr(C)]
struct RawLane {
    kc: *mut c_void,
    vc: *mut c_void,
    codes: *mut HistoryCodes,
    tree: *const TreeRows,
    pos: i32,
    rows: i32,
    capacity: i32,
    window: i32,
}

/// The rows of a verify pass that form a draft tree: the chunk rows each row
/// reads (its ancestors and itself, as bits) and how many positions it sits
/// after the first.
#[repr(C)]
pub struct TreeRows {
    reads: [u32; Self::ROWS],
    depth: [u8; Self::ROWS],
}
impl TreeRows {
    pub const ROWS: usize = 32;
    /// `parents[row]` precedes `row`; row 0 is the root.
    pub fn new(parents: &[usize]) -> Result<Self> {
        ensure!(
            (1..=Self::ROWS).contains(&parents.len())
                && parents.iter().zip(0..).skip(1).all(|(&p, row)| p < row),
            "invalid draft tree"
        );
        let mut tree = Self {
            reads: [1; Self::ROWS],
            depth: [0; Self::ROWS],
        };
        for (row, &parent) in parents.iter().enumerate().skip(1) {
            tree.reads[row] = tree.reads[parent] | 1 << row;
            tree.depth[row] = tree.depth[parent] + 1;
        }
        Ok(tree)
    }
}

/// Slots of a layer's KV cache, reused in turn, and the newest keys a query
/// reads from it, itself included. The slots beyond the window keep recent
/// history, so a sequence can step back without recomputing it. A global layer
/// reads codes in pages for what its ring no longer holds.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Ring {
    pub slots: usize,
    pub window: usize,
}
impl Ring {
    fn valid(self) -> bool {
        self.window > 0 && self.window <= self.slots
    }
}

/// Copies on the second stream.
#[derive(Clone, Copy, PartialEq)]
enum Aside {
    Done,
    /// They may run next to one pass.
    Queued,
    /// That pass is queued as well.
    BesidePass,
}

struct Profile {
    last: Instant,
    milliseconds: BTreeMap<&'static str, f64>,
}

pub struct Gpu {
    pub lookup_storage: Storage,
    ctx: NonNull<c_void>,
    aside: Cell<Aside>,
    profile: RefCell<Option<Profile>>,
    _thread: PhantomData<Rc<()>>,
}
#[allow(clippy::too_many_arguments)]
impl Gpu {
    pub fn matmul16_bias(
        &self,
        w: &Buffer,
        x: &Buffer,
        b: &Buffer,
        out: &Buffer,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        w.fits(m * k)?;
        x.fits(n * k)?;
        b.fits(m)?;
        out.fits(m * n)?;
        check(unsafe {
            gl_matmul16_bias(
                self.ctx.as_ptr(),
                w.p(),
                x.p(),
                b.p(),
                out.p(),
                m as _,
                n as _,
                k as _,
            )
        })
    }
    pub fn vision_rope(
        &self,
        x: &Buffer,
        tokens: usize,
        heads: usize,
        dim: usize,
        grid_w: usize,
    ) -> Result<()> {
        x.fits(tokens * heads * dim)?;
        check(unsafe {
            gl_vision_rope(
                x.p(),
                tokens as _,
                heads as _,
                dim as _,
                grid_w as _,
                10000.,
            )
        })
    }
    /// `scores` and `prob` hold the scores of `rows` queries, as many as one step takes.
    pub fn vision_attention(
        &self,
        q: &Buffer,
        k: &Buffer,
        v: &Buffer,
        out: &Buffer,
        scores: &Buffer,
        prob: &Buffer,
        rows: usize,
        tokens: usize,
        heads: usize,
        dim: usize,
        grid_w: usize,
        window: bool,
    ) -> Result<()> {
        for b in [q, k, v, out] {
            b.fits(tokens * heads * dim)?;
        }
        ensure!(scores.bytes >= rows * tokens * 4, "score buffer too small");
        prob.fits(rows * tokens)?;
        check(unsafe {
            gl_vision_attention(
                self.ctx.as_ptr(),
                q.p(),
                k.p(),
                v.p(),
                out.p(),
                scores.p(),
                prob.p(),
                rows as _,
                tokens as _,
                heads as _,
                dim as _,
                grid_w as _,
                window as _,
            )
        })
    }
    pub fn new() -> Result<Self> {
        let mut p = std::ptr::null_mut();
        check(unsafe { gl_init(&mut p) })?;
        Ok(Self {
            lookup_storage: Storage::Device,
            ctx: NonNull::new(p).unwrap(),
            aside: Cell::new(Aside::Done),
            profile: RefCell::new(None),
            _thread: PhantomData,
        })
    }
    /// Attributes GPU time to the operations named by `mark`, waiting for the
    /// device at each one. The total is therefore longer than a normal run.
    pub fn start_profile(&self) -> Result<()> {
        self.sync()?;
        *self.profile.borrow_mut() = Some(Profile {
            last: Instant::now(),
            milliseconds: BTreeMap::new(),
        });
        Ok(())
    }
    pub fn finish_profile(&self) -> BTreeMap<&'static str, f64> {
        self.profile
            .borrow_mut()
            .take()
            .map_or_else(BTreeMap::new, |p| p.milliseconds)
    }
    pub fn mark(&self, name: &'static str) -> Result<()> {
        if let Some(profile) = self.profile.borrow_mut().as_mut() {
            self.sync()?;
            *profile.milliseconds.entry(name).or_default() +=
                profile.last.elapsed().as_secs_f64() * 1e3;
            profile.last = Instant::now();
        }
        Ok(())
    }
    pub fn sync(&self) -> Result<()> {
        check(unsafe { gl_sync() })
    }
    pub fn swizzle(&self, src: &Buffer, rows: usize, k: usize) -> Result<Buffer> {
        ensure!(k.is_multiple_of(64), "NVFP4 K must be multiple of 64");
        ensure!(src.bytes >= rows * k / 16, "NVFP4 scales exceed buffer");
        let dst = Buffer::new(rows.div_ceil(128) * 128 * (k / 16))?;
        check(unsafe { gl_swizzle(src.p(), dst.p(), rows as _, (k / 16) as _) })?;
        Ok(dst)
    }
    pub fn pack_scales5(&self, src: &Buffer, rows: usize, k: usize) -> Result<PackedScales> {
        ensure!(
            rows > 0 && rows.is_multiple_of(8) && k > 0 && k.is_multiple_of(64),
            "invalid packed NVFP4 scale shape {rows}x{k}"
        );
        ensure!(src.bytes >= rows * (k / 16), "NVFP4 scales exceed buffer");
        let data = Buffer::new((rows / 8) * (k / 64) * 20)?;
        let bases = Buffer::new(rows)?;
        check(unsafe { gl_pack_scales5(src.p(), data.p(), bases.p(), rows as _, k as _) })?;
        Ok(PackedScales { data, bases })
    }
    pub fn embed(
        &self,
        w: &Buffer,
        s: &Buffer,
        g: f32,
        out: &Buffer,
        token: usize,
        k: usize,
    ) -> Result<()> {
        ensure!(
            (token + 1) * k / 2 <= w.bytes && (token + 1) * k / 16 <= s.bytes,
            "embedding token out of bounds"
        );
        out.fits(k)?;
        check(unsafe { gl_embed(w.p(), s.p(), g, out.p(), token as _, k as _) })
    }
    pub fn project_attention(
        &self,
        x: &Buffer,
        matrices: [(&Buffer, &Buffer, &Buffer, f32); 4],
    ) -> Result<()> {
        let p = attention_projections(x, matrices, 1)?;
        check(unsafe { gl_project_attention(x.p(), p.as_ptr()) })
    }
    /// `project_attention` for up to 16 rows.
    pub fn project_attention_rows(
        &self,
        x: &Buffer,
        matrices: [(&Buffer, &Buffer, &Buffer, f32); 4],
        n: usize,
    ) -> Result<()> {
        let p = attention_projections(x, matrices, n)?;
        check(unsafe { gl_project_attention_rows(x.p(), p.as_ptr(), n as _) })
    }
    /// Multiplies up to 16 rows by a packed W4A16 matrix.
    pub fn gemm4_rows(
        &self,
        x: &Buffer,
        w: &Buffer,
        scales: &Buffer,
        global: f32,
        out: &Buffer,
        [m, n, k]: [usize; 3],
    ) -> Result<()> {
        x.fits(n * k)?;
        out.fits(n * m)?;
        ensure!(
            w.bytes >= m * k / 2 && scales.bytes >= m * k / 16,
            "invalid NVFP4 matrix"
        );
        let projection = Projection {
            weight: w.p(),
            scales: scales.p(),
            out: out.p(),
            global,
        };
        check(unsafe { gl_gemm4_rows(&projection, x.p(), m as _, n as _, k as _) })
    }
    pub fn decode_output(
        &self,
        x: &Buffer,
        w: &Buffer,
        scales: &Buffer,
        global: f32,
        out: &Buffer,
        [up, gate]: [&Buffer; 2],
    ) -> Result<()> {
        x.fits(4096)?;
        out.fits(6656)?;
        ensure!(
            w.bytes == 6656 * 4096 / 2 && scales.bytes == 6656 * 4096 / 16,
            "invalid attention output weights"
        );
        ensure!(
            RadixWeights::valid_prefetch(up.bytes) && gate.bytes == up.bytes,
            "invalid MLP prefetch size"
        );
        let projection = Projection {
            weight: w.p(),
            scales: scales.p(),
            out: out.p(),
            global,
        };
        check(unsafe { gl_decode_output(x.p(), &projection, up.p(), gate.p()) })
    }
    pub fn gemv4(
        &self,
        w: &Buffer,
        s: &Buffer,
        g: f32,
        x: &Buffer,
        out: &Buffer,
        m: usize,
        k: usize,
    ) -> Result<()> {
        x.fits(k)?;
        out.fits(m)?;
        ensure!(
            w.bytes >= m * k / 2 && s.bytes >= m * k / 16,
            "invalid NVFP4 matrix"
        );
        check(unsafe { gl_gemv4(w.p(), s.p(), g, x.p(), out.p(), m as _, k as _) })
    }
    pub fn quant4(
        &self,
        x: &Buffer,
        swiglu: Option<(&Buffer, Option<&TiledDown>)>,
        packed: &Buffer,
        s: &Buffer,
        n: usize,
        k: usize,
        g: f32,
    ) -> Result<()> {
        x.fits(n * k)?;
        ensure!(
            g > 0.0 && g.is_finite() && k.is_multiple_of(16),
            "invalid activation quantization"
        );
        ensure!(
            packed.bytes >= n * k / 2
                && s.bytes >= n.div_ceil(128) * 128 * (k / 16).div_ceil(4) * 4,
            "activation buffers too small"
        );
        let (up, tiled_down) = if let Some((up, down)) = swiglu {
            up.fits(n * k)?;
            if let Some(tile) = down {
                ensure!(n == 1 && k == 19968, "invalid tiled SwiGLU prefetch");
                tile.validate()?;
                if let TiledDown::Radix15(w) = tile {
                    return check(unsafe {
                        gl_swiglu_radix15(x.p(), up.p(), packed.p(), s.p(), g, w.p())
                    });
                }
            }
            (Some(up), down.map(TiledDown::weights))
        } else {
            (None, None)
        };
        check(unsafe {
            gl_quant4(
                x.p(),
                packed.p(),
                s.p(),
                n as _,
                k as _,
                g,
                ptr(up),
                ptr(tiled_down),
            )
        })
    }
    /// Encodes rows, or their SwiGLU products with `up`, in the order in which
    /// `mlp_gate_up_packed` and `mlp_down_rows` read several.
    pub fn quant4_tiled(
        &self,
        x: &Buffer,
        up: Option<&Buffer>,
        packed: &Buffer,
        s: &Buffer,
        n: usize,
        k: usize,
        g: f32,
    ) -> Result<()> {
        x.fits(n * k)?;
        if let Some(up) = up {
            up.fits(n * k)?;
        }
        ensure!(
            is_tiled(n) && g > 0.0 && g.is_finite() && k.is_multiple_of(64),
            "invalid activation quantization"
        );
        ensure!(
            packed.bytes >= n * k / 2 && s.bytes >= 128 * (k / 16).div_ceil(4) * 4,
            "activation buffers too small"
        );
        check(unsafe { gl_quant4_tiled(x.p(), ptr(up), packed.p(), s.p(), n as _, k as _, g) })
    }
    /// Encodes each of `n` rows from row `first` on as two NVFP4 rows that add up to
    /// it, times a power of two whose inverse goes to `inverse`.
    pub fn quant4_terms(
        &self,
        x: &Buffer,
        first: usize,
        packed: &Buffer,
        scales: &Buffer,
        inverse: &Buffer,
        n: usize,
        k: usize,
    ) -> Result<()> {
        x.fits((first + n) * k)?;
        ensure!(inverse.bytes >= n * 4, "missing term scales");
        fits_terms(packed, scales, n, k)?;
        let x = unsafe { x.p().byte_add(first * k * 2) };
        check(unsafe { gl_quant4_terms(x, packed.p(), scales.p(), inverse.p(), n as _, k as _) })
    }
    /// Multiplies the `n` rows that `quant4_terms` encoded with NVFP4 matrices
    /// of `k` columns, given as weights, swizzled scales, global scale, rows and
    /// output.
    pub fn multiply_terms<const N: usize>(
        &self,
        m: [(&Buffer, &Buffer, f32, usize, &Buffer); N],
        packed: &Buffer,
        scales: &Buffer,
        inverse: &Buffer,
        n: usize,
        k: usize,
    ) -> Result<()> {
        ensure!(inverse.bytes >= n * 4, "missing term scales");
        fits_terms(packed, scales, n, k)?;
        for (w, s, _, rows, out) in m {
            out.fits(rows * n)?;
            ensure!(
                w.bytes >= rows * k / 2 && s.bytes >= rows.next_multiple_of(128) * k / 16,
                "invalid NVFP4 matrix"
            );
        }
        let w = m.map(|(w, ..)| w.p() as *const c_void);
        let s = m.map(|(_, s, ..)| s.p() as *const c_void);
        let alpha = m.map(|(_, _, g, ..)| g);
        let rows = m.map(|(.., rows, _)| rows as i32);
        let out = m.map(|(.., out)| out.p());
        check(unsafe {
            gl_multiply_terms(
                self.ctx.as_ptr(),
                w.as_ptr(),
                s.as_ptr(),
                alpha.as_ptr(),
                rows.as_ptr(),
                out.as_ptr(),
                N as _,
                packed.p(),
                scales.p(),
                inverse.p(),
                n as _,
                k as _,
            )
        })
    }
    pub fn matmul4(
        &self,
        w: &Buffer,
        ws: &Buffer,
        x: &Buffer,
        xs: &Buffer,
        out: &Buffer,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
    ) -> Result<()> {
        out.fits(m * n)?;
        ensure!(
            w.bytes >= m * k / 2 && x.bytes >= n * k / 2,
            "invalid FP4 matmul buffers"
        );
        let stride = (k / 16).div_ceil(4) * 4;
        ensure!(
            ws.bytes >= m.div_ceil(128) * 128 * stride
                && xs.bytes >= n.div_ceil(128) * 128 * stride,
            "invalid FP4 scale buffers"
        );
        check(unsafe {
            gl_matmul4(
                self.ctx.as_ptr(),
                w.p(),
                ws.p(),
                x.p(),
                xs.p(),
                out.p(),
                m as _,
                n as _,
                k as _,
                alpha,
            )
        })
    }
    pub fn matmul4_packed(
        &self,
        w: &Buffer,
        tiled: Option<&TiledDown>,
        next_q: Option<&Buffer>,
        packed: &PackedScales,
        swizzled: &Buffer,
        x: &Buffer,
        xs: &Buffer,
        out: &Buffer,
        m: usize,
        k: usize,
        alpha: f32,
    ) -> Result<()> {
        ensure!(
            m > 0 && m.is_multiple_of(8) && k > 0 && k.is_multiple_of(64),
            "invalid packed FP4 shape {m}x{k}"
        );
        out.fits(m)?;
        ensure!(
            w.bytes >= m * k / 2 && x.bytes >= k / 2,
            "invalid FP4 matmul buffers"
        );
        let stride = (k / 16).div_ceil(4) * 4;
        ensure!(
            packed.data.bytes >= (m / 8) * (k / 64) * 20
                && packed.bases.bytes >= m
                && swizzled.bytes >= m.div_ceil(128) * 128 * stride
                && xs.bytes >= 128 * stride,
            "invalid packed FP4 scale buffers"
        );
        let proj = PackedMlp {
            weight: w.p(),
            packed_scales: packed.data.p(),
            scale_bases: packed.bases.p(),
            swizzled_scales: swizzled.p(),
            out: out.p(),
            alpha,
        };
        if let Some(tile) = tiled {
            ensure!((m, k) == (6656, 19968), "invalid tiled down projection");
            tile.validate()?;
            let tiled_proj = PackedMlp {
                weight: tile.weights().p(),
                ..proj
            };
            ensure!(
                next_q.is_none_or(|q| q.bytes >= 4096 * 6656 / 2),
                "query matrix too small for prefetch"
            );
            let launch = match tile {
                TiledDown::Plain(_) => gl_tiled_down,
                TiledDown::Radix15(_) => gl_down_radix15,
            };
            return check(unsafe { launch(&tiled_proj, x.p(), xs.p(), ptr(next_q)) });
        }
        check(unsafe { gl_matmul4_packed(&proj, x.p(), xs.p(), m as _, k as _) })
    }
    /// Multiplies rows from `quant4_tiled` by a down projection.
    pub fn mlp_down_rows(
        &self,
        w: &Buffer,
        ws: &Buffer,
        packed: Option<&PackedScales>,
        x: &Buffer,
        xs: &Buffer,
        out: &Buffer,
        n: usize,
        alpha: f32,
    ) -> Result<()> {
        const M: usize = 6656;
        const K: usize = 19968;
        out.fits(n * M)?;
        ensure!(
            is_tiled(n)
                && w.bytes >= M * K / 2
                && ws.bytes >= M * K / 16
                && x.bytes >= n * K / 2
                && xs.bytes >= 128 * K / 16,
            "invalid tiled down shape or buffers"
        );
        let (deltas, bases) = packed.map(|p| (&p.data, &p.bases)).unzip();
        check(unsafe {
            gl_mlp_down_rows(
                w.p(),
                ws.p(),
                ptr(deltas),
                ptr(bases),
                x.p(),
                xs.p(),
                out.p(),
                n as _,
                alpha,
            )
        })
    }
    pub fn mlp_gate_up_packed(
        &self,
        matrices: [(&Buffer, &PackedScales, &Buffer, &Buffer, f32); 2],
        x: &Buffer,
        xs: &Buffer,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        ensure!(
            m > 0 && m.is_multiple_of(8) && k > 0 && k.is_multiple_of(64),
            "invalid packed FP4 gate/up shape {m}x{n}x{k}"
        );
        let stride = (k / 16).div_ceil(4) * 4;
        ensure!(
            x.bytes >= n * k / 2 && xs.bytes >= n.div_ceil(128) * 128 * stride,
            "invalid FP4 activation buffers"
        );
        for (w, packed, swizzled, out, _) in &matrices {
            out.fits(m * n)?;
            ensure!(
                w.bytes >= m * k / 2
                    && packed.data.bytes >= (m / 8) * (k / 64) * 20
                    && packed.bases.bytes >= m
                    && swizzled.bytes >= m.div_ceil(128) * 128 * stride,
                "invalid packed FP4 gate/up buffers"
            );
        }
        let projs = matrices.map(|(w, packed, swizzled, out, alpha)| PackedMlp {
            weight: w.p(),
            packed_scales: packed.data.p(),
            scale_bases: packed.bases.p(),
            swizzled_scales: swizzled.p(),
            out: out.p(),
            alpha,
        });
        check(unsafe {
            gl_mlp_gate_up_packed(projs.as_ptr(), x.p(), xs.p(), m as _, n as _, k as _)
        })
    }
    pub fn post_norm(
        &self,
        x: &Buffer,
        w: &Buffer,
        residual: &Buffer,
        next_w: Option<&Buffer>,
        next: &Buffer,
        next_eps: f32,
        rows: usize,
        width: usize,
        eps: f32,
        prefetch: Option<UpPrefetch<'_>>,
    ) -> Result<()> {
        ensure!(width == 6656, "unsupported hidden width");
        let (up, before_attention) = match prefetch {
            Some(UpPrefetch::BeforeAttention(w)) => (Some(w), true),
            Some(UpPrefetch::BeforeMlp(w)) => (Some(w), false),
            None => (None, false),
        };
        ensure!(
            up.is_none_or(|w| rows == 1 && RadixWeights::valid_prefetch(w.bytes)),
            "invalid up projection prefetch"
        );
        x.fits(rows * width)?;
        w.fits(width)?;
        residual.fits(rows * width)?;
        if let Some(gain) = next_w {
            gain.fits(width)?;
            next.fits(rows * width)?;
            return check(unsafe {
                gl_residual_norm(
                    x.p(),
                    w.p(),
                    residual.p(),
                    rows as _,
                    eps,
                    gain.p(),
                    next.p(),
                    next_eps,
                    ptr(up),
                    before_attention,
                )
            });
        }
        check(unsafe { gl_post_norm(x.p(), w.p(), residual.p(), rows as _, eps) })
    }
    pub fn norm(
        &self,
        x: &Buffer,
        w: Option<&Buffer>,
        bias: Option<&Buffer>,
        out: &Buffer,
        rows: usize,
        width: usize,
        eps: f32,
        mode: i32,
    ) -> Result<()> {
        x.fits(rows * width)?;
        out.fits(rows * width)?;
        if let Some(w) = w {
            w.fits(width)?;
        }
        if let Some(bias) = bias {
            bias.fits(width)?;
        }
        check(unsafe {
            gl_norm(
                x.p(),
                ptr(w),
                ptr(bias),
                out.p(),
                rows as _,
                width as _,
                eps,
                mode,
            )
        })
    }
    pub fn element(
        &self,
        a: &Buffer,
        b: Option<&Buffer>,
        out: &Buffer,
        n: usize,
        mode: i32,
        scale: f32,
    ) -> Result<()> {
        a.fits(n)?;
        out.fits(n)?;
        if let Some(b) = b {
            b.fits(n)?;
        }
        check(unsafe { gl_element(a.p(), ptr(b), out.p(), n as _, mode, scale) })
    }
    /// Normalizes and rotates `rows` rows of a pass in place and
    /// appends their keys and values to the cache.
    pub fn prepare_qk(
        &self,
        q: &Buffer,
        k: &Buffer,
        v: &Buffer,
        cache: &KvCache,
        rows: usize,
        qh: usize,
        kvh: usize,
        dim: usize,
        pos: usize,
        eps: f32,
        theta: f32,
        multiplier: f32,
        tree: Option<&TreeRows>,
    ) -> Result<()> {
        ensure!(dim == 128, "unsupported rotary head size");
        q.fits(rows * qh * dim)?;
        k.fits(rows * kvh * dim)?;
        let ring = cache.ring();
        // Longer chunks would evict keys that their first rows still read.
        ensure!(cache.holds(pos, rows), "chunk exceeds KV ring");
        let [kc, vc] = cache.buffers(Access::WriteFrom(pos));
        v.fits(rows * kvh * dim)?;
        kc.fits(ring.slots * kvh * dim)?;
        vc.fits(ring.slots * kvh * dim)?;
        check(unsafe {
            gl_prepare_tree_qk(
                q.p(),
                k.p(),
                v.p(),
                kc.p(),
                vc.p(),
                rows as _,
                qh as _,
                kvh as _,
                pos as _,
                ring.slots as _,
                eps,
                theta,
                multiplier,
                tree.map_or(std::ptr::null(), std::ptr::from_ref),
            )
        })
    }
    /// `prepare_qk` and `prefill_attention` for the rows of several conversations, which
    /// follow each other in the pass, in the launches of one.
    pub fn attend_lanes(
        &self,
        [q, k, v]: [&Buffer; 3],
        gate: &Buffer,
        out: &Buffer,
        lanes: &[AttentionLane],
        (qh, kvh, dim): (usize, usize, usize),
        (eps, theta, multiplier): (f32, f32, f32),
    ) -> Result<()> {
        ensure!(
            (qh, kvh, dim) == (32, 2, 128),
            "unsupported attention dimensions"
        );
        let rows = lanes.iter().map(|l| l.rows).sum::<usize>();
        for x in [q, gate, out] {
            x.fits(rows * qh * dim)?;
        }
        for x in [k, v] {
            x.fits(rows * kvh * dim)?;
        }
        let raw = lanes.iter().map(|l| {
            ensure!(l.cache.holds(l.pos, l.rows), "chunk exceeds KV ring");
            let ring = l.cache.ring();
            let [kc, vc] = l.cache.buffers(Access::WriteFrom(l.pos));
            for x in [kc, vc] {
                x.fits(ring.slots * kvh * dim)?;
            }
            Ok(RawLane {
                kc: kc.p(),
                vc: vc.p(),
                codes: l.cache.codes(),
                tree: l.tree.map_or(std::ptr::null(), std::ptr::from_ref),
                pos: l.pos as _,
                rows: l.rows as _,
                capacity: ring.slots as _,
                window: ring.window as _,
            })
        });
        let raw = raw.collect::<Result<Vec<_>>>()?;
        check(unsafe {
            gl_lane_attention(
                self.ctx.as_ptr(),
                q.p(),
                k.p(),
                v.p(),
                gate.p(),
                out.p(),
                raw.as_ptr(),
                raw.len() as _,
                eps,
                theta,
                multiplier,
            )
        })
    }
    pub fn attention_workspace(qh: usize) -> usize {
        unsafe { gl_attention_workspace(qh as _) }
    }
    /// Single-token decode from the raw projections: prepares q and k,
    /// appends k and v to the cache ring and attends.
    pub fn decode_attention(
        &self,
        q: &Buffer,
        k: &Buffer,
        v: &Buffer,
        cache: &KvCache,
        out: &Buffer,
        workspace: &Buffer,
        gate: &Buffer,
        pos: usize,
        qh: usize,
        kvh: usize,
        dim: usize,
        eps: f32,
        theta: f32,
        multiplier: f32,
    ) -> Result<()> {
        let ring = cache.ring();
        ensure!(
            dim == 128 && ring.valid() && kvh > 0 && qh.is_multiple_of(kvh),
            "unsupported attention dimensions"
        );
        ensure!(
            workspace.bytes >= Self::attention_workspace(qh),
            "attention workspace too small"
        );
        q.fits(qh * dim)?;
        k.fits(kvh * dim)?;
        v.fits(kvh * dim)?;
        gate.fits(qh * dim)?;
        out.fits(qh * dim)?;
        let [kc, vc] = cache.buffers(Access::WriteFrom(pos));
        kc.fits(ring.slots * kvh * dim)?;
        vc.fits(ring.slots * kvh * dim)?;
        check(unsafe {
            gl_decode_attention(
                q.p(),
                k.p(),
                v.p(),
                kc.p(),
                vc.p(),
                out.p(),
                workspace.p(),
                gate.p(),
                pos as _,
                ring.slots as _,
                ring.window as _,
                qh as _,
                kvh as _,
                dim as _,
                eps,
                theta,
                multiplier,
            )
        })
    }
    pub fn dequant(
        &self,
        w: &Buffer,
        s: &Buffer,
        out: &Buffer,
        n: usize,
        k: usize,
        mode: i32,
        g: f32,
    ) -> Result<()> {
        out.fits(n)?;
        ensure!(
            (mode == 0 && w.bytes >= n / 2 && s.bytes >= n / 16)
                || (mode == 1 && w.bytes >= n && s.bytes >= n / 32),
            "invalid quantized matrix buffers"
        );
        check(unsafe { gl_dequant(w.p(), s.p(), out.p(), n, k as _, mode, g) })
    }
    pub fn copy(
        &self,
        src: &Buffer,
        src_offset: usize,
        dst: &Buffer,
        dst_offset: usize,
        n: usize,
    ) -> Result<()> {
        src.fits(src_offset + n)?;
        dst.fits(dst_offset + n)?;
        check(unsafe {
            gl_copy(
                dst.p().byte_add(dst_offset * 2),
                src.p().byte_add(src_offset * 2),
                n * 2,
            )
        })
    }
    /// `copy_aside` copies what the work queued up to here leaves behind.
    pub fn open_aside(&self) -> Result<()> {
        check(unsafe { gl_open_aside() })
    }
    /// Copies on a second stream, next to the pass that is queued next. That one
    /// must not write to `src`; the passes after it wait, as `begin_pass` sees to.
    pub fn copy_aside(
        &self,
        src: &Buffer,
        src_offset: usize,
        dst: &Buffer,
        dst_offset: usize,
        n: usize,
    ) -> Result<()> {
        src.fits(src_offset + n)?;
        dst.fits(dst_offset + n)?;
        self.aside.set(Aside::Queued);
        check(unsafe {
            gl_copy_aside(
                dst.p().byte_add(dst_offset * 2),
                src.p().byte_add(src_offset * 2),
                n * 2,
            )
        })
    }
    /// Holds back all that is queued from here on until those copies are done.
    pub fn wait_aside(&self) -> Result<()> {
        if self.aside.replace(Aside::Done) != Aside::Done {
            check(unsafe { gl_wait_aside() })?;
        }
        Ok(())
    }
    pub fn begin_pass(&self) -> Result<()> {
        match self.aside.get() {
            Aside::Done => {}
            Aside::Queued => self.aside.set(Aside::BesidePass),
            Aside::BesidePass => self.wait_aside()?,
        }
        Ok(())
    }
    pub fn embed_rows(
        &self,
        w: &Buffer,
        s: &Buffer,
        g: f32,
        out: &Buffer,
        tokens: &Buffer,
        rows: usize,
        k: usize,
    ) -> Result<()> {
        out.fits(rows * k)?;
        ensure!(tokens.bytes >= rows * 4, "token buffer too small");
        check(unsafe { gl_embed_rows(w.p(), s.p(), g, out.p(), tokens.p(), rows as _, k as _) })
    }
    /// Rotates `rows` rows from row `first` on, the first of them at `pos`.
    pub fn rope_rows(
        &self,
        x: &Buffer,
        first: usize,
        rows: usize,
        heads: usize,
        dim: usize,
        pos: usize,
        theta: f32,
        mult: f32,
    ) -> Result<()> {
        x.fits((first + rows) * heads * dim)?;
        check(unsafe {
            gl_rope_rows(
                x.p().byte_add(first * heads * dim * 2),
                rows as _,
                heads as _,
                dim as _,
                pos as _,
                theta,
                mult,
            )
        })
    }
    pub fn cache_rows(
        &self,
        k: &Buffer,
        v: &Buffer,
        kc: &Buffer,
        vc: &Buffer,
        pos: usize,
        rows: usize,
        cap: usize,
        width: usize,
    ) -> Result<()> {
        k.fits(rows * width)?;
        v.fits(rows * width)?;
        kc.fits(cap * width)?;
        vc.fits(cap * width)?;
        ensure!(cap > 0, "empty cache");
        check(unsafe {
            gl_cache_rows(
                k.p(),
                v.p(),
                kc.p(),
                vc.p(),
                pos as _,
                rows as _,
                cap as _,
                width as _,
            )
        })
    }
    /// Attention of `rows` rows of a pass over their cache.
    pub fn prefill_attention(
        &self,
        q: &Buffer,
        k: &Buffer,
        v: &Buffer,
        cache: &KvCache,
        out: &Buffer,
        pos: usize,
        rows: usize,
        qh: usize,
        kvh: usize,
        dim: usize,
        gate: &Buffer,
        tree: Option<&TreeRows>,
    ) -> Result<()> {
        let ring = cache.ring();
        ensure!(cache.is_paged() || ring.valid(), "invalid KV ring");
        for x in [q, gate, out] {
            x.fits(rows * qh * dim)?;
        }
        k.fits(rows * kvh * dim)?;
        v.fits(rows * kvh * dim)?;
        let [kc, vc] = cache.buffers(Access::Read);
        kc.fits(ring.slots * kvh * dim)?;
        vc.fits(ring.slots * kvh * dim)?;
        check(unsafe {
            gl_tree_attention(
                q.p(),
                k.p(),
                v.p(),
                kc.p(),
                vc.p(),
                out.p(),
                pos as _,
                rows as _,
                ring.slots as _,
                ring.window as _,
                qh as _,
                kvh as _,
                dim as _,
                self.ctx.as_ptr(),
                gate.p(),
                tree.map_or(std::ptr::null(), std::ptr::from_ref),
                cache.codes(),
            )
        })
    }
    /// Moves rows `pos + kept[i]` of every buffer to `pos + i`. Each buffer
    /// holds `width` elements per row in the given number of reused slots.
    pub fn keep_rows(
        &self,
        buffers: &[(&Buffer, usize)],
        pos: usize,
        width: usize,
        kept: &[usize],
    ) -> Result<()> {
        ensure!(
            kept.is_sorted_by(|a, b| a < b) && kept.iter().zip(0..).all(|(&row, i)| row >= i),
            "kept rows must ascend"
        );
        for (buffer, slots) in buffers {
            ensure!(
                kept.iter().all(|row| row < slots),
                "kept row outside buffer"
            );
            buffer.fits(slots * width)?;
        }
        let pointers: Vec<_> = buffers.iter().map(|(b, _)| b.p()).collect();
        let slots: Vec<_> = buffers.iter().map(|&(_, slots)| slots as i32).collect();
        let kept: Vec<_> = kept.iter().map(|&row| row as u8).collect();
        check(unsafe {
            gl_keep_rows(
                pointers.as_ptr(),
                slots.as_ptr(),
                buffers.len() as _,
                pos as _,
                width as _,
                kept.as_ptr(),
                kept.len() as _,
            )
        })
    }
    pub fn queue_argmax(
        &self,
        logits: &Buffer,
        id: &Buffer,
        width: usize,
        step: usize,
    ) -> Result<()> {
        logits.fits(width)?;
        ensure!(id.bytes >= 4, "token buffer too small");
        check(unsafe {
            gl_argmax(
                self.ctx.as_ptr(),
                logits.p(),
                id.p(),
                width as _,
                (step % 2) as _,
            )
        })
    }
    pub fn wait_argmax(&self, step: usize, width: usize) -> Result<u32> {
        let mut token = 0;
        check(unsafe { gl_wait_argmax(self.ctx.as_ptr(), (step % 2) as _, &mut token) })?;
        ensure!((token as usize) < width, "invalid greedy token");
        Ok(token)
    }
    pub fn top64(
        &self,
        logits: &Buffer,
        vocab: usize,
        rows: usize,
    ) -> Result<Vec<[Candidate; VERIFY_TOP_K]>> {
        logits.fits(rows * vocab)?;
        let mut ranked = vec![[Candidate::default(); VERIFY_TOP_K]; rows];
        check(unsafe {
            gl_top64(
                self.ctx.as_ptr(),
                logits.p(),
                vocab as _,
                rows as _,
                ranked.as_mut_ptr().cast(),
            )
        })?;
        ensure!(
            ranked
                .iter()
                .flatten()
                .all(|c| c.logit.is_finite() && (c.id as usize) < vocab),
            "invalid verification logits"
        );
        Ok(ranked)
    }
    /// Logits `[n, m]` of `n` activation rows from row `first` of `x` on through
    /// a W4A16 head of `m` rows.
    pub fn head_rows(
        &self,
        w: &Buffer,
        s: &Buffer,
        g: f32,
        x: &Buffer,
        logits: &Buffer,
        [m, k]: [usize; 2],
        first: usize,
        n: usize,
    ) -> Result<()> {
        x.fits((first + n) * k)?;
        logits.fits(n * m)?;
        ensure!(
            w.bytes >= m * k / 2 && s.bytes >= m * k / 16,
            "invalid NVFP4 matrix"
        );
        check(unsafe {
            gl_head_rows(
                w.p(),
                s.p(),
                g,
                x.p().byte_add(first * k * 2),
                logits.p(),
                m as _,
                k as _,
                n as _,
            )
        })
    }
    /// Copies `rows` runs of `n` elements between buffers whose rows are
    /// `src_stride` and `dst_stride` elements apart.
    pub fn copy_strided(
        &self,
        src: &Buffer,
        src_offset: usize,
        src_stride: usize,
        dst: &Buffer,
        dst_offset: usize,
        dst_stride: usize,
        n: usize,
        rows: usize,
    ) -> Result<()> {
        ensure!(
            rows > 0 && n <= src_stride && n <= dst_stride,
            "invalid strided copy"
        );
        src.fits(src_offset + (rows - 1) * src_stride + n)?;
        dst.fits(dst_offset + (rows - 1) * dst_stride + n)?;
        check(unsafe {
            gl_copy_strided(
                dst.p().byte_add(dst_offset * 2),
                dst_stride * 2,
                src.p().byte_add(src_offset * 2),
                src_stride * 2,
                n * 2,
                rows,
            )
        })
    }
    pub fn matmul16(
        &self,
        w: &Buffer,
        x: &Buffer,
        out: &Buffer,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        w.fits(m * k)?;
        x.fits(n * k)?;
        out.fits(m * n)?;
        check(unsafe {
            gl_matmul16(
                self.ctx.as_ptr(),
                w.p(),
                x.p(),
                out.p(),
                m as _,
                n as _,
                k as _,
            )
        })
    }
}
/// Q and gate (4096 x 6656), K and V (256 x 6656) of one layer over `n` rows.
fn attention_projections(
    x: &Buffer,
    matrices: [(&Buffer, &Buffer, &Buffer, f32); 4],
    n: usize,
) -> Result<[Projection; 4]> {
    x.fits(n * 6656)?;
    for ((w, s, out, _), rows) in matrices.iter().zip([4096, 4096, 256, 256]) {
        ensure!(
            w.bytes == rows * 6656 / 2 && s.bytes == rows * 6656 / 16,
            "invalid attention weights"
        );
        out.fits(n * rows)?;
    }
    Ok(matrices.map(|(w, s, out, global)| Projection {
        weight: w.p(),
        scales: s.p(),
        out: out.p(),
        global,
    }))
}
impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe { gl_destroy(self.ctx.as_ptr()) }
    }
}

pub fn self_test() -> Result<()> {
    let gpu = Gpu::new()?;
    let (m, n, k) = (256, 16, 128);
    let weights: Vec<u8> = (0..m * k / 2)
        .map(|i| ((i % 16) | ((i / 13 % 16) << 4)) as u8)
        .collect();
    let scales: Vec<u8> = (0..m * k / 16).map(|i| 0x28 + (i % 24) as u8).collect();
    let w = Buffer::upload(&weights)?;
    let s = Buffer::upload(&scales)?;
    let sw = gpu.swizzle(&s, m, k)?;
    let xvalues: Vec<f32> = (0..n * k)
        .map(|i| ((i * 17 % 43) as f32 - 21.) / 8.)
        .collect();
    let x = Buffer::floats(&xvalues)?;
    let xp = Buffer::new(n * k / 2)?;
    let xs = Buffer::new(128 * k / 16)?;
    gpu.quant4(&x, None, &xp, &xs, n, k, 1.)?;
    let out = Buffer::zeros(m * n)?;
    gpu.matmul4(&w, &sw, &xp, &xs, &out, m, n, k, 1.)?;
    let result = out.to_floats(m * n)?;
    let codes = xp.read(n * k / 2)?;
    let xscales = xs.read(128 * k / 16)?;
    let f4 = |v: u8| {
        let a = [0., 0.5, 1., 1.5, 2., 3., 4., 6.][(v & 7) as usize];
        if v & 8 != 0 { -a } else { a }
    };
    let f8 = |v: u8| {
        let exp = (v >> 3) & 15;
        let mant = (v & 7) as f32;
        if exp == 0 {
            mant * 2f32.powi(-9)
        } else {
            (1. + mant / 8.) * 2f32.powi(exp as i32 - 7)
        }
    };
    let mut worst = 0f32;
    for row in 0..n {
        for col in 0..m {
            let mut expected = 0f32;
            for j in 0..k {
                let wi = col * k + j;
                let xi = row * k + j;
                let block = j / 16;
                let si = (block / 4) * 512 + (row % 32) * 16 + (row / 32) * 4 + block % 4;
                expected += f4((weights[wi / 2] >> (4 * (wi % 2))) & 15)
                    * f8(scales[wi / 16])
                    * f4((codes[xi / 2] >> (4 * (xi % 2))) & 15)
                    * f8(xscales[si]);
            }
            let rounded = f32_bf16(bf16(expected));
            let error = (result[row * m + col] - rounded).abs();
            worst = worst.max(error);
            ensure!(
                error <= 0.02 + rounded.abs() * 0.008,
                "NVFP4 tensor-core mismatch row {row} col {col}: {} vs {rounded}",
                result[row * m + col]
            );
        }
    }
    let gv = Buffer::zeros(m)?;
    gpu.gemv4(&w, &s, 1., &x, &gv, m, k)?;
    let actual = gv.to_floats(m)?;
    for (row, actual) in actual.iter().enumerate() {
        let expected = (0..k)
            .map(|j| {
                let i = row * k + j;
                f4((weights[i / 2] >> (4 * (i % 2))) & 15) * f8(scales[i / 16]) * xvalues[j]
            })
            .sum::<f32>();
        ensure!(
            (*actual - expected).abs() <= 0.03 + expected.abs() * 0.008,
            "GEMV mismatch at {row}"
        );
    }
    gpu.sync()?;
    tracing::info!(
        worst_absolute_error = worst,
        "NVFP4 Tensor Core and W4A16 GEMV match independent CPU reference"
    );
    Ok(())
}

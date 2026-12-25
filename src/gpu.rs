#![expect(
    clippy::unused_self,
    reason = "a `Gpu` proves that the CUDA context of the kernels exists"
)]

use crate::sampling::{Candidate, VERIFY_TOP_K};
use anyhow::{Context, Result, bail, ensure};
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
pub struct Projection {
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
// `safe` are those that take no pointers.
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
    safe fn gl_error() -> *const c_char;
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
    safe fn gl_sync() -> i32;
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
    fn gl_prefill_gate_up(
        ctx: *mut c_void,
        w: *const *const c_void,
        ws: *const *const c_void,
        alpha: *const f32,
        x: *const c_void,
        xs: *const c_void,
        codes: *mut c_void,
        scales: *mut c_void,
        global: f32,
        rows: i32,
        tokens: i32,
        columns: i32,
    ) -> i32;
    fn gl_prefill_down(
        ctx: *mut c_void,
        w: *const c_void,
        ws: *const c_void,
        alpha: f32,
        x: *const c_void,
        xs: *const c_void,
        out: *mut c_void,
        rows: i32,
        tokens: i32,
        columns: i32,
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
    safe fn gl_attention_workspace(qheads: i32) -> usize;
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
        mode: i32,
        global: f32,
    ) -> i32;
    fn gl_copy(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    safe fn gl_open_aside() -> i32;
    fn gl_copy_aside(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    safe fn gl_wait_aside() -> i32;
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
    fn gl_encode_history(
        k: *const c_void,
        v: *const c_void,
        kc: *const c_void,
        vc: *const c_void,
        pos: i32,
        rows: i32,
        capacity: i32,
        window: i32,
        ctx: *mut c_void,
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
        logits: *const c_void,
        id: *mut c_void,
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
/// `n` as the kernels count. They must not get a number that wrapped.
pub fn int(n: usize) -> Result<i32> {
    i32::try_from(n).with_context(|| format!("{n} is more than the kernels can count"))
}
/// The first position of a pass and its rows. Kernels take positions modulo the slots
/// of a ring, so one that wrapped would lie before the buffer.
fn positions(pos: usize, rows: usize) -> Result<[i32; 2]> {
    int(pos + rows)?;
    Ok([int(pos)?, int(rows)?])
}
/// Bytes of the scales of `rows` x `k` NVFP4 values in the order that the FP4 Tensor
/// Cores read, `scale_idx` in the kernels: blocks of 128 rows by four scales.
const fn swizzled_bytes(rows: usize, k: usize) -> usize {
    rows.next_multiple_of(128) * (k / 16).next_multiple_of(4)
}
/// `n` NVFP4 values as the checkpoint has them: two in a byte, and a scale for 16.
/// Whether NVFP4 rows with swizzled scales, padded as cuBLASLt reads them, are an
/// operand of `rows` x `k`.
fn fits_product(w: &Buffer, scales: &Buffer, rows: usize, k: usize) -> Result<()> {
    ensure!(
        w.bytes >= rows * k / 2 && scales.bytes >= swizzled_bytes(rows, k),
        "invalid NVFP4 operand of {rows} x {k}"
    );
    Ok(())
}
pub fn fits_nvfp4(w: &Buffer, scales: &Buffer, n: usize) -> Result<()> {
    ensure!(
        w.bytes >= n.div_ceil(2) && scales.bytes >= n.div_ceil(16),
        "invalid NVFP4 matrix"
    );
    Ok(())
}
/// Second terms start at a multiple of 128 rows, where a block of scales does.
fn fits_terms(packed: &Buffer, scales: &Buffer, n: usize, k: usize) -> Result<()> {
    let rows = n.next_multiple_of(128) + n;
    ensure!(
        packed.bytes >= rows * k / 2 && scales.bytes >= swizzled_bytes(rows, k),
        "activation term buffers too small"
    );
    Ok(())
}
pub fn check(code: i32) -> Result<()> {
    if code != 0 {
        // SAFETY: `snprintf` ended the text, which only calls from this thread change.
        let text = unsafe { CStr::from_ptr(gl_error()) };
        return Err(Failure(text.to_string_lossy().into_owned()).into());
    }
    Ok(())
}
/// A call to the kernels or to CUDA that failed.
#[derive(Debug)]
pub struct Failure(String);
impl std::fmt::Display for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Failure {}
pub const fn bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    ((bits.wrapping_add(0x7fff + ((bits >> 16) & 1))) >> 16) as u16
}
pub fn f32_bf16(x: u16) -> f32 {
    f32::from_bits(u32::from(x) << 16)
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
        let alloc = match storage {
            Storage::Device => gl_alloc,
            Storage::Mapped => gl_alloc_mapped,
            Storage::Pinned => gl_alloc_pinned,
        };
        // SAFETY: writes one pointer, to `p`.
        check(unsafe { alloc(&raw mut p, bytes) })
            .with_context(|| format!("cannot allocate {} KiB", bytes.div_ceil(1024)))?;
        Ok(Self {
            storage,
            ptr: NonNull::new(p).context("CUDA allocated nothing")?,
            bytes,
            _thread: PhantomData,
        })
    }
    /// An address that no memory has, for kernels to fail on.
    #[cfg(test)]
    pub(crate) const fn astray(bytes: usize) -> Self {
        Self {
            storage: Storage::Device,
            ptr: NonNull::without_provenance(std::num::NonZero::new(1 << 16).unwrap()),
            bytes,
            _thread: PhantomData,
        }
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
        let to = self.bytes_at(offset, data.len())?;
        // SAFETY: `to` has room for all of `data`, which CUDA has read on return.
        check(unsafe { gl_upload(to, data.as_ptr().cast(), data.len()) })
    }
    pub fn read(&self, bytes: usize) -> Result<Vec<u8>> {
        ensure!(bytes <= self.bytes, "GPU read exceeds buffer");
        let mut data = vec![0; bytes];
        // SAFETY: both hold `bytes` bytes, and the copy is done on return.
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
    pub(crate) const fn byte_len(&self) -> usize {
        self.bytes
    }
    pub(crate) fn is_on_gpu(&self) -> bool {
        self.storage == Storage::Device
    }
    /// Pinned memory. No copy may still be running.
    pub(crate) fn host(&self) -> &[u8] {
        assert!(matches!(self.storage, Storage::Pinned));
        // SAFETY: host memory of that size, which lives as long as `self`. That no copy
        // writes to it is up to the caller.
        unsafe { std::slice::from_raw_parts(self.p().cast(), self.bytes) }
    }
    pub(crate) fn host_mut(&mut self) -> &mut [u8] {
        assert!(matches!(self.storage, Storage::Pinned));
        // SAFETY: as in `host`, and `&mut self` makes this the only reference.
        unsafe { std::slice::from_raw_parts_mut(self.p().cast(), self.bytes) }
    }
    pub(crate) const fn p(&self) -> *mut c_void {
        self.ptr.as_ptr()
    }
    /// The first `n` elements of two bytes are there, and an `int` can count them, as
    /// many kernels do.
    fn fits(&self, n: usize) -> Result<()> {
        int(n)?;
        ensure!(n * 2 <= self.bytes, "GPU operation exceeds buffer");
        Ok(())
    }
    /// Where `n` elements from `first` on start, if they are there.
    pub(crate) fn at(&self, first: usize, n: usize) -> Result<*mut c_void> {
        self.bytes_at(first * 2, n * 2)
    }
    fn bytes_at(&self, offset: usize, len: usize) -> Result<*mut c_void> {
        ensure!(
            offset.checked_add(len).is_some_and(|end| end <= self.bytes),
            "GPU operation exceeds buffer"
        );
        // SAFETY: stays in the allocation or right behind it.
        Ok(unsafe { self.p().byte_add(offset) })
    }
}
impl Drop for Buffer {
    fn drop(&mut self) {
        let free = match self.storage {
            Storage::Device => gl_free,
            Storage::Mapped => gl_free_mapped,
            Storage::Pinned => gl_free_pinned,
        };
        // SAFETY: the counterpart of the call that allocated it. Each waits for the
        // kernels that may still use the memory.
        unsafe { free(self.p()) }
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

#[derive(Clone, Copy)]
pub enum UpPrefetch<'a> {
    BeforeAttention(&'a Buffer),
    BeforeMlp(&'a Buffer),
}

pub enum TiledDown {
    Plain(Buffer),
    Radix15(Buffer),
}
impl TiledDown {
    pub const fn weights(&self) -> &Buffer {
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
pub const fn is_tiled(n: usize) -> bool {
    matches!(n, 16 | 32 | 48)
}

impl Gpu {
    pub fn free_bytes(&self) -> Result<usize> {
        let mut bytes = 0;
        // SAFETY: writes one `size_t`, to `bytes`.
        check(unsafe { gl_free_bytes(&raw mut bytes) })?;
        Ok(bytes)
    }

    pub fn pack_down_radix15(&self, w: &Buffer, invalid: &Buffer) -> Result<TiledDown> {
        ensure!(
            w.bytes == RadixWeights::RAW && invalid.bytes == 4,
            "invalid down pack buffers"
        );
        let out = Buffer::new(RadixWeights::PACKED)?;
        // SAFETY: reads `RAW` bytes, writes `PACKED` and sets the flag of four.
        check(unsafe { gl_pack_down_radix15(w.p(), out.p(), invalid.p()) })?;
        Ok(TiledDown::Radix15(out))
    }

    pub fn tile_down(&self, w: &Buffer) -> Result<TiledDown> {
        ensure!(w.bytes == RadixWeights::RAW, "invalid down projection size");
        let out = Buffer::new(w.bytes)?;
        // SAFETY: reads `RAW` bytes and writes as many.
        check(unsafe { gl_tile_down(w.p(), out.p()) })?;
        Ok(TiledDown::Plain(out))
    }
}
/// The scales of a matrix in five bits each: 20 bytes for eight rows of 64 values, and
/// a base for each row.
pub struct PackedScales {
    pub data: Buffer,
    pub bases: Buffer,
}
impl PackedScales {
    const fn data_bytes(rows: usize, k: usize) -> usize {
        (rows / 8) * (k / 64) * 20
    }
    const fn holds(&self, rows: usize, k: usize) -> bool {
        self.data.bytes >= Self::data_bytes(rows, k) && self.bases.bytes >= rows
    }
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

    const fn body_bytes(rows: usize) -> usize {
        rows * (Self::K / 64) * 2
    }
    const fn side_bytes(rows: usize) -> usize {
        rows / 8 * Self::SIDE_BYTES
    }
    pub const fn bytes(rows: usize) -> usize {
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

    pub const fn buffers(&self) -> [&Buffer; 2] {
        [&self.0[0], &self.0[1]]
    }

    const fn valid_prefetch(bytes: usize) -> bool {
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
            // SAFETY: reads `RAW` bytes, writes `PACKED` and sets the flag of four.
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
            swizzled.bytes >= swizzled_bytes(rows, NibbleScales::K),
            "NVFP4 scales exceed buffer"
        );
        let body = Buffer::new(NibbleScales::body_bytes(rows))?;
        let side = Buffer::new(NibbleScales::side_bytes(rows))?;
        // SAFETY: reads the swizzled scales of `rows` rows, checked above, and writes
        // the two layouts, allocated for as many.
        check(unsafe { gl_pack_nibble_scales(swizzled.p(), body.p(), side.p(), int(rows)?) })?;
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
            x.bytes >= k / 2 && xs.bytes >= swizzled_bytes(1, k),
            "invalid FP4 activation buffers"
        );
        for (w, scales, swizzled, out, _) in &matrices {
            out.fits(rows)?;
            ensure!(
                scales.rows == rows
                    && w.bytes >= rows * k / 2
                    && swizzled.bytes >= swizzled_bytes(rows, k),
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
            // SAFETY: reads two of each, as `projs` has: weights of a `RadixWeights`,
            // which has `PACKED` bytes, and the rest as below.
            return check(unsafe { gl_mlp_gate_up_radix15(projs.as_ptr(), x.p(), xs.p()) });
        }
        // SAFETY: the loop checked both matrices for `rows` rows, for which their
        // nibble scales were made. A row of `x` and its scales were checked before.
        check(unsafe { gl_mlp_gate_up_nibble(projs.as_ptr(), x.p(), xs.p(), int(rows)?) })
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

    const fn word_bytes(rows: usize) -> usize {
        rows * 32 * 8
    }
    /// Peak bytes while packing, before the exception table.
    pub const fn packing_bytes(rows: usize) -> usize {
        Self::word_bytes(rows) + (rows + 1) * 4
    }
    pub const fn bytes(&self) -> usize {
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
        // SAFETY: reads 416 scales a row, checked above, and writes the words and `rows
        // + 1` counts, allocated for them, and one number.
        check(unsafe {
            gl_pack_head_scales(
                raw.p(),
                words.p(),
                offsets.p(),
                int(rows)?,
                &raw mut exceptions,
            )
        })?;
        let exception_lanes = exceptions as usize;
        let table = Buffer::new(exception_lanes.max(1) * CompressedHeadScales::EXCEPTION_BYTES)?;
        // SAFETY: as above, and the table has an entry for each lane that the call
        // before marked.
        check(unsafe {
            gl_fill_head_exceptions(raw.p(), words.p(), offsets.p(), table.p(), int(rows)?)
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
        // SAFETY: the words and the table were made for `rows` rows. The weights, a row
        // of `x` and the logits are checked above.
        check(unsafe {
            gl_head_f4e(
                w.p(),
                scales.words.p(),
                scales.table.p(),
                global,
                x.p(),
                out.p(),
                int(rows)?,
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
    const fn valid(self) -> bool {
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

/// The CUDA context. Its methods launch the kernels.
///
/// Each method checks that the buffers hold what its kernel touches. The `SAFETY`
/// comments say what that is, and leave out what holds for all of them:
/// - The pointers of a `Buffer` are aligned for any kernel, and its memory stays while
///   the kernel runs, even if the buffer is dropped: freeing waits.
/// - No shape reaches C wrapped, as `int` refuses it. `Buffer::fits` does the same for
///   the products of a shape that kernels compute in an `int`.
/// - C reads structs and arrays of the host before it returns, and reports shapes that it
///   has no kernel for.
pub struct Gpu {
    pub lookup_storage: Storage,
    ctx: NonNull<c_void>,
    aside: Cell<Aside>,
    profile: RefCell<Option<Profile>>,
    _thread: PhantomData<Rc<()>>,
}
#[expect(
    clippy::too_many_arguments,
    reason = "a method takes the buffers, shape and constants of its kernel"
)]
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
        // SAFETY: the checks are the four operands of an `m` x `n` product over `k`.
        check(unsafe {
            gl_matmul16_bias(
                self.ctx.as_ptr(),
                w.p(),
                x.p(),
                b.p(),
                out.p(),
                int(m)?,
                int(n)?,
                int(k)?,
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
        ensure!(
            dim > 0 && dim.is_multiple_of(4) && grid_w > 0,
            "invalid vision rotary shape"
        );
        // SAFETY: rotates `tokens` x `heads` x `dim` elements in place, in halves of
        // `dim`.
        check(unsafe {
            gl_vision_rope(
                x.p(),
                int(tokens)?,
                int(heads)?,
                int(dim)?,
                int(grid_w)?,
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
        // The C side takes `rows` queries at a time until none are left.
        ensure!(rows > 0 && grid_w > 0, "invalid vision attention shape");
        ensure!(scores.bytes >= rows * tokens * 4, "score buffer too small");
        prob.fits(rows * tokens)?;
        // SAFETY: `q`, `k`, `v` and `out` have `tokens` rows of `heads` x `dim`. A step
        // writes the scores and weights of up to `rows` queries for all tokens.
        check(unsafe {
            gl_vision_attention(
                self.ctx.as_ptr(),
                q.p(),
                k.p(),
                v.p(),
                out.p(),
                scores.p(),
                prob.p(),
                int(rows)?,
                int(tokens)?,
                int(heads)?,
                int(dim)?,
                int(grid_w)?,
                window.into(),
            )
        })
    }
    pub fn new() -> Result<Self> {
        let mut p = std::ptr::null_mut();
        // SAFETY: writes one pointer, to `p`.
        check(unsafe { gl_init(&raw mut p) })?;
        Ok(Self {
            lookup_storage: Storage::Device,
            ctx: NonNull::new(p).context("CUDA made no context")?,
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
        check(gl_sync())
    }
    pub fn swizzle(&self, src: &Buffer, rows: usize, k: usize) -> Result<Buffer> {
        ensure!(k.is_multiple_of(64), "NVFP4 K must be multiple of 64");
        ensure!(src.bytes >= rows * (k / 16), "NVFP4 scales exceed buffer");
        // The kernel counts the scales in an `int`.
        int(rows * (k / 16))?;
        let dst = Buffer::new(swizzled_bytes(rows, k))?;
        // SAFETY: reads `rows` x `k / 16` scales, checked above, and pads them to what
        // `dst` was allocated for.
        check(unsafe { gl_swizzle(src.p(), dst.p(), int(rows)?, int(k / 16)?) })?;
        Ok(dst)
    }
    pub fn pack_scales5(&self, src: &Buffer, rows: usize, k: usize) -> Result<PackedScales> {
        ensure!(
            rows > 0 && rows.is_multiple_of(8) && k > 0 && k.is_multiple_of(64),
            "invalid packed NVFP4 scale shape {rows}x{k}"
        );
        ensure!(src.bytes >= rows * (k / 16), "NVFP4 scales exceed buffer");
        let data = Buffer::new(PackedScales::data_bytes(rows, k))?;
        let bases = Buffer::new(rows)?;
        // SAFETY: reads `rows` x `k / 16` scales, checked above, and writes the two
        // parts, allocated for as many.
        check(unsafe { gl_pack_scales5(src.p(), data.p(), bases.p(), int(rows)?, int(k)?) })?;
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
        fits_nvfp4(w, s, (token + 1) * k).context("embedding token out of bounds")?;
        out.fits(k)?;
        // SAFETY: reads row `token` and writes `k` elements.
        check(unsafe { gl_embed(w.p(), s.p(), g, out.p(), int(token)?, int(k)?) })
    }
    pub fn project_attention(
        &self,
        x: &Buffer,
        matrices: [(&Buffer, &Buffer, &Buffer, f32); 4],
    ) -> Result<()> {
        let p = attention_projections(x, matrices, 1)?;
        // SAFETY: `attention_projections` checked all buffers for one row, and the
        // kernel takes its fixed shapes.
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
        // SAFETY: `attention_projections` checked all buffers for `n` rows.
        check(unsafe { gl_project_attention_rows(x.p(), p.as_ptr(), int(n)?) })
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
        fits_nvfp4(w, scales, m * k)?;
        let projection = Projection {
            weight: w.p(),
            scales: scales.p(),
            out: out.p(),
            global,
        };
        // SAFETY: the checks are the operands of an `m` x `n` product over `k`.
        check(unsafe { gl_gemm4_rows(&raw const projection, x.p(), int(m)?, int(n)?, int(k)?) })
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
        // SAFETY: the shape is fixed and checked above. The prefetch covers 56 MiB of
        // `up` and of `gate`, less than either valid size.
        check(unsafe { gl_decode_output(x.p(), &raw const projection, up.p(), gate.p()) })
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
        fits_nvfp4(w, s, m * k)?;
        // SAFETY: the checks are the operands of a product of `m` x `k` with one row.
        check(unsafe { gl_gemv4(w.p(), s.p(), g, x.p(), out.p(), int(m)?, int(k)?) })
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
            packed.bytes >= n * k / 2 && s.bytes >= swizzled_bytes(n, k),
            "activation buffers too small"
        );
        let (up, tiled_down) = if let Some((up, down)) = swiglu {
            up.fits(n * k)?;
            if let Some(tile) = down {
                ensure!(n == 1 && k == 19968, "invalid tiled SwiGLU prefetch");
                tile.validate()?;
                if let TiledDown::Radix15(w) = tile {
                    // SAFETY: one row of 19,968, for which the checks above hold, and
                    // `validate` checked the size of the weights that it prefetches.
                    return check(unsafe {
                        gl_swiglu_radix15(x.p(), up.p(), packed.p(), s.p(), g, w.p())
                    });
                }
            }
            (Some(up), down.map(TiledDown::weights))
        } else {
            (None, None)
        };
        // SAFETY: reads `n` x `k` elements of `x` and `up`, writes as many codes and
        // their swizzled scales. It prefetches `tiled_down` for the one row that
        // `validate` was called for.
        check(unsafe {
            gl_quant4(
                x.p(),
                packed.p(),
                s.p(),
                int(n)?,
                int(k)?,
                g,
                ptr(up),
                ptr(tiled_down),
            )
        })
    }
    /// Encodes rows, or their `SwiGLU` products with `up`, in the order in which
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
            packed.bytes >= n * k / 2 && s.bytes >= swizzled_bytes(n, k),
            "activation buffers too small"
        );
        // SAFETY: reads `n` x `k` elements of `x` and `up`, writes as many codes, in
        // whole tiles of 16 rows, and their swizzled scales.
        check(unsafe { gl_quant4_tiled(x.p(), ptr(up), packed.p(), s.p(), int(n)?, int(k)?, g) })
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
        let x = x.at(first * k, n * k)?;
        ensure!(inverse.bytes >= n * 4, "missing term scales");
        fits_terms(packed, scales, n, k)?;
        // SAFETY: reads `n` rows from `x` on and writes `n` inverses and the rows that
        // `fits_terms` counts.
        check(unsafe { gl_quant4_terms(x, packed.p(), scales.p(), inverse.p(), int(n)?, int(k)?) })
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
        let mut counts = [0; N];
        for ((w, s, _, rows, out), count) in m.into_iter().zip(&mut counts) {
            out.fits(rows * n)?;
            // The kernel writes the products of eight rows at a time.
            ensure!(
                rows.is_multiple_of(8),
                "term products need a multiple of 8 rows, not {rows}"
            );
            ensure!(
                w.bytes >= rows * k / 2 && s.bytes >= swizzled_bytes(rows, k),
                "invalid NVFP4 matrix"
            );
            *count = int(rows)?;
        }
        let w = m.map(|(w, ..)| w.p().cast_const());
        let s = m.map(|(_, s, ..)| s.p().cast_const());
        let alpha = m.map(|(_, _, g, ..)| g);
        let out = m.map(|(.., out)| out.p());
        // SAFETY: the arrays have `N` entries, the number of parts. `fits_terms`
        // checked the activations, and the loop the operands of each part.
        check(unsafe {
            gl_multiply_terms(
                self.ctx.as_ptr(),
                w.as_ptr(),
                s.as_ptr(),
                alpha.as_ptr(),
                counts.as_ptr(),
                out.as_ptr(),
                int(N)?,
                packed.p(),
                scales.p(),
                inverse.p(),
                int(n)?,
                int(k)?,
            )
        })
    }
    /// Encodes the `SwiGLU` product of `n` rows with the up and the gate matrix of
    /// `m` x `k`, given as weights, swizzled scales and global scale. The same as
    /// two `matmul4` and `quant4` with the global scale `g`, for long passes.
    pub fn prefill_gate_up(
        &self,
        matrices: [(&Buffer, &Buffer, f32); 2],
        [x, xs]: [&Buffer; 2],
        [codes, scales]: [&Buffer; 2],
        g: f32,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        for (w, ws, _) in matrices {
            fits_product(w, ws, m, k)?;
        }
        fits_product(x, xs, n, k)?;
        fits_product(codes, scales, n, m)?;
        ensure!(
            m.is_multiple_of(128) && k.is_multiple_of(128) && g > 0.0 && g.is_finite(),
            "invalid feed-forward product"
        );
        // SAFETY: the checks are the operands of two `m` x `n` products over `k`, and
        // the codes and swizzled scales of `n` rows of `m`.
        check(unsafe {
            gl_prefill_gate_up(
                self.ctx.as_ptr(),
                matrices.map(|(w, ..)| w.p().cast_const()).as_ptr(),
                matrices.map(|(_, ws, _)| ws.p().cast_const()).as_ptr(),
                matrices.map(|(.., alpha)| alpha).as_ptr(),
                x.p(),
                xs.p(),
                codes.p(),
                scales.p(),
                g,
                int(m)?,
                int(n)?,
                int(k)?,
            )
        })
    }
    /// `matmul4` for what `prefill_gate_up` encoded.
    pub fn prefill_down(
        &self,
        (w, ws, alpha): (&Buffer, &Buffer, f32),
        [x, xs]: [&Buffer; 2],
        out: &Buffer,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        out.fits(m * n)?;
        fits_product(w, ws, m, k)?;
        fits_product(x, xs, n, k)?;
        ensure!(k.is_multiple_of(128), "invalid feed-forward product");
        // SAFETY: the checks are the operands of an `m` x `n` product over `k`.
        check(unsafe {
            gl_prefill_down(
                self.ctx.as_ptr(),
                w.p(),
                ws.p(),
                alpha,
                x.p(),
                xs.p(),
                out.p(),
                int(m)?,
                int(n)?,
                int(k)?,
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
        fits_product(w, ws, m, k)?;
        fits_product(x, xs, n, k)?;
        // SAFETY: the checks are the operands of an `m` x `n` product over `k`, with
        // scales padded as cuBLASLt reads them.
        check(unsafe {
            gl_matmul4(
                self.ctx.as_ptr(),
                w.p(),
                ws.p(),
                x.p(),
                xs.p(),
                out.p(),
                int(m)?,
                int(n)?,
                int(k)?,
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
        ensure!(
            packed.holds(m, k)
                && swizzled.bytes >= swizzled_bytes(m, k)
                && xs.bytes >= swizzled_bytes(1, k),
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
            // SAFETY: the shape is fixed and checked above, `tile` has the size of its
            // layout, and the prefetch takes the first 9 MiB of a whole query matrix.
            return check(unsafe { launch(&raw const tiled_proj, x.p(), xs.p(), ptr(next_q)) });
        }
        // SAFETY: the checks are the operands of a product of `m` x `k` with one row.
        check(unsafe { gl_matmul4_packed(&raw const proj, x.p(), xs.p(), int(m)?, int(k)?) })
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
                && ws.bytes >= swizzled_bytes(M, K)
                && packed.is_none_or(|p| p.holds(M, K))
                && x.bytes >= n * K / 2
                && xs.bytes >= swizzled_bytes(n, K),
            "invalid tiled down shape or buffers"
        );
        let (deltas, bases) = packed.map(|p| (&p.data, &p.bases)).unzip();
        // SAFETY: the checks are the operands of `n` rows by the `M` x `K` matrix.
        // Without `packed` the kernel reads the scales in `ws` only.
        check(unsafe {
            gl_mlp_down_rows(
                w.p(),
                ws.p(),
                ptr(deltas),
                ptr(bases),
                x.p(),
                xs.p(),
                out.p(),
                int(n)?,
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
        ensure!(
            x.bytes >= n * k / 2 && xs.bytes >= swizzled_bytes(n, k),
            "invalid FP4 activation buffers"
        );
        for (w, packed, swizzled, out, _) in &matrices {
            out.fits(m * n)?;
            ensure!(
                w.bytes >= m * k / 2
                    && packed.holds(m, k)
                    && swizzled.bytes >= swizzled_bytes(m, k),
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
        // SAFETY: `projs` has the two matrices, whose operands the loop checked for `n`
        // rows.
        check(unsafe {
            gl_mlp_gate_up_packed(projs.as_ptr(), x.p(), xs.p(), int(m)?, int(n)?, int(k)?)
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
            // SAFETY: `rows` rows of 6,656 of `x`, `residual` and `next`, and one of
            // either gain. The prefetch stays below 51 MiB of `up`, less than either
            // valid size.
            return check(unsafe {
                gl_residual_norm(
                    x.p(),
                    w.p(),
                    residual.p(),
                    int(rows)?,
                    eps,
                    gain.p(),
                    next.p(),
                    next_eps,
                    ptr(up),
                    before_attention,
                )
            });
        }
        // SAFETY: `rows` rows of 6,656 of `x` and `residual`, and one of `w`.
        check(unsafe { gl_post_norm(x.p(), w.p(), residual.p(), int(rows)?, eps) })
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
        // SAFETY: `rows` x `width` elements of `x` and `out`, and `width` of the gain
        // and the bias where there is one.
        check(unsafe {
            gl_norm(
                x.p(),
                ptr(w),
                ptr(bias),
                out.p(),
                int(rows)?,
                int(width)?,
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
        // SAFETY: `n` elements of each. Without `b` the kernel takes zeros.
        check(unsafe { gl_element(a.p(), ptr(b), out.p(), int(n)?, mode, scale) })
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
        let [pos, rows] = positions(pos, rows)?;
        // SAFETY: `rows` rows of `q`, `k` and `v`, and rings of `ring.slots` rows, in
        // which the kernel wraps positions. C has copied the tree on return, and
        // refuses more rows than one describes.
        check(unsafe {
            gl_prepare_tree_qk(
                q.p(),
                k.p(),
                v.p(),
                kc.p(),
                vc.p(),
                rows,
                int(qh)?,
                int(kvh)?,
                pos,
                int(ring.slots)?,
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
        lanes: &[AttentionLane<'_>],
        (qh, kvh, dim): (usize, usize, usize),
        (eps, theta, multiplier): (f32, f32, f32),
    ) -> Result<()> {
        ensure!(
            (qh, kvh, dim) == (32, 2, 128),
            "unsupported attention dimensions"
        );
        let rows = lanes.iter().map(|l| l.rows).sum::<usize>();
        // The partial sums of all lanes share the `CA_PARTIAL` bytes of the kernels,
        // `CA_RECORD` for each head of a row.
        ensure!(rows <= (128 << 20) / (32 * 520), "too many rows in a pass");
        for x in [q, gate, out] {
            x.fits(rows * qh * dim)?;
        }
        for x in [k, v] {
            x.fits(rows * kvh * dim)?;
        }
        let raw = lanes.iter().map(|l| {
            ensure!(l.cache.holds(l.pos, l.rows), "chunk exceeds KV ring");
            let [pos, rows] = positions(l.pos, l.rows)?;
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
                pos,
                rows,
                capacity: int(ring.slots)?,
                window: int(ring.window)?,
            })
        });
        let raw = raw.collect::<Result<Vec<_>>>()?;
        // SAFETY: the lanes share `rows` rows of the five buffers, and each has the
        // ring that was checked for it. C refuses more tiles than a cache has codes
        // for, and `holds` more positions than it has pages for. The codes are in a
        // `Cell`, so C may change them.
        check(unsafe {
            gl_lane_attention(
                self.ctx.as_ptr(),
                q.p(),
                k.p(),
                v.p(),
                gate.p(),
                out.p(),
                raw.as_ptr(),
                int(raw.len())?,
                eps,
                theta,
                multiplier,
            )
        })
    }
    /// Bytes that `decode_attention` needs, more than a buffer can have for heads that
    /// the kernels cannot count.
    pub fn attention_workspace(qh: usize) -> usize {
        int(qh).map_or(usize::MAX, |qh| gl_attention_workspace(qh))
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
        let [pos, _] = positions(pos, 1)?;
        // SAFETY: one row of each operand, rings of `ring.slots` rows, in which the
        // kernel wraps positions, and the workspace that C asks for.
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
                pos,
                int(ring.slots)?,
                int(ring.window)?,
                int(qh)?,
                int(kvh)?,
                int(dim)?,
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
        mode: i32,
        g: f32,
    ) -> Result<()> {
        out.fits(n)?;
        match mode {
            0 => fits_nvfp4(w, s, n)?,
            1 => ensure!(
                w.bytes >= n && s.bytes >= n.div_ceil(32),
                "invalid MXFP8 matrix"
            ),
            _ => bail!("unknown matrix format {mode}"),
        }
        // SAFETY: reads `n` values with their scales and writes `n` elements.
        check(unsafe { gl_dequant(w.p(), s.p(), out.p(), n, mode, g) })
    }
    pub fn copy(
        &self,
        src: &Buffer,
        src_offset: usize,
        dst: &Buffer,
        dst_offset: usize,
        n: usize,
    ) -> Result<()> {
        let (from, to) = (src.at(src_offset, n)?, dst.at(dst_offset, n)?);
        // SAFETY: `at` checked `n` elements at both.
        check(unsafe { gl_copy(to, from, n * 2) })
    }
    /// `copy_aside` copies what the work queued up to here leaves behind.
    pub fn open_aside(&self) -> Result<()> {
        check(gl_open_aside())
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
        let (from, to) = (src.at(src_offset, n)?, dst.at(dst_offset, n)?);
        self.aside.set(Aside::Queued);
        // SAFETY: `at` checked `n` elements at both.
        check(unsafe { gl_copy_aside(to, from, n * 2) })
    }
    /// Holds back all that is queued from here on until those copies are done.
    pub fn wait_aside(&self) -> Result<()> {
        if self.aside.replace(Aside::Done) != Aside::Done {
            check(gl_wait_aside())?;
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
    /// Embeds the ids in `tokens`, which must be below the rows of `w`: only the GPU
    /// knows them, and it does not check them.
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
        fits_nvfp4(w, s, k)?;
        ensure!(s.bytes >= w.bytes / 8, "embedding rows without scales");
        // SAFETY: reads `rows` ids and writes as many rows. That the ids are rows of
        // `w` is up to the caller.
        check(unsafe { gl_embed_rows(w.p(), s.p(), g, out.p(), tokens.p(), int(rows)?, int(k)?) })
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
        let x = x.at(first * heads * dim, rows * heads * dim)?;
        let [pos, rows] = positions(pos, rows)?;
        // SAFETY: rotates the `rows` x `heads` x `dim` elements that `at` checked, in
        // place.
        check(unsafe { gl_rope_rows(x, rows, int(heads)?, int(dim)?, pos, theta, mult) })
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
        let [pos, rows] = positions(pos, rows)?;
        // SAFETY: `rows` rows of `k` and `v`, and rings of `cap` rows, in which the
        // kernel wraps positions.
        check(unsafe {
            gl_cache_rows(
                k.p(),
                v.p(),
                kc.p(),
                vc.p(),
                pos,
                rows,
                int(cap)?,
                int(width)?,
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
        ensure!(
            dim == 128 && kvh > 0 && qh >= kvh && qh.is_multiple_of(kvh),
            "unsupported attention dimensions"
        );
        ensure!(
            (cache.is_paged() || ring.valid()) && cache.holds(pos, rows),
            "invalid KV ring"
        );
        for x in [q, gate, out] {
            x.fits(rows * qh * dim)?;
        }
        k.fits(rows * kvh * dim)?;
        v.fits(rows * kvh * dim)?;
        let [kc, vc] = cache.buffers(Access::Read);
        kc.fits(ring.slots * kvh * dim)?;
        vc.fits(ring.slots * kvh * dim)?;
        let [pos, rows] = positions(pos, rows)?;
        // SAFETY: `rows` rows of the five buffers, and rings of `ring.slots` rows, in
        // which the kernel wraps positions. `holds` checked that the cache has pages
        // for them. The codes are in a `Cell`, so C may change them.
        check(unsafe {
            gl_tree_attention(
                q.p(),
                k.p(),
                v.p(),
                kc.p(),
                vc.p(),
                out.p(),
                pos,
                rows,
                int(ring.slots)?,
                int(ring.window)?,
                int(qh)?,
                int(kvh)?,
                int(dim)?,
                self.ctx.as_ptr(),
                gate.p(),
                tree.map_or(std::ptr::null(), std::ptr::from_ref),
                cache.codes(),
            )
        })
    }
    /// Encodes `rows` keys and values from `pos` on for later passes, as
    /// `prefill_attention` over them would. `prepare_qk` has written them to `cache`.
    pub fn encode_history(
        &self,
        k: &Buffer,
        v: &Buffer,
        cache: &KvCache,
        pos: usize,
        rows: usize,
        width: usize,
    ) -> Result<()> {
        let ring = cache.ring();
        ensure!(
            cache.is_paged() && cache.holds(pos, rows),
            "invalid KV ring"
        );
        k.fits(rows * width)?;
        v.fits(rows * width)?;
        let [kc, vc] = cache.buffers(Access::Read);
        kc.fits(ring.slots * width)?;
        vc.fits(ring.slots * width)?;
        let [pos, rows] = positions(pos, rows)?;
        // SAFETY: `rows` rows of `k` and `v`, and rings of `ring.slots` rows, in which
        // the kernel wraps positions. `holds` checked that the cache has pages for
        // them. The codes are in a `Cell`, so C may change them.
        check(unsafe {
            gl_encode_history(
                k.p(),
                v.p(),
                kc.p(),
                vc.p(),
                pos,
                rows,
                int(ring.slots)?,
                int(ring.window)?,
                self.ctx.as_ptr(),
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
        ensure!(kept.is_sorted_by(|a, b| a < b), "kept rows must ascend");
        let [pos, _] = positions(pos, kept.last().map_or(0, |row| row + 1))?;
        for (buffer, slots) in buffers {
            ensure!(
                kept.iter().all(|row| row < slots),
                "kept row outside buffer"
            );
            buffer.fits(slots * width)?;
        }
        let pointers: Vec<_> = buffers.iter().map(|(b, _)| b.p()).collect();
        let slots = buffers.iter().map(|&(_, slots)| int(slots));
        let slots = slots.collect::<Result<Vec<_>>>()?;
        let kept = kept.iter().map(|&row| u8::try_from(row));
        let kept = kept
            .collect::<Result<Vec<_>, _>>()
            .context("kept row outside a pass")?;
        // SAFETY: the arrays have an entry for each buffer and each kept row. The
        // kernel wraps rows in the slots that were checked for each buffer.
        check(unsafe {
            gl_keep_rows(
                pointers.as_ptr(),
                slots.as_ptr(),
                int(buffers.len())?,
                pos,
                int(width)?,
                kept.as_ptr(),
                int(kept.len())?,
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
        // SAFETY: reads `width` logits and writes one id. The slot is one of two.
        check(unsafe {
            gl_argmax(
                self.ctx.as_ptr(),
                logits.p(),
                id.p(),
                int(width)?,
                int(step % 2)?,
            )
        })
    }
    pub fn wait_argmax(&self, step: usize, width: usize) -> Result<u32> {
        let mut token = 0;
        // SAFETY: writes one id, to `token`. The slot is one of two.
        check(unsafe { gl_wait_argmax(self.ctx.as_ptr(), int(step % 2)?, &raw mut token) })?;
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
        // SAFETY: reads `rows` x `vocab` logits. C has written 64 candidates a row on
        // return, which `ranked` has room for.
        check(unsafe {
            gl_top64(
                self.ctx.as_ptr(),
                logits.p(),
                int(vocab)?,
                int(rows)?,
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
        let x = x.at(first * k, n * k)?;
        logits.fits(n * m)?;
        fits_nvfp4(w, s, m * k)?;
        // SAFETY: `n` rows of `x` from there on, the `m` x `k` matrix, and `n` rows of
        // `m` logits.
        check(unsafe { gl_head_rows(w.p(), s.p(), g, x, logits.p(), int(m)?, int(k)?, int(n)?) })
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
        let from = src.at(src_offset, (rows - 1) * src_stride + n)?;
        let to = dst.at(dst_offset, (rows - 1) * dst_stride + n)?;
        // SAFETY: `at` checked both from the first run to the end of the last.
        check(unsafe { gl_copy_strided(to, dst_stride * 2, from, src_stride * 2, n * 2, rows) })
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
        // SAFETY: the checks are the operands of an `m` x `n` product over `k`.
        check(unsafe {
            gl_matmul16(
                self.ctx.as_ptr(),
                w.p(),
                x.p(),
                out.p(),
                int(m)?,
                int(n)?,
                int(k)?,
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
        // SAFETY: from `gl_init`, and nothing uses it after this.
        unsafe { gl_destroy(self.ctx.as_ptr()) }
    }
}

pub fn self_test() -> Result<()> {
    let gpu = Gpu::new()?;
    let (m, n, k) = (256, 16, 128);
    let weights = (0..m * k / 2)
        .map(|i| u8::try_from((i % 16) | ((i / 13 % 16) << 4)))
        .collect::<Result<Vec<_>, _>>()?;
    let scales = (0..m * k / 16)
        .map(|i| u8::try_from(0x28 + i % 24))
        .collect::<Result<Vec<_>, _>>()?;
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
        let mant = f32::from(v & 7);
        if exp == 0 {
            mant * 2f32.powi(-9)
        } else {
            (1. + mant / 8.) * 2f32.powi(i32::from(exp) - 7)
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

// Nibble scales: a second lossless layout of the 19968x6656 gate and up weight
// scales for n=1 decode, streaming 4.3 MB per matrix instead of 5.2 MB of
// packed 5-bit scales. A 15-code window misses about 1% of real codes,
// so every address stays static and outliers live in a per-block side record:
//
//   body  u16 [rows/8][104][8]  one 16-byte tile per warp step, four 4-bit
//                               scales per row. Nibble n < 15 is code
//                               base[row] + n; 15 is an escape
//   side  u8  [rows/8][64]      per 8-row block:
//                                 [0, 8)   base per row, at most 240
//                                 [8, 20)  first escape index of each warp,
//                                          saturated at 255
//                                 [20, 64) 88 escape nibbles in warp, tile,
//                                          row, column order
//
// An escape nibble x < 6 is code base - 6 + x and 6 <= x < 15 is
// base + 9 + x, so codes in [base - 6, base + 24) cost 4 more bits. x = 15,
// and escapes past the side record's capacity, read the row's swizzled scale
// word, which prefill keeps. Every E4M3 code round-trips.
//
// The MMA sequence and warp-order reduction match mlp_mma_p5_gate_up_6656, so
// outputs are bit-identical to the packed 5-bit path.
namespace nibble {
constexpr unsigned full = 0xffffffffu;
constexpr int K = 6656, Warps = 12, Iters = K / 64, Blocks = K / 16;
constexpr int Side = 64, Words = Side / 4, Header = 8 + Warps;
constexpr int Capacity = 2 * (Side - Header);
constexpr int Low = 6, MaxBase = 240;
static_assert(Words <= 32 && Capacity <= 255);

__host__ __device__ constexpr unsigned escape_nibble(int d) {
  return d >= -Low && d < 0 ? unsigned(d + Low)
         : d >= 15 && d < 30 - Low ? unsigned(d - 15 + Low)
                                   : 15u;
}

struct Tile {
  unsigned sw, fallback, fallback_mask;
  bool any_fallback;
  __device__ __forceinline__ unsigned word() const {
    return any_fallback ? (sw & ~fallback_mask) | (fallback & fallback_mask)
                        : sw;
  }
};

__device__ __forceinline__ unsigned lanemask_lt() {
  unsigned m;
  asm("mov.u32 %0, %%lanemask_lt;" : "=r"(m));
  return m;
}

// Lane l < 16 holds side word l of the warp's 8-row block.
struct Decoder {
  unsigned side, base, base4;
  int esc;

  __device__ __forceinline__ void init(int warp, int row) {
    unsigned bw = __shfl_sync(full, side, row >> 2);
    base = (bw >> (8 * (row & 3))) & 0xFFu;
    base4 = base * 0x01010101u;
    unsigned sw = __shfl_sync(full, side, 2 + (warp >> 2));
    esc = int((sw >> (8 * (warp & 3))) & 0xFFu);
  }

  __device__ __forceinline__ Tile decode(unsigned u, const unsigned *swz_row,
                                         int i, int lane, int col) {
    unsigned t = __byte_perm(u, u >> 4, 0x5140) & 0x0F0F0F0Fu;
    unsigned escapes = (t + 0x01010101u) & 0x10101010u;
    Tile d{t + base4, 0u, 0u, false};
    unsigned m = __ballot_sync(full, (escapes >> (8 * col + 4)) & 1u);
    if (m) {
      bool e = (m >> lane) & 1u;
      int k = esc + __popc(m & lanemask_lt());
      esc += __popc(m);
      int nib = 2 * Header + k;
      unsigned wv = __shfl_sync(full, side, (nib >> 3) & 31);
      unsigned x = (wv >> (4 * (nib & 7))) & 15u;
      bool fb = e && (k >= Capacity || x == 15u);
      unsigned code = (base + x + (x < Low ? 0u - Low : 15u - Low)) & 0xFFu;
      unsigned mine = (e && !fb) ? code << (8 * col) : 0u;
      mine |= __shfl_xor_sync(full, mine, 1);
      mine |= __shfl_xor_sync(full, mine, 2);
      d.sw = (d.sw & ~((escapes >> 4) * 0xFFu)) | mine;
      unsigned mf = __ballot_sync(full, fb);
      if (mf) {
        unsigned rf = (mf >> (lane & ~3)) & 15u;
        d.fallback_mask = ((rf * 0x00204081u) & 0x01010101u) * 0xFFu;
        if (rf)
          d.fallback = __ldg(swz_row + size_t(i) * 128);
        d.any_fallback = true;
      }
    }
    return d;
  }
};
} // namespace nibble

struct NibbleMlp {
  const unsigned *w;
  const unsigned short *body;
  const unsigned *side;
  const unsigned *swizzled;
  bf16 *out;
  float alpha;
};

// One weight step in flight beyond the current MMA, with the same weight
// sector exchange as mlp_mma_p5_accum_d2.
__device__ __forceinline__ void mlp_mma_n4_accum(int blk, const NibbleMlp &m,
                                                 const unsigned *__restrict__ x,
                                                 const unsigned *__restrict__ xs,
                                                 float &a, float &b) {
  using namespace nibble;
  int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  int row = lane >> 2, col = lane & 3;
  int abs_row = blk * 8 + row;
  int n = (Iters - warp + Warps - 1) / Warps;

  const unsigned *wp = m.w + size_t(abs_row & ~2) * (K / 8) + warp * 8 + col +
                       ((row & 2) ? 4 : 0);
  const unsigned short *up = m.body + (size_t(blk) * Iters + warp) * 8 + row;
  const unsigned *swz_row = m.swizzled + scale_idx(abs_row, 0, Blocks) / 4;
  const unsigned *vp = x + warp * 8 + col;
  const unsigned *xsp = xs + warp * 128;

  Decoder st;
  st.side = lane < Words ? __ldg(m.side + size_t(blk) * Words + lane) : 0u;

  unsigned p0 = __ldcs(wp), p4 = __ldcs(wp + 2 * (K / 8));
  unsigned short u = __ldcs(up);
  await_prerequisites();

  a = 0;
  b = 0;
  float c = 0, d = 0;
  auto step = [&](int s, bool first) {
    unsigned np0 = p0, np4 = p4;
    unsigned short nu = u;
    if (s + 1 < n) {
      np0 = __ldcs(wp + (s + 1) * Warps * 8);
      np4 = __ldcs(wp + (s + 1) * Warps * 8 + 2 * (K / 8));
      nu = __ldcs(up + (s + 1) * Warps * 8);
    }
    if (first)
      st.init(warp, row);
    Tile cur = st.decode(u, swz_row, warp + s * Warps, lane, col);
    unsigned v0 = __ldg(vp + s * Warps * 8);
    unsigned v4 = __ldg(vp + s * Warps * 8 + 4);
    unsigned sx = __ldg(xsp + s * Warps * 128);
    unsigned sw = cur.word();
    unsigned exchanged = __shfl_xor_sync(full, (lane & 8) ? p0 : p4, 8);
    mma_n1_step(a, b, c, d, v0, v4, (lane & 8) ? exchanged : p0,
                (lane & 8) ? p4 : exchanged, sx, sw);
    p0 = np0;
    p4 = np4;
    u = nu;
  };
  step(0, true);
#pragma unroll 1
  for (int s = 1; s < n; s++)
    step(s, false);
}

__global__ void __launch_bounds__(12 * 32, 4)
    mlp_mma_n4_gate_up_6656(NibbleMlp m0, NibbleMlp m1,
                            const unsigned *__restrict__ x,
                            const unsigned *__restrict__ xs) {
  NibbleMlp m = blockIdx.y == 0 ? m0 : m1;
  float a, b;
  mlp_mma_n4_accum(blockIdx.x, m, x, xs, a, b);
  mlp_mma_n1_reduce<nibble::Warps>(blockIdx.x, a, b, m.out, m.alpha);
}

// One block per eight rows. Reads the swizzled prefill scales, so the layout
// can be built after the row-major checkpoint scales are gone.
__global__ void __launch_bounds__(128)
    pack_nibble_scales(const uint8_t *__restrict__ swizzled,
                       unsigned short *__restrict__ body,
                       unsigned *__restrict__ side) {
  using namespace nibble;
  static_assert(Iters <= 128);
  int blk = blockIdx.x, t = threadIdx.x;
  __shared__ unsigned hist[8][256];
  __shared__ unsigned best[8];
  __shared__ unsigned record[Words];
  __shared__ int start[Iters];
  auto code = [&](int r, int c) {
    return int(swizzled[scale_idx(blk * 8 + r, c, Blocks)]);
  };

  for (int j = t; j < 8 * 256; j += blockDim.x)
    hist[j / 256][j % 256] = 0;
  if (t < 8)
    best[t] = 0;
  if (t < Words)
    record[t] = 0;
  __syncthreads();
  for (int j = t; j < 8 * Blocks; j += blockDim.x)
    atomicAdd(&hist[j / Blocks][code(j / Blocks, j % Blocks)], 1u);
  __syncthreads();
  // The base covering the most codes in [base, base + 15), ties to the
  // lowest base.
  for (int j = t; j < 8 * (MaxBase + 1); j += blockDim.x) {
    int r = j / (MaxBase + 1), b = j % (MaxBase + 1);
    unsigned count = 0;
    for (int d = 0; d < 15; d++)
      count += hist[r][b + d];
    atomicMax(&best[r], (count << 8) | unsigned(255 - b));
  }
  __syncthreads();
  int base[8];
#pragma unroll
  for (int r = 0; r < 8; r++)
    base[r] = 255 - int(best[r] & 0xFFu);

  // Thread t packs tile t.
  if (t < Iters) {
    int escapes = 0;
#pragma unroll
    for (int r = 0; r < 8; r++) {
      unsigned u = 0;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        int d = code(r, 4 * t + j) - base[r];
        bool escape = d < 0 || d >= 15;
        escapes += escape;
        u |= (escape ? 15u : unsigned(d)) << (4 * j);
      }
      body[(size_t(blk) * Iters + t) * 8 + r] = (unsigned short)u;
    }
    start[t] = escapes;
  }
  __syncthreads();
  if (t == 0) {
    auto bytes = reinterpret_cast<uint8_t *>(record);
    for (int r = 0; r < 8; r++)
      bytes[r] = uint8_t(base[r]);
    int total = 0;
    for (int w = 0; w < Warps; w++) {
      bytes[8 + w] = uint8_t(min(total, 255));
      for (int i = w; i < Iters; i += Warps) {
        int count = start[i];
        start[i] = total;
        total += count;
      }
    }
  }
  __syncthreads();
  if (t < Iters) {
    int e = start[t];
    for (int r = 0; r < 8; r++)
      for (int j = 0; j < 4; j++) {
        int d = code(r, 4 * t + j) - base[r];
        if (d >= 0 && d < 15)
          continue;
        if (e < Capacity) {
          int nib = 2 * Header + e;
          atomicOr(&record[nib >> 3], escape_nibble(d) << (4 * (nib & 7)));
        }
        e++;
      }
  }
  __syncthreads();
  if (t < Words)
    side[size_t(blk) * Words + t] = record[t];
}

extern "C" int gl_pack_nibble_scales(const void *swizzled, void *body,
                                     void *side, int rows) {
  if (rows <= 0 || rows % 8 != 0) {
    snprintf(error_text, sizeof(error_text), "invalid nibble scale rows %d",
             rows);
    return -1;
  }
  pack_nibble_scales<<<rows / 8, 128>>>((const uint8_t *)swizzled,
                                        (unsigned short *)body,
                                        (unsigned *)side);
  CU(cudaGetLastError());
  return 0;
}

extern "C" int gl_mlp_gate_up_nibble(const NibbleMlp *p, const void *x,
                                     const void *xs, int rows) {
  if (rows <= 0 || rows % 8 != 0) {
    snprintf(error_text, sizeof(error_text), "invalid nibble gate/up rows %d",
             rows);
    return -1;
  }
  CU(launch_after(mlp_mma_n4_gate_up_6656, dim3(rows / 8, 2), 12 * 32, p[0],
                  p[1], static_cast<const unsigned *>(x),
                  static_cast<const unsigned *>(xs)));
  return 0;
}

// MMA A holds 16 tokens during verification. For single-token decode,
// broadcast the same row through registers and store only row zero.
// B reads eight 32-byte segments directly from the packed checkpoint.
template <int K, int Warps, bool Batch = false>
__global__ void
mlp_mma(const unsigned *__restrict__ w, const unsigned *__restrict__ ws,
        const unsigned *__restrict__ x, const unsigned *__restrict__ xs,
        bf16 *out, float alpha) {
  int t = threadIdx.x, warp = t / 32, row = (t % 32) / 4, col = t % 4;
  int first = blockIdx.x * 8;
  float a = 0, b = 0, c = 0, d = 0;
#pragma unroll 4
  for (int i = warp; i < K / 64; i += Warps) {
    const unsigned *p = w + (first + row) * (K / 8) + i * 8 + col;
    const unsigned *v = x + (Batch ? row * (K / 8) : 0) + i * 8 + col;
    unsigned sw = ws[scale_idx(first + row, i * 4, K / 16) / 4];
    unsigned sx =
        xs[scale_idx(Batch ? row + 8 * (col & 1) : 0, i * 4, K / 16) / 4];
    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale."
                 "scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, "
                 "{0,0}, %11, {0,0};"
                 : "+f"(a), "+f"(b), "+f"(c), "+f"(d)
                 : "r"(v[0]), "r"(v[Batch ? K : 0]), "r"(v[4]),
                   "r"(v[Batch ? K + 4 : 4]), "r"(p[0]), "r"(p[4]), "r"(sx),
                   "r"(sw));
  }
  constexpr int count = Batch ? 128 : 8;
  static_assert(Warps * 32 >= count);
  __shared__ float partial[Warps][count];
  if constexpr (Batch) {
    int idx = row * 8 + 2 * col;
    partial[warp][idx] = a;
    partial[warp][idx + 1] = b;
    partial[warp][idx + 64] = c;
    partial[warp][idx + 65] = d;
  } else if (row == 0) {
    partial[warp][2 * col] = a;
    partial[warp][2 * col + 1] = b;
  }
  __syncthreads();
  if (t < count) {
    float sum = 0;
#pragma unroll
    for (int j = 0; j < Warps; j++)
      sum += partial[j][t];
    out[(t / 8) * (gridDim.x * 8) + first + t % 8] = bf16(alpha * sum);
  }
}

// Lossless 5-bit per-row delta packing of NVFP4 weight scales for n=1 decode.
// Each 8-row x 4-scale MMA tile packs into five contiguous uint32 words
// (20 bytes vs 32 bytes scattered across four L2 sectors in swizzled layout).
// Sentinel 0xFFFFF falls back to the prefill swizzled scale buffer so every
// E4M3 code in [0, 255] reproduces bit-identical MMA operands.
struct PackedMlp {
  const unsigned *w;
  const unsigned *ws_packed;
  const uint8_t *ws_bases;
  const unsigned *ws_swizzled;
  bf16 *out;
  float alpha;
};

__global__ void pack_scales5_bases(const uint8_t *__restrict__ src,
                                   uint8_t *__restrict__ bases, int blocks) {
  int row = blockIdx.x, t = threadIdx.x;
  __shared__ unsigned hist[256];
  hist[t] = 0;
  hist[t + 128] = 0;
  __syncthreads();

  const uint8_t *rp = src + size_t(row) * blocks;
  for (int c = t; c < blocks; c += 128)
    atomicAdd(&hist[rp[c]], 1u);
  __syncthreads();

  // Base is clamped to <= 224 so base + 31 never overflows a byte.
  auto eval = [&](int b) -> uint64_t {
    unsigned cnt = 0;
#pragma unroll
    for (int d = 0; d < 32; d++)
      cnt += hist[b + d];
    unsigned top = hist[b + 31];
    unsigned inv_top = top < 0x0FFFFFFFu ? (0x0FFFFFFFu - top) : 0u;
    return (uint64_t(cnt) << 36) | (uint64_t(inv_top) << 8) | uint64_t(255 - b);
  };

  uint64_t best = eval(t);
  if (t + 128 <= 224) {
    best = max(best, eval(t + 128));
  }

  __shared__ uint64_t red[128];
  red[t] = best;
  __syncthreads();
  for (int s = 64; s > 0; s >>= 1) {
    if (t < s && red[t + s] > red[t])
      red[t] = red[t + s];
    __syncthreads();
  }
  if (t == 0)
    bases[row] = uint8_t(255 - (red[0] & 0xFFu));
}

__global__ void pack_scales5_tiles(const uint8_t *__restrict__ src,
                                   const uint8_t *__restrict__ bases,
                                   unsigned *__restrict__ dst, int rows,
                                   int blocks) {
  int k_tiles = blocks / 4;
  size_t tile = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = size_t(rows / 8) * k_tiles;
  if (tile >= total)
    return;

  int tm = int(tile / k_tiles);
  int tk = int(tile % k_tiles);
  int r0 = tm * 8;
  int b0 = tk * 4;

  unsigned v[8];
#pragma unroll
  for (int r = 0; r < 8; r++) {
    int base = int(bases[r0 + r]);
    const uint8_t *p = src + size_t(r0 + r) * blocks + b0;
    auto d0 = unsigned(int(p[0]) - base);
    auto d1 = unsigned(int(p[1]) - base);
    auto d2 = unsigned(int(p[2]) - base);
    auto d3 = unsigned(int(p[3]) - base);
    if ((d0 | d1 | d2 | d3) > 31u) {
      v[r] = 0xFFFFFu;
    } else {
      v[r] = d0 | (d1 << 5) | (d2 << 10) | (d3 << 15);
    }
  }

  unsigned *out = dst + tile * 5;
  out[0] = v[0] | (v[1] << 20);
  out[1] = (v[1] >> 12) | (v[2] << 8) | (v[3] << 28);
  out[2] = (v[3] >> 4) | (v[4] << 16);
  out[3] = (v[4] >> 16) | (v[5] << 4) | (v[6] << 24);
  out[4] = (v[6] >> 8) | (v[7] << 12);
}

__device__ __forceinline__ unsigned
decode_scales5(unsigned raw, int bit_pos, unsigned base_byte,
               const unsigned *__restrict__ ws_swizzled, int abs_row, int i,
               int blocks) {
  int w_idx = bit_pos >> 5;
  int w_hi = w_idx < 4 ? w_idx + 1 : 4;
  unsigned lo = __shfl_sync(0xffffffff, raw, w_idx);
  unsigned hi = __shfl_sync(0xffffffff, raw, w_hi);
  unsigned v20 = __funnelshift_r(lo, hi, bit_pos) & 0xFFFFFu;
  unsigned sw = ((v20 & 0x0000001Fu) | ((v20 << 3) & 0x00001F00u) |
                 ((v20 << 6) & 0x001F0000u) | ((v20 << 9) & 0x1F000000u)) +
                base_byte * 0x01010101u;
  if (__builtin_expect(v20 == 0xFFFFFu, 0)) {
    sw = ws_swizzled[scale_idx(abs_row, i * 4, blocks) / 4];
  }
  return sw;
}

__device__ __forceinline__ void mma_n1_step(float &a, float &b, float &c,
                                            float &d, unsigned v0, unsigned v4,
                                            unsigned p0, unsigned p4,
                                            unsigned sx, unsigned sw) {
  asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale."
               "scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, "
               "{0,0}, %11, {0,0};"
               : "+f"(a), "+f"(b), "+f"(c), "+f"(d)
               : "r"(v0), "r"(v0), "r"(v4), "r"(v4), "r"(p0), "r"(p4), "r"(sx),
                 "r"(sw));
}

template <int Warps>
__device__ __forceinline__ void mlp_mma_n1_reduce(int blk, float a, float b,
                                                  bf16 *out, float alpha) {
  int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  int row = lane >> 2, col = lane & 3;
  __shared__ float partial[Warps][8];
  if (row == 0) {
    partial[warp][2 * col] = a;
    partial[warp][2 * col + 1] = b;
  }
  __syncthreads();
  if (t < 8) {
    float sum = 0;
#pragma unroll
    for (int j = 0; j < Warps; j++)
      sum += partial[j][t];
    out[blk * 8 + t] = bf16(alpha * sum);
  }
}

// Software-pipelined 2-deep n=1 accumulator preserving mlp_mma's exact warp
// stride and FP32 accumulation order.
template <int K, int Warps>
__device__ __forceinline__ void
mlp_mma_p5_accum_d2(int blk, const unsigned *__restrict__ w,
                    const unsigned *__restrict__ ws_packed,
                    const uint8_t *__restrict__ ws_bases,
                    const unsigned *__restrict__ ws_swizzled,
                    const unsigned *__restrict__ x,
                    const unsigned *__restrict__ xs, float &a, float &b) {
  constexpr int ITERS = K / 64;
  constexpr int BLOCKS = K / 16;
  int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  int row = lane >> 2, col = lane & 3;
  int abs_row = blk * 8 + row;

  auto base_byte = unsigned(__ldg(ws_bases + abs_row));
  int bit_pos = row * 20;

  // Read four full sectors per instruction. Rows two apart share a
  // sector's worth of lanes, then exchange halves for the MMA layout.
  const unsigned *wp =
      w + size_t(abs_row & ~2) * (K / 8) + warp * 8 + col + ((row & 2) ? 4 : 0);
  const unsigned *sp = ws_packed + (size_t(blk) * ITERS + warp) * 5 + lane;
  const unsigned *vp = x + warp * 8 + col;
  const unsigned *xsp = xs + warp * 128;

  a = 0;
  b = 0;
  float c = 0, d = 0;

  unsigned p0 = __ldcs(wp);
  unsigned p4 = __ldcs(wp + 2 * (K / 8));
  unsigned raw = (lane < 5) ? __ldcs(sp) : 0u;

  await_prerequisites();
  int i = warp;
  for (; i + Warps < ITERS; i += Warps) {
    wp += Warps * 8;
    sp += Warps * 5;
    unsigned np0 = __ldcs(wp);
    unsigned np4 = __ldcs(wp + 2 * (K / 8));
    unsigned nraw = (lane < 5) ? __ldcs(sp) : 0u;

    unsigned v0 = __ldg(vp);
    unsigned v4 = __ldg(vp + 4);
    unsigned sx = __ldg(xsp);
    vp += Warps * 8;
    xsp += Warps * 128;

    unsigned sw = decode_scales5(raw, bit_pos, base_byte, ws_swizzled, abs_row,
                                 i, BLOCKS);
    unsigned exchanged = __shfl_xor_sync(0xffffffff, (lane & 8) ? p0 : p4, 8);
    mma_n1_step(a, b, c, d, v0, v4, (lane & 8) ? exchanged : p0,
                (lane & 8) ? p4 : exchanged, sx, sw);

    p0 = np0;
    p4 = np4;
    raw = nraw;
  }
  {
    unsigned v0 = __ldg(vp);
    unsigned v4 = __ldg(vp + 4);
    unsigned sx = __ldg(xsp);
    unsigned sw = decode_scales5(raw, bit_pos, base_byte, ws_swizzled, abs_row,
                                 i, BLOCKS);
    unsigned exchanged = __shfl_xor_sync(0xffffffff, (lane & 8) ? p0 : p4, 8);
    mma_n1_step(a, b, c, d, v0, v4, (lane & 8) ? exchanged : p0,
                (lane & 8) ? p4 : exchanged, sx, sw);
  }
}

__global__ void __launch_bounds__(12 * 32, 4)
    mlp_mma_p5_single_6656(PackedMlp m, const unsigned *__restrict__ x,
                           const unsigned *__restrict__ xs) {
  float a, b;
  mlp_mma_p5_accum_d2<6656, 12>(blockIdx.x, m.w, m.ws_packed, m.ws_bases,
                                m.ws_swizzled, x, xs, a, b);
  mlp_mma_n1_reduce<12>(blockIdx.x, a, b, m.out, m.alpha);
}

__global__ void __launch_bounds__(12 * 32, 4)
    mlp_mma_p5_gate_up_6656(PackedMlp m0, PackedMlp m1,
                            const unsigned *__restrict__ x,
                            const unsigned *__restrict__ xs) {
  float a, b;
  if (blockIdx.y == 0) {
    mlp_mma_p5_accum_d2<6656, 12>(blockIdx.x, m0.w, m0.ws_packed, m0.ws_bases,
                                  m0.ws_swizzled, x, xs, a, b);
    mlp_mma_n1_reduce<12>(blockIdx.x, a, b, m0.out, m0.alpha);
  } else {
    mlp_mma_p5_accum_d2<6656, 12>(blockIdx.x, m1.w, m1.ws_packed, m1.ws_bases,
                                  m1.ws_swizzled, x, xs, a, b);
    mlp_mma_n1_reduce<12>(blockIdx.x, a, b, m1.out, m1.alpha);
  }
}

// Neighboring blocks read the same 64-column slice from consecutive
// eight-row tiles. cuBLASLt still needs the checkpoint layout for prefill.
constexpr int down_width = 19968, down_rows = 6656, down_group = 64;
constexpr int down_tile_words = 8 * 64 / 8;
__device__ int down_tile(int b, int k, int row, int col) {
  int slice = (b / down_group) * (down_width / 64) + k;
  return (slice * down_group + b % down_group) * down_tile_words + row * 8 +
         col;
}
__global__ void tile_down(const unsigned *w, unsigned *out) {
  int b = blockIdx.x, k = blockIdx.y * 4 + (threadIdx.x >> 5);
  int r = (threadIdx.x >> 2) & 7, c = threadIdx.x & 3;
  int idx = (b * 8 + r) * (down_width / 8) + k * 8 + c;
  int t = down_tile(b, k, r, c);
  out[t] = w[idx];
  out[t + 4] = w[idx + 4];
}
extern "C" int gl_tile_down(const unsigned *w, unsigned *out) {
  tile_down<<<dim3(down_rows / 8, down_width / (64 * 4)), 128>>>(w, out);
  CU(cudaGetLastError());
  return 0;
}
// Down projection (6656x19968) has 832 blocks (~5 per SM on RTX 5090), leaving
// ample register headroom for a 3-deep ring-buffered pipeline including xs.
template <bool Tiled>
__device__ __forceinline__ unsigned down_activation(const unsigned *p) {
  if constexpr (!Tiled)
    return __ldg(p);
  // The tiled kernel overlaps SwiGLU. Keep activation reads after the
  // grid dependency wait even when weight reads are scheduled earlier.
  unsigned value;
  asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(value) : "l"(p) : "memory");
  return value;
}

template <int Chunks = 96>
__device__ __forceinline__ void prefetch_next_query(int blk,
                                                    const uint8_t *next_q) {
  // Seed L2 with the next layer's first query rows during the reduction.
  constexpr int bytes = 64 * 1024;
  static_assert(Chunks * bytes <= 4096 * 6656 / 2);
  if (blk < Chunks && threadIdx.x == 0 && next_q) {
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(
                     next_q + blk * bytes),
                 "r"(bytes));
  }
}

template <bool Tiled = false>
__global__ void __launch_bounds__(4 * 32, 5)
    mlp_mma_p5_down_19968(PackedMlp m, const unsigned *__restrict__ x,
                          const unsigned *__restrict__ xs,
                          const uint8_t *next_q) {
  constexpr int K = down_width;
  constexpr int Warps = 4;
  constexpr int ITERS = K / 64;
  constexpr int BLOCKS = K / 16;
  constexpr int STEPS = ITERS / Warps;
  static_assert(ITERS % Warps == 0 && STEPS % 3 == 0);

  int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  int row = lane >> 2, col = lane & 3;
  int blk = blockIdx.x;
  int abs_row = blk * 8 + row;

  auto base_byte = unsigned(__ldg(m.ws_bases + abs_row));
  int bit_pos = row * 20;

  constexpr int stride = Warps * (Tiled ? down_group * down_tile_words : 8);
  const unsigned *wp = m.w + (Tiled ? down_tile(blk, warp, row, col)
                                    : abs_row * (K / 8) + warp * 8 + col);
  const unsigned *sp = m.ws_packed + (size_t(blk) * ITERS + warp) * 5 + lane;
  const unsigned *vp = x + warp * 8 + col;
  const unsigned *xsp = xs + warp * 128;

  float a = 0, b = 0, c = 0, d = 0;

  unsigned p0[3], p4[3], raw[3], sx[3];
  p0[0] = __ldcs(wp);
  p4[0] = __ldcs(wp + 4);
  raw[0] = (lane < 5) ? __ldcs(sp) : 0u;
  await_prerequisites();
  sx[0] = down_activation<Tiled>(xsp);
  wp += stride;
  sp += Warps * 5;
  xsp += Warps * 128;

  p0[1] = __ldcs(wp);
  p4[1] = __ldcs(wp + 4);
  raw[1] = (lane < 5) ? __ldcs(sp) : 0u;
  sx[1] = down_activation<Tiled>(xsp);

  int i = warp;
#pragma unroll 1
  for (int s = 0; s < (STEPS / 3) - 1; s++) {
    wp += stride;
    sp += Warps * 5;
    xsp += Warps * 128;
    p0[2] = __ldcs(wp);
    p4[2] = __ldcs(wp + 4);
    raw[2] = (lane < 5) ? __ldcs(sp) : 0u;
    sx[2] = down_activation<Tiled>(xsp);
    {
      unsigned v0 = down_activation<Tiled>(vp),
               v4 = down_activation<Tiled>(vp + 4);
      vp += Warps * 8;
      unsigned sw = decode_scales5(raw[0], bit_pos, base_byte, m.ws_swizzled,
                                   abs_row, i, BLOCKS);
      mma_n1_step(a, b, c, d, v0, v4, p0[0], p4[0], sx[0], sw);
      i += Warps;
    }

    wp += stride;
    sp += Warps * 5;
    xsp += Warps * 128;
    p0[0] = __ldcs(wp);
    p4[0] = __ldcs(wp + 4);
    raw[0] = (lane < 5) ? __ldcs(sp) : 0u;
    sx[0] = down_activation<Tiled>(xsp);
    {
      unsigned v0 = down_activation<Tiled>(vp),
               v4 = down_activation<Tiled>(vp + 4);
      vp += Warps * 8;
      unsigned sw = decode_scales5(raw[1], bit_pos, base_byte, m.ws_swizzled,
                                   abs_row, i, BLOCKS);
      mma_n1_step(a, b, c, d, v0, v4, p0[1], p4[1], sx[1], sw);
      i += Warps;
    }

    wp += stride;
    sp += Warps * 5;
    xsp += Warps * 128;
    p0[1] = __ldcs(wp);
    p4[1] = __ldcs(wp + 4);
    raw[1] = (lane < 5) ? __ldcs(sp) : 0u;
    sx[1] = down_activation<Tiled>(xsp);
    {
      unsigned v0 = down_activation<Tiled>(vp),
               v4 = down_activation<Tiled>(vp + 4);
      vp += Warps * 8;
      unsigned sw = decode_scales5(raw[2], bit_pos, base_byte, m.ws_swizzled,
                                   abs_row, i, BLOCKS);
      mma_n1_step(a, b, c, d, v0, v4, p0[2], p4[2], sx[2], sw);
      i += Warps;
    }
  }
  {
    wp += stride;
    sp += Warps * 5;
    xsp += Warps * 128;
    p0[2] = __ldcs(wp);
    p4[2] = __ldcs(wp + 4);
    raw[2] = (lane < 5) ? __ldcs(sp) : 0u;
    sx[2] = down_activation<Tiled>(xsp);
    unsigned v0 = down_activation<Tiled>(vp),
             v4 = down_activation<Tiled>(vp + 4);
    vp += Warps * 8;
    unsigned sw = decode_scales5(raw[0], bit_pos, base_byte, m.ws_swizzled,
                                 abs_row, i, BLOCKS);
    mma_n1_step(a, b, c, d, v0, v4, p0[0], p4[0], sx[0], sw);
    i += Warps;
  }
  {
    unsigned v0 = down_activation<Tiled>(vp),
             v4 = down_activation<Tiled>(vp + 4);
    vp += Warps * 8;
    unsigned sw = decode_scales5(raw[1], bit_pos, base_byte, m.ws_swizzled,
                                 abs_row, i, BLOCKS);
    mma_n1_step(a, b, c, d, v0, v4, p0[1], p4[1], sx[1], sw);
    i += Warps;
  }
  {
    unsigned v0 = down_activation<Tiled>(vp),
             v4 = down_activation<Tiled>(vp + 4);
    unsigned sw = decode_scales5(raw[2], bit_pos, base_byte, m.ws_swizzled,
                                 abs_row, i, BLOCKS);
    mma_n1_step(a, b, c, d, v0, v4, p0[2], p4[2], sx[2], sw);
  }
  if constexpr (Tiled) {
    prefetch_next_query(blk, next_q);
  }
  mlp_mma_n1_reduce<Warps>(blk, a, b, m.out, m.alpha);
}

__device__ __forceinline__ unsigned
decode_scales5_row(unsigned raw, int bit_pos, unsigned base4,
                   const unsigned *__restrict__ ws_swiz_row, int i) {
  int w_idx = bit_pos >> 5;
  int w_hi = w_idx < 4 ? w_idx + 1 : 4;
  unsigned lo = __shfl_sync(0xffffffff, raw, w_idx);
  unsigned hi = __shfl_sync(0xffffffff, raw, w_hi);
  unsigned v20 = __funnelshift_r(lo, hi, bit_pos) & 0xFFFFFu;
  unsigned sw = ((v20 & 0x0000001Fu) | ((v20 << 3) & 0x00001F00u) |
                 ((v20 << 6) & 0x001F0000u) | ((v20 << 9) & 0x1F000000u)) +
                base4;
  if (__builtin_expect(v20 == 0xFFFFFu, 0)) {
    sw = ws_swiz_row[size_t(i) * 128];
  }
  return sw;
}

__device__ __forceinline__ void mma_n16_step(float &a, float &b, float &c,
                                             float &d, unsigned v0, unsigned v1,
                                             unsigned v2, unsigned v3,
                                             unsigned p0, unsigned p4,
                                             unsigned sx, unsigned sw) {
  asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale."
               "scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, "
               "{0,0}, %11, {0,0};"
               : "+f"(a), "+f"(b), "+f"(c), "+f"(d)
               : "r"(v0), "r"(v1), "r"(v2), "r"(v3), "r"(p0), "r"(p4), "r"(sx),
                 "r"(sw));
}

template <int M>
__device__ __forceinline__ void
mlp_mma_n16_reduce8(float (&partial)[8][128], int blk, int t, int warp, int row,
                    int col, float a, float b, float c, float d, bf16 *out,
                    float alpha) {
  int idx = row * 8 + 2 * col;
  *reinterpret_cast<float2 *>(&partial[warp][idx]) = make_float2(a, b);
  *reinterpret_cast<float2 *>(&partial[warp][idx + 64]) = make_float2(c, d);
  __syncthreads();
  if (t < 128) {
    float sum = 0;
#pragma unroll
    for (auto &part : partial)
      sum += part[t];
    out[(t >> 3) * M + blk * 8 + (t & 7)] = bf16(alpha * sum);
  }
}

// Kernels for a few rows, 16 to a tile, whose activations gl_quant4_tiled lays
// out. DRAM delivers a weight once for all of them. A block takes 16 weight
// rows so that it reads the activations half as often as with eight.
constexpr int row_warps = 8, row_groups = 2; // of eight weight rows a warp
template <int Tiles, int K> struct TiledRows {
  const uint4 *x;
  const unsigned *scales;
  uint4 v[Tiles];
  unsigned s[Tiles];
  __device__ __forceinline__ TiledRows(const uint4 *tiles,
                                       const unsigned *tile_scales, int warp,
                                       int lane)
      : x(tiles + warp * 32 + lane),
        scales(tile_scales + warp * 128 + (lane / 4 + 8 * (lane & 1)) * 4) {}
  __device__ __forceinline__ void load() {
#pragma unroll
    for (int i = 0; i < Tiles; i++) {
      v[i] = __ldg(x + i * (K / 2));
      s[i] = __ldg(scales + i % 2 * 64 + i / 2);
    }
    x += row_warps * 32;
    scales += row_warps * 128;
  }
  __device__ __forceinline__ void multiply(float (&acc)[Tiles][4], unsigned w0,
                                           unsigned w1, unsigned scale) const {
#pragma unroll
    for (int i = 0; i < Tiles; i++)
      mma_n16_step(acc[i][0], acc[i][1], acc[i][2], acc[i][3], v[i].x, v[i].y,
                   v[i].z, v[i].w, w0, w1, s[i], scale);
  }
};
template <int M, int Tiles>
__device__ __forceinline__ void
reduce_rows(const float (&acc)[row_groups][Tiles][4], bf16 *out, float alpha) {
  __shared__ float partial[row_warps][128];
  const int t = threadIdx.x, lane = t % 32;
#pragma unroll
  for (int g = 0; g < row_groups; g++)
#pragma unroll
    for (int i = 0; i < Tiles; i++) {
      if (g + i)
        __syncthreads();
      const auto &a = acc[g][i];
      mlp_mma_n16_reduce8<M>(partial, blockIdx.x * row_groups + g, t, t / 32,
                             lane / 4, lane % 4, a[0], a[1], a[2], a[3],
                             out + size_t(i) * 16 * M, alpha);
    }
}

template <int Tiles>
__global__ void __launch_bounds__(row_warps * 32, 3)
    mlp_gate_up_rows(PackedMlp m0, PackedMlp m1, const uint4 *__restrict__ x,
                     const unsigned *__restrict__ xs) {
  constexpr int M = 19968, K = 6656, steps = K / 64;
  const PackedMlp m = blockIdx.y == 0 ? m0 : m1;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int row = lane / 4, first = blockIdx.x * row_groups * 8 + row;
  unsigned bases[row_groups];
  const unsigned *swizzled[row_groups];
#pragma unroll
  for (int g = 0; g < row_groups; g++) {
    bases[g] = unsigned(__ldg(m.ws_bases + first + g * 8)) * 0x01010101u;
    swizzled[g] = m.ws_swizzled + scale_idx(first + g * 8, 0, K / 16) / 4;
  }
  // Read whole sectors, as in mlp_mma_p5_accum_d2.
  const unsigned *w = m.w + size_t(first & ~2) * (K / 8) + warp * 8 + lane % 4 +
                      ((row & 2) ? 4 : 0);
  const unsigned *ws =
      m.ws_packed + (size_t(blockIdx.x) * row_groups * steps + warp) * 5 + lane;
  TiledRows<Tiles, K> rows(x, xs, warp, lane);

  struct Weights {
    unsigned p0, p4, scales;
  } now[row_groups], next[row_groups];
  const auto load = [&](Weights(&to)[row_groups]) {
#pragma unroll
    for (int g = 0; g < row_groups; g++)
      to[g] = {__ldcs(w + g * K), __ldcs(w + g * K + 2 * (K / 8)),
               lane < 5 ? __ldcs(ws + g * steps * 5) : 0u};
    w += row_warps * 8;
    ws += row_warps * 5;
  };
  float acc[row_groups][Tiles][4]{};
  const auto step = [&](int i) {
    rows.load();
#pragma unroll
    for (int g = 0; g < row_groups; g++) {
      const auto [p0, p4, packed] = now[g];
      const unsigned scale =
          decode_scales5_row(packed, row * 20, bases[g], swizzled[g], i);
      const unsigned other =
          __shfl_xor_sync(0xffffffff, (lane & 8) ? p0 : p4, 8);
      rows.multiply(acc[g], (lane & 8) ? other : p0, (lane & 8) ? p4 : other,
                    scale);
    }
  };
  load(now);
  await_prerequisites();
  int i = warp;
  for (; i + row_warps < steps; i += row_warps) {
    load(next);
    step(i);
#pragma unroll
    for (int g = 0; g < row_groups; g++)
      now[g] = next[g];
  }
  step(i);
  reduce_rows<M>(acc, m.out, m.alpha);
}

// All 416 blocks run at once, three to an SM.
template <int Tiles, bool Packed>
__global__ void __launch_bounds__(row_warps * 32, 3)
    mlp_down_rows(PackedMlp m, const uint4 *__restrict__ x,
                  const unsigned *__restrict__ xs) {
  constexpr int M = down_rows, K = down_width, steps = K / 64;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int row = lane / 4, first = blockIdx.x * row_groups * 8 + row;
  // Read whole sectors, as in mlp_mma_p5_accum_d2.
  const unsigned *w = m.w + size_t(first & ~2) * (K / 8) + warp * 8 + lane % 4 +
                      ((row & 2) ? 4 : 0);
  const unsigned *swizzled[row_groups];
  unsigned bases[row_groups];
#pragma unroll
  for (int g = 0; g < row_groups; g++) {
    swizzled[g] = m.ws_swizzled + scale_idx(first + g * 8, 0, K / 16) / 4;
    if constexpr (Packed)
      bases[g] = unsigned(__ldg(m.ws_bases + first + g * 8)) * 0x01010101u;
  }
  const unsigned *packed =
      m.ws_packed + (size_t(blockIdx.x) * row_groups * steps + warp) * 5 + lane;
  TiledRows<Tiles, K> rows(x, xs, warp, lane);

  unsigned p0[row_groups], p4[row_groups], next[row_groups];
  const auto load = [&](int i) {
#pragma unroll
    for (int g = 0; g < row_groups; g++) {
      p0[g] = __ldcs(w + g * K);
      p4[g] = __ldcs(w + g * K + 2 * (K / 8));
      if constexpr (Packed)
        next[g] = lane < 5 ? __ldcs(packed + g * steps * 5) : 0u;
      else
        next[g] = __ldg(swizzled[g] + i * 128);
    }
    w += row_warps * 8;
    packed += row_warps * 5;
  };
  float acc[row_groups][Tiles][4]{};
  load(warp);
  for (int i = warp; i < steps; i += row_warps) {
    unsigned w0[row_groups], w1[row_groups], scale[row_groups];
#pragma unroll
    for (int g = 0; g < row_groups; g++) {
      const unsigned other =
          __shfl_xor_sync(0xffffffff, (lane & 8) ? p0[g] : p4[g], 8);
      w0[g] = (lane & 8) ? other : p0[g];
      w1[g] = (lane & 8) ? p4[g] : other;
      scale[g] = next[g];
    }
    if (i + row_warps < steps)
      load(i + row_warps);
    if constexpr (Packed)
#pragma unroll
      for (int g = 0; g < row_groups; g++)
        scale[g] =
            decode_scales5_row(scale[g], row * 20, bases[g], swizzled[g], i);
    rows.load();
#pragma unroll
    for (int g = 0; g < row_groups; g++)
      rows.multiply(acc[g], w0[g], w1[g], scale[g]);
  }
  reduce_rows<M>(acc, m.out, m.alpha);
}

#include <climits>

// DFlash2 drafter kernels. Included at the end of engine.cu, so it shares the
// error buffer, the CU macro and the FP4/FP8 decoders.

// W4A16 GEMM for short activation batches: out[n][m] = x[n][k] . W[m][k]^T.
// The NVFP4 weights are read once per 16*NT activation rows, expanded to BF16
// (the rounding gemv4 and the dense prefill path use) and multiplied on BF16
// Tensor Cores with FP32 accumulation. A block owns 16 output features; its
// four warps split K and are summed at the end.
constexpr int DG_WARPS = 4, DG_K = 64;

__device__ __forceinline__ void dg_cp_async_ca_16(void *dst, const void *src) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
               :
               : "r"(addr), "l"(src)
               : "memory");
}
__device__ __forceinline__ void dg_ldmatrix_x4(uint32_t &r0, uint32_t &r1,
                                               uint32_t &r2, uint32_t &r3,
                                               uint32_t smem_addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(smem_addr));
}
__device__ __forceinline__ void dg_ldmatrix_x2(uint32_t &r0, uint32_t &r1,
                                               uint32_t smem_addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(r0), "=r"(r1)
               : "r"(smem_addr));
}
__device__ __forceinline__ void dg_mma_m16n8k16_bf16(
    float &c0, float &c1, float &c2, float &c3, uint32_t a0, uint32_t a1,
    uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float2 dg_fp8x2_to_float2(uint16_t sc16) {
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(sc16));
  return __half22float2(*reinterpret_cast<const __half2 *>(&h2));
}
template <int B>
__device__ __forceinline__ uint32_t dg_dequant_byte_e2m1x2(uint32_t word,
                                                           float s) {
  uint32_t bf_raw;
  if constexpr (B == 0) {
    asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %1; "
        "cvt.rn.bf16x2.e2m1x2 %0, b0; }"
        : "=r"(bf_raw)
        : "r"(word));
  } else if constexpr (B == 1) {
    asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %1; "
        "cvt.rn.bf16x2.e2m1x2 %0, b1; }"
        : "=r"(bf_raw)
        : "r"(word));
  } else if constexpr (B == 2) {
    asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %1; "
        "cvt.rn.bf16x2.e2m1x2 %0, b2; }"
        : "=r"(bf_raw)
        : "r"(word));
  } else {
    asm("{ .reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %1; "
        "cvt.rn.bf16x2.e2m1x2 %0, b3; }"
        : "=r"(bf_raw)
        : "r"(word));
  }
  float q0 = __uint_as_float(bf_raw << 16);
  float q1 = __uint_as_float(bf_raw & 0xffff0000u);
  __nv_bfloat162 r = __floats2bfloat162_rn(q0 * s, q1 * s);
  return *reinterpret_cast<const uint32_t *>(&r);
}

// Transpose 16x64 packed NVFP4 weights (loaded as one uint4 per lane) across
// each 4-lane quad directly into m16n8k16 A-fragment byte order for d=0..3.
__device__ __forceinline__ void dg_transpose_w16x64(
    uint4 p, bool odd, bool hi2, uint32_t &r0_lo, uint32_t &r1_lo,
    uint32_t &r0_hi, uint32_t &r1_hi) {
  uint32_t even_lo = __byte_perm(p.x, p.z, 0x6420);
  uint32_t odd_lo = __byte_perm(p.x, p.z, 0x7531);
  uint32_t even_hi = __byte_perm(p.y, p.w, 0x6420);
  uint32_t odd_hi = __byte_perm(p.y, p.w, 0x7531);

  uint32_t peer_lo = __shfl_xor_sync(0xffffffff, odd ? even_lo : odd_lo, 1);
  uint32_t peer_hi = __shfl_xor_sync(0xffffffff, odd ? even_hi : odd_hi, 1);

  uint32_t h0_lo = odd ? peer_lo : even_lo;
  uint32_t h1_lo = odd ? odd_lo : peer_lo;
  uint32_t h0_hi = odd ? peer_hi : even_hi;
  uint32_t h1_hi = odd ? odd_hi : peer_hi;

  uint32_t lo_01 = __byte_perm(h0_lo, h1_lo, 0x6420);
  uint32_t lo_23 = __byte_perm(h0_lo, h1_lo, 0x7531);
  uint32_t hi_01 = __byte_perm(h0_hi, h1_hi, 0x6420);
  uint32_t hi_23 = __byte_perm(h0_hi, h1_hi, 0x7531);

  uint32_t peer2_lo = __shfl_xor_sync(0xffffffff, hi2 ? lo_01 : lo_23, 2);
  r0_lo = hi2 ? peer2_lo : lo_01;
  r1_lo = hi2 ? lo_23 : peer2_lo;

  uint32_t peer2_hi = __shfl_xor_sync(0xffffffff, hi2 ? hi_01 : hi_23, 2);
  r0_hi = hi2 ? peer2_hi : hi_01;
  r1_hi = hi2 ? hi_23 : peer2_hi;
}

template <int D, bool N8>
__device__ __forceinline__ void dg_mma_step(
    float acc0[4], float acc1[4], uint32_t r0_lo, uint32_t r1_lo,
    uint32_t r0_hi, uint32_t r1_hi, float sa, float sb, uint32_t xb,
    int ldm_c0) {
  uint32_t addr = xb + (((D << 1) ^ ldm_c0) << 4);
  uint32_t b0, b1, b2 = 0, b3 = 0;
  if constexpr (N8) {
    dg_ldmatrix_x2(b0, b1, addr);
  } else {
    dg_ldmatrix_x4(b0, b1, b2, b3, addr);
  }
  float s_src = (D & 1) ? sb : sa;
  constexpr int src0 = D >> 1;
  float s0 = __shfl_sync(0xffffffff, s_src, src0, 4);
  float s1 = __shfl_sync(0xffffffff, s_src, src0 + 2, 4);
  uint32_t a0 = dg_dequant_byte_e2m1x2<D>(r0_lo, s0);
  uint32_t a1 = dg_dequant_byte_e2m1x2<D>(r1_lo, s1);
  uint32_t a2 = dg_dequant_byte_e2m1x2<D>(r0_hi, s0);
  uint32_t a3 = dg_dequant_byte_e2m1x2<D>(r1_hi, s1);
  dg_mma_m16n8k16_bf16(acc0[0], acc0[1], acc0[2], acc0[3], a0, a1, a2, a3, b0,
                       b1);
  if constexpr (!N8) {
    dg_mma_m16n8k16_bf16(acc1[0], acc1[1], acc1[2], acc1[3], a0, a1, a2, a3, b2,
                         b3);
  }
}

struct DraftKv {
  Projection matrices[10];
};

// Register-MMA W4A16 GEMM for short batches (n <= 16). Preserves the exact
// 4-way K reduction, per-step HMMA.16816.F32.BF16 order and FP32 weight
// scaling of draft_gemm4 while sharing double-buffered activations across WM
// warp groups and MR output tiles per warp, keeping NVFP4 weights in registers.
template <int WM, int MR, bool N8, typename Out,
          bool Unroll2 = (WM != 2 || MR != 2)>
__device__ __forceinline__ void draft_gemm4_tile(const uint8_t *__restrict__ w,
                    const uint8_t *__restrict__ scales, float global,
                    const bf16 *__restrict__ x, Out *__restrict__ out, int m,
                    int n, int k) {
  constexpr int NR = N8 ? 8 : 16;
  constexpr int EP_STRIDE = 20;
  constexpr uint32_t X_STAGE_BYTES = sizeof(uint4) * DG_WARPS * NR * 8;
  union Shared {
    uint4 x_buf[2][DG_WARPS][NR][8];
    float sum[WM][DG_WARPS][NR][EP_STRIDE];
  };
  __shared__ __align__(32) Shared shared;

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int warp_k = warp_id & 3;
  const int warp_m = warp_id >> 2;
  const int local_tid = (warp_m << 5) | lane;

  const int group_id = lane >> 2;
  const int tid = lane & 3;
  const bool odd = (tid & 1) != 0;
  const bool hi2 = (tid & 2) != 0;
  const int load_row_off = group_id + (hi2 ? 8 : 0);
  const int load_half = tid & 1;

  const int m_base = (blockIdx.x * WM * MR + warp_m * MR) * 16;

  float acc0[MR][4];
  float acc1[MR][4];
#pragma unroll
  for (int mr = 0; mr < MR; mr++) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
      acc0[mr][i] = 0.0f;
      if constexpr (!N8)
        acc1[mr][i] = 0.0f;
    }
  }

  auto sync_k = [&]() {
    if constexpr (WM == 1) {
      __syncwarp();
    } else {
      int bar_id = warp_k + 1;
      asm volatile("bar.sync %0, %1;\n" : : "r"(bar_id), "n"(WM * 32)
                   : "memory");
    }
  };

  // Zero padded activation rows once in both stages so the loop only copies
  // active rows without per-iteration zero-fill predication.
#pragma unroll
  for (int idx = local_tid; idx < NR * 8; idx += WM * 32) {
    int r = idx >> 3;
    if (r >= n) {
      int c_swiz = (idx & 7) ^ (r & 7);
      shared.x_buf[0][warp_k][r][c_swiz] = make_uint4(0, 0, 0, 0);
      shared.x_buf[1][warp_k][r][c_swiz] = make_uint4(0, 0, 0, 0);
    }
  }

  auto issue_x = [&](int stage, int k0) {
#pragma unroll
    for (int idx = local_tid; idx < NR * 8; idx += WM * 32) {
      int r = idx >> 3;
      if (r < n) {
        int c = idx & 7;
        int c_swiz = c ^ (r & 7);
        dg_cp_async_ca_16(&shared.x_buf[stage][warp_k][r][c_swiz],
                          x + size_t(r) * k + k0 + c * 8);
      }
    }
    cp_async_commit();
  };

  const int ldm_r = N8 ? (lane & 7) : ((lane & 7) + ((lane >> 4) << 3));
  const int ldm_c0 = ((lane >> 3) & 1) ^ (lane & 7);
  const uint32_t x_smem_base0 = static_cast<uint32_t>(
      __cvta_generic_to_shared(&shared.x_buf[0][warp_k][ldm_r][0]));

  const size_t w_row_stride = size_t(k) >> 1;
  const size_t s_row_stride = size_t(k) >> 4;
  const uint8_t *w_ptr[MR];
  const uint8_t *s_ptr[MR];
  bool valid_m[MR];
#pragma unroll
  for (int mr = 0; mr < MR; mr++) {
    int m0 = m_base + mr * 16;
    valid_m[mr] = (m0 < m);
    size_t row = size_t(valid_m[mr] ? (m0 + load_row_off) : 0);
    w_ptr[mr] = w + row * w_row_stride +
                (size_t(warp_k) * DG_K + load_half * 32) / 2;
    s_ptr[mr] = scales + row * s_row_stride +
                (size_t(warp_k) * DG_K + load_half * 32) / 16;
  }

  // Stream weights evict-first so they do not displace activations or the
  // second half of each 32-byte scale sector from L1/L2.
  auto load_ws = [&](int mr, size_t w_off, size_t s_off, uint4 &pw,
                     uint16_t &ps) {
    if (valid_m[mr]) {
      pw = __ldcs(reinterpret_cast<const uint4 *>(w_ptr[mr] + w_off));
      ps = __ldg(reinterpret_cast<const uint16_t *>(s_ptr[mr] + s_off));
    } else {
      pw = make_uint4(0, 0, 0, 0);
      ps = 0;
    }
  };

  auto compute_tile = [&](int mr, uint4 pw, uint16_t ps, uint32_t xb) {
    uint32_t r0_lo, r1_lo, r0_hi, r1_hi;
    dg_transpose_w16x64(pw, odd, hi2, r0_lo, r1_lo, r0_hi, r1_hi);
    float2 sv = dg_fp8x2_to_float2(ps);
    float sa = sv.x * global;
    float sb = sv.y * global;
    dg_mma_step<0, N8>(acc0[mr], acc1[mr], r0_lo, r1_lo, r0_hi, r1_hi, sa, sb,
                       xb, ldm_c0);
    dg_mma_step<1, N8>(acc0[mr], acc1[mr], r0_lo, r1_lo, r0_hi, r1_hi, sa, sb,
                       xb, ldm_c0);
    dg_mma_step<2, N8>(acc0[mr], acc1[mr], r0_lo, r1_lo, r0_hi, r1_hi, sa, sb,
                       xb, ldm_c0);
    dg_mma_step<3, N8>(acc0[mr], acc1[mr], r0_lo, r1_lo, r0_hi, r1_hi, sa, sb,
                       xb, ldm_c0);
  };

  const int k_start = warp_k * DG_K;
  const int full_iters = k >> 8;
  const bool has_tail = (k & 255) != 0;

  if (full_iters > 0) {
    issue_x(0, k_start);
    uint4 cur_w;
    uint16_t cur_s;
    load_ws(0, 0, 0, cur_w, cur_s);
    cp_async_wait<0>();
    sync_k();

    auto body = [&](int iter) {
      const int cur_stage = iter & 1;
      const int nxt_stage = cur_stage ^ 1;
      const size_t cur_w_off = size_t(iter) * 128;
      const size_t cur_s_off = size_t(iter) * 16;
      const uint32_t xb = x_smem_base0 + (cur_stage ? X_STAGE_BYTES : 0u);

      if (iter + 1 < full_iters)
        issue_x(nxt_stage, k_start + ((iter + 1) << 8));

#pragma unroll
      for (int mr = 0; mr < MR; mr++) {
        uint4 nxt_w;
        uint16_t nxt_s;
        if (mr + 1 < MR) {
          load_ws(mr + 1, cur_w_off, cur_s_off, nxt_w, nxt_s);
        } else if (iter + 1 < full_iters) {
          load_ws(0, cur_w_off + 128, cur_s_off + 16, nxt_w, nxt_s);
        }

        compute_tile(mr, cur_w, cur_s, xb);

        if (mr + 1 < MR || iter + 1 < full_iters) {
          cur_w = nxt_w;
          cur_s = nxt_s;
        }
      }

      if (iter + 1 < full_iters) {
        cp_async_wait<0>();
        sync_k();
      }
    };

    if constexpr (Unroll2) {
#pragma unroll 2
      for (int iter = 0; iter < full_iters; iter++)
        body(iter);
    } else {
      for (int iter = 0; iter < full_iters; iter++)
        body(iter);
    }
  }

  if (has_tail) {
    const int k0 = (full_iters << 8) + k_start;
    if (k0 < k) {
      if (full_iters > 0)
        sync_k();
      issue_x(0, k0);
      cp_async_wait<0>();
      sync_k();
      const size_t w_off = size_t(full_iters) * 128;
      const size_t s_off = size_t(full_iters) * 16;
#pragma unroll
      for (int mr = 0; mr < MR; mr++) {
        uint4 pw;
        uint16_t ps;
        load_ws(mr, w_off, s_off, pw, ps);
        compute_tile(mr, pw, ps, x_smem_base0);
      }
    }
  }

#pragma unroll
  for (int mr = 0; mr < MR; mr++) {
    __syncthreads();
    int m0 = m_base + mr * 16;
    if (valid_m[mr]) {
      int c0 = tid * 2;
      shared.sum[warp_m][warp_k][c0][group_id] = acc0[mr][0];
      shared.sum[warp_m][warp_k][c0 + 1][group_id] = acc0[mr][1];
      shared.sum[warp_m][warp_k][c0][group_id + 8] = acc0[mr][2];
      shared.sum[warp_m][warp_k][c0 + 1][group_id + 8] = acc0[mr][3];
      if constexpr (!N8) {
        shared.sum[warp_m][warp_k][c0 + 8][group_id] = acc1[mr][0];
        shared.sum[warp_m][warp_k][c0 + 9][group_id] = acc1[mr][1];
        shared.sum[warp_m][warp_k][c0 + 8][group_id + 8] = acc1[mr][2];
        shared.sum[warp_m][warp_k][c0 + 9][group_id + 8] = acc1[mr][3];
      }
    }
    __syncthreads();
    int group_tid = (warp_k << 5) | lane;
    if (valid_m[mr]) {
#pragma unroll
      for (int e = group_tid; e < NR * 16; e += 128) {
        int c = e >> 4;
        int r = e & 15;
        if (c >= n)
          continue;
        float value = 0.0f;
#pragma unroll
        for (int i = 0; i < DG_WARPS; i++)
          value += shared.sum[warp_m][i][c][r];
        out[size_t(c) * m + m0 + r] = Out(value);
      }
    }
  }
}

template <int WM, int MR, bool N8, typename Out,
          bool Unroll2 = (WM != 2 || MR != 2)>
__global__ void __launch_bounds__(WM * 128,
                                  WM <= 1 ? 8 : (WM <= 2 ? 4 : (WM <= 4 ? 2 : 1)))
    draft_gemm4_reg(const uint8_t *__restrict__ w,
                    const uint8_t *__restrict__ scales, float global,
                    const bf16 *__restrict__ x, Out *__restrict__ out, int m,
                    int n, int k) {
  draft_gemm4_tile<WM, MR, N8, Out, Unroll2>(w, scales, global, x, out, m, n, k);
}

template <bool N8>
__global__ void __launch_bounds__(128, 8)
    draft_kv(const __grid_constant__ DraftKv kv, const bf16 *x, int n) {
  const auto &p = kv.matrices[blockIdx.y];
  draft_gemm4_tile<1, 1, N8, bf16>(p.w, p.scales, p.global, x, p.out, 1024, n, 6656);
}

template <int WM, int MR, bool N8, typename Out>
static void launch_draft_gemm4_reg(const uint8_t *w, const uint8_t *scales,
                                   float global, const bf16 *x, Out *out, int m,
                                   int n, int k) {
  constexpr int BM = WM * MR * 16;
  dim3 grid((m + BM - 1) / BM, 1);
  draft_gemm4_reg<WM, MR, N8, Out>
      <<<grid, WM * 128>>>(w, scales, global, x, out, m, n, k);
}

template <bool N8, typename Out>
static void dispatch_draft_gemm4_reg(const uint8_t *w, const uint8_t *scales,
                                     float global, const bf16 *x, Out *out,
                                     int m, int n, int k) {
  if (m > 4096)
    launch_draft_gemm4_reg<4, 1, N8, Out>(w, scales, global, x, out, m, n, k);
  else if (m >= 4096)
    launch_draft_gemm4_reg<2, 1, N8, Out>(w, scales, global, x, out, m, n, k);
  else
    launch_draft_gemm4_reg<1, 1, N8, Out>(w, scales, global, x, out, m, n, k);
}

template <int NT, typename Out>
__global__ void __launch_bounds__(DG_WARPS * 32)
    draft_gemm4(const uint8_t *w, const uint8_t *scales, float global,
                const bf16 *x, Out *out, int m, int n, int k) {
  using namespace nvcuda;
  // A 64-element row maps every lane pair to the same shared banks.
  // Keep the wider four-tile batch below 48 KiB per block.
  constexpr int DG_STRIDE = NT == 1 ? 88 : 72;
  struct Tiles {
    bf16 w[DG_WARPS][16 * DG_STRIDE];
    bf16 x[DG_WARPS][NT][16 * DG_STRIDE];
  };
  union Shared {
    Tiles tiles;
    float sum[DG_WARPS][NT][16 * 16];
  };
  __shared__ __align__(32) Shared shared;
  int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  int m0 = blockIdx.x * 16, n0 = blockIdx.y * 16 * NT;
  int row = lane / 2, half = lane % 2;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[NT];
#pragma unroll
  for (int t = 0; t < NT; t++)
    wmma::fill_fragment(acc[t], 0.f);
  bf16 *wt = shared.tiles.w[warp];
  for (int k0 = warp * DG_K; k0 < k; k0 += DG_WARPS * DG_K) {
    size_t idx = size_t(m0 + row) * k + k0 + half * 32;
    uint4 packed = *(const uint4 *)(w + idx / 2);
    float s0 = fp8(scales[idx / 16]) * global,
          s1 = fp8(scales[idx / 16 + 1]) * global;
    // Store eight BF16 elements at once. Scalar writes here send the whole
    // warp to just two shared-memory banks.
    const uint32_t *words = (const uint32_t *)&packed;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      float s = i < 2 ? s0 : s1;
      uint4 group;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        uint8_t pair = words[i] >> (8 * j);
        float2 q =
            __bfloat1622float2(__nv_cvt_fp4x2_to_bf162raw(pair, __NV_E2M1));
        ((__nv_bfloat162 *)&group)[j] = __floats2bfloat162_rn(q.x * s, q.y * s);
      }
      ((uint4 *)(wt + row * DG_STRIDE + half * 32))[i] = group;
    }
#pragma unroll
    for (int t = 0; t < NT; t++) {
      int nrow = n0 + t * 16 + row;
      uint4 *dst = (uint4 *)(shared.tiles.x[warp][t] + row * DG_STRIDE + half * 32);
      const uint4 *src = (const uint4 *)(x + size_t(nrow) * k + k0 + half * 32);
#pragma unroll
      for (int i = 0; i < 4; i++)
        dst[i] = nrow < n ? src[i] : make_uint4(0, 0, 0, 0);
    }
    __syncwarp();
#pragma unroll
    for (int d = 0; d < DG_K; d += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> a;
      wmma::load_matrix_sync(a, wt + d, DG_STRIDE);
#pragma unroll
      for (int t = 0; t < NT; t++) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> b;
        wmma::load_matrix_sync(b, shared.tiles.x[warp][t] + d, DG_STRIDE);
        wmma::mma_sync(acc[t], a, b, acc[t]);
      }
    }
    __syncwarp();
  }
  __syncthreads();
#pragma unroll
  for (int t = 0; t < NT; t++)
    wmma::store_matrix_sync(shared.sum[warp][t], acc[t], 16,
                            wmma::mem_row_major);
  __syncthreads();
  for (int e = threadIdx.x; e < NT * 256; e += blockDim.x) {
    int t = e / 256, r = e % 256 / 16, c = e % 16, nrow = n0 + t * 16 + c;
    if (nrow >= n)
      continue;
    float value = 0;
#pragma unroll
    for (int i = 0; i < DG_WARPS; i++)
      value += shared.sum[i][t][r * 16 + c];
    out[size_t(nrow) * m + m0 + r] = Out(value);
  }
}
extern "C" int dr_gemm4(const void *w, const void *scales, float global,
                        const void *x, void *out, int m, int n, int k,
                        int float_out) {
  if (m % 16 || k % DG_K || n <= 0) {
    snprintf(error_text, sizeof(error_text),
             "draft GEMM requires M%%16 and K%%%d, got %dx%dx%d", DG_K, m, n,
             k);
    return -1;
  }
  auto u8 = (const uint8_t *)w;
  auto s8 = (const uint8_t *)scales;
  auto xb = (const bf16 *)x;
  if (n <= 8) {
    if (float_out)
      dispatch_draft_gemm4_reg<true, float>(u8, s8, global, xb, (float *)out, m,
                                            n, k);
    else
      dispatch_draft_gemm4_reg<true, bf16>(u8, s8, global, xb, (bf16 *)out, m,
                                           n, k);
  } else if (n <= 16) {
    if (float_out)
      dispatch_draft_gemm4_reg<false, float>(u8, s8, global, xb, (float *)out,
                                             m, n, k);
    else
      dispatch_draft_gemm4_reg<false, bf16>(u8, s8, global, xb, (bf16 *)out, m,
                                            n, k);
  } else {
    dim3 grid(m / 16, (n + 63) / 64);
    if (float_out)
      draft_gemm4<4, float>
          <<<grid, DG_WARPS * 32>>>(u8, s8, global, xb, (float *)out, m, n, k);
    else
      draft_gemm4<4, bf16>
          <<<grid, DG_WARPS * 32>>>(u8, s8, global, xb, (bf16 *)out, m, n, k);
  }
  CU(cudaGetLastError());
  return 0;
}

// All draft layers observe the same hidden rows. Grouping their small
// K/V matrices fills the SMs without changing the four-way reduction.
extern "C" int dr_kv(const Projection *p, int count, const void *x, int n) {
  if ((count != 2 && count != 10) || n < 1 || n > 16)
    return -1;
  DraftKv args{};
  for (int i = 0; i < count; i++)
    args.matrices[i] = p[i];
  dim3 grid(1024 / 16, count);
  if (n <= 8)
    draft_kv<true><<<grid, 128>>>(args, (const bf16 *)x, n);
  else
    draft_kv<false><<<grid, 128>>>(args, (const bf16 *)x, n);
  CU(cudaGetLastError());
  return 0;
}

// Grouped dynamic convolution along the block. Tap t mixes in the row t
// positions earlier in the same block, weighted by the shared base kernel plus
// the row's projected per-group delta; taps before the block start add nothing.
__global__ void draft_conv(const bf16 *x, const bf16 *coeff, const bf16 *base,
                           bf16 *out, int rows, int width, int group, int taps,
                           int block, int side) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * width)
    return;
  int row = i / width, c = i % width, groups = width / group;
  int position = row % block;
  const bf16 *delta = coeff + size_t(row) * 2 * taps * groups;
  float acc = 0;
  for (int tap = 0; tap < taps && tap <= position; tap++) {
    int slot = side * taps + tap;
    float weight =
        float(base[size_t(slot) * width + c]) + float(delta[slot * groups + c / group]);
    acc += weight * float(x[size_t(row - tap) * width + c]);
  }
  out[i] = bf16(acc);
}
extern "C" int dr_conv(const void *x, const void *coeff, const void *base,
                       void *out, int rows, int width, int group, int taps,
                       int block, int side) {
  draft_conv<<<(rows * width + 255) / 256, 256>>>(
      (const bf16 *)x, (const bf16 *)coeff, (const bf16 *)base, (bf16 *)out,
      rows, width, group, taps, block, side);
  CU(cudaGetLastError());
  return 0;
}

// Bidirectional block attention. The block's queries at pos..pos+rows-1 see
// every key of the block and the context keys of the draft ring that lie
// inside their sliding window. Each block of the grid holds one KV head with
// its rows x grouped heads (at most 64) query rows over one key range; ranges
// are merged by draft_attention_combine.
constexpr int DA_DIM = 128, DA_ROWS = 64, DA_KEYS = 32, DA_THREADS = 64,
              DA_CHUNK = 128, DA_PAD = DA_DIM + 8;
__global__ void __launch_bounds__(DA_THREADS)
    draft_attention_split(const bf16 *q, const bf16 *k, const bf16 *v,
                          const bf16 *kc, const bf16 *vc, float *partial_ml,
                          float *partial_acc, int pos, int rows, int capacity,
                          int window, int qheads, int kvheads, int first) {
  __shared__ __align__(16) bf16 ks[DA_KEYS * DA_PAD];
  __shared__ __align__(16) bf16 vs[DA_KEYS * DA_PAD];
  int group = qheads / kvheads, kh = blockIdx.x, split = blockIdx.y;
  // Distribute query rows across SMs without changing the online softmax order.
  int tid = threadIdx.x, part = tid % 4;
  int r = (blockIdx.z * DA_THREADS + tid) / 4;
  int token = r / group, head = kh * group + r % group, width = kvheads * DA_DIM;
  bool active = token < rows;
  int query = pos + token, last = pos + rows - 1;
  int begin = first + split * DA_CHUNK, end = min(last + 1, begin + DA_CHUNK);
  float scale = rsqrtf(float(DA_DIM)), query_part[32], acc[32];
  for (int d = 0; d < 32; d++) {
    query_part[d] =
        active ? float(q[(size_t(token) * qheads + head) * DA_DIM + part * 32 + d]) * scale
               : 0.f;
    acc[d] = 0;
  }
  float maximum = -INFINITY, denom = 0;
  for (int base = begin; base < end; base += DA_KEYS) {
    __syncthreads();
    for (int e = tid; e < DA_KEYS * DA_DIM / 8; e += DA_THREADS) {
      int j = e / (DA_DIM / 8), c = e % (DA_DIM / 8) * 8, t = base + j;
      uint4 kv = make_uint4(0, 0, 0, 0), vv = kv;
      if (t < end) {
        size_t offset = kh * DA_DIM + c;
        if (t >= pos) {
          offset += size_t(t - pos) * width;
          kv = *(const uint4 *)(k + offset);
          vv = *(const uint4 *)(v + offset);
        } else {
          offset += size_t(t % capacity) * width;
          kv = *(const uint4 *)(kc + offset);
          vv = *(const uint4 *)(vc + offset);
        }
      }
      *(uint4 *)(ks + j * DA_PAD + c) = kv;
      *(uint4 *)(vs + j * DA_PAD + c) = vv;
    }
    __syncthreads();
    float score[DA_KEYS], tile_max = -INFINITY;
#pragma unroll 4
    for (int j = 0; j < DA_KEYS; j++) {
      const bf16 *key = ks + j * DA_PAD + part * 32;
      float dot = 0;
      for (int d = 0; d < 32; d++)
        dot += query_part[d] * float(key[d]);
      dot += __shfl_xor_sync(0xffffffff, dot, 1);
      dot += __shfl_xor_sync(0xffffffff, dot, 2);
      int t = base + j;
      bool valid = active && t < end && t > query - window;
      score[j] = valid ? dot : -INFINITY;
      tile_max = fmaxf(tile_max, score[j]);
    }
    float next = fmaxf(maximum, tile_max);
    if (next == -INFINITY)
      continue;
    float old = maximum == -INFINITY ? 0.f : expf(maximum - next);
    denom *= old;
    for (int d = 0; d < 32; d++)
      acc[d] *= old;
#pragma unroll 4
    for (int j = 0; j < DA_KEYS; j++) {
      if (score[j] == -INFINITY)
        continue;
      float weight = expf(score[j] - next);
      denom += weight;
      const bf16 *value = vs + j * DA_PAD + part * 32;
      for (int d = 0; d < 32; d++)
        acc[d] += weight * float(value[d]);
    }
    maximum = next;
  }
  size_t index = (size_t(kh) * gridDim.y + split) * DA_ROWS + r;
  if (part == 0) {
    partial_ml[index * 2] = maximum;
    partial_ml[index * 2 + 1] = denom;
  }
  for (int d = 0; d < 32; d++)
    partial_acc[index * DA_DIM + part * 32 + d] = acc[d];
}
__global__ void draft_attention_combine(const float *partial_ml,
                                        const float *partial_acc, bf16 *out,
                                        int qheads, int kvheads, int splits) {
  int token = blockIdx.x / qheads, head = blockIdx.x % qheads, d = threadIdx.x;
  int group = qheads / kvheads, kh = head / group, r = token * group + head % group;
  float m = -INFINITY;
  for (int s = 0; s < splits; s++)
    m = fmaxf(m, partial_ml[((size_t(kh) * splits + s) * DA_ROWS + r) * 2]);
  float l = 0, a = 0;
  for (int s = 0; s < splits; s++) {
    size_t index = (size_t(kh) * splits + s) * DA_ROWS + r;
    float ms = partial_ml[index * 2];
    if (ms == -INFINITY)
      continue;
    float w = expf(ms - m);
    l += partial_ml[index * 2 + 1] * w;
    a += partial_acc[index * DA_DIM + d] * w;
  }
  out[(size_t(token) * qheads + head) * DA_DIM + d] = bf16(a / l);
}
extern "C" size_t dr_attention_workspace(int kvheads, int window, int rows) {
  int splits = (window + rows + DA_CHUNK - 1) / DA_CHUNK;
  return size_t(kvheads) * splits * DA_ROWS * (DA_DIM + 2) * sizeof(float);
}
extern "C" int dr_attention(const void *q, const void *k, const void *v,
                            const void *kc, const void *vc, void *out,
                            void *workspace, int pos, int rows, int capacity,
                            int window, int qheads, int kvheads, int dim) {
  int group = qheads / kvheads;
  if (dim != DA_DIM || qheads % kvheads || rows * group > DA_ROWS ||
      window > capacity) {
    snprintf(error_text, sizeof(error_text),
             "draft attention requires head dim %d, at most %d query rows and "
             "a window inside the ring",
             DA_DIM, DA_ROWS);
    return -1;
  }
  int first = std::max(0, pos - window + 1);
  int splits = (pos + rows - first + DA_CHUNK - 1) / DA_CHUNK;
  float *partial_ml = (float *)workspace,
        *partial_acc = partial_ml + size_t(kvheads) * splits * DA_ROWS * 2;
  draft_attention_split<<<dim3(kvheads, splits, DA_ROWS * 4 / DA_THREADS), DA_THREADS>>>(
      (const bf16 *)q, (const bf16 *)k, (const bf16 *)v, (const bf16 *)kc,
      (const bf16 *)vc, partial_ml, partial_acc, pos, rows, capacity, window,
      qheads, kvheads, first);
  CU(cudaGetLastError());
  draft_attention_combine<<<rows * qheads, DA_DIM>>>(
      partial_ml, partial_acc, (bf16 *)out, qheads, kvheads, splits);
  CU(cudaGetLastError());
  return 0;
}

// Top-k of each logit row, highest first, ties to the lower token id. Each
// round of a block picks the best entry strictly below the previous pick.
struct Pick {
  float value;
  int index;
};
__device__ bool pick_before(Pick a, Pick b) {
  return a.value > b.value || (a.value == b.value && a.index < b.index);
}
__device__ Pick best_block(Pick p) {
  __shared__ Pick scratch[32];
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  for (int delta = 16; delta; delta /= 2) {
    Pick o = {__shfl_down_sync(0xffffffff, p.value, delta),
              __shfl_down_sync(0xffffffff, p.index, delta)};
    if (pick_before(o, p))
      p = o;
  }
  __syncthreads();
  if (lane == 0)
    scratch[warp] = p;
  __syncthreads();
  p = lane < blockDim.x / 32 ? scratch[lane] : Pick{-INFINITY, INT_MAX};
  if (warp == 0)
    for (int delta = 16; delta; delta /= 2) {
      Pick o = {__shfl_down_sync(0xffffffff, p.value, delta),
                __shfl_down_sync(0xffffffff, p.index, delta)};
      if (pick_before(o, p))
        p = o;
    }
  if (threadIdx.x == 0)
    scratch[0] = p;
  __syncthreads();
  return scratch[0];
}
__device__ __forceinline__ Pick warp_winner(Pick p) {
  // Ordered integer keys let REDUX find the largest score, then the
  // earliest index with that score. Preserve the winning zero's sign.
  int bits = __float_as_int(p.value);
  int key = p.value == 0.f ? 0 : bits ^ ((bits >> 31) & INT_MAX);
  int best = __reduce_max_sync(0xffffffff, key);
  int index = __reduce_min_sync(0xffffffff, key == best ? p.index : INT_MAX);
  unsigned owners = __ballot_sync(0xffffffff, p.index == index);
  return {__shfl_sync(0xffffffff, p.value, __ffs(owners) - 1), index};
}

__device__ __forceinline__ Pick block_winner(Pick p) {
  __shared__ Pick winners[32];
  int lane = threadIdx.x % 32;
  p = warp_winner(p);
  __syncthreads();
  if (lane == 0)
    winners[threadIdx.x / 32] = p;
  __syncthreads();
  return warp_winner(lane < blockDim.x / 32 ? winners[lane]
                                            : Pick{-INFINITY, INT_MAX});
}
constexpr int DT_SEGMENTS = 64, DT_MAX_K = 16;
__global__ void draft_topk_segments(const float *logits, size_t stride,
                                    int vocab, int top_k, float *values,
                                    int *indices) {
  int row = blockIdx.x, segment = blockIdx.y;
  int length = (vocab + DT_SEGMENTS - 1) / DT_SEGMENTS;
  int begin = segment * length, end = min(vocab, begin + length);
  const float *x = logits + row * stride;
  Pick previous = {INFINITY, -1};
  for (int round = 0; round < top_k; round++) {
    Pick best = {-INFINITY, INT_MAX};
    for (int i = begin + threadIdx.x; i < end; i += blockDim.x) {
      Pick p = {x[i], i};
      if (pick_before(previous, p) && pick_before(p, best))
        best = p;
    }
    best = best_block(best);
    if (threadIdx.x == 0) {
      size_t out = (size_t(row) * DT_SEGMENTS + segment) * top_k + round;
      values[out] = best.value;
      indices[out] = best.index;
    }
    previous = best;
  }
}
// Same picks as draft_topk_segments in one read of the segment: each thread
// keeps its own best K in order, and every round the block takes the best
// list head and the owning thread pops it.
template <int K>
__global__ void draft_topk_segments_listed(const float *logits, size_t stride,
                                           int vocab, float *values,
                                           int *indices) {
  int row = blockIdx.x, segment = blockIdx.y;
  int length = (vocab + DT_SEGMENTS - 1) / DT_SEGMENTS;
  int begin = segment * length, end = min(vocab, begin + length);
  const float *x = logits + row * stride;
  Pick list[K];
#pragma unroll
  for (int j = 0; j < K; j++)
    list[j] = {-INFINITY, INT_MAX};
  for (int i = begin + threadIdx.x; i < end; i += blockDim.x) {
    Pick carry = {x[i], i};
    if (!pick_before(carry, list[K - 1]))
      continue;
#pragma unroll
    for (int j = 0; j < K; j++)
      if (pick_before(carry, list[j])) {
        Pick t = list[j];
        list[j] = carry;
        carry = t;
      }
  }
  for (int round = 0; round < K; round++) {
    Pick best = block_winner(list[0]);
    if (threadIdx.x == 0) {
      size_t out = (size_t(row) * DT_SEGMENTS + segment) * K + round;
      values[out] = best.value;
      indices[out] = best.index;
    }
    if (list[0].index == best.index && best.index != INT_MAX) {
#pragma unroll
      for (int j = 0; j + 1 < K; j++)
        list[j] = list[j + 1];
      list[K - 1] = {-INFINITY, INT_MAX};
    }
  }
}
template <bool Fast = true>
__global__ void draft_topk_merge(const float *values, const int *indices,
                                 int top_k, float *out_values,
                                 int *out_indices) {
  int row = blockIdx.x, i = threadIdx.x;
  size_t base = size_t(row) * DT_SEGMENTS * top_k;
  Pick mine = i < DT_SEGMENTS * top_k
                  ? Pick{values[base + i], indices[base + i]}
                  : Pick{-INFINITY, INT_MAX};
  Pick previous = {INFINITY, -1};
  for (int round = 0; round < top_k; round++) {
    Pick p = pick_before(previous, mine) ? mine : Pick{-INFINITY, INT_MAX};
    Pick best = Fast ? block_winner(p) : best_block(p);
    if (threadIdx.x == 0) {
      out_values[row * top_k + round] = best.value;
      out_indices[row * top_k + round] = best.index;
    }
    previous = best;
  }
}
extern "C" size_t dr_topk_workspace(int rows, int top_k) {
  return size_t(rows) * DT_SEGMENTS * top_k * (sizeof(float) + sizeof(int));
}
extern "C" int dr_topk(const void *logits, size_t stride, int rows, int vocab,
                       int top_k, void *workspace, void *out_values,
                       void *out_indices) {
  if (top_k > DT_MAX_K || top_k <= 0 || vocab < DT_SEGMENTS * top_k) {
    snprintf(error_text, sizeof(error_text), "unsupported draft top-k %d",
             top_k);
    return -1;
  }
  float *values = (float *)workspace;
  int *indices = (int *)(values + size_t(rows) * DT_SEGMENTS * top_k);
  if (top_k == DT_MAX_K)
    draft_topk_segments_listed<DT_MAX_K><<<dim3(rows, DT_SEGMENTS), 256>>>(
        (const float *)logits, stride, vocab, values, indices);
  else
    draft_topk_segments<<<dim3(rows, DT_SEGMENTS), 256>>>(
        (const float *)logits, stride, vocab, top_k, values, indices);
  CU(cudaGetLastError());
  draft_topk_merge<<<rows, DT_SEGMENTS * DT_MAX_K>>>(
      values, indices, top_k, (float *)out_values, (int *)out_indices);
  CU(cudaGetLastError());
  return 0;
}

// Greedy walk of the candidate lattice. Step s scores candidate c after
// predecessor p as unary[s][c] + sum_r P[p][r] * h[s][r] * S[c][r]; the first
// predecessor is the anchor token, later ones the previous step's choice.
// Ties go to the earlier (higher logit) candidate.
__global__ void draft_select(const bf16 *hidden, const int *candidates,
                             const float *unary, const bf16 *predecessor,
                             const bf16 *successor, int anchor, int steps,
                             int top_k, int rank, int *tokens) {
  __shared__ float scores[DT_MAX_K];
  __shared__ int chosen;
  int slots = blockDim.x / top_k, c = threadIdx.x / slots,
      lane = threadIdx.x % slots;
  if (threadIdx.x == 0)
    chosen = anchor;
  __syncthreads();
  for (int s = 0; s < steps; s++) {
    int previous = chosen;
    float sum = 0;
    if (c < top_k) {
      const bf16 *p = predecessor + size_t(previous) * rank;
      const bf16 *h = hidden + size_t(s) * rank;
      const bf16 *n =
          successor + size_t(candidates[s * top_k + c]) * rank;
      for (int r = lane; r < rank; r += slots)
        sum += float(bf16(float(p[r]) * float(h[r]))) * float(n[r]);
    }
    for (int delta = slots / 2; delta; delta /= 2)
      sum += __shfl_xor_sync(0xffffffff, sum, delta);
    if (c < top_k && lane == 0)
      scores[c] = unary[s * top_k + c] + sum;
    __syncthreads();
    if (threadIdx.x == 0) {
      int best = 0;
      for (int i = 1; i < top_k; i++)
        if (scores[i] > scores[best])
          best = i;
      chosen = candidates[s * top_k + best];
      tokens[s] = chosen;
    }
    __syncthreads();
  }
}
// Each possible predecessor has an independent winner. Preserve the
// serial kernel's 16-lane dot product and strict score comparison so ties
// still choose the earliest candidate.
__global__ void draft_transitions(const bf16 *hidden, const int *candidates,
                                  const float *unary, const bf16 *predecessor,
                                  const bf16 *successor, int anchor, int *next) {
  int s = blockIdx.x / 16, prev = blockIdx.x % 16;
  int c = threadIdx.x / 16, lane = threadIdx.x % 16;
  int previous = s ? candidates[(s - 1) * 16 + prev] : anchor;
  int candidate = candidates[s * 16 + c];
  const bf16 *p = predecessor + previous * 256;
  const bf16 *h = hidden + s * 256;
  const bf16 *n = successor + candidate * 256;
  float sum = 0;
#pragma unroll
  for (int r = lane; r < 256; r += 16)
    sum += float(bf16(float(p[r]) * float(h[r]))) * float(n[r]);
  for (int delta = 8; delta; delta /= 2)
    sum += __shfl_xor_sync(0xffffffff, sum, delta);
  __shared__ float scores[16];
  if (!lane)
    scores[c] = unary[s * 16 + c] + sum;
  __syncthreads();
  if (!threadIdx.x) {
    int best = 0;
#pragma unroll
    for (int i = 1; i < 16; i++)
      if (scores[i] > scores[best])
        best = i;
    next[blockIdx.x] = best;
  }
}

__global__ void draft_walk(const int *next, const int *candidates, int steps,
                           int *tokens) {
  // Stage the whole table before following the dependent indices.
  __shared__ int table[16 * 16];
  if (threadIdx.x < steps * 16)
    table[threadIdx.x] = next[threadIdx.x];
  __syncthreads();
  if (!threadIdx.x) {
    int best = 0;
    for (int s = 0; s < steps; s++) {
      best = table[s * 16 + best];
      tokens[s] = candidates[s * 16 + best];
    }
  }
}

extern "C" int dr_select(const void *hidden, const void *candidates,
                         const void *unary, const void *predecessor,
                         const void *successor, int anchor, int steps,
                         int top_k, int rank, void *tokens, void *workspace) {
  if (workspace && top_k == 16 && rank == 256 && steps > 0 && steps <= 16) {
    draft_transitions<<<steps * 16, 256>>>(
        (const bf16 *)hidden, (const int *)candidates, (const float *)unary,
        (const bf16 *)predecessor, (const bf16 *)successor, anchor,
        (int *)workspace);
    CU(cudaGetLastError());
    draft_walk<<<1, 256>>>((const int *)workspace, (const int *)candidates,
                           steps, (int *)tokens);
    CU(cudaGetLastError());
    return 0;
  }
  if (top_k > DT_MAX_K || 256 % top_k || 256 / top_k > 32) {
    snprintf(error_text, sizeof(error_text), "unsupported selector top-k %d",
             top_k);
    return -1;
  }
  draft_select<<<1, 256>>>((const bf16 *)hidden, (const int *)candidates,
                           (const float *)unary, (const bf16 *)predecessor,
                           (const bf16 *)successor, anchor, steps, top_k, rank,
                           (int *)tokens);
  CU(cudaGetLastError());
  return 0;
}

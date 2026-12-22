// W4A16 GEMMs over a few rows, out[n][m] = x[n][k] . W[m][k]^T: BF16 Tensor
// Cores with FP32 accumulation multiply NVFP4 weights expanded in registers.
constexpr int DG_WARPS = 4, DG_K = 64;

__device__ __forceinline__ void dg_cp_async_ca_16(void *dst, const void *src) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
               :
               : "r"(addr), "l"(src)
               : "memory");
}
__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N> __device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" : : "n"(N) : "memory");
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

// Kahan summation: `error` is what rounding has added to `sum` so far.
__device__ __forceinline__ void compensated_add(float &sum, float &error,
                                                float value) {
  float y = value - error, next = sum + y;
  error = (next - sum) - y;
  sum = next;
}

// Output tile `tile` of a GEMM over n <= 16 rows, or 8 with N8. Four warps split
// K. WM groups of them share double-buffered activations, and each warp owns MR
// tiles of 16 outputs, whose NVFP4 weights stay in registers.
//
// An MMA that adds to a long sum rounds worse than an FMA. `Compensated` starts
// every pair of MMAs from zero and adds the pairs up by Kahan summation, which
// ends closer to the exact product than gemv4.
template <int WM, int MR, bool N8, typename Out,
          bool Unroll2 = (WM != 2 || MR != 2), bool Compensated = false>
__device__ __forceinline__ void w4a16_tile(int tile,
                    const uint8_t *__restrict__ w,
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

  const int m_base = (tile * WM * MR + warp_m * MR) * 16;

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

  constexpr int halves = N8 ? 1 : 2;
  float error[MR][2][4]{};
  auto collect = [&](int mr, float (&pair)[2][4]) {
#pragma unroll
    for (int h = 0; h < halves; h++)
#pragma unroll
      for (int i = 0; i < 4; i++) {
        compensated_add((h ? acc1 : acc0)[mr][i], error[mr][h][i], pair[h][i]);
        pair[h][i] = 0.0f;
      }
  };

  auto compute_tile = [&](int mr, uint4 pw, uint16_t ps, uint32_t xb) {
    uint32_t r0_lo, r1_lo, r0_hi, r1_hi;
    dg_transpose_w16x64(pw, odd, hi2, r0_lo, r1_lo, r0_hi, r1_hi);
    float2 sv = dg_fp8x2_to_float2(ps);
    float sa = sv.x * global;
    float sb = sv.y * global;
    float pair[2][4]{};
    float *to0 = Compensated ? pair[0] : acc0[mr];
    float *to1 = Compensated ? pair[1] : acc1[mr];
    dg_mma_step<0, N8>(to0, to1, r0_lo, r1_lo, r0_hi, r1_hi, sa, sb, xb, ldm_c0);
    dg_mma_step<1, N8>(to0, to1, r0_lo, r1_lo, r0_hi, r1_hi, sa, sb, xb, ldm_c0);
    if constexpr (Compensated)
      collect(mr, pair);
    dg_mma_step<2, N8>(to0, to1, r0_lo, r1_lo, r0_hi, r1_hi, sa, sb, xb, ldm_c0);
    dg_mma_step<3, N8>(to0, to1, r0_lo, r1_lo, r0_hi, r1_hi, sa, sb, xb, ldm_c0);
    if constexpr (Compensated)
      collect(mr, pair);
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
        float value = 0.0f, lost = 0.0f;
#pragma unroll
        for (int i = 0; i < DG_WARPS; i++) {
          if constexpr (Compensated)
            compensated_add(value, lost, shared.sum[warp_m][i][c][r]);
          else
            value += shared.sum[warp_m][i][c][r];
        }
        out[size_t(c) * m + m0 + r] = Out(value);
      }
    }
  }
}

template <bool N8>
__global__ void __launch_bounds__(128, 5)
    w4a16_rows(Projection p, const bf16 *__restrict__ x, int m, int n, int k) {
  w4a16_tile<1, 1, N8, bf16, true, true>(blockIdx.x, p.w, p.scales, p.global, x,
                                         p.out, m, n, k);
}
extern "C" int gl_gemm4_rows(const Projection *p, const void *x, int m, int n,
                             int k) {
  if (m % 16 || k % DG_K || n < 1 || n > 16) {
    snprintf(error_text, sizeof(error_text),
             "unsupported W4A16 GEMM shape %dx%dx%d", m, n, k);
    return -1;
  }
  (n <= 8 ? w4a16_rows<true> : w4a16_rows<false>)<<<m / 16, 128>>>(
      *p, (const bf16 *)x, m, n, k);
  CU(cudaGetLastError());
  return 0;
}

// Q, gate, K and V of one layer share their input, so one launch covers all
// four.
struct AttentionProjections {
  Projection q, gate, k, v;
};
template <int WM, bool N8>
__global__ void __launch_bounds__(WM * 128, 8 / WM)
    project_attention_rows(const __grid_constant__ AttentionProjections a,
                           const bf16 *__restrict__ x, int n) {
  constexpr int large = 4096 / (16 * WM), small = 256 / (16 * WM);
  const int block = blockIdx.x, kv = block - 2 * large;
  const Projection &p = kv < 0 ? (block < large ? a.q : a.gate)
                               : (kv < small ? a.k : a.v);
  w4a16_tile<WM, 1, N8, bf16, true, true>(
      kv < 0 ? block % large : kv % small, p.w, p.scales, p.global, x, p.out,
      kv < 0 ? 4096 : 256, n, 6656);
}
template <int WM, bool N8>
static void launch_project_attention_rows(const AttentionProjections &a,
                                          const bf16 *x, int n) {
  project_attention_rows<WM, N8><<<2 * (4096 + 256) / (16 * WM), WM * 128>>>(
      a, x, n);
}
extern "C" int gl_project_attention_rows(const void *x, const Projection *p,
                                         int n) {
  if (n < 1 || n > 16) {
    snprintf(error_text, sizeof(error_text),
             "expected 1..16 attention rows, got %d", n);
    return -1;
  }
  const AttentionProjections a{p[0], p[1], p[2], p[3]};
  if (n <= 8)
    launch_project_attention_rows<2, true>(a, (const bf16 *)x, n);
  else
    launch_project_attention_rows<4, false>(a, (const bf16 *)x, n);
  CU(cudaGetLastError());
  return 0;
}

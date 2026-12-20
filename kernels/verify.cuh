// DFlash target verification.
constexpr int verify_rows = 16;
constexpr int head_tile = 4;

__device__ __forceinline__ void cp_async_cg_16(void *dst, const void *src) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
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
__device__ __forceinline__ void sync_pair(int barrier_id) {
  asm volatile("bar.sync %0, 64;\n" : : "r"(barrier_id) : "memory");
}

// Decode two (E2M1 weight, E4M3 scale) pairs into BF16-rounded FP32 weights.
// Every product of E2M1 (1 mantissa bit) and finite E4M3 (3 mantissa bits,
// min 2^-9) is exact in FP16 (10 mantissa bits, min normal 2^-14).
__device__ __forceinline__ void decode_nvfp4_pair(uint32_t nibs, uint32_t scs,
                                                  float global, float &w0,
                                                  float &w1) {
  uint32_t q_h2, s_h2;
  uint16_t nib16 = static_cast<uint16_t>(nibs);
  uint16_t sc16 = static_cast<uint16_t>(scs);
  asm("{ .reg .b8 lo, hi; mov.b16 {lo, hi}, %1; cvt.rn.f16x2.e2m1x2 %0, lo; }"
      : "=r"(q_h2)
      : "h"(nib16));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(s_h2) : "h"(sc16));
  __half2 qh = *reinterpret_cast<__half2 *>(&q_h2);
  __half2 sh = *reinterpret_cast<__half2 *>(&s_h2);
  float2 qs = __half22float2(__hmul2(qh, sh));
  __nv_bfloat162 bf = __floats2bfloat162_rn(qs.x * global, qs.y * global);
  uint32_t u = *reinterpret_cast<uint32_t *>(&bf);
  w0 = __uint_as_float(u << 16);
  w1 = __uint_as_float(u & 0xffff0000u);
}

// Each pair of warps works on four vocabulary rows. The order 0,2,1,3
// reproduces the single-token reduction across the eight original warps.
// All pairs reuse the same transposed activations for each 64-column slice.
template <int N_MAX, int M_PASSES>
__global__ void __launch_bounds__(512, N_MAX <= 8 ? 2 : 1)
    gemv4_rows(const uint8_t *__restrict__ w,
               const uint8_t *__restrict__ scales, float global,
               const bf16 *__restrict__ x, bf16 *__restrict__ out, int rows,
               int width, int n) {
  constexpr int K_WIDTH = 6656;
  constexpr int K_ITERS = 26;
  constexpr int W_ROW_BYTES = 3328;
  constexpr int S_ROW_BYTES = 416;
  constexpr int WARP_PAIRS = 8;
  constexpr int CHUNK_I = 8;
  constexpr int ROWS_PER_CTA = WARP_PAIRS * M_PASSES * head_tile;
  constexpr int SLOT_W = (N_MAX == 4) ? 4 : 8;
  constexpr int N_GROUPS = N_MAX / SLOT_W;

  extern __shared__ __align__(16) uint8_t smem[];
  auto xs = reinterpret_cast<uint16_t (*)[N_GROUPS][64][SLOT_W]>(smem);
  size_t xs_bytes = sizeof(uint16_t) * K_ITERS * N_GROUPS * 64 * SLOT_W;
  auto scratch = reinterpret_cast<float (*)[N_MAX][4]>(smem + xs_bytes);
  size_t scratch_bytes = sizeof(float) * ROWS_PER_CTA * N_MAX * 4;
  auto w_stage = reinterpret_cast<uint8_t (*)[2][head_tile][CHUNK_I][32]>(
      smem + xs_bytes + scratch_bytes);

  const int tid = threadIdx.x;
  const int pair_id = tid >> 6;
  const int local_tid = tid & 63;
  const int sub_warp = local_tid >> 5;
  const int lane = local_tid & 31;
  const int row_base = blockIdx.x * ROWS_PER_CTA;

  const int cp_half = local_tid & 1;
  const int cp_di = (local_tid >> 1) & 7;
  const int cp_ri = local_tid >> 4;
  const int byte_idx = local_tid >> 1;
  const int scale_off = local_tid >> 4;
  const int nib_shift = (local_tid & 1) * 4;
  const int nib_shift_hi = 4 - nib_shift;
  const int barrier_id = pair_id + 1;

  constexpr int pair_order[4] = {0, 2, 1, 3};

  for (int p_idx = 0; p_idx < 4; ++p_idx) {
    const int pair = pair_order[p_idx];

    // Cooperatively load and transpose x for this 64-column pair into SMEM.
    constexpr int TOTAL_X_U4 = K_ITERS * N_MAX * 8;
    for (int idx = tid; idx < TOTAL_X_U4; idx += 512) {
      int c_grp = idx & 7;
      int ir = idx >> 3;
      int i = ir / N_MAX;
      int r = ir - i * N_MAX;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (r < n) {
        v = *reinterpret_cast<const uint4 *>(x + size_t(r) * K_WIDTH + i * 256 +
                                             pair * 64 + c_grp * 8);
      }
      const uint16_t *h = reinterpret_cast<const uint16_t *>(&v);
      int grp = r / SLOT_W;
      int slot = r - grp * SLOT_W;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        int k_rot = (k + c_grp) & 7;
        xs[i][grp][c_grp * 8 + k_rot][slot] = h[k_rot];
      }
    }
    __syncthreads();

#pragma unroll
    for (int pass = 0; pass < M_PASSES; ++pass) {
      const int row_local0 = (pair_id * M_PASSES + pass) * head_tile;
      const int r0 = row_base + row_local0;
      if (r0 < rows) {
        const uint8_t *w_cp_base =
            w + size_t(r0 + cp_ri) * W_ROW_BYTES + pair * 32 + cp_half * 16;
        const uint8_t *s_row[head_tile];
#pragma unroll
        for (int ri = 0; ri < head_tile; ++ri)
          s_row[ri] =
              scales + size_t(r0 + ri) * S_ROW_BYTES + pair * 4 + scale_off;

        float acc[head_tile][N_MAX] = {};

        // Prefetch chunk 0 (i = 0..7).
        cp_async_cg_16(&w_stage[pair_id][0][cp_ri][cp_di][cp_half * 16],
                       w_cp_base + cp_di * 128);
        cp_async_commit();

        for (int chunk = 0; chunk < 4; ++chunk) {
          const int i0 = chunk * CHUNK_I;
          const int cur = chunk & 1;
          const int nxt = cur ^ 1;
          if (chunk < 3) {
            const int i_next = (chunk + 1) * CHUNK_I + cp_di;
            if (i_next < K_ITERS) {
              cp_async_cg_16(&w_stage[pair_id][nxt][cp_ri][cp_di][cp_half * 16],
                             w_cp_base + i_next * 128);
            }
            cp_async_commit();
            cp_async_wait<1>();
          } else {
            cp_async_wait<0>();
          }
          sync_pair(barrier_id);

          const int di_end = (chunk < 3) ? CHUNK_I : (K_ITERS - 3 * CHUNK_I);
          for (int di = 0; di < di_end; ++di) {
            const int i = i0 + di;
            uint32_t b0 = w_stage[pair_id][cur][0][di][byte_idx];
            uint32_t b1 = w_stage[pair_id][cur][1][di][byte_idx];
            uint32_t b2 = w_stage[pair_id][cur][2][di][byte_idx];
            uint32_t b3 = w_stage[pair_id][cur][3][di][byte_idx];
            uint32_t s0 = __ldg(s_row[0] + i * 16);
            uint32_t s1 = __ldg(s_row[1] + i * 16);
            uint32_t s2 = __ldg(s_row[2] + i * 16);
            uint32_t s3 = __ldg(s_row[3] + i * 16);

            uint32_t nib01 =
                ((b0 >> nib_shift) & 0x0fu) | ((b1 << nib_shift_hi) & 0xf0u);
            uint32_t nib23 =
                ((b2 >> nib_shift) & 0x0fu) | ((b3 << nib_shift_hi) & 0xf0u);
            uint32_t sc01 = __byte_perm(s0, s1, 0x0040);
            uint32_t sc23 = __byte_perm(s2, s3, 0x0040);

            float weights[head_tile];
            decode_nvfp4_pair(nib01, sc01, global, weights[0], weights[1]);
            decode_nvfp4_pair(nib23, sc23, global, weights[2], weights[3]);

            if constexpr (N_MAX == 4) {
              uint2 xv = *reinterpret_cast<const uint2 *>(xs[i][0][local_tid]);
              uint32_t words[2] = {xv.x, xv.y};
#pragma unroll
              for (int w_i = 0; w_i < 2; ++w_i) {
                float v0 = __uint_as_float(words[w_i] << 16);
                float v1 = __uint_as_float(words[w_i] & 0xffff0000u);
#pragma unroll
                for (int ri = 0; ri < head_tile; ++ri) {
                  acc[ri][w_i * 2] += weights[ri] * v0;
                  acc[ri][w_i * 2 + 1] += weights[ri] * v1;
                }
              }
            } else {
#pragma unroll
              for (int g = 0; g < N_GROUPS; ++g) {
                uint4 xv =
                    *reinterpret_cast<const uint4 *>(xs[i][g][local_tid]);
                uint32_t words[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                for (int w_i = 0; w_i < 4; ++w_i) {
                  float v0 = __uint_as_float(words[w_i] << 16);
                  float v1 = __uint_as_float(words[w_i] & 0xffff0000u);
#pragma unroll
                  for (int ri = 0; ri < head_tile; ++ri) {
                    acc[ri][g * 8 + w_i * 2] += weights[ri] * v0;
                    acc[ri][g * 8 + w_i * 2 + 1] += weights[ri] * v1;
                  }
                }
              }
            }
          }
          // Both warps must finish reading before either reuses the slot.
          if (chunk < 3 || pass + 1 < M_PASSES)
            sync_pair(barrier_id);
        }

        // Exact single-token warp reduction and 8-warp tree accumulation.
#pragma unroll
        for (int ri = 0; ri < head_tile; ++ri) {
#pragma unroll
          for (int r = 0; r < N_MAX; ++r) {
            float v = acc[ri][r];
            for (int d = 16; d; d >>= 1)
              v += __shfl_down_sync(0xffffffff, v, d);
            if (lane == 0) {
              // Match sum_block's d=16 and d=8 additions with 0.f (normalizes
              // -0.f).
              v = __fadd_rn(v, 0.0f);
              float *sc = scratch[row_local0 + ri][r];
              if (p_idx == 0) {
                sc[sub_warp] = v;
              } else if (p_idx == 1) {
                sc[sub_warp] = sc[sub_warp] + v;
              } else if (p_idx == 2) {
                sc[2 + sub_warp] = v;
              } else {
                float a_hi = sc[2 + sub_warp] + v;
                sc[2 + sub_warp] = sc[sub_warp] + a_hi;
              }
            }
          }
        }
      }
    }
    __syncthreads();
  }

  // Coalesced final reduction (b0 + b1) and BF16 output store.
  const int total_out = ROWS_PER_CTA * n;
  for (int k = tid; k < total_out; k += 512) {
    int r = k / ROWS_PER_CTA;
    int row_local = k - r * ROWS_PER_CTA;
    int row_global = row_base + row_local;
    if (row_global < rows) {
      out[size_t(r) * rows + row_global] =
          bf16(scratch[row_local][r][2] + scratch[row_local][r][3]);
    }
  }
}

template <int N_MAX, int M_PASSES>
static int launch_gemv4_rows(const uint8_t *w, const uint8_t *scales,
                             float global, const bf16 *x, bf16 *out, int rows,
                             int width, int n) {
  constexpr int K_ITERS = 26;
  constexpr int WARP_PAIRS = 8;
  constexpr int CHUNK_I = 8;
  constexpr int ROWS_PER_CTA = WARP_PAIRS * M_PASSES * head_tile;
  constexpr int SLOT_W = (N_MAX == 4) ? 4 : 8;
  constexpr int N_GROUPS = N_MAX / SLOT_W;
  constexpr size_t smem_bytes =
      sizeof(uint16_t) * K_ITERS * N_GROUPS * 64 * SLOT_W +
      sizeof(float) * ROWS_PER_CTA * N_MAX * 4 +
      sizeof(uint8_t) * WARP_PAIRS * 2 * head_tile * CHUNK_I * 32;
  static thread_local bool configured = false;
  if (!configured && smem_bytes > 49152) {
    CU(cudaFuncSetAttribute(gemv4_rows<N_MAX, M_PASSES>,
                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                            static_cast<int>(smem_bytes)));
    configured = true;
  }
  int grid = (rows + ROWS_PER_CTA - 1) / ROWS_PER_CTA;
  gemv4_rows<N_MAX, M_PASSES>
      <<<grid, 512, smem_bytes>>>(w, scales, global, x, out, rows, width, n);
  CU(cudaGetLastError());
  return 0;
}

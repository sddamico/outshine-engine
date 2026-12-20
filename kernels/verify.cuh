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
__device__ __forceinline__ void cp_async_ca_4(void *dst, const void *src) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n"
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

// The verification logits must equal the single-token head bit for bit, so
// every logit keeps that kernel's summation: 256 sequential FMA chains, each
// over the 26 columns c, c + 256, ..., then a 32-lane tree inside each of the
// eight 32-column slices and the tree (s, s + 4), (s, s + 2), (0, 1) across
// slices. A warp owns R vocabulary rows and walks the slices in turn; the lane
// tree runs as a halving exchange and the slice tree stays in registers.
namespace verify_head {
constexpr int width = 6656;
constexpr int blocks = 26;
constexpr int slices = 8;
constexpr int steps = slices * blocks;
constexpr int w_row_bytes = width / 2;
constexpr int s_row_bytes = width / 16;

// Activations widened to FP32 and laid out [slice][block][lane][token], so a
// tile's step reads one contiguous run. Token quads are XOR-swizzled by lane
// to keep each quarter-warp's 16-byte reads on distinct banks.

template <int N_MAX> __device__ __forceinline__ int quad_swizzle(int lane) {
  constexpr int Q = N_MAX / 4;
  if constexpr (Q == 4)
    return (lane >> 1) & 3;
  else if constexpr (Q == 2)
    return (lane >> 2) & 1;
  else
    return 0;
}

template <int N_MAX>
__global__ void __launch_bounds__(256) widen_x(const bf16 *__restrict__ x,
                                               int n, float *xt) {
  constexpr int Q = N_MAX / 4;
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= width)
    return;
  int col = c & 255;
  int lane = col & 31;
  int step = (col >> 5) * blocks + (c >> 8);
  float v[N_MAX];
#pragma unroll
  for (int t = 0; t < N_MAX; ++t)
    v[t] = t < n ? __bfloat162float(x[size_t(t) * width + c]) : 0.0f;
  float4 *dst = reinterpret_cast<float4 *>(xt + (step * 32 + lane) * N_MAX);
  int swz = quad_swizzle<N_MAX>(lane);
#pragma unroll
  for (int q = 0; q < Q; ++q)
    dst[q ^ swz] = make_float4(v[4 * q], v[4 * q + 1], v[4 * q + 2],
                               v[4 * q + 3]);
}

// Number of values each lane holds after the halving exchange of K values.
__host__ __device__ constexpr int lane_share(int K) {
  for (int level = 0; level < 5; ++level)
    if (K % 2 == 0)
      K /= 2;
  return K;
}

// Pairs lane l with l ^ (16 >> LEVEL), in the order of the single-token
// shfl_down tree. With an even count each lane keeps half of the sums.
template <int K, int LEVEL>
__device__ __forceinline__ void lane_tree(float *v, int lane) {
  if constexpr (LEVEL < 5) {
    constexpr int mask = 16 >> LEVEL;
    if constexpr (K % 2 == 0) {
      constexpr int H = K / 2;
      const bool upper = lane & mask;
#pragma unroll
      for (int k = 0; k < H; ++k) {
        float send = upper ? v[k] : v[k + H];
        float keep = upper ? v[k + H] : v[k];
        v[k] = keep + __shfl_xor_sync(0xffffffff, send, mask);
      }
      lane_tree<H, LEVEL + 1>(v, lane);
    } else {
#pragma unroll
      for (int k = 0; k < K; ++k)
        v[k] += __shfl_xor_sync(0xffffffff, v[k], mask);
      lane_tree<K, LEVEL + 1>(v, lane);
    }
  }
}

template <int N_MAX, int R, int WARPS, int CI, int STAGES> struct Config {
  static_assert(R % 4 == 0 && N_MAX % 4 == 0 && N_MAX <= verify_rows);
  static_assert(blocks % CI == 0 && STAGES >= 2);
  static constexpr int threads = WARPS * 32;
  static constexpr int tile_rows = WARPS * R;
  static constexpr int chunks_per_tile = steps / CI;
  static constexpr int x_bytes = CI * 32 * N_MAX * 4;
  static constexpr int w_bytes = WARPS * CI * R * 16;
  static constexpr int s_bytes = WARPS * CI * R * 4;
  static constexpr int stage_bytes = x_bytes + w_bytes + s_bytes;
  static constexpr int out_bytes = N_MAX * tile_rows * 2;
  static constexpr size_t smem_bytes = size_t(STAGES) * stage_bytes + out_bytes;
  static_assert(chunks_per_tile >= 2);
};

template <int N_MAX, int R, int WARPS, int CI, int STAGES>
__global__ void __launch_bounds__(WARPS * 32, R == 4 ? 16 / WARPS : 1)
    head(const uint8_t *__restrict__ w, const uint8_t *__restrict__ scales,
         float global, bf16 *__restrict__ out, int rows, int n, float *xt) {
  using C = Config<N_MAX, R, WARPS, CI, STAGES>;
  constexpr int Q = N_MAX / 4;
  constexpr int T = R * N_MAX;
  constexpr int P = lane_share(T);

  extern __shared__ __align__(16) uint8_t smem[];
  auto out_s = reinterpret_cast<bf16(*)[C::tile_rows]>(
      smem + size_t(STAGES) * C::stage_bytes);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tiles = (rows + C::tile_rows - 1) / C::tile_rows;
  const int my_tiles =
      int(blockIdx.x) < tiles ? (tiles - 1 - blockIdx.x) / gridDim.x + 1 : 0;
  const int total = my_tiles * C::chunks_per_tile;

  // Lane-constant position of this lane's values after the lane tree.
  int base = 0, dup = 0;
  {
    int K = T;
#pragma unroll
    for (int level = 0; level < 5; ++level) {
      int mask = 16 >> level;
      if (K % 2 == 0) {
        K /= 2;
        if (lane & mask)
          base += K;
      } else {
        dup |= mask;
      }
    }
  }

  // Copy k of a stage takes row k % R of warp (k / R) % WARPS at block
  // k / (R * WARPS) of the chunk, and lands in the warp's [block][row] order.
  auto load = [&](int slot, int tile, int slice, int i0) {
    uint8_t *st = smem + slot * C::stage_bytes;
    const uint8_t *xsrc = reinterpret_cast<const uint8_t *>(
        xt + (slice * blocks + i0) * 32 * N_MAX);
#pragma unroll
    for (int k = tid; k < C::x_bytes / 16; k += C::threads)
      cp_async_cg_16(st + k * 16, xsrc + k * 16);
    const int row0 = tile * C::tile_rows;
    const int w_off = i0 * 128 + slice * 16;
    const int s_off = i0 * 16 + (slice >> 1) * 4;
#pragma unroll
    for (int k = tid; k < WARPS * CI * R; k += C::threads) {
      const int ri = k % R, wp = (k / R) % WARPS, j = k / (R * WARPS);
      const int row = min(row0 + wp * R + ri, rows - 1);
      const int d = (wp * CI + j) * R + ri;
      cp_async_cg_16(st + C::x_bytes + d * 16,
                     w + size_t(row) * w_row_bytes + w_off + j * 128);
      cp_async_ca_4(st + C::x_bytes + C::w_bytes + d * 4,
                    scales + size_t(row) * s_row_bytes + s_off + j * 16);
    }
  };
  auto advance = [&](int &tile, int &slice, int &i0) {
    i0 += CI;
    if (i0 == blocks) {
      i0 = 0;
      if (++slice == slices) {
        slice = 0;
        tile += gridDim.x;
      }
    }
  };
  auto flush = [&](int tile) {
    for (int k = tid; k < n * C::tile_rows; k += C::threads) {
      int t = k / C::tile_rows, rl = k - t * C::tile_rows;
      int row = tile * C::tile_rows + rl;
      if (row < rows)
        out[size_t(t) * rows + row] = out_s[t][rl];
    }
  };

  int p_tile = blockIdx.x, p_slice = 0, p_i0 = 0;
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < total) {
      load(s, p_tile, p_slice, p_i0);
      advance(p_tile, p_slice, p_i0);
    }
    cp_async_commit();
  }

  const int nib_shift = (lane & 1) * 4;
  const int nib_shift_hi = 4 - nib_shift;
  const int swz = quad_swizzle<N_MAX>(lane);

  float acc[R][N_MAX];
  float part[4][P];
#pragma unroll
  for (int ri = 0; ri < R; ++ri)
#pragma unroll
    for (int t = 0; t < N_MAX; ++t)
      acc[ri][t] = 0.0f;

  int c_tile = blockIdx.x, c_slice = 0, c_i0 = 0;
  int slot = 0, load_slot = STAGES - 1;
  int flush_tile = -1;
  for (int c = 0; c < total; ++c) {
    cp_async_wait<STAGES - 2>();
    __syncthreads();
    if (flush_tile >= 0) {
      flush(flush_tile);
      flush_tile = -1;
    }
    if (c + STAGES - 1 < total) {
      load(load_slot, p_tile, p_slice, p_i0);
      advance(p_tile, p_slice, p_i0);
    }
    cp_async_commit();
    load_slot = load_slot + 1 == STAGES ? 0 : load_slot + 1;

    const uint8_t *st = smem + slot * C::stage_bytes;
    const float *xs = reinterpret_cast<const float *>(st);
    const uint8_t *ws = st + C::x_bytes + warp * CI * R * 16 + (lane >> 1);
    const uint8_t *ss = st + C::x_bytes + C::w_bytes + warp * CI * R * 4;
    const int sk = (c_slice & 1) * 2 + (lane >> 4);
    const uint32_t ssel = sk | ((sk + 4) << 4);
    slot = slot + 1 == STAGES ? 0 : slot + 1;

#pragma unroll
    for (int j = 0; j < CI; ++j) {
      float wt[R];
#pragma unroll
      for (int g = 0; g < R / 4; ++g) {
        const int r0 = j * R + g * 4;
        uint32_t b0 = ws[(r0 + 0) * 16];
        uint32_t b1 = ws[(r0 + 1) * 16];
        uint32_t b2 = ws[(r0 + 2) * 16];
        uint32_t b3 = ws[(r0 + 3) * 16];
        uint4 sv = *reinterpret_cast<const uint4 *>(ss + r0 * 4);
        uint32_t nib01 =
            ((b0 >> nib_shift) & 0x0fu) | ((b1 << nib_shift_hi) & 0xf0u);
        uint32_t nib23 =
            ((b2 >> nib_shift) & 0x0fu) | ((b3 << nib_shift_hi) & 0xf0u);
        decode_nvfp4_pair(nib01, __byte_perm(sv.x, sv.y, ssel), global,
                          wt[g * 4], wt[g * 4 + 1]);
        decode_nvfp4_pair(nib23, __byte_perm(sv.z, sv.w, ssel), global,
                          wt[g * 4 + 2], wt[g * 4 + 3]);
      }
      const float4 *xv =
          reinterpret_cast<const float4 *>(xs + (j * 32 + lane) * N_MAX);
#pragma unroll
      for (int q = 0; q < Q; ++q) {
        float4 v = xv[q ^ swz];
#pragma unroll
        for (int ri = 0; ri < R; ++ri) {
          acc[ri][4 * q + 0] += wt[ri] * v.x;
          acc[ri][4 * q + 1] += wt[ri] * v.y;
          acc[ri][4 * q + 2] += wt[ri] * v.z;
          acc[ri][4 * q + 3] += wt[ri] * v.w;
        }
      }
    }

    if (c_i0 + CI == blocks) {
      float *v = &acc[0][0];
      lane_tree<T, 0>(v, lane);
      // Matches the single-token tree's additions of 0.f, which normalize -0.f.
#pragma unroll
      for (int p = 0; p < P; ++p)
        v[p] = __fadd_rn(v[p], 0.0f);
#pragma unroll
      for (int s = 0; s < 4; ++s)
#pragma unroll
        for (int p = 0; p < P; ++p) {
          if (c_slice == s)
            part[s][p] = v[p];
          else if (c_slice == s + 4)
            part[s][p] = part[s][p] + v[p];
        }
      if (c_slice == slices - 1) {
        if ((lane & dup) == 0) {
#pragma unroll
          for (int p = 0; p < P; ++p) {
            int idx = base + p;
            int ri = idx / N_MAX, t = idx - ri * N_MAX;
            if (t < n)
              out_s[t][warp * R + ri] =
                  bf16((part[0][p] + part[2][p]) + (part[1][p] + part[3][p]));
          }
        }
        flush_tile = c_tile;
      }
#pragma unroll
      for (int ri = 0; ri < R; ++ri)
#pragma unroll
        for (int t = 0; t < N_MAX; ++t)
          acc[ri][t] = 0.0f;
    }
    advance(c_tile, c_slice, c_i0);
  }
  cp_async_wait<0>();
  __syncthreads();
  if (flush_tile >= 0)
    flush(flush_tile);
}

template <int N_MAX, int R, int WARPS, int CI, int STAGES>
static int launch(const uint8_t *w, const uint8_t *scales, float global,
                  const bf16 *x, bf16 *out, int rows, int n, float *xt) {
  using C = Config<N_MAX, R, WARPS, CI, STAGES>;
  auto kernel = head<N_MAX, R, WARPS, CI, STAGES>;
  static thread_local int grid_cap = 0;
  if (!grid_cap) {
    CU(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            static_cast<int>(C::smem_bytes)));
    int device, sms, per_sm;
    CU(cudaGetDevice(&device));
    CU(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel,
                                                     C::threads, C::smem_bytes));
    if (per_sm < 1) {
      snprintf(error_text, sizeof(error_text),
               "verification head does not fit an SM");
      return -1;
    }
    grid_cap = sms * per_sm;
  }
  widen_x<N_MAX><<<(width + 255) / 256, 256>>>(x, n, xt);
  CU(cudaGetLastError());
  int tiles = (rows + C::tile_rows - 1) / C::tile_rows;
  kernel<<<std::min(tiles, grid_cap), C::threads, C::smem_bytes>>>(
      w, scales, global, out, rows, n, xt);
  CU(cudaGetLastError());
  return 0;
}

template <int N_MAX>
static int launch_rows(const uint8_t *w, const uint8_t *scales, float global,
                       const bf16 *x, bf16 *out, int rows, int n, float *xt) {
  return launch<N_MAX, 8, 8, 13, 2>(w, scales, global, x, out, rows, n, xt);
}
} // namespace verify_head

// Direct W4A16 projections for 16-row verification batches. Each split-K
// partition stores FP32 partials; the last partition to finish a tile sums
// them in partition order, matching the SM120 cuBLAS reduction bitwise.

// One counter per output tile, returned to zero by the block that reduces it.
constexpr int W16_COUNTERS = 512;
__device__ unsigned w16_counters[W16_COUNTERS];

// Called by every thread after its partial stores. Returns true in exactly
// one block per tile, once all `splits` partitions have stored.
__device__ __forceinline__ bool w16_last_split(unsigned *counter, int splits) {
  __shared__ bool last;
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    last = atomicAdd(counter, 1u) == unsigned(splits - 1);
    if (last)
      *counter = 0;
  }
  __syncthreads();
  if (last)
    __threadfence();
  return last;
}

// Sums `splits` partials of a 16-row by `cols`-column tile in partition order
// and rounds once to BF16, as w4a16_splitk_reduce did.
__device__ __forceinline__ void w16_reduce_tile(const float *partials,
                                                bf16 *out, int m, int first,
                                                int cols, int splits) {
  for (int e = threadIdx.x * 4; e < 16 * cols; e += blockDim.x * 4) {
    int idx = (e / cols) * m + first + e % cols;
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = 0; s < splits; ++s) {
      float4 v = __ldcg(
          reinterpret_cast<const float4 *>(partials + size_t(s) * 16 * m + idx));
      sum.x += v.x;
      sum.y += v.y;
      sum.z += v.z;
      sum.w += v.w;
    }
    __nv_bfloat162 lo = __floats2bfloat162_rn(sum.x, sum.y);
    __nv_bfloat162 hi = __floats2bfloat162_rn(sum.z, sum.w);
    *reinterpret_cast<uint2 *>(out + idx) =
        make_uint2(*reinterpret_cast<const uint32_t *>(&lo),
                   *reinterpret_cast<const uint32_t *>(&hi));
  }
}

struct W16Matrix {
  const uint8_t *w, *scales;
  float global;
  bf16 *out;
};

// K and V (256 x 6656). CUDA 13.5 accumulates each 16-wide slice of a
// 128-wide K tile independently, then adds the eight accumulators in order.
// Each of the Warps warps owns 8 / Warps slices.
template <int Warps> union W16KvShared {
  struct {
    bf16 inputs[8][16][24], weights[8][16][24];
  } tiles;
  float results[8][16][16];
};
template <int Warps>
__device__ __forceinline__ void w16_kv_tile(const W16Matrix &mat,
                                            const bf16 *x, float *partial,
                                            unsigned *counters, int tile,
                                            int split,
                                            W16KvShared<Warps> &sh) {
  using namespace nvcuda;
  constexpr int m = 256, k = 6656, splits = 16, per = 8 / Warps;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int base = tile * 16, row = lane / 2, col = lane % 2 * 8;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[per];
#pragma unroll
  for (int p = 0; p < per; p++)
    wmma::fill_fragment(acc[p], 0.f);
#pragma unroll
  for (int j = 0; j < 4; j++) {
    if ((split + j * 16) * 128 >= k)
      break;
#pragma unroll
    for (int p = 0; p < per; p++) {
      const int slice = warp + p * Warps;
      int kk = (split + j * 16) * 128 + slice * 16 + col;
      int offset = (base + row) * k + kk;
      unsigned packed = *(const unsigned *)(mat.w + offset / 2);
      float scale = fp8(mat.scales[offset / 16]);
      *(uint4 *)&sh.tiles.inputs[slice][row][col] =
          *(const uint4 *)(x + row * k + kk);
      uint4 data;
#pragma unroll
      for (int r = 0; r < 4; r++) {
        float2 q = __bfloat1622float2(__nv_cvt_fp4x2_to_bf162raw(
            (uint8_t)(packed >> (r * 8)), __NV_E2M1));
        ((__nv_bfloat162 *)&data)[r] = __floats2bfloat162_rn(
            q.x * scale * mat.global, q.y * scale * mat.global);
      }
      *(uint4 *)&sh.tiles.weights[slice][row][col] = data;
    }
    __syncwarp();
#pragma unroll
    for (int p = 0; p < per; p++) {
      const int slice = warp + p * Warps;
      wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> a;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> b;
      wmma::load_matrix_sync(a, &sh.tiles.inputs[slice][0][0], 24);
      wmma::load_matrix_sync(b, &sh.tiles.weights[slice][0][0], 24);
      wmma::mma_sync(acc[p], a, b, acc[p]);
    }
    __syncwarp();
  }
  __syncthreads();
#pragma unroll
  for (int p = 0; p < per; p++)
    wmma::store_matrix_sync(&sh.results[warp + p * Warps][0][0], acc[p], 16,
                            wmma::mem_row_major);
  __syncthreads();
  for (int e = threadIdx.x; e < 256; e += Warps * 32) {
    int y = e / 16, z = e % 16;
    float sum = sh.results[0][y][z];
#pragma unroll
    for (int i = 1; i < 8; i++)
      sum += sh.results[i][y][z];
    partial[(split * 16 + y) * m + base + z] = sum;
  }
  if (w16_last_split(counters + tile, splits))
    w16_reduce_tile(partial, mat.out, m, base, 16, splits);
}

// Q, gate (4096 x 6656, 128-wide tiles) and O (6656 x 4096, 64-wide tiles).
// Each warp owns 16 output features; the K partitions match the server's
// 16-row BF16 GEMM.
template <int Tile, int Warps> struct W16ProjShared {
  bf16 weights[Warps][16][Tile + 8];
  bf16 inputs[16][Tile + 8];
};
template <int M, int K, int Splits, int Tile, int Warps>
__device__ __forceinline__ void
w16_projection_tile(const W16Matrix &mat, const bf16 *x, float *partials,
                    unsigned *counters, int tile, int split,
                    W16ProjShared<Tile, Warps> &sh) {
  using namespace nvcuda;
  constexpr int stride = Tile + 8;
  const int warp = threadIdx.x / 32;
  const int first = (tile * Warps + warp) * 16;
  const int lane = threadIdx.x % 32;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[Tile == 128 ? 3 : 1];
  for (auto &fragment : acc)
    wmma::fill_fragment(fragment, 0.f);
  for (int k0 = split * Tile; k0 < K; k0 += Splits * Tile) {
#pragma unroll
    for (int idx = threadIdx.x; idx < 16 * Tile / 8; idx += Warps * 32) {
      int r = idx / (Tile / 8), c = idx % (Tile / 8) * 8;
      *(uint4 *)&sh.inputs[r][c] = *(const uint4 *)(x + r * K + k0 + c);
    }
    int row = lane / 2;
    int col = (lane % 2) * 32;
#pragma unroll
    for (int j = 0; j < Tile; j += 64) {
      int offset = (first + row) * K + k0 + col + j;
      uint4 packed = *(const uint4 *)(mat.w + offset / 2);
      uint16_t sc = *(const uint16_t *)(mat.scales + offset / 16);
      float sa = fp8(sc & 255), sb = fp8(sc >> 8);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        float s = i < 2 ? sa : sb;
        uint4 group;
#pragma unroll
        for (int r = 0; r < 4; r++) {
          uint8_t pair = ((uint32_t *)&packed)[i] >> (r * 8);
          __nv_bfloat162 q = __nv_cvt_fp4x2_to_bf162raw(pair, __NV_E2M1);
          float2 v;
          if constexpr (Tile == 64) {
            // E2M1 times E4M3 fits exactly in BF16. The paired multiply
            // helps O, while Q and gate run faster with scalar multiplies.
            v = __bfloat1622float2(__hmul2(q, __float2bfloat162_rn(s)));
          } else {
            v = __bfloat1622float2(q);
            v.x *= s;
            v.y *= s;
          }
          ((__nv_bfloat162 *)&group)[r] =
              __floats2bfloat162_rn(v.x * mat.global, v.y * mat.global);
        }
        *(uint4 *)&sh.weights[warp][row][col + j + i * 8] = group;
      }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Tile; j += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> a;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> b;
      wmma::load_matrix_sync(a, &sh.inputs[0][j], stride);
      wmma::load_matrix_sync(b, &sh.weights[warp][0][j], stride);
      int group = Tile == 128 ? (j / 16) % 3 : 0;
      wmma::mma_sync(acc[group], a, b, acc[group]);
    }
    __syncthreads();
  }
  if constexpr (Tile == 128) {
#pragma unroll
    for (int i = 0; i < acc[0].num_elements; i++) {
      // Match the SM120 cuBLAS reduction in each 8-row by 16-column quadrant.
      // A different addition order can change greedy draft acceptance.
      float a = acc[0].x[i], b = acc[1].x[i], c = acc[2].x[i];
      bool right = first & 16;
      acc[0].x[i] = i & 2 ? (right ? a + b + c : a + c + b)
                          : (right ? b + c + a : a + b + c);
    }
  }
  wmma::store_matrix_sync(partials + split * 16 * M + first, acc[0], M,
                          wmma::mem_row_major);
  if (w16_last_split(counters + tile, Splits))
    w16_reduce_tile(partials, mat.out, M, tile * Warps * 16, Warps * 16,
                    Splits);
}

// Q, gate, K and V of one layer share their input, so one launch covers all
// four. KvFirst schedules the K and V blocks ahead of Q and gate.
constexpr int W16_Q_SPLITS = 10, W16_KV_SPLITS = 16, W16_O_SPLITS = 5;
template <int Warps> struct W16Qkvg {
  static constexpr int q_tiles = 4096 / (16 * Warps);
  static constexpr int q_blocks = q_tiles * W16_Q_SPLITS;
  static constexpr int kv_blocks = 16 * W16_KV_SPLITS;
  static constexpr int blocks = 2 * q_blocks + 2 * kv_blocks;
  static constexpr size_t q_partials = size_t(W16_Q_SPLITS) * 16 * 4096;
  static constexpr size_t kv_partials = size_t(W16_KV_SPLITS) * 16 * 256;
};
template <int Warps, bool KvFirst>
__global__ void __launch_bounds__(Warps * 32)
    w16_qkvg(W16Matrix q, W16Matrix gate, W16Matrix k, W16Matrix v,
             const bf16 *__restrict__ x, float *partials) {
  using L = W16Qkvg<Warps>;
  __shared__ __align__(32) union {
    W16ProjShared<128, Warps> proj;
    W16KvShared<Warps> kv;
  } sh;
  int b = KvFirst ? (blockIdx.x + 2 * L::q_blocks) % L::blocks : blockIdx.x;
  if (b < 2 * L::q_blocks) {
    bool is_gate = b >= L::q_blocks;
    b -= is_gate * L::q_blocks;
    w16_projection_tile<4096, 6656, W16_Q_SPLITS, 128, Warps>(
        is_gate ? gate : q, x, partials + is_gate * L::q_partials,
        w16_counters + is_gate * L::q_tiles, b % L::q_tiles, b / L::q_tiles,
        sh.proj);
  } else {
    b -= 2 * L::q_blocks;
    bool is_v = b >= L::kv_blocks;
    b -= is_v * L::kv_blocks;
    w16_kv_tile<Warps>(is_v ? v : k, x,
                       partials + 2 * L::q_partials + is_v * L::kv_partials,
                       w16_counters + 2 * L::q_tiles + is_v * 16, b % 16,
                       b / 16, sh.kv);
  }
}

// Standalone projections share the counters after the fused launch's.
constexpr int W16_SOLO_COUNTERS = 256;
template <int Warps>
__global__ void __launch_bounds__(Warps * 32)
    w16_kv(W16Matrix mat, const bf16 *__restrict__ x, float *partials) {
  __shared__ __align__(32) W16KvShared<Warps> sh;
  w16_kv_tile<Warps>(mat, x, partials, w16_counters + W16_SOLO_COUNTERS,
                     blockIdx.x, blockIdx.y, sh);
}
template <int M, int K, int Splits, int Tile, int Warps>
__global__ void __launch_bounds__(Warps * 32)
    w16_projection(W16Matrix mat, const bf16 *__restrict__ x,
                   float *partials) {
  __shared__ __align__(32) W16ProjShared<Tile, Warps> sh;
  w16_projection_tile<M, K, Splits, Tile, Warps>(
      mat, x, partials, w16_counters + W16_SOLO_COUNTERS, blockIdx.x,
      blockIdx.y, sh);
}

constexpr int W16_QKVG_WARPS = 4, W16_KV_WARPS = 8, W16_O_WARPS = 4;
constexpr bool W16_KV_FIRST = false;
static_assert(2 * W16Qkvg<W16_QKVG_WARPS>::q_tiles + 32 <= W16_SOLO_COUNTERS);
static_assert(6656 / (16 * W16_O_WARPS) <= W16_COUNTERS - W16_SOLO_COUNTERS);

extern "C" int gl_gemm4_n16(Context *c, const void *w, const void *scales,
                            float global, const void *x, void *out, int m,
                            int n, int k) {
  if (n != 16)
    return -1;
  W16Matrix mat{(const uint8_t *)w, (const uint8_t *)scales, global,
                (bf16 *)out};
  auto xb = (const bf16 *)x;
  auto buf = (float *)c->workspace;
  if (m == 256 && k == 6656)
    w16_kv<W16_KV_WARPS>
        <<<dim3(16, W16_KV_SPLITS), W16_KV_WARPS * 32>>>(mat, xb, buf);
  else if (m == 4096 && k == 6656)
    w16_projection<4096, 6656, W16_Q_SPLITS, 128, 4>
        <<<dim3(4096 / 64, W16_Q_SPLITS), 128>>>(mat, xb, buf);
  else if (m == 6656 && k == 4096)
    w16_projection<6656, 4096, W16_O_SPLITS, 64, W16_O_WARPS>
        <<<dim3(6656 / (16 * W16_O_WARPS), W16_O_SPLITS), W16_O_WARPS * 32>>>(
            mat, xb, buf);
  else
    return -1;
  CU(cudaGetLastError());
  return 0;
}

// Q and gate are 4096 x 6656, K and V 256 x 6656, all over the same 16 rows.
extern "C" int gl_qkvg_n16(Context *c, const void *const w[4],
                           const void *const scales[4], const float global[4],
                           const void *x, void *const out[4]) {
  W16Matrix mats[4];
  for (int i = 0; i < 4; i++)
    mats[i] = {(const uint8_t *)w[i], (const uint8_t *)scales[i], global[i],
               (bf16 *)out[i]};
  using L = W16Qkvg<W16_QKVG_WARPS>;
  w16_qkvg<W16_QKVG_WARPS, W16_KV_FIRST><<<L::blocks, W16_QKVG_WARPS * 32>>>(
      mats[0], mats[1], mats[2], mats[3], (const bf16 *)x,
      (float *)c->workspace);
  CU(cudaGetLastError());
  return 0;
}

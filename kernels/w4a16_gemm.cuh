template <int SPLITS>
__global__ void __launch_bounds__(256)
    w4a16_splitk_reduce(const float *__restrict__ partials,
                        bf16 *__restrict__ out, int total_elems) {
  int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  if (idx >= total_elems)
    return;
  float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
  for (int s = 0; s < SPLITS; ++s) {
    float4 v = *reinterpret_cast<const float4 *>(partials +
                                                 size_t(s) * total_elems + idx);
    sum.x += v.x;
    sum.y += v.y;
    sum.z += v.z;
    sum.w += v.w;
  }

  __nv_bfloat162 lo = __floats2bfloat162_rn(sum.x, sum.y);
  __nv_bfloat162 hi = __floats2bfloat162_rn(sum.z, sum.w);
  uint2 packed = make_uint2(*reinterpret_cast<const uint32_t *>(&lo),
                            *reinterpret_cast<const uint32_t *>(&hi));
  *reinterpret_cast<uint2 *>(out + idx) = packed;
}

// Verification uses the same K partitions as the server's 16-row BF16 GEMM.
template <int M, int K, int Splits, int Tile>
__global__ void verify_projection(const uint8_t *w, const uint8_t *scales,
                                  float global, const bf16 *x,
                                  float *partials) {
  using namespace nvcuda;
  constexpr int stride = Tile + 8;
  constexpr int warps = 4;
  __shared__ __align__(32) bf16 weights[warps][16][stride];
  __shared__ __align__(32) bf16 inputs[16][stride];
  const int warp = threadIdx.x / 32;
  const int first = (blockIdx.x * warps + warp) * 16;
  const int lane = threadIdx.x % 32;
  const int split = blockIdx.y;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[Tile == 128 ? 3 : 1];
  for (auto &fragment : acc)
    wmma::fill_fragment(fragment, 0.f);
  for (int k0 = split * Tile; k0 < K; k0 += Splits * Tile) {
#pragma unroll
    for (int idx = threadIdx.x; idx < 16 * Tile / 8; idx += warps * 32) {
      int r = idx / (Tile / 8), c = idx % (Tile / 8) * 8;
      *(uint4 *)&inputs[r][c] = *(const uint4 *)(x + r * K + k0 + c);
    }
    int row = lane / 2;
    int col = (lane % 2) * 32;
#pragma unroll
    for (int j = 0; j < Tile; j += 64) {
      int offset = (first + row) * K + k0 + col + j;
      uint4 packed = *(const uint4 *)(w + offset / 2);
      uint16_t sc = *(const uint16_t *)(scales + offset / 16);
      float sa = fp8(sc & 255), sb = fp8(sc >> 8);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        float s = i < 2 ? sa : sb;
        uint4 group;
#pragma unroll
        for (int r = 0; r < 4; r++) {
          uint8_t pair = ((uint32_t *)&packed)[i] >> (r * 8);
          float2 q =
              __bfloat1622float2(__nv_cvt_fp4x2_to_bf162raw(pair, __NV_E2M1));
          ((__nv_bfloat162 *)&group)[r] =
              __floats2bfloat162_rn(q.x * s * global, q.y * s * global);
        }
        *(uint4 *)&weights[warp][row][col + j + i * 8] = group;
      }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Tile; j += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> a;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> b;
      wmma::load_matrix_sync(a, &inputs[0][j], stride);
      wmma::load_matrix_sync(b, &weights[warp][0][j], stride);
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
}
template <int M, int K, int Splits, int Tile>
static void project(Context *c, const void *w, const void *scales, float global,
                    const void *x, void *out) {
  float *buf = (float *)c->workspace;
  verify_projection<M, K, Splits, Tile><<<dim3(M / 64, Splits), 128>>>(
      (const uint8_t *)w, (const uint8_t *)scales, global, (const bf16 *)x,
      buf);
  w4a16_splitk_reduce<Splits><<<M / 64, 256>>>(buf, (bf16 *)out, M * 16);
}
extern "C" int gl_gemm4_n16(Context *c, const void *w, const void *scales,
                            float global, const void *x, void *out, int m,
                            int n, int k) {
  if (n != 16)
    return -1;
  if (m == 4096 && k == 6656)
    project<4096, 6656, 10, 128>(c, w, scales, global, x, out);
  else if (m == 6656 && k == 4096)
    project<6656, 4096, 5, 64>(c, w, scales, global, x, out);
  else
    return -1;
  CU(cudaGetLastError());
  return 0;
}

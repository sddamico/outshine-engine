#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <type_traits>

using bf16 = __nv_bfloat16;
static thread_local char error_text[512];
#define CU(call)                                                               \
  do {                                                                         \
    auto e = (call);                                                           \
    if (e != cudaSuccess) {                                                    \
      snprintf(error_text, sizeof(error_text), "%s: %s", #call,                \
               cudaGetErrorString(e));                                         \
      return -1;                                                               \
    }                                                                          \
  } while (0)
#define BL(call)                                                               \
  do {                                                                         \
    auto e = (call);                                                           \
    if (e != CUBLAS_STATUS_SUCCESS) {                                          \
      snprintf(error_text, sizeof(error_text), "%s: cuBLAS status %d", #call,  \
               int(e));                                                        \
      return -1;                                                               \
    }                                                                          \
  } while (0)
// Programmatic dependent launch lets a kernel start while its predecessor in
// the stream is still running. Decode spends most of its time streaming
// weights that no predecessor writes, so dependents fetch those early and
// only wait before touching activations. A dependent must call
// await_prerequisites before reading earlier results or writing anything;
// a predecessor calls release_dependents to let them start. Both are no-ops
// for ordinary launches.
__device__ __forceinline__ void await_prerequisites() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ void release_dependents() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
template <typename... Params, typename... Args>
static cudaError_t launch_after(void (*kernel)(Params...), dim3 grid,
                                dim3 block, Args... args) {
  cudaLaunchAttribute overlap{};
  overlap.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  overlap.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = grid;
  config.blockDim = block;
  config.attrs = &overlap;
  config.numAttrs = 1;
  return cudaLaunchKernelEx(&config, kernel, args...);
}

struct Context {
  cublasLtHandle_t lt;
  cublasHandle_t blas;
  void *workspace;
  size_t workspace_bytes = 32 << 20;
  int sms;
};

extern "C" const char *gl_error() { return error_text; }
extern "C" int gl_init(Context **result) {
  cudaDeviceProp prop;
  CU(cudaGetDeviceProperties(&prop, 0));
  if (prop.major != 12 || prop.minor != 0) {
    snprintf(error_text, sizeof(error_text), "Requires SM120, found SM%d%d",
             prop.major, prop.minor);
    return -1;
  }
  auto c = new Context{};
  c->sms = prop.multiProcessorCount;
  BL(cublasLtCreate(&c->lt));
  BL(cublasCreate(&c->blas));
  CU(cudaMalloc(&c->workspace, c->workspace_bytes));
  *result = c;
  return 0;
}
extern "C" void gl_destroy(Context *c) {
  if (c) {
    cudaFree(c->workspace);
    cublasDestroy(c->blas);
    cublasLtDestroy(c->lt);
    delete c;
  }
}
extern "C" int gl_alloc(void **p, size_t bytes) {
  CU(cudaMalloc(p, bytes));
  CU(cudaMemset(*p, 0, bytes));
  return 0;
}
extern "C" void gl_free(void *p) { cudaFree(p); }
extern "C" int gl_upload(void *dst, const void *src, size_t bytes) {
  CU(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
  return 0;
}
extern "C" int gl_download(void *dst, const void *src, size_t bytes) {
  CU(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost));
  return 0;
}
extern "C" int gl_sync() {
  CU(cudaDeviceSynchronize());
  return 0;
}

__device__ float fp4(uint8_t n) {
  const float lut[8] = {0, .5, 1, 1.5, 2, 3, 4, 6};
  return (n & 8) ? -lut[n & 7] : lut[n & 7];
}
__device__ float fp8(uint8_t b) {
  __nv_fp8_e4m3 x;
  x.__x = b;
  return float(x);
}
__device__ size_t scale_idx(int row, int block, int blocks) {
  int padded = (blocks + 3) / 4 * 4;
  return size_t(row / 128) * 128 * padded + size_t(block / 4) * 512 +
         (row % 32) * 16 + (row % 128 / 32) * 4 + block % 4;
}
__global__ void swizzle(const uint8_t *src, uint8_t *dst, int rows,
                        int blocks) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < rows * blocks)
    dst[scale_idx(i / blocks, i % blocks, blocks)] = src[i];
}
extern "C" int gl_swizzle(const void *src, void *dst, int rows, int blocks) {
  swizzle<<<(rows * blocks + 255) / 256, 256>>>((const uint8_t *)src,
                                                (uint8_t *)dst, rows, blocks);
  CU(cudaGetLastError());
  return 0;
}
__device__ float sum_block(float x) {
  __shared__ float scratch[32];
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  for (int delta = 16; delta; delta /= 2)
    x += __shfl_down_sync(0xffffffff, x, delta);
  if (lane == 0)
    scratch[warp] = x;
  __syncthreads();
  x = threadIdx.x < blockDim.x / 32 ? scratch[lane] : 0;
  if (warp == 0)
    for (int delta = 16; delta; delta /= 2)
      x += __shfl_down_sync(0xffffffff, x, delta);
  if (threadIdx.x == 0)
    scratch[0] = x;
  __syncthreads();
  return scratch[0];
}
__global__ void norm(const bf16 *x, const bf16 *w, const bf16 *bias, bf16 *y,
                     int width, float eps, int mode) {
  int row = blockIdx.x;
  float sum = 0, sq = 0;
  for (int j = threadIdx.x; j < width; j += blockDim.x) {
    float v = float(x[row * width + j]);
    sum += v;
    sq += v * v;
  }
  float mean = mode == 3 ? sum_block(sum) / width : 0;
  float r = rsqrtf(fmaxf(sum_block(sq) / width - mean * mean, 0.f) + eps);
  for (int j = threadIdx.x; j < width; j += blockDim.x) {
    float weight = w ? float(w[j]) : 1.f;
    if (mode == 1)
      weight += 1;
    y[row * width + j] = bf16((float(x[row * width + j]) - mean) * r * weight +
                              (bias ? float(bias[j]) : 0.f));
  }
}
// Keep each thread's 26 values live across the reduction. The 256-lane
// stride preserves the generic kernel's FP32 accumulation order.
template <bool Offset, bool Residual = false, bool Next = false>
__global__ void rms_hidden(const bf16 *x, const bf16 *w, bf16 *y, float eps,
                           const bf16 *next_w = nullptr, bf16 *next = nullptr,
                           float next_eps = 0) {
  release_dependents();
  constexpr int width = 6656;
  int start = blockIdx.x * width + threadIdx.x;
  float v[width / 256], weight[width / 256];
  float residual[width / 256], gain[width / 256];
  float sq = 0;
#pragma unroll
  for (int i = 0; i < width / 256; i++) {
    if constexpr (Next)
      gain[i] = 1.f + float(next_w[threadIdx.x + 256 * i]);
    if constexpr (Residual)
      residual[i] = float(y[start + 256 * i]);
    v[i] = float(x[start + 256 * i]);
    weight[i] = w ? float(w[threadIdx.x + 256 * i]) : 1.f;
    if constexpr (Offset)
      weight[i] += 1.f;
    sq += v[i] * v[i];
  }
  float r = rsqrtf(fmaxf(sum_block(sq) / width, 0.f) + eps);
#pragma unroll
  for (int i = 0; i < width / 256; i++) {
    bf16 normalized = bf16(v[i] * r * weight[i]);
    if constexpr (Residual)
      normalized = bf16(residual[i] + float(normalized));
    y[start + 256 * i] = normalized;
    if constexpr (Next)
      v[i] = float(normalized);
  }
  if constexpr (Next) {
    // The second reduction reuses the first reduction's shared scratch.
    __syncthreads();
    float sum = 0;
#pragma unroll
    for (int i = 0; i < width / 256; i++)
      sum += v[i] * v[i];
    float inv = rsqrtf(fmaxf(sum_block(sum) / width, 0.f) + next_eps);
#pragma unroll
    for (int i = 0; i < width / 256; i++)
      next[start + 256 * i] = bf16(v[i] * inv * gain[i]);
  }
}
__device__ __forceinline__ float2 bf162_to_f2(uint32_t u) {
  return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u));
}
__device__ __forceinline__ uint32_t f2_to_bf162(float a, float b) {
  __nv_bfloat162 h = __float22bfloat162_rn(make_float2(a, b));
  return *reinterpret_cast<const uint32_t *>(&h);
}
// Four warps own two adjacent logical lanes each (128B coalesced BF162 loads)
// and reproduce rms_hidden's 256-lane reduction tree with one barrier per norm.
__device__ __forceinline__ float reduce_256_v2(float sq0, float sq1,
                                               float smem[8]) {
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int delta = 8; delta; delta >>= 1) {
    sq0 += __shfl_down_sync(0xffffffff, sq0, delta);
    sq1 += __shfl_down_sync(0xffffffff, sq1, delta);
  }
  float wsum = sq0 + sq1;
  if ((lane & 15) == 0)
    smem[warp * 2 + (lane >> 4)] = wsum;
  __syncthreads();
  float e0 = smem[0] + smem[4], e1 = smem[1] + smem[5];
  float e2 = smem[2] + smem[6], e3 = smem[3] + smem[7];
  return (e0 + e2) + (e1 + e3);
}
// Bitwise equal to rms_hidden<true, true, true>. Preload issues every weight
// and residual read before the first reduction, which wins for a single row.
template <bool Preload>
__global__ void __launch_bounds__(128)
    residual_norm_v2(const bf16 *__restrict__ x, const bf16 *__restrict__ w,
                     bf16 *__restrict__ y, float eps,
                     const bf16 *__restrict__ next_w, bf16 *__restrict__ next,
                     float next_eps) {
  release_dependents();
  constexpr int width = 6656;
  constexpr int slices = width / 256;
  __shared__ float smem1[8], smem2[8];
  int row = blockIdx.x, tid = threadIdx.x;
  auto x1 = reinterpret_cast<const uint32_t *>(x + size_t(row) * width);
  auto w1 = reinterpret_cast<const uint32_t *>(w);
  auto y1 = reinterpret_cast<uint32_t *>(y + size_t(row) * width);
  auto nw1 = reinterpret_cast<const uint32_t *>(next_w);

  uint32_t vx[slices];
#pragma unroll
  for (int i = 0; i < slices; i++)
    vx[i] = x1[tid + 128 * i];
  uint32_t vw[Preload ? slices : 1], vy[Preload ? slices : 1];
  if constexpr (Preload) {
#pragma unroll
    for (int i = 0; i < slices; i++) {
      vw[i] = w1[tid + 128 * i];
      vy[i] = y1[tid + 128 * i];
    }
  }
  float sq0 = 0.f, sq1 = 0.f;
#pragma unroll
  for (int i = 0; i < slices; i++) {
    float2 a = bf162_to_f2(vx[i]);
    sq0 += a.x * a.x;
    sq1 += a.y * a.y;
  }
  float r = rsqrtf(fmaxf(reduce_256_v2(sq0, sq1, smem1) / width, 0.f) + eps);

  uint32_t vnw[Preload ? slices : 1];
  if constexpr (Preload) {
#pragma unroll
    for (int i = 0; i < slices; i++)
      vnw[i] = nw1[tid + 128 * i];
  }
  float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
  for (int i = 0; i < slices; i++) {
    float2 xf = bf162_to_f2(vx[i]);
    float2 wf = bf162_to_f2(Preload ? vw[i] : w1[tid + 128 * i]);
    float2 yf = bf162_to_f2(Preload ? vy[i] : y1[tid + 128 * i]);
    uint32_t norm =
        f2_to_bf162((xf.x * r) * (wf.x + 1.f), (xf.y * r) * (wf.y + 1.f));
    float2 nf = bf162_to_f2(norm);
    uint32_t out = f2_to_bf162(yf.x + nf.x, yf.y + nf.y);
    y1[tid + 128 * i] = out;
    vx[i] = out;
    float2 of = bf162_to_f2(out);
    sum0 += of.x * of.x;
    sum1 += of.y * of.y;
  }
  float inv =
      rsqrtf(fmaxf(reduce_256_v2(sum0, sum1, smem2) / width, 0.f) + next_eps);
  auto n1 = reinterpret_cast<uint32_t *>(next + size_t(row) * width);
#pragma unroll
  for (int i = 0; i < slices; i++) {
    float2 of = bf162_to_f2(vx[i]);
    float2 gf = bf162_to_f2(Preload ? vnw[i] : nw1[tid + 128 * i]);
    n1[tid + 128 * i] =
        f2_to_bf162((of.x * inv) * (1.f + gf.x), (of.y * inv) * (1.f + gf.y));
  }
}
extern "C" int gl_residual_norm(const void *x, const void *w, void *residual,
                                int rows, float eps, const void *next_w,
                                void *next, float next_eps) {
  if (rows == 1)
    residual_norm_v2<true><<<1, 128>>>(
        (const bf16 *)x, (const bf16 *)w, (bf16 *)residual, eps,
        (const bf16 *)next_w, (bf16 *)next, next_eps);
  else
    rms_hidden<true, true, true><<<rows, 256>>>(
        (const bf16 *)x, (const bf16 *)w, (bf16 *)residual, eps,
        (const bf16 *)next_w, (bf16 *)next, next_eps);
  CU(cudaGetLastError());
  return 0;
}
extern "C" int gl_post_norm(const void *x, const void *w, void *residual,
                            int rows, float eps) {
  rms_hidden<true, true><<<rows, 256>>>(
      (const bf16 *)x, (const bf16 *)w, (bf16 *)residual, eps);
  CU(cudaGetLastError());
  return 0;
}
extern "C" int gl_norm(const void *x, const void *w, const void *bias, void *y,
                       int rows, int width, float eps, int mode) {
  if (width == 6656 && !bias && mode == 1 && w)
    rms_hidden<true><<<rows, 256>>>((const bf16 *)x, (const bf16 *)w, (bf16 *)y, eps);
  else if (width == 6656 && !bias && mode == 0)
    rms_hidden<false><<<rows, 256>>>((const bf16 *)x, (const bf16 *)w, (bf16 *)y, eps);
  else
    norm<<<rows, 256>>>((const bf16 *)x, (const bf16 *)w, (const bf16 *)bias,
                      (bf16 *)y, width, eps, mode);
  CU(cudaGetLastError());
  return 0;
}
__global__ void embed(const uint8_t *w, const uint8_t *scales, float global,
                      bf16 *out, int token, int width) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= width)
    return;
  size_t idx = size_t(token) * width + j;
  out[j] = bf16(fp4((w[idx / 2] >> (4 * (idx % 2))) & 15) *
                fp8(scales[idx / 16]) * global);
}
extern "C" int gl_embed(const void *w, const void *scales, float global,
                        void *out, int token, int width) {
  embed<<<(width + 255) / 256, 256>>>((const uint8_t *)w,
                                      (const uint8_t *)scales, global,
                                      (bf16 *)out, token, width);
  CU(cudaGetLastError());
  return 0;
}
__global__ void gemv4(const uint8_t *w, const uint8_t *scales, float global,
                      const bf16 *x, bf16 *out, int rows, int width) {
  int row = blockIdx.x;
  float acc = 0;
  for (int j = threadIdx.x; j < width; j += blockDim.x) {
    size_t idx = size_t(row) * width + j;
    float a = float(bf16(fp4((w[idx / 2] >> (4 * (idx % 2))) & 15) *
                         fp8(scales[idx / 16]) * global));
    acc += a * float(x[j]);
  }
  acc = sum_block(acc);
  if (threadIdx.x == 0)
    out[row] = bf16(acc);
}
// gemv4_staged produces bit-identical results to gemv4: each thread owns the
// same columns, accumulates them in the same order and reduces through the
// same tree. It is faster because rows arrive through 16-byte loads into
// shared memory, x stays in registers across ROWS rows, and decoding avoids
// the conversion pipe, which bounds gemv4.
//
// E2M1 and E4M3 decode by placing the code bits in a float's exponent and
// mantissa fields and rescaling by the bias difference; this is exact for
// zero, subnormal and normal codes. E4M3 0x7f/0xff (NaN) decode as 480
// rather than NaN; ModelOpt scales never use them.
__device__ __forceinline__ float bf16_round(float v) {
  uint32_t u = __float_as_uint(v);
  return __uint_as_float((u + 0x7fffu + ((u >> 16) & 1)) & 0xffff0000u);
}
template <int ROWS, int ITERS>
__global__ void __launch_bounds__(256)
    gemv4_staged(const uint8_t *w, const uint8_t *scales, float global,
                 const bf16 *x, bf16 *out, int rows) {
  constexpr int width = ITERS * 256, nw = width / 32, ns = width / 256;
  __shared__ uint4 stage[ROWS][nw + ns];
  __shared__ float scratch[ROWS][8];
  int row0 = blockIdx.x * ROWS, t = threadIdx.x;
  int lane = t % 32, warp = t / 32;
#pragma unroll
  for (int r = 0; r < ROWS; r++) {
    if (row0 + r >= rows)
      break;
    auto wr = (const uint4 *)(w + size_t(row0 + r) * width / 2);
    auto sr = (const uint4 *)(scales + size_t(row0 + r) * width / 16);
    for (int i = t; i < nw; i += 256)
      stage[r][i] = __ldcs(wr + i);
    if (t < ns)
      stage[r][nw + t] = __ldcs(sr + t);
  }
  auto xs = (const uint16_t *)x;
  float xv[ITERS];
#pragma unroll
  for (int i = 0; i < ITERS; i++)
    xv[i] = __uint_as_float(uint32_t(xs[t + 256 * i]) << 16);
  __syncthreads();
  int shift = 4 * (t % 2);
  float acc[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; r++) {
    auto ws = (const uint8_t *)stage[r], ss = ws + width / 2;
    acc[r] = 0;
#pragma unroll
    for (int i = 0; i < ITERS; i++) {
      int j = t + 256 * i;
      uint32_t n = uint32_t(ws[j / 2]) >> shift;
      uint32_t b = ss[j / 16];
      float q = __uint_as_float(((n & 7) << 22) | ((n & 8) << 28)) * 0x1p126f;
      float s =
          __uint_as_float(((b & 0x7f) << 20) | ((b & 0x80) << 24)) * 0x1p120f;
      acc[r] += bf16_round(q * s * global) * xv[i];
    }
  }
#pragma unroll
  for (int r = 0; r < ROWS; r++) {
    for (int delta = 16; delta; delta /= 2)
      acc[r] += __shfl_down_sync(0xffffffff, acc[r], delta);
    if (lane == 0)
      scratch[r][warp] = acc[r];
  }
  __syncthreads();
  if (warp == 0)
#pragma unroll
    for (int r = 0; r < ROWS; r++) {
      float sum = lane < 8 ? scratch[r][lane] : 0;
      for (int delta = 16; delta; delta /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, delta);
      if (lane == 0 && row0 + r < rows)
        out[row0 + r] = bf16(sum);
    }
}
// Eight adjacent columns per lane keep loads coalesced. The raw E2M1
// bits represent values scaled by 2^-126. Split the compensating exponent
// between the E4M3 and global scales so the products stay representable.
template <int K> __device__ __forceinline__ float decode_fp4_raw(uint32_t w8) {
  constexpr int se = 22 - 4 * K;
  constexpr int ss = 28 - 4 * K;
  uint32_t e;
  if constexpr (se > 0)
    e = (w8 << se) & 0x01c00000u;
  else if constexpr (se < 0)
    e = (w8 >> -se) & 0x01c00000u;
  else
    e = w8 & 0x01c00000u;
  uint32_t s;
  if constexpr (ss > 0)
    s = (w8 << ss) & 0x80000000u;
  else
    s = w8 & 0x80000000u;
  return __uint_as_float(e | s);
}

template <int K0>
__device__ __forceinline__ void fma_pair_raw(float &acc0, float &acc1,
                                             uint32_t w8, float s_big,
                                             float g_scaled, uint32_t x2) {
  float v0 = (decode_fp4_raw<K0>(w8) * s_big) * g_scaled;
  float v1 = (decode_fp4_raw<K0 + 1>(w8) * s_big) * g_scaled;
  __nv_bfloat162 h2 = __float22bfloat162_rn(make_float2(v0, v1));
  uint32_t u = *reinterpret_cast<const uint32_t *>(&h2);
  float q0 = __uint_as_float(u << 16);
  float q1 = __uint_as_float(u & 0xffff0000u);
  float x0 = __uint_as_float(x2 << 16);
  float x1 = __uint_as_float(x2 & 0xffff0000u);
  acc0 += q0 * x0;
  acc1 += q1 * x1;
}

__device__ __forceinline__ void
fma_8_raw(float acc[8], uint32_t w8, float s_big, float g_scaled, uint4 x8) {
  fma_pair_raw<0>(acc[0], acc[1], w8, s_big, g_scaled, x8.x);
  fma_pair_raw<2>(acc[2], acc[3], w8, s_big, g_scaled, x8.y);
  fma_pair_raw<4>(acc[4], acc[5], w8, s_big, g_scaled, x8.z);
  fma_pair_raw<6>(acc[6], acc[7], w8, s_big, g_scaled, x8.w);
}

__device__ __forceinline__ float reduce_warp8_exact(float acc[8]) {
#pragma unroll
  for (int k = 0; k < 8; k++)
    acc[k] += __shfl_down_sync(0xffffffff, acc[k], 2);
#pragma unroll
  for (int k = 0; k < 8; k++)
    acc[k] += __shfl_down_sync(0xffffffff, acc[k], 1);
  float a0 = acc[0] + acc[4], a1 = acc[1] + acc[5];
  float a2 = acc[2] + acc[6], a3 = acc[3] + acc[7];
  float wsum = __fadd_rn((a0 + a2) + (a1 + a3), 0.0f);
  wsum += __shfl_down_sync(0xffffffff, wsum, 16);
  wsum += __shfl_down_sync(0xffffffff, wsum, 8);
  wsum += __shfl_down_sync(0xffffffff, wsum, 4);
  return wsum;
}

template <int ROWS, int ITERS, int WPB>
__device__ __forceinline__ void
    gemv4_rows_warp(int block, const uint8_t *__restrict__ w,
               const uint8_t *__restrict__ scales, float g_scaled,
               const bf16 *__restrict__ x, bf16 *__restrict__ out, int rows) {
  static_assert(ITERS % 2 == 0);
  constexpr int width = ITERS * 256;
  constexpr int PAIRS = ITERS / 2;
  int warp = block * WPB + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  int row0 = warp * ROWS;
  if (row0 >= rows)
    return;

  const uint32_t *wr[ROWS];
  const uint8_t *sr[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; r++) {
    int rr = (r == 0) ? row0 : min(row0 + r, rows - 1);
    wr[r] =
        reinterpret_cast<const uint32_t *>(w + size_t(rr) * (width / 2)) + lane;
    sr[r] = scales + size_t(rr) * (width / 16) + lane;
  }
  const uint4 *xr = reinterpret_cast<const uint4 *>(x) + lane;

  float acc[ROWS][8];
#pragma unroll
  for (int r = 0; r < ROWS; r++)
#pragma unroll
    for (int k = 0; k < 8; k++)
      acc[r][k] = 0.0f;

  uint32_t cur_w0[ROWS], cur_w1[ROWS];
  uint8_t cur_s[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; r++) {
    cur_w0[r] = __ldcs(wr[r]);
    cur_w1[r] = __ldcs(wr[r] + 32);
    cur_s[r] = __ldcs(sr[r]);
  }
  if constexpr (ROWS == 1)
    await_prerequisites();

#pragma unroll 1
  for (int p = 0; p < PAIRS; p++) {
    uint32_t nxt_w0[ROWS], nxt_w1[ROWS];
    uint8_t nxt_s[ROWS];
    if (p + 1 < PAIRS) {
      int np = p + 1;
#pragma unroll
      for (int r = 0; r < ROWS; r++) {
        nxt_w0[r] = __ldcs(wr[r] + np * 64);
        nxt_w1[r] = __ldcs(wr[r] + np * 64 + 32);
        nxt_s[r] = __ldcs(sr[r] + np * 32);
      }
    }
    uint4 x0 = __ldg(xr + p * 64);
    uint4 x1 = __ldg(xr + p * 64 + 32);
#pragma unroll
    for (int r = 0; r < ROWS; r++) {
      float s_all = fp8(cur_s[r]) * 0x1p90f;
      float s0 = __shfl_sync(0xffffffff, s_all, lane >> 1);
      float s1 = __shfl_sync(0xffffffff, s_all, 16 + (lane >> 1));
      fma_8_raw(acc[r], cur_w0[r], s0, g_scaled, x0);
      fma_8_raw(acc[r], cur_w1[r], s1, g_scaled, x1);
    }
    if (p + 1 < PAIRS) {
#pragma unroll
      for (int r = 0; r < ROWS; r++) {
        cur_w0[r] = nxt_w0[r];
        cur_w1[r] = nxt_w1[r];
        cur_s[r] = nxt_s[r];
      }
    }
  }

#pragma unroll
  for (int r = 0; r < ROWS; r++) {
    float sum = reduce_warp8_exact(acc[r]);
    if (lane == 0 && row0 + r < rows)
      out[row0 + r] = bf16(sum);
  }
}

template <int ROWS, int ITERS, int WPB>
__global__ void __launch_bounds__(WPB * 32)
    gemv4_warp(const uint8_t *w, const uint8_t *scales, float global,
               const bf16 *x, bf16 *out, int rows) {
  gemv4_rows_warp<ROWS, ITERS, WPB>(blockIdx.x, w, scales, global, x, out, rows);
}
struct Projection {
  const uint8_t *w, *scales;
  bf16 *out;
  float global;
};
__global__ void project_attention(const bf16 *x, Projection q, Projection gate,
                                  Projection k, Projection v) {
  int block = blockIdx.x;
  // Interleave the two short projections with the large ones in one grid.
  bool small = block >= 4096;
  int blocks = small ? 128 : 2048;
  Projection p = small ? (block < 4224 ? k : v) : (block < 2048 ? q : gate);
  gemv4_rows_warp<1, 26, 2>(block % blocks, p.w, p.scales, p.global * 0x1p36f,
                             x, p.out, blocks * 2);
}
extern "C" int gl_project_attention(const void *x, const Projection *p) {
  CU(launch_after(project_attention, 4352, 64, (const bf16 *)x, p[0], p[1],
                  p[2], p[3]));
  CU(cudaGetLastError());
  return 0;
}
template <int ITERS>
static void launch_gemv4(const uint8_t *w, const uint8_t *scales, float global,
                         const bf16 *x, bf16 *out, int rows) {
  // K/V have only 256 rows, so dedicate a whole CTA to each row.
  if (rows <= 512)
    gemv4_staged<1, ITERS><<<rows, 256>>>(w, scales, global, x, out, rows);
  else if (rows >= 32768)
    gemv4_warp<2, ITERS, 4>
        <<<(rows + 7) / 8, 128>>>(w, scales, global * 0x1p36f, x, out, rows);
  else
    gemv4_warp<1, ITERS, 2>
        <<<(rows + 1) / 2, 64>>>(w, scales, global * 0x1p36f, x, out, rows);
}
extern "C" int gl_gemv4(const void *w, const void *scales, float global,
                        const void *x, void *out, int rows, int width) {
  auto wp = (const uint8_t *)w, sp = (const uint8_t *)scales;
  auto xp = (const bf16 *)x;
  auto op = (bf16 *)out;
  if (width == 6656)
    launch_gemv4<26>(wp, sp, global, xp, op, rows);
  else if (width == 4096 && rows == 6656) {
    CU(launch_after(gemv4_warp<1, 16, 2>, rows / 2, 64, wp, sp,
                    global * 0x1p36f, xp, op, rows));
  } else if (width == 4096)
    launch_gemv4<16>(wp, sp, global, xp, op, rows);
  else
    gemv4<<<rows, 256>>>(wp, sp, global, xp, op, rows, width);
  CU(cudaGetLastError());
  return 0;
}
__global__ void quant4(const bf16 *x, uint8_t *packed, uint8_t *scales,
                       int rows, int width, float global) {
  release_dependents();
  int b = blockIdx.x * blockDim.x + threadIdx.x, blocks = width / 16;
  if (b >= rows * blocks)
    return;
  uint4 data[2] = {((const uint4 *)x)[2 * b], ((const uint4 *)x)[2 * b + 1]};
  float2 values[8];
  float amax = 0;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    values[i] = __bfloat1622float2(((const __nv_bfloat162 *)data)[i]);
    amax = fmaxf(amax, fmaxf(fabsf(values[i].x), fabsf(values[i].y)));
  }
  __nv_fp8_e4m3 scale(fminf(448.f, fmaxf(0.001953125f, amax / (6 * global))));
  float s = float(scale) * global;
  scales[scale_idx(b / blocks, b % blocks, blocks)] = scale.__x;
  uint2 result;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    float2 pair = make_float2(values[i].x / s, values[i].y / s);
    ((uint8_t *)&result)[i] =
        __nv_cvt_float2_to_fp4x2(pair, __NV_E2M1, cudaRoundNearest);
  }
  ((uint2 *)packed)[b] = result;
}
// Bitwise equal to quant4, with Lanes threads sharing each 16-value scale so
// a single row spreads over enough threads to hide load latency. Every thread
// stays alive through the shuffles; the zero seed matches quant4's amax.
template <int Lanes>
__global__ void quant4_lanes(const bf16 *__restrict__ x,
                             uint8_t *__restrict__ packed,
                             uint8_t *__restrict__ scales, int threads,
                             int blocks, float global) {
  constexpr int pairs = 8 / Lanes;
  using Load = std::conditional_t<pairs == 1, uint32_t,
                                  std::conditional_t<pairs == 2, uint2, uint4>>;
  release_dependents();
  await_prerequisites();
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  bool live = t < threads;
  Load data{};
  if (live)
    data = reinterpret_cast<const Load *>(x)[t];
  float2 values[pairs];
  float amax = 0;
#pragma unroll
  for (int i = 0; i < pairs; i++) {
    values[i] = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 *>(&data)[i]);
    amax = fmaxf(amax, fmaxf(fabsf(values[i].x), fabsf(values[i].y)));
  }
#pragma unroll
  for (int delta = Lanes / 2; delta; delta /= 2)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, delta, Lanes));
  if (!live)
    return;
  __nv_fp8_e4m3 scale(fminf(448.f, fmaxf(0.001953125f, amax / (6 * global))));
  float s = float(scale) * global;
  int b = t / Lanes;
  if (t % Lanes == 0)
    scales[scale_idx(b / blocks, b % blocks, blocks)] = scale.__x;
  uint32_t result = 0;
#pragma unroll
  for (int i = 0; i < pairs; i++)
    result |= uint32_t(__nv_cvt_float2_to_fp4x2(
                  make_float2(values[i].x / s, values[i].y / s), __NV_E2M1,
                  cudaRoundNearest))
              << (8 * i);
  if constexpr (pairs == 1)
    packed[t] = uint8_t(result);
  else if constexpr (pairs == 2)
    reinterpret_cast<uint16_t *>(packed)[t] = uint16_t(result);
  else
    reinterpret_cast<uint32_t *>(packed)[t] = result;
}
// Eight lanes share a scale. Round both SiLU and its product as in element().
__global__ void quant_swiglu(const bf16 *gate, const bf16 *up, uint8_t *packed,
                             uint8_t *scales, int pairs, int blocks, float global) {
  release_dependents();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= pairs)
    return;
  float2 g = __bfloat1622float2(((const __nv_bfloat162 *)gate)[i]);
  float2 u = __bfloat1622float2(((const __nv_bfloat162 *)up)[i]);
  float x = float(bf16(float(bf16(g.x / (1 + expf(-g.x)))) * u.x));
  float y = float(bf16(float(bf16(g.y / (1 + expf(-g.y)))) * u.y));
  float amax = fmaxf(fabsf(x), fabsf(y));
#pragma unroll
  for (int delta = 4; delta; delta /= 2)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, delta, 8));
  __nv_fp8_e4m3 scale(fminf(448.f, fmaxf(0.001953125f, amax / (6 * global))));
  float s = float(scale) * global;
  if (!(i % 8))
    scales[scale_idx(i / 8 / blocks, i / 8 % blocks, blocks)] = scale.__x;
  packed[i] = __nv_cvt_float2_to_fp4x2(make_float2(x / s, y / s), __NV_E2M1,
                                        cudaRoundNearest);
}
extern "C" int gl_quant4(const void *x, void *packed, void *scales, int rows,
                         int width, float global, const bf16 *up = nullptr) {
  if (up) {
    int pairs = rows * width / 2;
    quant_swiglu<<<(pairs + 63) / 64, 64>>>((const bf16 *)x, up, (uint8_t *)packed,
        (uint8_t *)scales, pairs, width / 16, global);
    CU(cudaGetLastError());
    return 0;
  }
  if (rows == 1) {
    int threads = width / 2;
    CU(launch_after(quant4_lanes<8>, dim3((threads + 127) / 128), dim3(128),
                    (const bf16 *)x, (uint8_t *)packed, (uint8_t *)scales,
                    threads, width / 16, global));
    return 0;
  }
  quant4<<<(rows * (width / 16) + 255) / 256, 256>>>(
      (const bf16 *)x, (uint8_t *)packed, (uint8_t *)scales, rows, width,
      global);
  CU(cudaGetLastError());
  return 0;
}
#include "mlp.cuh"
extern "C" int gl_pack_scales5(const void *src, void *packed, void *bases,
                               int rows, int k) {
  if (rows <= 0 || rows % 8 != 0 || k <= 0 || k % 64 != 0) {
    snprintf(error_text, sizeof(error_text),
             "invalid packed scale shape %dx%d", rows, k);
    return -1;
  }
  int blocks = k / 16;
  pack_scales5_bases<<<rows, 128>>>((const uint8_t *)src, (uint8_t *)bases,
                                    blocks);
  CU(cudaGetLastError());
  size_t tiles = size_t(rows / 8) * (blocks / 4);
  pack_scales5_tiles<<<(tiles + 255) / 256, 256>>>(
      (const uint8_t *)src, (const uint8_t *)bases, (unsigned *)packed, rows,
      blocks);
  CU(cudaGetLastError());
  return 0;
}
extern "C" int gl_matmul4_packed(const PackedMlp *p, const void *x,
                                 const void *xs, int m, int k) {
  auto input = static_cast<const unsigned *>(x);
  auto input_scales = static_cast<const unsigned *>(xs);
  if (k == 6656 && m == 19968)
    mlp_mma_p5_single_6656<<<m / 8, 12 * 32>>>(*p, input, input_scales);
  else if (k == 19968 && m == 6656) {
    CU(launch_after(mlp_mma_p5_down_19968, m / 8, 4 * 32, *p, input,
                    input_scales));
  } else {
    snprintf(error_text, sizeof(error_text),
             "unsupported packed NVFP4 decode shape %dx%d", m, k);
    return -1;
  }
  CU(cudaGetLastError());
  return 0;
}
extern "C" int gl_mlp_gate_up_packed(const PackedMlp *p, const void *x,
                                     const void *xs, int m, int k) {
  if (k != 6656 || m != 19968) {
    snprintf(error_text, sizeof(error_text),
             "unsupported packed NVFP4 gate/up shape %dx%d", m, k);
    return -1;
  }
  auto input = static_cast<const unsigned *>(x);
  auto input_scales = static_cast<const unsigned *>(xs);
  CU(launch_after(mlp_mma_p5_gate_up_6656, dim3(m / 8, 2), 12 * 32, p[0], p[1],
                  input, input_scales));
  CU(cudaGetLastError());
  return 0;
}
extern "C" int gl_matmul4(Context *c, const void *w, const void *ws,
                          const void *x, const void *xs, void *out, int m,
                          int n, int k, float alpha) {
  if (n == 1 || (n == 16 && k == 6656 && m == 19968)) {
    auto weights = static_cast<const unsigned *>(w);
    auto scales = static_cast<const unsigned *>(ws);
    auto input = static_cast<const unsigned *>(x);
    auto input_scales = static_cast<const unsigned *>(xs);
    if (n == 16)
      mlp_mma<6656, 8, true><<<m / 8, 8 * 32>>>(
          weights, scales, input, input_scales, (bf16 *)out, alpha);
    else if (k == 6656 && m == 19968)
      mlp_mma<6656, 12><<<m / 8, 12 * 32>>>(weights, scales, input,
                                            input_scales, (bf16 *)out, alpha);
    else if (k == 19968 && m == 6656)
      mlp_mma<19968, 4><<<m / 8, 4 * 32>>>(weights, scales, input, input_scales,
                                           (bf16 *)out, alpha);
    else {
      snprintf(error_text, sizeof(error_text),
               "unsupported NVFP4 decode shape %dx%d", m, k);
      return -1;
    }
    CU(cudaGetLastError());
    return 0;
  }
  cublasLtMatmulDesc_t op;
  cublasLtMatrixLayout_t a, b, d;
  BL(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  cublasOperation_t trans = CUBLAS_OP_T;
  BL(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &trans,
                                    sizeof(trans)));
  cublasLtMatmulMatrixScale_t scale = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
  BL(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE,
                                    &scale, sizeof(scale)));
  BL(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE,
                                    &scale, sizeof(scale)));
  BL(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                    &ws, sizeof(ws)));
  BL(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                    &xs, sizeof(xs)));
  BL(cublasLtMatrixLayoutCreate(&a, CUDA_R_4F_E2M1, k, m, k));
  BL(cublasLtMatrixLayoutCreate(&b, CUDA_R_4F_E2M1, k, n, k));
  BL(cublasLtMatrixLayoutCreate(&d, CUDA_R_16BF, m, n, m));
  cublasLtMatmulPreference_t pref;
  BL(cublasLtMatmulPreferenceCreate(&pref));
  BL(cublasLtMatmulPreferenceSetAttribute(
      pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &c->workspace_bytes,
      sizeof(size_t)));
  cublasLtMatmulHeuristicResult_t result{};
  int found = 0;
  auto status = cublasLtMatmulAlgoGetHeuristic(c->lt, op, a, b, d, d, pref, 1,
                                               &result, &found);
  float beta = 0;
  if (status == CUBLAS_STATUS_SUCCESS && found)
    status =
        cublasLtMatmul(c->lt, op, &alpha, w, a, x, b, &beta, out, d, out, d,
                       &result.algo, c->workspace, c->workspace_bytes, 0);
  cublasLtMatmulPreferenceDestroy(pref);
  cublasLtMatrixLayoutDestroy(a);
  cublasLtMatrixLayoutDestroy(b);
  cublasLtMatrixLayoutDestroy(d);
  cublasLtMatmulDescDestroy(op);
  if (status != CUBLAS_STATUS_SUCCESS || !found) {
    snprintf(error_text, sizeof(error_text),
             "NVFP4 matmul %dx%dx%d: status %d, algorithms %d", m, n, k,
             int(status), found);
    return -1;
  }
  return 0;
}
__global__ void element(const bf16 *a, const bf16 *b, bf16 *out, int count,
                        int mode, float scale) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  float x = float(a[i]), y = b ? float(b[i]) : 0, z;
  if (mode == 0)
    z = x + y;
  else if (mode == 1)
    z = float(bf16(x / (1 + expf(-x)))) * y;
  else if (mode == 2)
    z = x * float(bf16(1 / (1 + expf(-y))));
  else if (mode == 3)
    z = x * .5f * (1 + erff(x * .7071067811865475f));
  else if (mode == 4)
    z = scale * tanhf(x / scale);
  else
    z = x * scale;
  out[i] = bf16(z);
}
extern "C" int gl_element(const void *a, const void *b, void *out, int count,
                          int mode, float scale) {
  element<<<(count + 255) / 256, 256>>>((const bf16 *)a, (const bf16 *)b,
                                        (bf16 *)out, count, mode, scale);
  CU(cudaGetLastError());
  return 0;
}
// One block per head. Four warps reproduce the generic RMS reduction
// because the other four warps in the 256-thread version contribute zero.
__global__ void prepare_qk(bf16 *q, bf16 *k, const bf16 *v, bf16 *kc, bf16 *vc,
                           int qh, int kvh, int pos, int capacity, float eps,
                           float theta, float multiplier) {
  int row = blockIdx.y, head = blockIdx.x, j = threadIdx.x;
  bool query = head < qh;
  int offset = query ? (row * qh + head) * 128 : (row * kvh + head - qh) * 128;
  bf16 *x = (query ? q : k) + offset;
  float a = float(x[j]);
  float r = rsqrtf(sum_block(a * a) / 128 + eps);
  __shared__ float normalized[128];
  // Both roundings are visible to the rotary embedding.
  normalized[j] = float(bf16(float(bf16(a * r)) * (query ? multiplier : 1.f)));
  __syncthreads();
  bf16 *dst = x;
  if (!query && capacity) {
    int slot = (pos % capacity * kvh + head - qh) * 128;
    vc[slot + j] = v[offset + j];
    dst = kc + slot;
  }
  if (j < 64) {
    float angle = theta > 0 ? (pos + row) * powf(theta, -float(2 * j) / 128) : 0;
    float co = float(bf16(cosf(angle))), si = float(bf16(sinf(angle)));
    float lo = normalized[j], hi = normalized[j + 64];
    dst[j] = bf16(lo * co - hi * si);
    dst[j + 64] = bf16(hi * co + lo * si);
  }
}
extern "C" int gl_prepare_qk(void *q, void *k, const void *v, void *kc, void *vc,
                             int rows, int qh, int kvh, int pos, int capacity,
                             float eps, float theta, float multiplier) {
  prepare_qk<<<dim3(qh + kvh, rows), 128>>>(
      (bf16 *)q, (bf16 *)k, (const bf16 *)v, (bf16 *)kc, (bf16 *)vc, qh, kvh,
      pos, capacity, eps, theta, multiplier);
  CU(cudaGetLastError());
  return 0;
}
constexpr int attention_dim = 128, attention_streams = 16,
              attention_max_splits = 64, attention_min_chunk = 128;
struct AttentionPlan {
  int start, tokens, splits, chunk;
};
static AttentionPlan attention_plan(int pos, int capacity) {
  AttentionPlan p;
  p.start = std::max(0, pos - capacity + 1);
  p.tokens = pos - p.start + 1;
  p.splits =
      std::min(attention_max_splits,
               (p.tokens + attention_min_chunk - 1) / attention_min_chunk);
  p.chunk = (p.tokens + p.splits - 1) / p.splits;
  p.splits = (p.tokens + p.chunk - 1) / p.chunk;
  return p;
}
__device__ void load16(const bf16 *p, float *out) {
  uint4 raw[2] = {reinterpret_cast<const uint4 *>(p)[0],
                  reinterpret_cast<const uint4 *>(p)[1]};
  const bf16 *h = reinterpret_cast<const bf16 *>(raw);
#pragma unroll
  for (int i = 0; i < 16; i++)
    out[i] = float(h[i]);
}
__device__ inline bf16 gated_attention(bf16 x, const bf16 *gate, int offset) {
  if (!gate)
    return x;
  return bf16(float(x) * float(bf16(1.f / (1.f + expf(-float(gate[offset]))))));
}
__global__ void __launch_bounds__(128)
    attention_split(const bf16 *q, const bf16 *kc, const bf16 *vc, bf16 *out,
                    float *partial_ml, float *partial_acc, AttentionPlan plan,
                    int capacity, int qheads, int kvheads, const bf16 *gate) {
  constexpr int dim = attention_dim;
  __shared__ float stream_m[attention_streams], stream_l[attention_streams],
      stream_acc[attention_streams][dim];
  int head = blockIdx.x, split = blockIdx.y, kh = head / (qheads / kvheads);
  int lane = threadIdx.x % 32, slot = lane / 8, part = lane % 8,
      stream = threadIdx.x / 32 * 4 + slot;
  unsigned mask = 0xffu << (slot * 8);
  float query[16], acc[16] = {}, m = -INFINITY, l = 0;
  load16(q + head * dim + part * 16, query);
  float scale = rsqrtf(float(dim)) * 1.4426950408889634f;
#pragma unroll
  for (int i = 0; i < 16; i++)
    query[i] *= scale;
  int first = split * plan.chunk, last = min(plan.tokens, first + plan.chunk);
  for (int i = first + stream; i < last; i += attention_streams) {
    size_t row = size_t((plan.start + i) % capacity) * kvheads * dim +
                 kh * dim + part * 16;
    float key[16], value[16];
    load16(kc + row, key);
    load16(vc + row, value);
    float dot = 0;
#pragma unroll
    for (int d = 0; d < 16; d++)
      dot += query[d] * key[d];
    for (int delta = 4; delta; delta /= 2)
      dot += __shfl_xor_sync(mask, dot, delta);
    float next = fmaxf(m, dot), old = exp2f(m - next), p = exp2f(dot - next);
    l = l * old + p;
#pragma unroll
    for (int d = 0; d < 16; d++)
      acc[d] = acc[d] * old + p * value[d];
    m = next;
  }
  if (part == 0) {
    stream_m[stream] = m;
    stream_l[stream] = l;
  }
#pragma unroll
  for (int d = 0; d < 16; d++)
    stream_acc[stream][part * 16 + d] = acc[d];
  __syncthreads();
  int d = threadIdx.x;
  float block_m = -INFINITY;
  for (int s = 0; s < attention_streams; s++)
    block_m = fmaxf(block_m, stream_m[s]);
  float block_l = 0, block_acc = 0;
  for (int s = 0; s < attention_streams; s++) {
    // Streams past the end of a short range saw no tokens.
    float w = stream_m[s] == -INFINITY ? 0.f : exp2f(stream_m[s] - block_m);
    block_l += stream_l[s] * w;
    block_acc += stream_acc[s][d] * w;
  }
  if (gridDim.y == 1) {
    out[head * dim + d] = gated_attention(bf16(block_acc / block_l), gate, head * dim + d);
    return;
  }
  size_t index = size_t(head) * gridDim.y + split;
  partial_acc[index * dim + d] = block_acc;
  if (d == 0) {
    partial_ml[index * 2] = block_m;
    partial_ml[index * 2 + 1] = block_l;
  }
}
__global__ void attention_combine(const float *partial_ml,
                                  const float *partial_acc, bf16 *out,
                                  int splits, const bf16 *gate = nullptr) {
  release_dependents();
  constexpr int dim = attention_dim;
  int head = blockIdx.x, d = threadIdx.x;
  const float *ml = partial_ml + size_t(head) * splits * 2;
  const float *acc = partial_acc + size_t(head) * splits * dim;
  float m = -INFINITY;
  for (int s = 0; s < splits; s++)
    m = fmaxf(m, ml[s * 2]);
  float l = 0, a = 0;
  for (int s = 0; s < splits; s++) {
    float w = exp2f(ml[s * 2] - m);
    l += ml[s * 2 + 1] * w;
    a += acc[s * dim + d] * w;
  }
  out[head * dim + d] = gated_attention(bf16(a / l), gate, head * dim + d);
}
extern "C" size_t gl_attention_workspace(int qheads) {
  return size_t(qheads) * attention_max_splits * (attention_dim + 2) *
         sizeof(float);
}
extern "C" int gl_attention(const void *q, const void *kc, const void *vc,
                            void *out, void *workspace, int pos, int capacity,
                            int qheads, int kvheads, int dim, const bf16 *gate = nullptr) {
  if (dim != attention_dim) {
    snprintf(error_text, sizeof(error_text),
             "attention head dimension %d unsupported", dim);
    return -1;
  }
  AttentionPlan plan = attention_plan(pos, capacity);
  float *partial_ml = (float *)workspace,
        *partial_acc = partial_ml + size_t(qheads) * plan.splits * 2;
  attention_split<<<dim3(qheads, plan.splits), 128>>>(
      (const bf16 *)q, (const bf16 *)kc, (const bf16 *)vc, (bf16 *)out,
      partial_ml, partial_acc, plan, capacity, qheads, kvheads, gate);
  CU(cudaGetLastError());
  if (plan.splits > 1) {
    attention_combine<<<qheads, attention_dim>>>(partial_ml, partial_acc,
                                                 (bf16 *)out, plan.splits, gate);
    CU(cudaGetLastError());
  }
  return 0;
}
__global__ void dequant(const uint8_t *w, const uint8_t *scales, bf16 *out,
                        size_t n, int width, int mode, float global) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  float v;
  if (mode == 0)
    v = fp4((w[i / 2] >> (4 * (i % 2))) & 15) * fp8(scales[i / 16]) * global;
  else
    v = fp8(w[i]) * exp2f(float(scales[i / 32]) - 127);
  out[i] = bf16(v);
}
// A thread expands half a scale group, so the eight stores coalesce
// into one aligned 128-bit write and share one scale conversion.
__global__ void unpack_nvfp4(const uint32_t *w, const uint8_t *scales,
                             uint4 *out, size_t groups, float global) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= groups)
    return;
  uint32_t word = w[i];
  float scale = fp8(scales[i / 2]);
  uint4 result;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    uint32_t code = word >> (4 * j);
    float v =
        __uint_as_float(((code & 7) << 22) | ((code & 8) << 28)) * 0x1p126f;
    ((bf16 *)&result)[j] = bf16(v * scale * global);
  }
  out[i] = result;
}
extern "C" int gl_dequant(const void *w, const void *scales, void *out,
                          size_t count, int width, int mode, float global) {
  if (mode == 0 && count % 8 == 0) {
    unpack_nvfp4<<<(count / 8 + 255) / 256, 256>>>(
        (const uint32_t *)w, (const uint8_t *)scales, (uint4 *)out, count / 8,
        global);
    CU(cudaGetLastError());
    return 0;
  }
  dequant<<<(count + 255) / 256, 256>>>((const uint8_t *)w,
                                        (const uint8_t *)scales, (bf16 *)out,
                                        count, width, mode, global);
  CU(cudaGetLastError());
  return 0;
}
extern "C" int gl_matmul16(Context *c, const void *w, const void *x, void *out,
                           int m, int n, int k) {
  float alpha = 1, beta = 0;
  BL(cublasGemmEx(c->blas, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, w,
                  CUDA_R_16BF, k, x, CUDA_R_16BF, k, &beta, out, CUDA_R_16BF, m,
                  CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  return 0;
}
extern "C" int gl_matmul16_bias(Context *c, const void *w, const void *x,
                                const void *bias, void *out, int m, int n,
                                int k) {
  cublasLtMatmulDesc_t op;
  cublasLtMatrixLayout_t a, b, d;
  BL(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  cublasOperation_t trans = CUBLAS_OP_T;
  BL(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &trans,
                                    sizeof(trans)));
  cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
  BL(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EPILOGUE,
                                    &epilogue, sizeof(epilogue)));
  BL(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                                    &bias, sizeof(bias)));
  BL(cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, k, m, k));
  BL(cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, k, n, k));
  BL(cublasLtMatrixLayoutCreate(&d, CUDA_R_16BF, m, n, m));
  float alpha = 1, beta = 0;
  auto status =
      cublasLtMatmul(c->lt, op, &alpha, w, a, x, b, &beta, out, d, out, d,
                     nullptr, c->workspace, c->workspace_bytes, 0);
  cublasLtMatrixLayoutDestroy(a);
  cublasLtMatrixLayoutDestroy(b);
  cublasLtMatrixLayoutDestroy(d);
  cublasLtMatmulDescDestroy(op);
  BL(status);
  return 0;
}
__global__ void bias_add(bf16 *x, const bf16 *bias, int rows, int cols) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < rows * cols)
    x[i] = bf16(float(x[i]) + float(bias[i % cols]));
}
extern "C" int gl_bias(void *x, const void *bias, int rows, int cols) {
  bias_add<<<(rows * cols + 255) / 256, 256>>>((bf16 *)x, (const bf16 *)bias,
                                               rows, cols);
  CU(cudaGetLastError());
  return 0;
}
__global__ void vision_rope(bf16 *x, int tokens, int heads, int dim, int grid_w,
                            float theta) {
  int token = blockIdx.x, head = blockIdx.y, j = threadIdx.x;
  if (j >= dim / 2)
    return;
  int axis = j / (dim / 4), freq = j % (dim / 4);
  float pos = axis == 0 ? token % grid_w + 1 : token / grid_w + 1;
  float angle = pos * powf(theta, -float(freq * 2) / (dim / 2));
  float co = float(bf16(cosf(angle))), si = float(bf16(sinf(angle)));
  int i = token * heads * dim + head * dim + j;
  float a = float(x[i]), b = float(x[i + dim / 2]);
  x[i] = bf16(a * co - b * si);
  x[i + dim / 2] = bf16(b * co + a * si);
}
extern "C" int gl_vision_rope(void *x, int tokens, int heads, int dim,
                              int grid_w, float theta) {
  vision_rope<<<dim3(tokens, heads), dim / 2>>>((bf16 *)x, tokens, heads, dim,
                                                grid_w, theta);
  CU(cudaGetLastError());
  return 0;
}
__device__ float max_block(float x) {
  __shared__ float scratch[32];
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  for (int d = 16; d; d /= 2)
    x = fmaxf(x, __shfl_down_sync(0xffffffff, x, d));
  if (lane == 0)
    scratch[warp] = x;
  __syncthreads();
  x = threadIdx.x < blockDim.x / 32 ? scratch[lane] : -INFINITY;
  if (warp == 0)
    for (int d = 16; d; d /= 2)
      x = fmaxf(x, __shfl_down_sync(0xffffffff, x, d));
  if (threadIdx.x == 0)
    scratch[0] = x;
  __syncthreads();
  return scratch[0];
}
__global__ void vision_softmax(const float *scores, bf16 *prob, int tokens,
                               int grid_w, bool window) {
  int q = blockIdx.x;
  float maximum = -INFINITY;
  for (int k = threadIdx.x; k < tokens; k += blockDim.x) {
    bool valid = !window || (q / grid_w / 32 == k / grid_w / 32 &&
                             q % grid_w / 32 == k % grid_w / 32);
    if (valid)
      maximum = fmaxf(maximum, scores[size_t(q) * tokens + k]);
  }
  maximum = max_block(maximum);
  float denominator = 0;
  for (int k = threadIdx.x; k < tokens; k += blockDim.x) {
    bool valid = !window || (q / grid_w / 32 == k / grid_w / 32 &&
                             q % grid_w / 32 == k % grid_w / 32);
    if (valid)
      denominator += expf(scores[size_t(q) * tokens + k] - maximum);
  }
  denominator = sum_block(denominator);
  for (int k = threadIdx.x; k < tokens; k += blockDim.x) {
    bool valid = !window || (q / grid_w / 32 == k / grid_w / 32 &&
                             q % grid_w / 32 == k % grid_w / 32);
    prob[size_t(q) * tokens + k] = bf16(
        valid ? expf(scores[size_t(q) * tokens + k] - maximum) / denominator
              : 0.f);
  }
}
extern "C" int gl_vision_attention(Context *c, const void *q, const void *k,
                                   const void *v, void *out, void *scores,
                                   void *prob, int tokens, int heads, int dim,
                                   int grid_w, int window) {
  int width = heads * dim;
  float alpha = 1 / sqrtf(float(dim)), one = 1, zero = 0;
  for (int h = 0; h < heads; h++) {
    BL(cublasGemmEx(c->blas, CUBLAS_OP_T, CUBLAS_OP_N, tokens, tokens, dim,
                    &alpha, (const bf16 *)k + h * dim, CUDA_R_16BF, width,
                    (const bf16 *)q + h * dim, CUDA_R_16BF, width, &zero,
                    scores, CUDA_R_32F, tokens, CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT));
    vision_softmax<<<tokens, 256>>>((const float *)scores, (bf16 *)prob, tokens,
                                    grid_w, window != 0);
    BL(cublasGemmEx(c->blas, CUBLAS_OP_N, CUBLAS_OP_N, dim, tokens, tokens,
                    &one, (const bf16 *)v + h * dim, CUDA_R_16BF, width, prob,
                    CUDA_R_16BF, tokens, &zero, (bf16 *)out + h * dim,
                    CUDA_R_16BF, width, CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT));
  }
  CU(cudaGetLastError());
  return 0;
}
extern "C" int gl_copy(void *dst, const void *src, size_t bytes) {
  CU(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice));
  return 0;
}
__global__ void embed_rows(const uint8_t *w, const uint8_t *scales,
                           float global, bf16 *out, const int *tokens,
                           int width) {
  int j = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
  if (j >= width)
    return;
  size_t idx = size_t(tokens[row]) * width + j;
  out[size_t(row) * width + j] =
      bf16(fp4((w[idx / 2] >> (4 * (idx % 2))) & 15) * fp8(scales[idx / 16]) *
           global);
}
extern "C" int gl_embed_rows(const void *w, const void *scales, float global,
                             void *out, const void *tokens, int rows,
                             int width) {
  embed_rows<<<dim3((width + 255) / 256, rows), 256>>>(
      (const uint8_t *)w, (const uint8_t *)scales, global, (bf16 *)out,
      (const int *)tokens, width);
  CU(cudaGetLastError());
  return 0;
}
// Row i of x is the token at position pos + i; the arithmetic matches rope.
__global__ void rope_rows(bf16 *x, int heads, int dim, int pos, float theta,
                          float multiplier) {
  int head = blockIdx.x, row = blockIdx.y, j = threadIdx.x;
  if (j >= dim / 2)
    return;
  float angle = theta > 0 ? (pos + row) * powf(theta, -float(2 * j) / dim) : 0;
  float co = float(bf16(cosf(angle))), si = float(bf16(sinf(angle)));
  size_t base = (size_t(row) * heads + head) * dim;
  float a = float(bf16(float(x[base + j]) * multiplier)),
        b = float(bf16(float(x[base + j + dim / 2]) * multiplier));
  x[base + j] = bf16(a * co - b * si);
  x[base + j + dim / 2] = bf16(b * co + a * si);
}
extern "C" int gl_rope_rows(void *x, int rows, int heads, int dim, int pos,
                            float theta, float multiplier) {
  rope_rows<<<dim3(heads, rows), dim / 2>>>((bf16 *)x, heads, dim, pos, theta,
                                            multiplier);
  CU(cudaGetLastError());
  return 0;
}
// Rows that a later row of the same chunk would overwrite in a sliding ring
// are skipped, so no two threads race for one slot.
__global__ void cache_rows(const bf16 *k, const bf16 *v, bf16 *kc, bf16 *vc,
                           int pos, int rows, int capacity, int width) {
  int row = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= width || row < rows - capacity)
    return;
  size_t slot = size_t((pos + row) % capacity) * width + j;
  kc[slot] = k[size_t(row) * width + j];
  vc[slot] = v[size_t(row) * width + j];
}
extern "C" int gl_cache_rows(const void *k, const void *v, void *kc, void *vc,
                             int pos, int rows, int capacity, int width) {
  cache_rows<<<dim3((width + 255) / 256, rows), 256>>>(
      (const bf16 *)k, (const bf16 *)v, (bf16 *)kc, (bf16 *)vc, pos, rows,
      capacity, width);
  CU(cudaGetLastError());
  return 0;
}
// Causal prefill attention for a chunk of `rows` query tokens at positions
// pos..pos+rows-1. Keys before the chunk come from the KV cache ring; keys in
// the chunk come from k/v directly, because writing a sliding chunk into the
// ring first would evict keys that its earliest queries still need. A block
// is one KV head and the 64 query rows (tokens x grouped heads) that share
// it. Scores use BF16 Tensor Cores with FP32 accumulation; softmax weights
// and the value product stay in FP32, matching the decode kernel.
//
// Short verification passes leave most of the 5090 idle at 64 rows per CTA,
// so a block can be divided over CTAs of `Rows` rows. Key tiles and split
// ranges always come from the whole block, so each row takes the same
// online-softmax steps and FMA sequence whatever the division.
constexpr int PA_DIM = 128, PA_ROWS = 64, PA_KEYS = 32;
constexpr int PA_PAD = PA_DIM + 8, PA_SPAD = PA_KEYS + 4;
template <bool Split, int Rows>
__global__ void __launch_bounds__(Rows * 4)
    prefill_attention(const bf16 *q, const bf16 *k, const bf16 *v,
                      const bf16 *kc, const bf16 *vc, bf16 *out, int pos,
                      int rows, int capacity, int qheads, int kvheads,
                      float *ml, float *partial) {
  using namespace nvcuda;
  constexpr int threads = Rows * 4, divisions = PA_ROWS / Rows;
  constexpr int loads = PA_KEYS * PA_DIM / 8 / threads;
  // Values are widened to FP32 once per tile instead of once per query row.
  // The query tile is only read before the first value tile is stored.
  constexpr int value_floats = PA_KEYS * PA_DIM > Rows * PA_PAD / 2
                                   ? PA_KEYS * PA_DIM
                                   : Rows * PA_PAD / 2;
  __shared__ __align__(32) bf16 ks[PA_KEYS * PA_PAD];
  __shared__ __align__(32) float vs[value_floats];
  __shared__ __align__(32) float ss[Rows * PA_SPAD];
  bf16 *qs = reinterpret_cast<bf16 *>(vs);
  int group = qheads / kvheads, tokens = PA_ROWS / group;
  int kh = blockIdx.y, first = blockIdx.x / divisions * tokens;
  int row0 = blockIdx.x % divisions * Rows, tid = threadIdx.x, warp = tid / 32;
  int width = kvheads * PA_DIM;
  if (first + row0 / group >= rows)
    return;
  int last = pos + min(first + tokens, rows) - 1;
  int begin = max(0, pos + first - capacity + 1);
  if constexpr (Split) {
    int tiles = (last - begin + PA_KEYS) / PA_KEYS;
    int end = begin + PA_KEYS * ((blockIdx.z + 1) * tiles / gridDim.z);
    begin += PA_KEYS * (blockIdx.z * tiles / gridDim.z);
    last = min(last, end - 1);
  }
  uint4 kr[loads], vr[loads];
  auto fetch = [&](int base) {
#pragma unroll
    for (int i = 0; i < loads; i++) {
      int e = tid + i * threads, j = e / (PA_DIM / 8), c = e % (PA_DIM / 8) * 8;
      int t = base + j;
      kr[i] = vr[i] = make_uint4(0, 0, 0, 0);
      if (t <= last) {
        size_t offset = kh * PA_DIM + c;
        if (t >= pos) {
          offset += size_t(t - pos) * width;
          kr[i] = *(const uint4 *)(k + offset);
          vr[i] = *(const uint4 *)(v + offset);
        } else {
          offset += size_t(t % capacity) * width;
          kr[i] = *(const uint4 *)(kc + offset);
          vr[i] = *(const uint4 *)(vc + offset);
        }
      }
    }
  };
  if (begin <= last)
    fetch(begin);
  for (int e = tid; e < Rows * PA_DIM / 8; e += threads) {
    int r = e / (PA_DIM / 8), c = e % (PA_DIM / 8) * 8, br = row0 + r;
    int token = first + br / group, head = kh * group + br % group;
    uint4 value = make_uint4(0, 0, 0, 0);
    if (token < rows)
      value =
          *(const uint4 *)(q + (size_t(token) * qheads + head) * PA_DIM + c);
    *(uint4 *)(qs + r * PA_PAD + c) = value;
  }
  __syncthreads();
  int row_tile = warp / 2, key_tile = warp % 2;
  wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major>
      qa[PA_DIM / 16];
#pragma unroll
  for (int d = 0; d < PA_DIM / 16; d++)
    wmma::load_matrix_sync(qa[d], qs + row_tile * 16 * PA_PAD + d * 16, PA_PAD);
  // Softmax: four threads per row, eight keys each.
  int r = tid / 4, part = tid % 4, br = row0 + r, token = first + br / group;
  int head = kh * group + br % group, query = pos + token;
  bool active = token < rows;
  float maximum = -INFINITY, denom = 0;
  // Value product: four rows by eight dimensions per thread. A warp holds
  // the same eight rows in both layouts, so weights pass by __syncwarp.
  int dims = tid % 16 * 4, rg = tid / 16 * 4, owner = rg % 8 * 4;
  float acc[4][8];
#pragma unroll
  for (int i = 0; i < 4; i++)
#pragma unroll
    for (int d = 0; d < 8; d++)
      acc[i][d] = 0;
  float scale = rsqrtf(float(PA_DIM));
  for (int base = begin; base <= last; base += PA_KEYS) {
    __syncthreads();
#pragma unroll
    for (int i = 0; i < loads; i++) {
      int e = tid + i * threads, j = e / (PA_DIM / 8), c = e % (PA_DIM / 8) * 8;
      *(uint4 *)(ks + j * PA_PAD + c) = kr[i];
      const __nv_bfloat162 *h = (const __nv_bfloat162 *)&vr[i];
      float2 a = __bfloat1622float2(h[0]), b = __bfloat1622float2(h[1]),
             x = __bfloat1622float2(h[2]), y = __bfloat1622float2(h[3]);
      *(float4 *)(vs + j * PA_DIM + c) = make_float4(a.x, a.y, b.x, b.y);
      *(float4 *)(vs + j * PA_DIM + c + 4) = make_float4(x.x, x.y, y.x, y.y);
    }
    __syncthreads();
    if (base + PA_KEYS <= last)
      fetch(base + PA_KEYS);
    {
      wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> b;
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> s;
      wmma::fill_fragment(s, 0.f);
#pragma unroll
      for (int d = 0; d < PA_DIM / 16; d++) {
        wmma::load_matrix_sync(b, ks + key_tile * 16 * PA_PAD + d * 16, PA_PAD);
        wmma::mma_sync(s, qa[d], b, s);
      }
      wmma::store_matrix_sync(ss + row_tile * 16 * PA_SPAD + key_tile * 16, s,
                              PA_SPAD, wmma::mem_row_major);
    }
    __syncthreads();
    float score[PA_KEYS / 4], tile_max = -INFINITY;
    for (int i = 0; i < PA_KEYS / 4; i++) {
      int t = base + part * (PA_KEYS / 4) + i;
      bool valid = active && t <= query && t > query - capacity;
      score[i] = valid ? ss[r * PA_SPAD + part * (PA_KEYS / 4) + i] * scale
                       : -INFINITY;
      tile_max = fmaxf(tile_max, score[i]);
    }
    tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffff, tile_max, 1));
    tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffff, tile_max, 2));
    float next = fmaxf(maximum, tile_max);
    float old = next == -INFINITY ? 1.f : expf(maximum - next), sum = 0;
    for (int i = 0; i < PA_KEYS / 4; i++) {
      float weight = score[i] == -INFINITY ? 0.f : expf(score[i] - next);
      ss[r * PA_SPAD + part * (PA_KEYS / 4) + i] = weight;
      sum += weight;
    }
    sum += __shfl_xor_sync(0xffffffff, sum, 1);
    sum += __shfl_xor_sync(0xffffffff, sum, 2);
    denom = denom * old + sum;
    maximum = next;
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 4; i++) {
      float o = __shfl_sync(0xffffffff, old, owner + 4 * i);
#pragma unroll
      for (int d = 0; d < 8; d++)
        acc[i][d] = __fmul_rn(acc[i][d], o);
    }
#pragma unroll 2
    for (int j = 0; j < PA_KEYS; j += 4) {
      float4 w[4];
#pragma unroll
      for (int i = 0; i < 4; i++)
        w[i] = *(const float4 *)(ss + (rg + i) * PA_SPAD + j);
#pragma unroll
      for (int u = 0; u < 4; u++) {
        const float *row = vs + (j + u) * PA_DIM + dims;
        float4 lo = *(const float4 *)row, hi = *(const float4 *)(row + 64);
        float value[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
        for (int i = 0; i < 4; i++) {
          float weight = u == 0   ? w[i].x
                         : u == 1 ? w[i].y
                         : u == 2 ? w[i].z
                                  : w[i].w;
#pragma unroll
          for (int d = 0; d < 8; d++)
            acc[i][d] = __fmaf_rn(weight, value[d], acc[i][d]);
        }
      }
    }
  }
  if constexpr (Split) {
    if (active && part == 0) {
      size_t index = (size_t(token) * qheads + head) * gridDim.z + blockIdx.z;
      // Decode's shared combine kernel uses base-2 exponentials.
      ml[index * 2] = maximum * 1.4426950408889634f;
      ml[index * 2 + 1] = denom;
    }
  }
  float scale_out[4];
#pragma unroll
  for (int i = 0; i < 4; i++)
    scale_out[i] = __shfl_sync(0xffffffff, denom, owner + 4 * i);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    int row = row0 + rg + i, t = first + row / group;
    if (t >= rows)
      continue;
    size_t index = size_t(t) * qheads + kh * group + row % group;
    if constexpr (Split) {
      float *dst = partial + (index * gridDim.z + blockIdx.z) * PA_DIM + dims;
      *(float4 *)dst = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
      *(float4 *)(dst + 64) =
          make_float4(acc[i][4], acc[i][5], acc[i][6], acc[i][7]);
    } else {
      bf16 *o = out + index * PA_DIM + dims;
      float n = scale_out[i];
      __nv_bfloat162 h[4] = {
          __floats2bfloat162_rn(acc[i][0] / n, acc[i][1] / n),
          __floats2bfloat162_rn(acc[i][2] / n, acc[i][3] / n),
          __floats2bfloat162_rn(acc[i][4] / n, acc[i][5] / n),
          __floats2bfloat162_rn(acc[i][6] / n, acc[i][7] / n)};
      *(uint2 *)o = *(const uint2 *)&h[0];
      *(uint2 *)(o + 64) = *(const uint2 *)&h[2];
    }
  }
}
// Short verification runs leave SMs idle with 64-row blocks. Halving
// them keeps enough value reuse to outperform the 16-row variant.
static int attention_divisions(int ctas, int rows, int sms) {
  return rows <= 16 && ctas < sms ? 2 : 1;
}
template <bool Split>
static void
launch_prefill_attention(dim3 grid, int divisions, const bf16 *q, const bf16 *k,
                         const bf16 *v, const bf16 *kc, const bf16 *vc,
                         bf16 *out, int pos, int rows, int capacity, int qheads,
                         int kvheads, float *ml, float *partial) {
  grid.x *= divisions;
  if (divisions == 4)
    prefill_attention<Split, 16><<<grid, 64>>>(q, k, v, kc, vc, out, pos, rows,
                                               capacity, qheads, kvheads, ml,
                                               partial);
  else if (divisions == 2)
    prefill_attention<Split, 32><<<grid, 128>>>(q, k, v, kc, vc, out, pos, rows,
                                                capacity, qheads, kvheads, ml,
                                                partial);
  else
    prefill_attention<Split, 64><<<grid, 256>>>(q, k, v, kc, vc, out, pos, rows,
                                                capacity, qheads, kvheads, ml,
                                                partial);
}
extern "C" int gl_prefill_attention(const void *q, const void *k, const void *v,
                                    const void *kc, const void *vc, void *out,
                                    int pos, int rows, int capacity, int qheads,
                                    int kvheads, int dim, Context *ctx, const bf16 *gate = nullptr) {
  int group = qheads / kvheads;
  if (dim != PA_DIM || qheads % kvheads || PA_ROWS % group) {
    snprintf(error_text, sizeof(error_text),
             "prefill attention requires head dim %d and grouped heads "
             "dividing %d",
             PA_DIM, PA_ROWS);
    return -1;
  }
  int tokens = PA_ROWS / group;
  int blocks = (rows + tokens - 1) / tokens;
  // A full verification block launches only eight CTAs on the 170-SM 5090.
  // Borrow the idle cuBLAS workspace on the same stream between projections.
  int splits = std::min(32, std::min(pos, capacity) / 64);
  size_t count = size_t(rows) * qheads * splits;
  auto qp = (const bf16 *)q, kp = (const bf16 *)k, vp = (const bf16 *)v;
  auto kcp = (const bf16 *)kc, vcp = (const bf16 *)vc;
  if (rows <= 16 && splits > 1 &&
      count * (PA_DIM + 2) * sizeof(float) <= ctx->workspace_bytes) {
    float *ml = (float *)ctx->workspace, *partial = ml + count * 2;
    launch_prefill_attention<true>(
        dim3(blocks, kvheads, splits),
        attention_divisions(blocks * kvheads * splits, rows, ctx->sms), qp, kp,
        vp, kcp, vcp, (bf16 *)out, pos, rows, capacity, qheads, kvheads, ml,
        partial);
    CU(cudaGetLastError());
    attention_combine<<<rows * qheads, PA_DIM>>>(ml, partial, (bf16 *)out,
                                                 splits, gate);
  } else {
    launch_prefill_attention<false>(
        dim3(blocks, kvheads),
        attention_divisions(blocks * kvheads, rows, ctx->sms), qp, kp, vp, kcp,
        vcp, (bf16 *)out, pos, rows, capacity, qheads, kvheads, nullptr,
        nullptr);
    if (gate)
      return gl_element(out, gate, out, rows * qheads * dim, 2, 1.f);
  }
  CU(cudaGetLastError());
  return 0;
}

#include "verify.cuh"

// Greedy id per logits row. Softcapping is monotonic, so the maximum raw
// logit is the maximum capped one. Ties go to the highest id, as in the
// host-side greedy sampler.
template <bool Partition = false>
__global__ void argmax_rows(const bf16 *logits, int *ids, int width,
                            const int *candidates = nullptr) {
  __shared__ float best_v[32];
  __shared__ int best_i[32];
  const bf16 *x = Partition ? logits : logits + size_t(blockIdx.x) * width;
  float v = -INFINITY;
  int i = -1;
  int start = Partition ? blockIdx.x * blockDim.x : 0;
  int step = Partition ? gridDim.x * blockDim.x : blockDim.x;
  for (int j = start + threadIdx.x; j < width; j += step) {
    int token = candidates ? candidates[j] : j;
    if (token < 0)
      continue;
    float c = float(x[token]);
    if (c >= v) {
      v = c;
      i = token;
    }
  }
  for (int delta = 16; delta; delta /= 2) {
    float ov = __shfl_down_sync(0xffffffff, v, delta);
    int oi = __shfl_down_sync(0xffffffff, i, delta);
    if (ov > v || (ov == v && oi > i)) {
      v = ov;
      i = oi;
    }
  }
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  if (lane == 0) {
    best_v[warp] = v;
    best_i[warp] = i;
  }
  __syncthreads();
  if (warp == 0) {
    v = lane < blockDim.x / 32 ? best_v[lane] : -INFINITY;
    i = lane < blockDim.x / 32 ? best_i[lane] : -1;
    for (int delta = 16; delta; delta /= 2) {
      float ov = __shfl_down_sync(0xffffffff, v, delta);
      int oi = __shfl_down_sync(0xffffffff, i, delta);
      if (ov > v || (ov == v && oi > i)) {
        v = ov;
        i = oi;
      }
    }
    if (lane == 0)
      ids[blockIdx.x] = i;
  }
}
extern "C" int gl_greedy_rows(Context *ctx, const void *w, const void *scales, float global,
                              const void *x, void *logits, void *ids, int rows,
                              int width, int n) {
  if (width != 6656 || rows % head_tile || n < 1 || n > verify_rows) {
    snprintf(error_text, sizeof(error_text),
             "expected width 6656, vocab divisible by %d and 1..%d tokens, got "
             "%d/%d/%d",
             head_tile, verify_rows, width, rows, n);
    return -1;
  }
  auto wp = (const uint8_t *)w, sp = (const uint8_t *)scales;
  auto xp = (const bf16 *)x;
  auto lp = (bf16 *)logits;
  if (n == 1) {
    launch_gemv4<26>(wp, sp, global, xp, lp, rows);
    CU(cudaGetLastError());
  } else {
    auto launch = n <= 4    ? verify_head::launch_rows<4>
                  : n <= 8  ? verify_head::launch_rows<8>
                  : n <= 12 ? verify_head::launch_rows<12>
                            : verify_head::launch_rows<16>;
    if (launch(wp, sp, global, xp, lp, rows, n, (float *)ctx->workspace))
      return -1;
  }
  argmax_rows<<<n, 1024>>>(lp, (int *)ids, rows);
  CU(cudaGetLastError());
  return 0;
}
// Copies rows first..rows-1 of a chunk at pos between the KV ring and a
// backup laid out [rows][width] for k then v. Saving before a verify pass and
// restoring the rejected rows afterwards brings back the sliding-window keys
// that the rejected rows evicted.
__global__ void ring_backup(bf16 *kc, bf16 *vc, bf16 *backup, int pos,
                            int first, int rows, int capacity, int width,
                            int restore) {
  int row = first + blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= width)
    return;
  size_t slot = size_t((pos + row) % capacity) * width + j;
  size_t k = size_t(row) * width + j, v = size_t(rows + row) * width + j;
  if (restore) {
    kc[slot] = backup[k];
    vc[slot] = backup[v];
  } else {
    backup[k] = kc[slot];
    backup[v] = vc[slot];
  }
}
extern "C" int gl_ring_backup(void *kc, void *vc, void *backup, int pos,
                              int first, int rows, int capacity, int width,
                              int restore) {
  // Only a wrap can displace a key that a rejected draft must restore.
  first = std::max(first, capacity - pos);
  if (first >= rows)
    return 0;
  ring_backup<<<dim3((width + 255) / 256, rows - first), 256>>>(
      (bf16 *)kc, (bf16 *)vc, (bf16 *)backup, pos, first, rows, capacity, width,
      restore);
  CU(cudaGetLastError());
  return 0;
}
extern "C" int gl_copy_strided(void *dst, size_t dst_pitch, const void *src,
                               size_t src_pitch, size_t bytes, size_t rows) {
  CU(cudaMemcpy2DAsync(dst, dst_pitch, src, src_pitch, bytes, rows,
                       cudaMemcpyDeviceToDevice));
  return 0;
}

extern "C" int gl_argmax(Context *ctx, const void *logits, void *ids, int width) {
  constexpr int partitions = 256;
  int *winners = (int *)ctx->workspace;
  argmax_rows<true><<<partitions, 256>>>((const bf16 *)logits, winners, width);
  CU(cudaGetLastError());
  argmax_rows<<<1, partitions>>>((const bf16 *)logits, (int *)ids, partitions, winners);
  CU(cudaGetLastError());
  return 0;
}
#include "w4a16_gemm.cuh"
#include "draft.cuh"

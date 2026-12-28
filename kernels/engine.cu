#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <iterator>
#include <mma.h>
#include <sys/mman.h>
#include <type_traits>

using bf16 = __nv_bfloat16;
// ptxas 13.5 optimizes a kernel differently if its mangled name contains
// `cutlass`, which this template argument puts there. NVIDIA does not document
// it. Most kernels here get slower, up to five times, so measure each, and
// again when CUDA is updated.
struct cutlass;
static thread_local char error_text[512];
// CUDA would report a failed allocation again to the next caller that looks.
#define CU(call)                                                               \
  do {                                                                         \
    const auto e = (call);                                                     \
    if (e != cudaSuccess) {                                                    \
      (void)cudaGetLastError();                                                \
      snprintf(error_text, sizeof(error_text), "%s: %s", #call,                \
               cudaGetErrorString(e));                                         \
      return -1;                                                               \
    }                                                                          \
  } while (0)
#define BL(call)                                                               \
  do {                                                                         \
    const auto e = (call);                                                     \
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
static cudaError_t launch_kernel(void (*kernel)(Params...), dim3 grid,
                                 dim3 block, size_t smem, bool overlap,
                                 Args... args) {
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = grid;
  config.blockDim = block;
  config.dynamicSmemBytes = smem;
  config.attrs = &attribute;
  config.numAttrs = overlap;
  return cudaLaunchKernelEx(&config, kernel, args...);
}
template <typename... Params, typename... Args>
static cudaError_t launch_after(void (*kernel)(Params...), dim3 grid,
                                dim3 block, Args... args) {
  return launch_kernel(kernel, grid, block, 0, true, args...);
}

// Bytes that chunk_attention has for codes and for partial sums.
constexpr size_t CA_CODES = size_t(64) << 20, CA_PARTIAL = size_t(128) << 20;
struct Context {
  cublasLtHandle_t lt;
  cublasHandle_t blas;
  void *workspace;
  size_t workspace_bytes = 32 << 20;
  void *chunk_workspace; // of chunk_attention
  int sms;
  int *host_ids;
  cudaEvent_t ready[2];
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
  auto *c = new Context{};
  c->sms = prop.multiProcessorCount;
  BL(cublasLtCreate(&c->lt));
  BL(cublasCreate(&c->blas));
  CU(cudaMalloc(&c->workspace, c->workspace_bytes));
  CU(cudaMalloc(&c->chunk_workspace, CA_CODES + CA_PARTIAL));
  CU(cudaHostAlloc(&c->host_ids, 2 * sizeof(int), cudaHostAllocMapped));
  for (auto &event : c->ready)
    CU(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
  *result = c;
  return 0;
}
extern "C" void gl_destroy(Context *c) {
  if (c) {
    (void)cudaDeviceSynchronize();
    (void)cudaFree(c->workspace);
    (void)cudaFree(c->chunk_workspace);
    for (auto *event : c->ready)
      (void)cudaEventDestroy(event);
    (void)cudaFreeHost(c->host_ids);
    (void)cublasDestroy(c->blas);
    (void)cublasLtDestroy(c->lt);
    delete c;
  }
}
extern "C" int gl_alloc(void **p, size_t bytes) {
  CU(cudaMalloc(p, bytes));
  CU(cudaMemset(*p, 0, bytes));
  return 0;
}
// cudaFree promises no wait for the kernels that still use the memory.
extern "C" void gl_free(void *p) {
  (void)cudaDeviceSynchronize();
  (void)cudaFree(p);
}
// SM120 uses the same address for mapped host memory on CPU and GPU.
extern "C" int gl_alloc_mapped(void **p, size_t bytes) {
  CU(cudaHostAlloc(p, bytes, cudaHostAllocMapped));
  return 0;
}
extern "C" void gl_free_mapped(void *p) {
  (void)cudaDeviceSynchronize();
  (void)cudaFreeHost(p);
}
// Huge pages take a seventh of the time that cudaHostAlloc needs to pin.
extern "C" int gl_alloc_pinned(void **p, size_t bytes) {
  constexpr size_t huge = 2 << 20;
  const size_t size = (bytes + huge - 1) / huge * huge;
  void *host = aligned_alloc(huge, size);
  if (!host) {
    snprintf(error_text, sizeof(error_text), "out of host memory");
    return -1;
  }
  madvise(host, size, MADV_HUGEPAGE);
  // The cache file holds whole pages, used or not.
  memset(host, 0, size);
  const auto status = cudaHostRegister(host, size, cudaHostRegisterDefault);
  if (status != cudaSuccess)
    free(host);
  CU(status);
  *p = host;
  return 0;
}
extern "C" void gl_free_pinned(void *p) {
  (void)cudaDeviceSynchronize();
  (void)cudaHostUnregister(p);
  free(p);
}
extern "C" int gl_upload(void *dst, const void *src, size_t bytes) {
  CU(cudaMemcpy(dst, src, bytes, cudaMemcpyDefault));
  return 0;
}
extern "C" int gl_download(void *dst, const void *src, size_t bytes) {
  CU(cudaMemcpy(dst, src, bytes, cudaMemcpyDefault));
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
// The scale of 16 values of at most `amax`, on top of the `global` one, and two
// of the values as codes.
__device__ __forceinline__ __nv_fp8_e4m3 nvfp4_scale(float amax, float global) {
  return __nv_fp8_e4m3(fminf(448.f, fmaxf(0.001953125f, amax / (6 * global))));
}
__device__ __forceinline__ __nv_fp4x2_storage_t nvfp4_codes(float2 values,
                                                            float scale) {
  return __nv_cvt_float2_to_fp4x2(
      make_float2(values.x / scale, values.y / scale), __NV_E2M1,
      cudaRoundNearest);
}
// Rounds to BF16 after SiLU and after the product.
__device__ __forceinline__ float2 swiglu(const __nv_bfloat162 &gate,
                                         const __nv_bfloat162 &up) {
  const float2 g = __bfloat1622float2(gate), u = __bfloat1622float2(up);
  const float2 silu = __bfloat1622float2(
      __floats2bfloat162_rn(g.x / (1 + expf(-g.x)), g.y / (1 + expf(-g.y))));
  return __bfloat1622float2(__floats2bfloat162_rn(silu.x * u.x, silu.y * u.y));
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
  x = scratch[0];
  // The next call must not write before every thread has read.
  __syncthreads();
  return x;
}
__global__ void norm(const bf16 *x, const bf16 *w, const bf16 *bias, bf16 *y,
                     int width, float eps, int mode) {
  int row = blockIdx.x;
  float sum = 0, sq = 0;
  for (int j = threadIdx.x; j < width; j += blockDim.x) {
    auto v = float(x[row * width + j]);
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
    float sum = 0;
#pragma unroll
    for (float i : v)
      sum += i * i;
    float inv = rsqrtf(fmaxf(sum_block(sum) / width, 0.f) + next_eps);
#pragma unroll
    for (int i = 0; i < width / 256; i++)
      next[start + 256 * i] = bf16(v[i] * inv * gain[i]);
  }
}
__device__ __forceinline__ float2 bf162_to_f2(uint32_t u) {
  return make_float2(__uint_as_float(u << 16),
                     __uint_as_float(u & 0xffff0000u));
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
template <bool Preload, int OffsetMiB = 0, int ChunkKiB = 0>
__global__ void __launch_bounds__(128)
    residual_norm_v2(const bf16 *__restrict__ x, const bf16 *__restrict__ w,
                     bf16 *__restrict__ y, float eps,
                     const bf16 *__restrict__ next_w, bf16 *__restrict__ next,
                     float next_eps, const uint8_t *up = nullptr) {
  release_dependents();
  if constexpr (ChunkKiB > 0) {
    // Only block zero owns the residual. The other blocks fill the gap
    // before the output projection's prefetch, or refresh a later window.
    if (blockIdx.x != 0) {
      constexpr int offset = OffsetMiB * 1024 * 1024, bytes = ChunkKiB * 1024;
      static_assert(offset + 32 * bytes <= 19968 * 6656 / 2 / 64 * 63);
      if (threadIdx.x == 0) {
        const auto *src = up + offset + (blockIdx.x - 1) * bytes;
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src),
                     "r"(bytes));
      }
      return;
    }
  }
  constexpr int width = 6656;
  constexpr int slices = width / 256;
  __shared__ float smem1[8], smem2[8];
  int row = blockIdx.x, tid = threadIdx.x;
  const auto *x1 = reinterpret_cast<const uint32_t *>(x + size_t(row) * width);
  const auto *w1 = reinterpret_cast<const uint32_t *>(w);
  auto *y1 = reinterpret_cast<uint32_t *>(y + size_t(row) * width);
  const auto *nw1 = reinterpret_cast<const uint32_t *>(next_w);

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
  for (unsigned int i : vx) {
    float2 a = bf162_to_f2(i);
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
  auto *n1 = reinterpret_cast<uint32_t *>(next + size_t(row) * width);
#pragma unroll
  for (int i = 0; i < slices; i++) {
    float2 of = bf162_to_f2(vx[i]);
    float2 gf = bf162_to_f2(Preload ? vnw[i] : nw1[tid + 128 * i]);
    n1[tid + 128 * i] =
        f2_to_bf162((of.x * inv) * (1.f + gf.x), (of.y * inv) * (1.f + gf.y));
  }
}
// Most rows of a verify pass.
constexpr int verify_rows = 128;
extern "C" int gl_residual_norm(const void *x, const void *w, void *residual,
                                int rows, float eps, const void *next_w,
                                void *next, float next_eps,
                                const uint8_t *up = nullptr,
                                bool before_attention = false) {
  if (rows == 1 && up && before_attention)
    residual_norm_v2<true, 0, 128>
        <<<33, 128>>>((const bf16 *)x, (const bf16 *)w, (bf16 *)residual, eps,
                      (const bf16 *)next_w, (bf16 *)next, next_eps, up);
  else if (rows == 1 && up)
    residual_norm_v2<true, 48, 64>
        <<<33, 128>>>((const bf16 *)x, (const bf16 *)w, (bf16 *)residual, eps,
                      (const bf16 *)next_w, (bf16 *)next, next_eps, up);
  else if (rows <= verify_rows)
    residual_norm_v2<true>
        <<<rows, 128>>>((const bf16 *)x, (const bf16 *)w, (bf16 *)residual, eps,
                        (const bf16 *)next_w, (bf16 *)next, next_eps);
  else
    rms_hidden<true, true, true>
        <<<rows, 256>>>((const bf16 *)x, (const bf16 *)w, (bf16 *)residual, eps,
                        (const bf16 *)next_w, (bf16 *)next, next_eps);
  CU(cudaGetLastError());
  return 0;
}
extern "C" int gl_post_norm(const void *x, const void *w, void *residual,
                            int rows, float eps) {
  rms_hidden<true, true>
      <<<rows, 256>>>((const bf16 *)x, (const bf16 *)w, (bf16 *)residual, eps);
  CU(cudaGetLastError());
  return 0;
}
extern "C" int gl_norm(const void *x, const void *w, const void *bias, void *y,
                       int rows, int width, float eps, int mode) {
  if (width == 6656 && !bias && mode == 1 && w)
    rms_hidden<true>
        <<<rows, 256>>>((const bf16 *)x, (const bf16 *)w, (bf16 *)y, eps);
  else if (width == 6656 && !bias && mode == 0)
    rms_hidden<false>
        <<<rows, 256>>>((const bf16 *)x, (const bf16 *)w, (bf16 *)y, eps);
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
                      const bf16 *x, bf16 *out, int width) {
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
    const auto *wr = (const uint4 *)(w + size_t(row0 + r) * width / 2);
    const auto *sr = (const uint4 *)(scales + size_t(row0 + r) * width / 16);
    for (int i = t; i < nw; i += 256)
      stage[r][i] = __ldcs(wr + i);
    if (t < ns)
      stage[r][nw + t] = __ldcs(sr + t);
  }
  const auto *xs = (const uint16_t *)x;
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

// E2M1 times E4M3 needs at most six significant bits. The product is
// exact in FP16, including the smallest nonzero pair (2^-10).
__device__ __forceinline__ void
fma_8_packed(float acc[8], uint32_t w, float scale, float global, uint4 x) {
  __half2 s = __float2half2_rn(scale);
  uint32_t pairs[] = {x.x, x.y, x.z, x.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    __half2 q = __nv_cvt_fp4x2_to_halfraw2(w >> (8 * i), __NV_E2M1);
    float2 v = __half22float2(__hmul2(q, s));
    auto rounded =
        __float22bfloat162_rn(make_float2(v.x * global, v.y * global));
    float2 weight = __bfloat1622float2(rounded);
    acc[2 * i] += weight.x * __uint_as_float(pairs[i] << 16);
    acc[2 * i + 1] += weight.y * __uint_as_float(pairs[i] & 0xffff0000u);
  }
}

template <int ROWS, int ITERS, int WPB, bool RELEASE = false>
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
  if constexpr (RELEASE)
    release_dependents();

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
      float s_all = fp8(cur_s[r]) * (ROWS == 1 ? 1.f : 0x1p90f);
      float s0 = __shfl_sync(0xffffffff, s_all, lane >> 1);
      float s1 = __shfl_sync(0xffffffff, s_all, 16 + (lane >> 1));
      if constexpr (ROWS == 1) {
        fma_8_packed(acc[r], cur_w0[r], s0, g_scaled * 0x1p-36f, x0);
        fma_8_packed(acc[r], cur_w1[r], s1, g_scaled * 0x1p-36f, x1);
      } else {
        fma_8_raw(acc[r], cur_w0[r], s0, g_scaled, x0);
        fma_8_raw(acc[r], cur_w1[r], s1, g_scaled, x1);
      }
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
  gemv4_rows_warp<ROWS, ITERS, WPB>(blockIdx.x, w, scales, global, x, out,
                                    rows);
}
struct Projection {
  const uint8_t *w, *scales;
  bf16 *out;
  float global;
};
__global__ void __launch_bounds__(64, 16)
    project_attention(const bf16 *x, Projection q, Projection gate,
                      Projection k, Projection v) {
  int block = blockIdx.x;
  // Interleave the two short projections with the large ones in one grid.
  bool small = block >= 4096;
  int blocks = small ? 128 : 2048;
  Projection p = small ? (block < 4224 ? k : v) : (block < 2048 ? q : gate);
  // Releasing only after the wait means everything before this kernel has
  // finished, so decode attention may read older cache rows before its own
  // wait.
  gemv4_rows_warp<1, 26, 2, true>(block % blocks, p.w, p.scales,
                                  p.global * 0x1p36f, x, p.out, blocks * 2);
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
__global__ void __launch_bounds__(64)
    decode_output(const bf16 *x, Projection p, const uint8_t *up,
                  const uint8_t *gate) {
  // Alternating up and gate requests lets both streams make progress
  // while attention is finishing. Each pair covers the same offset.
  constexpr int bytes = 64 * 1024;
  constexpr int chunks = 56 * 1024 * 1024 / bytes;
  static_assert(chunks * bytes <= 19968 * 6656 / 2 / 64 * 63);
  int i = blockIdx.x;
  if (i < 2 * chunks && threadIdx.x == 0) {
    const uint8_t *src = (i % 2 ? gate : up) + i / 2 * bytes;
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src),
                 "r"(bytes));
  }
  gemv4_rows_warp<1, 16, 2>(blockIdx.x, p.w, p.scales, p.global * 0x1p36f, x,
                            p.out, 6656);
}
extern "C" int gl_decode_output(const void *x, const Projection *p,
                                const void *up, const void *gate) {
  CU(launch_after(decode_output, 6656 / 2, 64, (const bf16 *)x, *p,
                  (const uint8_t *)up, (const uint8_t *)gate));
  return 0;
}
extern "C" int gl_gemv4(const void *w, const void *scales, float global,
                        const void *x, void *out, int rows, int width) {
  auto wp = (const uint8_t *)w, sp = (const uint8_t *)scales;
  const auto *xp = (const bf16 *)x;
  auto *op = (bf16 *)out;
  if (width == 6656)
    launch_gemv4<26>(wp, sp, global, xp, op, rows);
  else if (width == 4096 && rows == 6656) {
    CU(launch_after(gemv4_warp<1, 16, 2>, rows / 2, 64, wp, sp,
                    global * 0x1p36f, xp, op, rows));
  } else if (width == 4096)
    launch_gemv4<16>(wp, sp, global, xp, op, rows);
  else
    gemv4<<<rows, 256>>>(wp, sp, global, xp, op, width);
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
  const __nv_fp8_e4m3 scale = nvfp4_scale(amax, global);
  float s = float(scale) * global;
  scales[scale_idx(b / blocks, b % blocks, blocks)] = scale.__x;
  uint2 result;
#pragma unroll
  for (int i = 0; i < 8; i++)
    ((uint8_t *)&result)[i] = nvfp4_codes(values[i], s);
  ((uint2 *)packed)[b] = result;
}
// Where the MLP kernels for a few rows read byte `byte` of row `row`, of
// `width` bytes. Each 64 values of 16 rows are one MMA operand of 512
// contiguous bytes, four registers a lane.
__device__ __forceinline__ size_t tiled_activation(int row, int byte,
                                                   int width) {
  int word = byte % 32 / 4;
  int lane = row % 8 * 4 + word % 4, reg = row % 16 / 8 + word / 4 * 2;
  return size_t(row / 16) * 16 * width + size_t(byte / 32) * 512 + lane * 16 +
         reg * 4 + byte % 4;
}
// Bitwise equal to quant4, with Lanes threads sharing each 16-value scale so
// a single row spreads over enough threads to hide load latency. Every thread
// stays alive through the shuffles; the zero seed matches quant4's amax.
template <int Lanes, bool Tiled = false>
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
    values[i] =
        __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 *>(&data)[i]);
    amax = fmaxf(amax, fmaxf(fabsf(values[i].x), fabsf(values[i].y)));
  }
#pragma unroll
  for (int delta = Lanes / 2; delta; delta /= 2)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, delta, Lanes));
  if (!live)
    return;
  const __nv_fp8_e4m3 scale = nvfp4_scale(amax, global);
  float s = float(scale) * global;
  int b = t / Lanes;
  if (t % Lanes == 0)
    scales[scale_idx(b / blocks, b % blocks, blocks)] = scale.__x;
  uint32_t result = 0;
#pragma unroll
  for (int i = 0; i < pairs; i++)
    result |= uint32_t(nvfp4_codes(values[i], s)) << (8 * i);
  if constexpr (Tiled) {
    static_assert(pairs == 1);
    packed[tiled_activation(t / (blocks * 8), t % (blocks * 8), blocks * 8)] =
        uint8_t(result);
  } else if constexpr (pairs == 1)
    packed[t] = uint8_t(result);
  else if constexpr (pairs == 2)
    reinterpret_cast<uint16_t *>(packed)[t] = uint16_t(result);
  else
    reinterpret_cast<uint32_t *>(packed)[t] = result;
}
#include "mlp.cuh"
// Eight lanes share a scale. Round both SiLU and its product as in element().
template <bool Prefetch = false, bool Radix = false>
__global__ void quant_swiglu(const bf16 *gate, const bf16 *up, uint8_t *packed,
                             uint8_t *scales, int pairs, int blocks,
                             float global, const uint8_t *down = nullptr) {
  release_dependents();
  if constexpr (Prefetch) {
    // The tiled down grid starts all 13 groups in parallel. Issue three
    // 512 KiB requests per group to cover at least the first 96 slices.
    constexpr int groups = down_rows / (8 * down_group);
    constexpr int stride = down_group * (down_width / 64) * (Radix ? 252 : 256);
    constexpr int bytes = 512 * 1024;
    static_assert(3 * bytes <= stride);
    if (blockIdx.x < 3 * groups && threadIdx.x == 0) {
      const auto *src =
          down + blockIdx.x % groups * stride + blockIdx.x / groups * bytes;
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src),
                   "r"(bytes));
    }
  }
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= pairs)
    return;
  const float2 x = swiglu(((const __nv_bfloat162 *)gate)[i],
                          ((const __nv_bfloat162 *)up)[i]);
  float amax = fmaxf(fabsf(x.x), fabsf(x.y));
#pragma unroll
  for (int delta = 4; delta; delta /= 2)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, delta, 8));
  const __nv_fp8_e4m3 scale = nvfp4_scale(amax, global);
  float s = float(scale) * global;
  if (!(i % 8))
    scales[scale_idx(i / 8 / blocks, i / 8 % blocks, blocks)] = scale.__x;
  packed[i] = nvfp4_codes(x, s);
}
// Bitwise equal to quant_swiglu, with one thread for each 16-value scale. That
// needs an eighth of the threads, which pays once many rows keep them busy.
template <bool Tiled>
__global__ void __launch_bounds__(256)
    quant_swiglu_rows(const uint4 *gate, const uint4 *up, uint8_t *packed,
                      uint8_t *scales, int rows, int groups, float global) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * groups)
    return;
  float2 values[8];
  float amax = 0;
#pragma unroll
  for (int half = 0; half < 2; half++) {
    const uint4 g4 = gate[2 * size_t(i) + half], u4 = up[2 * size_t(i) + half];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const float2 x = swiglu(reinterpret_cast<const __nv_bfloat162 *>(&g4)[j],
                              reinterpret_cast<const __nv_bfloat162 *>(&u4)[j]);
      values[4 * half + j] = x;
      amax = fmaxf(amax, fmaxf(fabsf(x.x), fabsf(x.y)));
    }
  }
  const __nv_fp8_e4m3 scale = nvfp4_scale(amax, global);
  const float s = float(scale) * global;
  scales[scale_idx(i / groups, i % groups, groups)] = scale.__x;
  uint2 codes;
#pragma unroll
  for (int j = 0; j < 8; j++)
    reinterpret_cast<uint8_t *>(&codes)[j] = nvfp4_codes(values[j], s);
  if constexpr (Tiled) {
    const int byte = i % groups * 8;
    const auto word = [&](int at) {
      return reinterpret_cast<unsigned *>(
          packed + tiled_activation(i / groups, at, groups * 8));
    };
    *word(byte) = codes.x;
    *word(byte + 4) = codes.y;
  } else {
    reinterpret_cast<uint2 *>(packed)[i] = codes;
  }
}
extern "C" int gl_swiglu_radix15(const bf16 *gate, const bf16 *up,
                                 uint8_t *packed, uint8_t *scales, float global,
                                 const uint8_t *down) {
  quant_swiglu<true, true><<<down_width / 128, 64>>>(
      gate, up, packed, scales, down_width / 2, down_width / 16, global, down);
  CU(cudaGetLastError());
  return 0;
}

extern "C" int gl_quant4(const void *x, void *packed, void *scales, int rows,
                         int width, float global, const bf16 *up = nullptr,
                         const uint8_t *down = nullptr) {
  if (up) {
    int pairs = rows * width / 2;
    if (down)
      quant_swiglu<true><<<(pairs + 63) / 64, 64>>>(
          (const bf16 *)x, up, (uint8_t *)packed, (uint8_t *)scales, pairs,
          width / 16, global, down);
    else if (rows > 16)
      quant_swiglu_rows<false><<<(rows * (width / 16) + 255) / 256, 256>>>(
          (const uint4 *)x, (const uint4 *)up, (uint8_t *)packed,
          (uint8_t *)scales, rows, width / 16, global);
    else
      quant_swiglu<false><<<(pairs + 63) / 64, 64>>>(
          (const bf16 *)x, up, (uint8_t *)packed, (uint8_t *)scales, pairs,
          width / 16, global);
    CU(cudaGetLastError());
    return 0;
  }
  if (rows == 1 || rows == 16) {
    int threads = rows * width / 2;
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
// Quantizes the rows that gl_mlp_gate_up_packed or, given `up`,
// gl_mlp_down_rows multiplies.
extern "C" int gl_quant4_tiled(const void *x, const void *up, void *packed,
                               void *scales, int rows, int width,
                               float global) {
  if (up) {
    quant_swiglu_rows<true><<<(rows * (width / 16) + 255) / 256, 256>>>(
        (const uint4 *)x, (const uint4 *)up, (uint8_t *)packed,
        (uint8_t *)scales, rows, width / 16, global);
    CU(cudaGetLastError());
    return 0;
  }
  int threads = rows * width / 2;
  CU(launch_after(quant4_lanes<8, true>, dim3((threads + 127) / 128), dim3(128),
                  (const bf16 *)x, (uint8_t *)packed, (uint8_t *)scales,
                  threads, width / 16, global));
  return 0;
}
#include "terms.cuh"
#include "bulk.cuh"
#include "term_gemm.cuh"
#include "mlp_prefill.cuh"
#include "mlp_nibble.cuh"
#include "mlp_radix.cuh"
#include "head_f4e.cuh"
extern "C" int gl_pack_scales5(const void *src, void *packed, void *bases,
                               int rows, int k) {
  if (rows <= 0 || rows % 8 != 0 || k <= 0 || k % 64 != 0) {
    snprintf(error_text, sizeof(error_text), "invalid packed scale shape %dx%d",
             rows, k);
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
extern "C" int gl_tiled_down(const PackedMlp *p, const unsigned *x,
                             const unsigned *xs,
                             const uint8_t *next_q = nullptr) {
  CU(launch_after(mlp_mma_p5_down_19968<true>, down_rows / 8, 128, *p, x, xs,
                  next_q));
  CU(cudaGetLastError());
  return 0;
}
extern "C" int gl_free_bytes(size_t *available) {
  size_t total;
  CU(cudaMemGetInfo(available, &total));
  return 0;
}
extern "C" int gl_matmul4_packed(const PackedMlp *p, const void *x,
                                 const void *xs, int m, int k) {
  const auto *input = static_cast<const unsigned *>(x);
  const auto *input_scales = static_cast<const unsigned *>(xs);
  if (k == 6656 && m == 19968)
    mlp_mma_p5_single_6656<<<m / 8, 12 * 32>>>(*p, input, input_scales);
  else if (k == 19968 && m == 6656) {
    CU(launch_after(mlp_mma_p5_down_19968<false>, m / 8, 4 * 32, *p, input,
                    input_scales, static_cast<const uint8_t *>(nullptr)));
  } else {
    snprintf(error_text, sizeof(error_text),
             "unsupported packed NVFP4 decode shape %dx%d", m, k);
    return -1;
  }
  CU(cudaGetLastError());
  return 0;
}
static bool tiled_rows(int n) { return n == 16 || n == 32 || n == 48; }
extern "C" int gl_mlp_gate_up_packed(const PackedMlp *p, const void *x,
                                     const void *xs, int m, int n, int k) {
  if (k != 6656 || m != 19968 || (n != 1 && !tiled_rows(n))) {
    snprintf(error_text, sizeof(error_text),
             "unsupported packed NVFP4 gate/up shape %dx%dx%d", m, n, k);
    return -1;
  }
  const auto *input = static_cast<const unsigned *>(x);
  const auto *input_scales = static_cast<const unsigned *>(xs);
  if (n == 1) {
    CU(launch_after(mlp_mma_p5_gate_up_6656, dim3(m / 8, 2), 12 * 32, p[0],
                    p[1], input, input_scales));
  } else {
    const auto kernel = n == 16   ? mlp_gate_up_rows<1>
                        : n == 32 ? mlp_gate_up_rows<2>
                                  : mlp_gate_up_rows<3>;
    CU(launch_after(kernel, dim3(m / (8 * row_groups), 2), row_warps * 32, p[0],
                    p[1], static_cast<const uint4 *>(x), input_scales));
  }
  CU(cudaGetLastError());
  return 0;
}
// Without the five-bit scales `packed` and `bases` are null.
extern "C" int gl_mlp_down_rows(const void *w, const void *ws,
                                const void *packed, const void *bases,
                                const void *x, const void *xs, void *out, int n,
                                float alpha) {
  if (!tiled_rows(n)) {
    snprintf(error_text, sizeof(error_text), "unsupported down rows %d", n);
    return -1;
  }
  constexpr decltype(&mlp_down_rows<1, true>) kernels[][2] = {
      {mlp_down_rows<1, false>, mlp_down_rows<1, true>},
      {mlp_down_rows<2, false>, mlp_down_rows<2, true>},
      {mlp_down_rows<3, false>, mlp_down_rows<3, true>}};
  const PackedMlp m{(const unsigned *)w,
                    (const unsigned *)packed,
                    (const uint8_t *)bases,
                    (const unsigned *)ws,
                    (bf16 *)out,
                    alpha};
  kernels[n / 16 - 1]
         [packed != nullptr]<<<down_rows / (8 * row_groups), row_warps * 32>>>(
             m, (const uint4 *)x, (const unsigned *)xs);
  CU(cudaGetLastError());
  return 0;
}
// cuBLASLt first ranks 128 x 128 tiles for gate and up over 400 rows, although
// its 256 x 128 ones take 3 to 14 % less time from 512 to 1,024 rows.
static const cublasLtMatmulHeuristicResult_t &
tall_algorithm(const cublasLtMatmulHeuristicResult_t (&results)[4], int found) {
  for (int i = 0; i < found; i++) {
    uint32_t tile = 0;
    int splits = 0;
    size_t size;
    const bool known =
        cublasLtMatmulAlgoConfigGetAttribute(
            &results[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile),
            &size) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulAlgoConfigGetAttribute(
            &results[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splits,
            sizeof(splits), &size) == CUBLAS_STATUS_SUCCESS;
    if (known && tile == CUBLASLT_MATMUL_TILE_256x128 && splits == 1)
      return results[i];
  }
  return results[0];
}
extern "C" int gl_matmul4(Context *c, const void *w, const void *ws,
                          const void *x, const void *xs, void *out, int m,
                          int n, int k, float alpha) {
  if (n == 1 || (n == 16 && k == 6656 && m == 19968)) {
    const auto *weights = static_cast<const unsigned *>(w);
    const auto *scales = static_cast<const unsigned *>(ws);
    const auto *input = static_cast<const unsigned *>(x);
    const auto *input_scales = static_cast<const unsigned *>(xs);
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
                                    (const void *)&ws, sizeof(ws)));
  BL(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                    (const void *)&xs, sizeof(xs)));
  BL(cublasLtMatrixLayoutCreate(&a, CUDA_R_4F_E2M1, k, m, k));
  BL(cublasLtMatrixLayoutCreate(&b, CUDA_R_4F_E2M1, k, n, k));
  BL(cublasLtMatrixLayoutCreate(&d, CUDA_R_16BF, m, n, m));
  cublasLtMatmulPreference_t pref;
  BL(cublasLtMatmulPreferenceCreate(&pref));
  BL(cublasLtMatmulPreferenceSetAttribute(
      pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &c->workspace_bytes,
      sizeof(size_t)));
  cublasLtMatmulHeuristicResult_t results[4]{};
  const int wanted = m > k && n > 400 ? 4 : 1;
  int found = 0;
  auto status = cublasLtMatmulAlgoGetHeuristic(c->lt, op, a, b, d, d, pref,
                                               wanted, results, &found);
  float beta = 0;
  if (status == CUBLAS_STATUS_SUCCESS && found)
    status = cublasLtMatmul(c->lt, op, &alpha, w, a, x, b, &beta, out, d, out,
                            d, &tall_algorithm(results, found).algo,
                            c->workspace, c->workspace_bytes, nullptr);
  (void)cublasLtMatmulPreferenceDestroy(pref);
  (void)cublasLtMatrixLayoutDestroy(a);
  (void)cublasLtMatrixLayoutDestroy(b);
  (void)cublasLtMatrixLayoutDestroy(d);
  (void)cublasLtMatmulDescDestroy(op);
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
// Shared by prepare_qk and the fused decode kernel so both round identically.
// Both roundings are visible to the rotary embedding.
__device__ __forceinline__ float qk_normalized(float a, float r,
                                               float multiplier) {
  return float(bf16(float(bf16(a * r)) * multiplier));
}
__device__ __forceinline__ void rotate_pair(float lo, float hi, int position,
                                            int j, float theta, bf16 *dst) {
  float angle = theta > 0 ? position * powf(theta, -float(2 * j) / 128) : 0;
  float co = float(bf16(cosf(angle))), si = float(bf16(sinf(angle)));
  dst[j] = bf16(lo * co - hi * si);
  dst[j + 64] = bf16(hi * co + lo * si);
}
// Rows of a verify pass that form a draft tree instead of a chain. Row i keeps
// slot pos + i of the chunk, sits `depth[i]` positions after row 0 and reads
// the chunk rows in `reads[i]`: its ancestors and itself.
constexpr int TREE_ROWS = 32;
struct ChunkTree {
  uint32_t reads[TREE_ROWS];
  uint8_t depth[TREE_ROWS];
  bool on;
  int first; // position of the oldest key in the cache
};
static ChunkTree chunk_tree(const void *rows) {
  ChunkTree t{};
  if (rows) {
    memcpy(&t, rows, offsetof(ChunkTree, on));
    t.on = true;
  }
  return t;
}
// One block per head. Four warps reproduce the generic RMS reduction
// because the other four warps in the 256-thread version contribute zero.
__device__ __forceinline__ void
prepare_head(int row, int head, bf16 *q, bf16 *k, const bf16 *v, bf16 *kc,
             bf16 *vc, int qh, int kvh, int pos, int capacity, float eps,
             float theta, float multiplier, const ChunkTree &tree) {
  int j = threadIdx.x;
  bool query = head < qh;
  int offset = query ? (row * qh + head) * 128 : (row * kvh + head - qh) * 128;
  bf16 *x = (query ? q : k) + offset;
  auto a = float(x[j]);
  float r = rsqrtf(sum_block(a * a) / 128 + eps);
  __shared__ float normalized[128];
  normalized[j] = qk_normalized(a, r, query ? multiplier : 1.f);
  __syncthreads();
  bf16 *dst = x;
  if (!query && capacity) {
    int slot = ((pos + row) % capacity * kvh + head - qh) * 128;
    vc[slot + j] = v[offset + j];
    dst = kc + slot;
  }
  if (j < 64) {
    rotate_pair(normalized[j], normalized[j + 64],
                pos + (tree.on ? tree.depth[row] : row), j, theta, dst);
    if (dst != x) {
      x[j] = dst[j];
      x[j + 64] = dst[j + 64];
    }
  }
}
__global__ void prepare_qk(bf16 *q, bf16 *k, const bf16 *v, bf16 *kc, bf16 *vc,
                           int qh, int kvh, int pos, int capacity, float eps,
                           float theta, float multiplier,
                           const __grid_constant__ ChunkTree tree) {
  prepare_head(blockIdx.y, blockIdx.x, q, k, v, kc, vc, qh, kvh, pos, capacity,
               eps, theta, multiplier, tree);
}
extern "C" int gl_prepare_tree_qk(void *q, void *k, const void *v, void *kc,
                                  void *vc, int rows, int qh, int kvh, int pos,
                                  int capacity, float eps, float theta,
                                  float multiplier, const void *tree) {
  if (tree && rows > TREE_ROWS) {
    snprintf(error_text, sizeof(error_text), "a draft tree has at most %d rows",
             TREE_ROWS);
    return -1;
  }
  prepare_qk<<<dim3(qh + kvh, rows), 128>>>(
      (bf16 *)q, (bf16 *)k, (const bf16 *)v, (bf16 *)kc, (bf16 *)vc, qh, kvh,
      pos, capacity, eps, theta, multiplier, chunk_tree(tree));
  CU(cudaGetLastError());
  return 0;
}
extern "C" int gl_prepare_qk(void *q, void *k, const void *v, void *kc,
                             void *vc, int rows, int qh, int kvh, int pos,
                             int capacity, float eps, float theta,
                             float multiplier) {
  return gl_prepare_tree_qk(q, k, v, kc, vc, rows, qh, kvh, pos, capacity, eps,
                            theta, multiplier, nullptr);
}
constexpr int attention_dim = 128, attention_streams = 16,
              attention_max_splits = 64, attention_min_chunk = 128,
              attention_max_atomic_heads = 256;
struct AttentionPlan {
  int start, tokens, splits, chunk;
};
static AttentionPlan attention_plan(int pos, int window) {
  AttentionPlan p;
  p.start = std::max(0, pos - window + 1);
  p.tokens = pos - p.start + 1;
  p.splits =
      std::min(attention_max_splits,
               (p.tokens + attention_min_chunk - 1) / attention_min_chunk);
  p.chunk = (p.tokens + p.splits - 1) / p.splits;
  p.splits = (p.tokens + p.chunk - 1) / p.chunk;
  return p;
}
struct Raw16 {
  uint4 a, b;
};
__device__ __forceinline__ Raw16 load16_raw(const bf16 *__restrict__ p) {
  const auto *u = reinterpret_cast<const uint4 *>(p);
  return {__ldg(u), __ldg(u + 1)};
}
// Volatile so the load stays ahead of griddepcontrol.wait.
__device__ __forceinline__ Raw16 load16_early(const bf16 *p) {
  Raw16 r;
  asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(r.a.x), "=r"(r.a.y), "=r"(r.a.z), "=r"(r.a.w)
               : "l"(p));
  asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4+16];"
               : "=r"(r.b.x), "=r"(r.b.y), "=r"(r.b.z), "=r"(r.b.w)
               : "l"(p));
  return r;
}
__device__ __forceinline__ Raw16 load16_shared(const bf16 *p) {
  const auto *u = reinterpret_cast<const uint4 *>(p);
  return {u[0], u[1]};
}
__device__ __forceinline__ void prefetch_l2(const void *p) {
  asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
}
__device__ __forceinline__ void unpack_bf16x2(uint32_t w, float &lo,
                                              float &hi) {
  lo = __uint_as_float(w << 16);
  hi = __uint_as_float(w & 0xffff0000u);
}
__device__ __forceinline__ void unpack16_scaled(const Raw16 &r, float scale,
                                                float (&out)[16]) {
  const uint32_t w[8] = {r.a.x, r.a.y, r.a.z, r.a.w,
                         r.b.x, r.b.y, r.b.z, r.b.w};
#pragma unroll
  for (int i = 0; i < 8; i++) {
    float f0, f1;
    unpack_bf16x2(w[i], f0, f1);
    out[2 * i] = f0 * scale;
    out[2 * i + 1] = f1 * scale;
  }
}
__device__ __forceinline__ float dot16_raw(const float (&q)[16],
                                           const Raw16 &k) {
  const uint32_t w[8] = {k.a.x, k.a.y, k.a.z, k.a.w,
                         k.b.x, k.b.y, k.b.z, k.b.w};
  float dot = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    float f0, f1;
    unpack_bf16x2(w[i], f0, f1);
    dot = fmaf(q[2 * i], f0, dot);
    dot = fmaf(q[2 * i + 1], f1, dot);
  }
  return dot;
}
__device__ __forceinline__ void update_acc16_raw(float (&acc)[16], float old,
                                                 float p, const Raw16 &v) {
  const uint32_t w[8] = {v.a.x, v.a.y, v.a.z, v.a.w,
                         v.b.x, v.b.y, v.b.z, v.b.w};
#pragma unroll
  for (int i = 0; i < 8; i++) {
    float f0, f1;
    unpack_bf16x2(w[i], f0, f1);
    acc[2 * i] = fmaf(acc[2 * i], old, p * f0);
    acc[2 * i + 1] = fmaf(acc[2 * i + 1], old, p * f1);
  }
}
// One online-softmax step of a token for G query heads sharing its key and
// value; each stream visits its tokens in ascending order.
template <int G>
__device__ __forceinline__ void
attend_token(const float (&query)[G][16], float (&acc)[G][16], float (&m)[G],
             float (&l)[G], const Raw16 &key, const Raw16 &value,
             unsigned mask) {
  float old[G], p[G];
#pragma unroll
  for (int g = 0; g < G; g++) {
    float dot = dot16_raw(query[g], key);
    for (int delta = 4; delta; delta >>= 1)
      dot += __shfl_xor_sync(mask, dot, delta);
    float next = fmaxf(m[g], dot);
    old[g] = exp2f(m[g] - next);
    p[g] = exp2f(dot - next);
    l[g] = fmaf(l[g], old[g], p[g]);
    m[g] = next;
  }
#pragma unroll
  for (int g = 0; g < G; g++)
    update_acc16_raw(acc[g], old[g], p[g], value);
}
__device__ __forceinline__ void
store_stream_acc_swiz(float (*sacc)[attention_dim], int stream, int part,
                      const float (&acc)[16]) {
#pragma unroll
  for (int j = 0; j < 4; j++) {
    int col = (j << 5) + ((part ^ (j << 1)) << 2);
    *reinterpret_cast<float4 *>(&sacc[stream][col]) =
        make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
  }
}
__device__ __forceinline__ void
reduce_16_streams(const float *__restrict__ sm, const float *__restrict__ sl,
                  const float (*sacc)[attention_dim], int d, float &block_m,
                  float &block_l, float &block_acc) {
  int lane = d & 31;
  float my_m = sm[lane & 15];
  float my_l = sl[lane & 15];
  float bm = my_m;
  bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 8));
  bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 4));
  bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 2));
  bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 1));
  // Streams past the end of a short range saw no tokens.
  float my_w = (lane < 16 && my_m != -INFINITY) ? exp2f(my_m - bm) : 0.f;
  int j = (d >> 2) & 3;
  int part = d >> 4;
  int elem = d & 3;
  int r_idx = (j << 5) + ((part ^ (j << 1)) << 2) + elem;
  float bl = 0.f, ba = 0.f;
#pragma unroll
  for (int s = 0; s < attention_streams; s++) {
    float w = __shfl_sync(0xffffffff, my_w, s);
    float ls = __shfl_sync(0xffffffff, my_l, s);
    bl = fmaf(ls, w, bl);
    ba = fmaf(sacc[s][r_idx], w, ba);
  }
  block_m = bm;
  block_l = bl;
  block_acc = ba;
}
__device__ inline bf16 gated_attention(bf16 x, const bf16 *gate, int offset) {
  if (!gate)
    return x;
  return {float(x) *
          float(bf16(1.f / (1.f + expf(-float(__ldg(gate + offset))))))};
}
// Merges split partials for prefill attention.
template <int FixedSplits = 0, class = void>
__global__ void attention_combine(const float *partial_ml,
                                  const float *partial_acc, bf16 *out,
                                  int splits, const bf16 *gate = nullptr) {
  release_dependents();
  constexpr int dim = attention_dim;
  int head = blockIdx.x, d = threadIdx.x;
  if constexpr (FixedSplits)
    splits = FixedSplits;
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
// Fixed split counts let the compiler overlap loads without changing the
// left-to-right accumulation order. Keep the dynamic loop for longer contexts.
template <int N>
static void launch_combine(int heads, int splits, const float *ml,
                           const float *acc, bf16 *out, const bf16 *gate) {
  if (splits == N) {
    attention_combine<N><<<heads, attention_dim>>>(ml, acc, out, splits, gate);
  } else if constexpr (N > 2) {
    launch_combine<N - 1>(heads, splits, ml, acc, out, gate);
  } else {
    attention_combine<0, cutlass>
        <<<heads, attention_dim>>>(ml, acc, out, splits, gate);
  }
}
struct DecodeAttention {
  const bf16 *q, *k, *v, *gate;
  bf16 *kc, *vc, *out;
  float *partial_ml, *partial_acc;
  AttentionPlan plan;
  int start_mod, step, capacity, group, kvheads, pos;
  float eps, theta, multiplier;
};
// Reproduces prepare_qk for the block's G query heads and, when the block
// attends to the newest token, its key head. Results land in shared memory
// so no block reads a cache row another block writes in the same launch.
// Every thread of the block must call this.
template <int G, int GROUPS>
__device__ __forceinline__ void
prepare_newest(const DecodeAttention &a, int head0, int kh, bool need_k,
               bool writer, bf16 (*qn)[attention_dim], bf16 *kn, bf16 *vn,
               float (*red)[4], float (*norm)[attention_dim]) {
  int group_id = threadIdx.x >> 7, j = threadIdx.x & 127, lane = j & 31,
      warp = j >> 5;
  int jobs = G + need_k;
  int slot = (a.pos % a.capacity * a.kvheads + kh) * 128;
  for (int base = 0; base < jobs; base += GROUPS) {
    int job = base + group_id;
    bool active = job < jobs, query = job < G;
    float x = 0.f;
    if (active)
      x = float(query ? a.q[(head0 + job) * 128 + j] : a.k[kh * 128 + j]);
    float sq = x * x;
    for (int delta = 16; delta; delta /= 2)
      sq += __shfl_down_sync(0xffffffff, sq, delta);
    if (active && lane == 0)
      red[group_id][warp] = sq;
    __syncthreads();
    if (active) {
      // sum_block's order for a 128-thread block.
      const float *s = red[group_id];
      float r = rsqrtf(((s[0] + s[2]) + (s[1] + s[3])) / 128 + a.eps);
      norm[group_id][j] = qk_normalized(x, r, query ? a.multiplier : 1.f);
    }
    __syncthreads();
    if (active && j < 64) {
      bf16 *dst = query ? qn[job] : kn;
      rotate_pair(norm[group_id][j], norm[group_id][j + 64], a.pos, j, a.theta,
                  dst);
      if (!query && writer) {
        a.kc[slot + j] = dst[j];
        a.kc[slot + j + 64] = dst[j + 64];
      }
    }
  }
  if (need_k && threadIdx.x < 128) {
    bf16 value = a.v[kh * 128 + j];
    vn[j] = value;
    if (writer)
      a.vc[slot + j] = value;
  }
  __syncthreads();
}
// Loads this thread's first ring row, and with PF >= 1 pulls all of its
// older rows into L2, before waiting on the projections. Rows older than the
// newest token were written by earlier decode steps, which finished before
// project_attention released this kernel.
template <int PF>
__device__ __forceinline__ void
stream_prologue(const bf16 *kbase, const bf16 *vbase, int i, int end, int slot,
                int step, int capacity, size_t stride, int part, Raw16 &key,
                Raw16 &value) {
  if constexpr (PF >= 1) {
    if ((part & 3) == 0)
      for (int t = i, s = slot; t < end; t += attention_streams) {
        prefetch_l2(kbase + size_t(s) * stride);
        prefetch_l2(vbase + size_t(s) * stride);
        s += step;
        if (s >= capacity)
          s -= capacity;
      }
  }
  if constexpr (PF >= 2) {
    if (i < end) {
      key = load16_early(kbase + size_t(slot) * stride);
      value = load16_early(vbase + size_t(slot) * stride);
    }
  }
}
template <int G>
__device__ __forceinline__ void
stream_tokens(const bf16 *kbase, const bf16 *vbase, int i, int end, int slot,
              int step, int capacity, size_t stride, Raw16 key, Raw16 value,
              const float (&query)[G][16], float (&acc)[G][16], float (&m)[G],
              float (&l)[G], unsigned mask) {
  while (i < end) {
    int next_i = i + attention_streams;
    Raw16 next_k, next_v;
    if (next_i < end) {
      slot += step;
      if (slot >= capacity)
        slot -= capacity;
      next_k = load16_raw(kbase + size_t(slot) * stride);
      next_v = load16_raw(vbase + size_t(slot) * stride);
    }
    attend_token<G>(query, acc, m, l, key, value, mask);
    i = next_i;
    key = next_k;
    value = next_v;
  }
}
template <int SPLITS, int G> struct FusedLayout {
  static constexpr int acc = 0;
  static constexpr int m = acc + SPLITS * attention_streams * attention_dim;
  static constexpr int l = m + SPLITS * attention_streams;
  static constexpr int split_acc = l + SPLITS * attention_streams;
  static constexpr int split_m = split_acc + G * SPLITS * attention_dim;
  static constexpr int split_l = split_m + G * SPLITS;
  static constexpr int qn = (split_l + G * SPLITS + 3) & ~3;
  static constexpr int kn = qn + G * attention_dim / 2;
  static constexpr int vn = kn + attention_dim / 2;
  static constexpr size_t bytes = (vn + attention_dim / 2) * sizeof(float);
};
// One block per G query heads of a KV head; each 128-thread group runs one
// split and the first group combines them. With PREPARE the block also does
// prepare_qk's work for the newest token.
template <int SPLITS, int G, bool PREPARE, int PF, bool Linear = false>
__global__ void __launch_bounds__(SPLITS * 128, 1)
    attention_fused(DecodeAttention a) {
  using L = FusedLayout<SPLITS, G>;
  constexpr int dim = attention_dim;
  extern __shared__ __align__(16) float smem[];
  auto *stream_acc = reinterpret_cast<float (*)[attention_streams][dim]>(smem);
  auto *stream_m = reinterpret_cast<float (*)[attention_streams]>(smem + L::m);
  auto *stream_l = reinterpret_cast<float (*)[attention_streams]>(smem + L::l);
  auto split_acc =
      reinterpret_cast<float (*)[SPLITS][dim]>(smem + L::split_acc);
  auto split_m = reinterpret_cast<float (*)[SPLITS]>(smem + L::split_m);
  auto split_l = reinterpret_cast<float (*)[SPLITS]>(smem + L::split_l);
  auto *qn = reinterpret_cast<bf16(*)[dim]>(smem + L::qn);
  bf16 *kn = reinterpret_cast<bf16 *>(smem + L::kn);
  bf16 *vn = reinterpret_cast<bf16 *>(smem + L::vn);
  release_dependents();

  const AttentionPlan &plan = a.plan;
  int kh = blockIdx.y, head0 = kh * a.group + blockIdx.x * G;
  int split = threadIdx.x >> 7, ltid = threadIdx.x & 127, lane = ltid & 31;
  int part = lane & 7, stream = ((ltid >> 5) << 2) + (lane >> 3);
  unsigned mask = 0xffu << (lane & 24);
  int first = split * plan.chunk, last = min(plan.tokens, first + plan.chunk);
  int end = PREPARE ? min(last, plan.tokens - 1) : last;
  int i = first + stream;
  int slot = a.start_mod + i;
  if (slot >= a.capacity)
    slot -= a.capacity;
  size_t stride = size_t(a.kvheads) * dim;
  const bf16 *kbase = a.kc + size_t(kh) * dim + part * 16;
  const bf16 *vbase = a.vc + size_t(kh) * dim + part * 16;
  Raw16 key, value;
  if constexpr (Linear) {
    if (i < end) {
      key = load16_early(kbase + size_t(i) * stride);
      value = load16_early(vbase + size_t(i) * stride);
    }
    if ((part & 3) == 0)
      for (int t = i + attention_streams; t < end; t += attention_streams) {
        prefetch_l2(kbase + size_t(t) * stride);
        prefetch_l2(vbase + size_t(t) * stride);
      }
  } else {
    stream_prologue<PF>(kbase, vbase, i, end, slot, a.step, a.capacity, stride,
                        part, key, value);
  }
  await_prerequisites();

  float query[G][16], acc[G][16] = {}, m[G], l[G];
  float scale = rsqrtf(float(dim)) * 1.4426950408889634f;
  if constexpr (PREPARE) {
    prepare_newest<G, SPLITS>(a, head0, kh, true, blockIdx.x == 0, qn, kn, vn,
                              reinterpret_cast<float (*)[4]>(smem + L::m),
                              reinterpret_cast<float (*)[dim]>(smem));
#pragma unroll
    for (int g = 0; g < G; g++)
      unpack16_scaled(load16_shared(qn[g] + part * 16), scale, query[g]);
  } else {
#pragma unroll
    for (int g = 0; g < G; g++)
      unpack16_scaled(load16_raw(a.q + (head0 + g) * dim + part * 16), scale,
                      query[g]);
  }
#pragma unroll
  for (int g = 0; g < G; g++) {
    m[g] = -INFINITY;
    l[g] = 0.f;
  }
  if (PF < 2 && i < end) {
    key = load16_raw(kbase + size_t(slot) * stride);
    value = load16_raw(vbase + size_t(slot) * stride);
  }
  if constexpr (Linear) {
    // The fused path handles fewer splits than the plan's cap, so each
    // stream visits at most eight old tokens in ascending position order.
    static_assert(SPLITS < attention_max_splits);
#pragma unroll
    for (int t = 0; t < attention_min_chunk; t += attention_streams) {
      if (i + t < end) {
        Raw16 next_k, next_v;
        int next = i + t + attention_streams;
        if (next < end) {
          next_k = load16_raw(kbase + size_t(next) * stride);
          next_v = load16_raw(vbase + size_t(next) * stride);
        }
        attend_token<G>(query, acc, m, l, key, value, mask);
        key = next_k;
        value = next_v;
      }
    }
  } else {
    stream_tokens<G>(kbase, vbase, i, end, slot, a.step, a.capacity, stride,
                     key, value, query, acc, m, l, mask);
  }
  if (PREPARE && end < last &&
      (end - first - stream) % attention_streams == 0 && end >= first + stream)
    attend_token<G>(query, acc, m, l, load16_shared(kn + part * 16),
                    load16_shared(vn + part * 16), mask);

#pragma unroll
  for (int g = 0; g < G; g++) {
    if (g)
      __syncthreads();
    if (part == 0) {
      stream_m[split][stream] = m[g];
      stream_l[split][stream] = l[g];
    }
    store_stream_acc_swiz(stream_acc[split], stream, part, acc[g]);
    __syncthreads();
    float block_m, block_l, block_acc;
    reduce_16_streams(stream_m[split], stream_l[split], stream_acc[split], ltid,
                      block_m, block_l, block_acc);
    int head = head0 + g;
    if constexpr (SPLITS == 1) {
      a.out[head * dim + ltid] =
          gated_attention(bf16(block_acc / block_l), a.gate, head * dim + ltid);
    } else {
      split_acc[g][split][ltid] = block_acc;
      if (ltid == 0) {
        split_m[g][split] = block_m;
        split_l[g][split] = block_l;
      }
    }
  }
  if constexpr (SPLITS > 1) {
    __syncthreads();
    if (split != 0)
      return;
#pragma unroll
    for (int g = 0; g < G; g++) {
      float fm = -INFINITY;
#pragma unroll
      for (int s = 0; s < SPLITS; s++)
        fm = fmaxf(fm, split_m[g][s]);
      float my_w = (lane < SPLITS) ? exp2f(split_m[g][lane] - fm) : 0.f;
      float my_l = (lane < SPLITS) ? split_l[g][lane] : 0.f;
      float fl = 0.f, fa = 0.f;
#pragma unroll
      for (int s = 0; s < SPLITS; s++) {
        float w = __shfl_sync(0xffffffff, my_w, s);
        float ls = __shfl_sync(0xffffffff, my_l, s);
        fl = fmaf(ls, w, fl);
        fa = fmaf(split_acc[g][s][ltid], w, fa);
      }
      int head = head0 + g;
      a.out[head * dim + ltid] =
          gated_attention(bf16(fa / fl), a.gate, head * dim + ltid);
    }
  }
}
static __device__ unsigned int
    attention_arrive_count[attention_max_atomic_heads];
// One block per (query head, split) for contexts too long for one block;
// the last split of a head to finish combines them.
template <bool PREPARE, int PF>
__global__ void __launch_bounds__(128) attention_atomic(DecodeAttention a) {
  constexpr int dim = attention_dim;
  __shared__ __align__(16) float stream_acc[attention_streams][dim];
  __shared__ float stream_m[attention_streams], stream_l[attention_streams];
  __shared__ __align__(16) bf16 qn[1][dim], kn[dim], vn[dim];
  __shared__ int is_last;
  release_dependents();

  const AttentionPlan &plan = a.plan;
  int kh = blockIdx.y, head = kh * a.group + blockIdx.x, split = blockIdx.z;
  int d = threadIdx.x, lane = d & 31;
  int part = lane & 7, stream = ((d >> 5) << 2) + (lane >> 3);
  unsigned mask = 0xffu << (lane & 24);
  int first = split * plan.chunk, last = min(plan.tokens, first + plan.chunk);
  bool newest = PREPARE && last == plan.tokens;
  int end = newest ? last - 1 : last;
  int i = first + stream;
  int slot = a.start_mod + i;
  if (slot >= a.capacity)
    slot -= a.capacity;
  size_t stride = size_t(a.kvheads) * dim;
  const bf16 *kbase = a.kc + size_t(kh) * dim + part * 16;
  const bf16 *vbase = a.vc + size_t(kh) * dim + part * 16;
  Raw16 key, value;
  stream_prologue<PF>(kbase, vbase, i, end, slot, a.step, a.capacity, stride,
                      part, key, value);
  await_prerequisites();

  float query[1][16], acc[1][16] = {}, m[1] = {-INFINITY}, l[1] = {0.f};
  float scale = rsqrtf(float(dim)) * 1.4426950408889634f;
  if constexpr (PREPARE) {
    prepare_newest<1, 1>(a, head, kh, newest, newest && blockIdx.x == 0, qn, kn,
                         vn, reinterpret_cast<float (*)[4]>(stream_m),
                         stream_acc);
    unpack16_scaled(load16_shared(qn[0] + part * 16), scale, query[0]);
  } else {
    unpack16_scaled(load16_raw(a.q + head * dim + part * 16), scale, query[0]);
  }
  if (PF < 2 && i < end) {
    key = load16_raw(kbase + size_t(slot) * stride);
    value = load16_raw(vbase + size_t(slot) * stride);
  }
  stream_tokens<1>(kbase, vbase, i, end, slot, a.step, a.capacity, stride, key,
                   value, query, acc, m, l, mask);
  if (newest && (end - first - stream) % attention_streams == 0 &&
      end >= first + stream)
    attend_token<1>(query, acc, m, l, load16_shared(kn + part * 16),
                    load16_shared(vn + part * 16), mask);

  if (part == 0) {
    stream_m[stream] = m[0];
    stream_l[stream] = l[0];
  }
  store_stream_acc_swiz(stream_acc, stream, part, acc[0]);
  __syncthreads();
  float block_m, block_l, block_acc;
  reduce_16_streams(stream_m, stream_l, stream_acc, d, block_m, block_l,
                    block_acc);
  int splits = plan.splits;
  size_t index = size_t(head) * splits + split;
  a.partial_acc[index * dim + d] = block_acc;
  if (d == 0) {
    a.partial_ml[index * 2] = block_m;
    a.partial_ml[index * 2 + 1] = block_l;
  }
  __threadfence();
  __syncthreads();
  if (d == 0) {
    unsigned int done = atomicAdd(&attention_arrive_count[head], 1u) + 1u;
    is_last = done == unsigned(splits);
    if (is_last)
      attention_arrive_count[head] = 0u;
  }
  __syncthreads();
  if (!is_last)
    return;
  const float *ml = a.partial_ml + size_t(head) * splits * 2;
  const float *pacc = a.partial_acc + size_t(head) * splits * dim;
  float fm = -INFINITY;
  for (int base = 0; base < splits; base += 32) {
    int s = base + lane;
    fm = fmaxf(fm, s < splits ? __ldcg(ml + s * 2) : -INFINITY);
  }
  for (int delta = 16; delta; delta >>= 1)
    fm = fmaxf(fm, __shfl_xor_sync(0xffffffff, fm, delta));
  float fl = 0.f, fa = 0.f;
  for (int base = 0; base < splits; base += 32) {
    int s = base + lane;
    float my_w = 0.f, my_l = 0.f;
    if (s < splits) {
      float2 pair = __ldcg(reinterpret_cast<const float2 *>(ml) + s);
      my_w = exp2f(pair.x - fm);
      my_l = pair.y;
    }
    int count = min(32, splits - base);
    for (int k = 0; k < count; k++) {
      float w = __shfl_sync(0xffffffff, my_w, k);
      float ls = __shfl_sync(0xffffffff, my_l, k);
      fl = fmaf(ls, w, fl);
      fa = fmaf(__ldcg(pacc + (base + k) * dim + d), w, fa);
    }
  }
  a.out[head * dim + d] =
      gated_attention(bf16(fa / fl), a.gate, head * dim + d);
}
template <int SPLITS, int G, bool PREPARE, int PF, bool Linear = false>
static cudaError_t launch_fused(const DecodeAttention &a, bool overlap) {
  auto kernel = attention_fused<SPLITS, G, PREPARE, PF, Linear>;
  size_t smem = FusedLayout<SPLITS, G>::bytes;
  static bool configured = false;
  if (!configured) {
    cudaError_t e = cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem));
    if (e != cudaSuccess)
      return e;
    configured = true;
  }
  return launch_kernel(kernel, dim3(a.group / G, a.kvheads), SPLITS * 128, smem,
                       overlap, a);
}
template <int SPLITS, int G, bool PREPARE, int PF>
static cudaError_t dispatch_fused(const DecodeAttention &a, bool overlap) {
  if (a.plan.splits == SPLITS) {
    if constexpr (PREPARE && G == 1 && PF == 2)
      if (a.plan.start == 0)
        return launch_fused<SPLITS, G, PREPARE, PF, true>(a, overlap);
    return launch_fused<SPLITS, G, PREPARE, PF>(a, overlap);
  }
  if constexpr (SPLITS > 1)
    return dispatch_fused<SPLITS - 1, G, PREPARE, PF>(a, overlap);
  return cudaErrorInvalidValue;
}
// G query heads per block share each key and value load. G > 1 runs up to
// MAX_G splits and G = 1 up to MAX_FUSED, beyond which registers spill or
// one block per split wins.
template <int G, int MAX_G, int MAX_FUSED, int PF, bool PREPARE>
static cudaError_t launch_attention(const DecodeAttention &a, bool overlap) {
  int splits = a.plan.splits;
  if constexpr (G > 1)
    if (splits <= MAX_G && a.group % G == 0)
      return dispatch_fused<MAX_G, G, PREPARE, PF>(a, overlap);
  if (splits <= MAX_FUSED)
    return dispatch_fused<MAX_FUSED, 1, PREPARE, PF>(a, overlap);
  return launch_kernel(attention_atomic<PREPARE, PF>,
                       dim3(a.group, a.kvheads, splits), 128, 0, overlap, a);
}
static DecodeAttention decode_attention_args(const void *q, const void *k,
                                             const void *v, const void *kc,
                                             const void *vc, void *out,
                                             void *workspace, const bf16 *gate,
                                             int pos, int capacity, int window,
                                             int qheads, int kvheads, float eps,
                                             float theta, float multiplier) {
  DecodeAttention a;
  a.q = (const bf16 *)q;
  a.k = (const bf16 *)k;
  a.v = (const bf16 *)v;
  a.gate = gate;
  a.kc = (bf16 *)kc;
  a.vc = (bf16 *)vc;
  a.out = (bf16 *)out;
  a.plan = attention_plan(pos, window);
  a.partial_ml = (float *)workspace;
  a.partial_acc = a.partial_ml + size_t(qheads) * a.plan.splits * 2;
  a.start_mod = a.plan.start % capacity;
  a.step = attention_streams % capacity;
  a.capacity = capacity;
  a.group = qheads / kvheads;
  a.kvheads = kvheads;
  a.pos = pos;
  a.eps = eps;
  a.theta = theta;
  a.multiplier = multiplier;
  return a;
}
constexpr int decode_attention_heads = 1, decode_attention_max_g = 1,
              decode_attention_max_fused = 7, decode_attention_prefetch = 2;
extern "C" size_t gl_attention_workspace(int qheads) {
  return size_t(qheads) * attention_max_splits * (attention_dim + 2) *
         sizeof(float);
}
static bool attention_shape_ok(int qheads, int dim) {
  if (dim != attention_dim) {
    snprintf(error_text, sizeof(error_text),
             "attention head dimension %d unsupported", dim);
    return false;
  }
  if (qheads > attention_max_atomic_heads) {
    snprintf(error_text, sizeof(error_text),
             "attention supports at most %d query heads",
             attention_max_atomic_heads);
    return false;
  }
  return true;
}
// Attention over an already prepared query and cache.
extern "C" int gl_attention(const void *q, const void *kc, const void *vc,
                            void *out, void *workspace, int pos, int capacity,
                            int window, int qheads, int kvheads, int dim,
                            const bf16 *gate = nullptr) {
  if (!attention_shape_ok(qheads, dim))
    return -1;
  DecodeAttention a = decode_attention_args(
      q, nullptr, nullptr, kc, vc, out, workspace, gate, pos, capacity, window,
      qheads, kvheads, 0.f, 0.f, 0.f);
  CU((launch_attention<decode_attention_heads, decode_attention_max_g,
                       decode_attention_max_fused, 0, false>(a, false)));
  CU(cudaGetLastError());
  return 0;
}
// Single-token decode: prepare_qk on the raw projections, the cache write
// and attention in one launch that overlaps project_attention and lets the
// output projection start streaming weights early.
extern "C" int gl_decode_attention(const void *q, const void *k, const void *v,
                                   void *kc, void *vc, void *out,
                                   void *workspace, const bf16 *gate, int pos,
                                   int capacity, int window, int qheads,
                                   int kvheads, int dim, float eps, float theta,
                                   float multiplier) {
  if (!attention_shape_ok(qheads, dim))
    return -1;
  DecodeAttention a = decode_attention_args(q, k, v, kc, vc, out, workspace,
                                            gate, pos, capacity, window, qheads,
                                            kvheads, eps, theta, multiplier);
  CU((launch_attention<decode_attention_heads, decode_attention_max_g,
                       decode_attention_max_fused, decode_attention_prefetch,
                       true>(a, true)));
  CU(cudaGetLastError());
  return 0;
}
__global__ void dequant(const uint8_t *w, const uint8_t *scales, bf16 *out,
                        size_t n, int mode, float global) {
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
                          size_t count, int mode, float global) {
  if (mode == 0 && count % 8 == 0) {
    unpack_nvfp4<<<(count / 8 + 255) / 256, 256>>>(
        (const uint32_t *)w, (const uint8_t *)scales, (uint4 *)out, count / 8,
        global);
    CU(cudaGetLastError());
    return 0;
  }
  dequant<<<(count + 255) / 256, 256>>>((const uint8_t *)w,
                                        (const uint8_t *)scales, (bf16 *)out,
                                        count, mode, global);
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
                                    (const void *)&bias, sizeof(bias)));
  BL(cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, k, m, k));
  BL(cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, k, n, k));
  BL(cublasLtMatrixLayoutCreate(&d, CUDA_R_16BF, m, n, m));
  float alpha = 1, beta = 0;
  auto status =
      cublasLtMatmul(c->lt, op, &alpha, w, a, x, b, &beta, out, d, out, d,
                     nullptr, c->workspace, c->workspace_bytes, nullptr);
  (void)cublasLtMatrixLayoutDestroy(a);
  (void)cublasLtMatrixLayoutDestroy(b);
  (void)cublasLtMatrixLayoutDestroy(d);
  (void)cublasLtMatmulDescDestroy(op);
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
__global__ void vision_rope(bf16 *x, int heads, int dim, int grid_w,
                            float theta) {
  int token = blockIdx.x, head = blockIdx.y, j = threadIdx.x;
  if (j >= dim / 2)
    return;
  int axis = j / (dim / 4), freq = j % (dim / 4);
  float pos = axis == 0 ? token % grid_w + 1 : token / grid_w + 1;
  float angle = pos * powf(theta, -float(freq * 2) / (dim / 2));
  float co = float(bf16(cosf(angle))), si = float(bf16(sinf(angle)));
  int i = token * heads * dim + head * dim + j;
  auto a = float(x[i]), b = float(x[i + dim / 2]);
  x[i] = bf16(a * co - b * si);
  x[i + dim / 2] = bf16(b * co + a * si);
}
extern "C" int gl_vision_rope(void *x, int tokens, int heads, int dim,
                              int grid_w, float theta) {
  vision_rope<<<dim3(tokens, heads), dim / 2>>>((bf16 *)x, heads, dim, grid_w,
                                                theta);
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
// A block takes a row of scores, those of patch `first` on.
__global__ void vision_softmax(const float *scores, bf16 *prob, int first,
                               int tokens, int grid_w, bool window) {
  const int row = blockIdx.x, q = first + row;
  float maximum = -INFINITY;
  for (int k = threadIdx.x; k < tokens; k += blockDim.x) {
    bool valid = !window || (q / grid_w / 32 == k / grid_w / 32 &&
                             q % grid_w / 32 == k % grid_w / 32);
    if (valid)
      maximum = fmaxf(maximum, scores[size_t(row) * tokens + k]);
  }
  maximum = max_block(maximum);
  float denominator = 0;
  for (int k = threadIdx.x; k < tokens; k += blockDim.x) {
    bool valid = !window || (q / grid_w / 32 == k / grid_w / 32 &&
                             q % grid_w / 32 == k % grid_w / 32);
    if (valid)
      denominator += expf(scores[size_t(row) * tokens + k] - maximum);
  }
  denominator = sum_block(denominator);
  for (int k = threadIdx.x; k < tokens; k += blockDim.x) {
    bool valid = !window || (q / grid_w / 32 == k / grid_w / 32 &&
                             q % grid_w / 32 == k % grid_w / 32);
    prob[size_t(row) * tokens + k] = bf16(
        valid ? expf(scores[size_t(row) * tokens + k] - maximum) / denominator
              : 0.f);
  }
}
// `scores` and `prob` hold `rows` rows of `tokens`, the queries of one step.
extern "C" int gl_vision_attention(Context *c, const void *q, const void *k,
                                   const void *v, void *out, void *scores,
                                   void *prob, int rows, int tokens, int heads,
                                   int dim, int grid_w, int window) {
  int width = heads * dim;
  float alpha = 1 / sqrtf(float(dim)), one = 1, zero = 0;
  for (int h = 0; h < heads; h++)
    for (int first = 0; first < tokens; first += rows) {
      const int n = std::min(rows, tokens - first);
      const size_t at = size_t(first) * width + h * dim;
      BL(cublasGemmEx(c->blas, CUBLAS_OP_T, CUBLAS_OP_N, tokens, n, dim, &alpha,
                      (const bf16 *)k + h * dim, CUDA_R_16BF, width,
                      (const bf16 *)q + at, CUDA_R_16BF, width, &zero, scores,
                      CUDA_R_32F, tokens, CUBLAS_COMPUTE_32F,
                      CUBLAS_GEMM_DEFAULT));
      vision_softmax<<<n, 256>>>((const float *)scores, (bf16 *)prob, first,
                                 tokens, grid_w, window != 0);
      BL(cublasGemmEx(c->blas, CUBLAS_OP_N, CUBLAS_OP_N, dim, n, tokens, &one,
                      (const bf16 *)v + h * dim, CUDA_R_16BF, width, prob,
                      CUDA_R_16BF, tokens, &zero, (bf16 *)out + at, CUDA_R_16BF,
                      width, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }
  CU(cudaGetLastError());
  return 0;
}
// A second stream, for copies that run next to a pass.
static struct {
  cudaStream_t stream;
  cudaEvent_t computed, copied;
} aside;
// Lets later copies on the second stream start once all work queued so far is
// done, whatever follows it.
extern "C" int gl_open_aside() {
  if (!aside.stream) {
    for (auto *event : {&aside.computed, &aside.copied})
      CU(cudaEventCreateWithFlags(event, cudaEventDisableTiming));
    // The default stream waits for every other stream without this flag.
    CU(cudaStreamCreateWithFlags(&aside.stream, cudaStreamNonBlocking));
  }
  CU(cudaEventRecord(aside.computed));
  CU(cudaStreamWaitEvent(aside.stream, aside.computed));
  return 0;
}
extern "C" int gl_copy_aside(void *dst, const void *src, size_t bytes) {
  CU(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, aside.stream));
  return 0;
}
// Holds back all work queued from here on until those copies are done.
extern "C" int gl_wait_aside() {
  CU(cudaEventRecord(aside.copied, aside.stream));
  CU(cudaStreamWaitEvent(nullptr, aside.copied));
  return 0;
}
extern "C" int gl_copy(void *dst, const void *src, size_t bytes) {
  CU(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault));
  return 0;
}
__global__ void embed_rows(const uint8_t *w, const uint8_t *scales,
                           float global, bf16 *out, const int *tokens,
                           int width) {
  int j = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
  if (j >= width)
    return;
  // An all-NaN row yields -1. The host rejects it after the next launch.
  size_t idx = size_t(max(0, tokens[row])) * width + j;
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
template <bool Split, int Rows, bool Linear = false>
__global__ void __launch_bounds__(Rows * 4)
    prefill_attention(const bf16 *q, const bf16 *k, const bf16 *v,
                      const bf16 *kc, const bf16 *vc, bf16 *out, int pos,
                      int rows, int capacity, int window, int qheads,
                      int kvheads, float *ml, float *partial,
                      const __grid_constant__ ChunkTree tree) {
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
  if constexpr (Linear) {
    qheads = 32;
    kvheads = 2;
    rows = 16;
  }
  int group = qheads / kvheads, tokens = PA_ROWS / group;
  int kh = blockIdx.y, first = blockIdx.x / divisions * tokens;
  int row0 = blockIdx.x % divisions * Rows, tid = threadIdx.x, warp = tid / 32;
  int width = kvheads * PA_DIM;
  if (first + row0 / group >= rows)
    return;
  int last = pos + min(first + tokens, rows) - 1;
  // A tree row can sit nearer the context than its slot.
  int begin = Linear    ? 0
              : tree.on ? max(tree.first, pos - window + 1)
                        : max(0, pos + first - window + 1);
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
          offset += size_t(Linear ? t : t % capacity) * width;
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
  for (auto &row : acc)
#pragma unroll
    for (auto &sum : row)
      sum = 0;
  float scale = rsqrtf(float(PA_DIM));
  for (int base = begin; base <= last; base += PA_KEYS) {
    __syncthreads();
#pragma unroll
    for (int i = 0; i < loads; i++) {
      int e = tid + i * threads, j = e / (PA_DIM / 8), c = e % (PA_DIM / 8) * 8;
      *(uint4 *)(ks + j * PA_PAD + c) = kr[i];
      const auto *h = (const __nv_bfloat162 *)&vr[i];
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
      bool valid = active && t <= query && (Linear || t > query - window);
      if (tree.on)
        valid = active &&
                (t < pos ? t > pos + tree.depth[token] - window
                         : t <= last && tree.reads[token] >> (t - pos) & 1);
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
                         bf16 *out, int pos, int rows, int capacity, int window,
                         int qheads, int kvheads, float *ml, float *partial,
                         ChunkTree tree) {
  grid.x *= divisions;
  // A full DFlash2 block before ring wrap has a fixed GQA ratio and
  // contiguous cache indices. Tail blocks still use the general masks.
  if (Split && rows == 16 && qheads == 32 && kvheads == 2 &&
      pos + rows <= window && divisions != 4 && !tree.on) {
    if (divisions == 2)
      prefill_attention<true, 32, true>
          <<<grid, 128>>>(q, k, v, kc, vc, out, pos, rows, capacity, window,
                          qheads, kvheads, ml, partial, tree);
    else
      prefill_attention<true, 64, true>
          <<<grid, 256>>>(q, k, v, kc, vc, out, pos, rows, capacity, window,
                          qheads, kvheads, ml, partial, tree);
  } else if (divisions == 4)
    prefill_attention<Split, 16><<<grid, 64>>>(q, k, v, kc, vc, out, pos, rows,
                                               capacity, window, qheads,
                                               kvheads, ml, partial, tree);
  else if (divisions == 2)
    prefill_attention<Split, 32><<<grid, 128>>>(q, k, v, kc, vc, out, pos, rows,
                                                capacity, window, qheads,
                                                kvheads, ml, partial, tree);
  else
    prefill_attention<Split, 64><<<grid, 256>>>(q, k, v, kc, vc, out, pos, rows,
                                                capacity, window, qheads,
                                                kvheads, ml, partial, tree);
}
#include "chunk_attention.cuh"
// Sizes the codes of any `positions` consecutive positions. Returns the bytes
// that `tiles` needs.
extern "C" size_t gl_history_codes(HistoryCodes *codes, int positions) {
  const int slots = (positions + CA_KEYS - 1) / CA_KEYS + 1;
  *codes = {{nullptr, slots, slots, 0}, 0, 0, nullptr};
  return size_t(slots) * 2 * CA_KV_HEADS * sizeof(ChunkTile);
}
extern "C" int gl_tree_attention(const void *q, const void *k, const void *v,
                                 const void *kc, const void *vc, void *out,
                                 int pos, int rows, int capacity, int window,
                                 int qheads, int kvheads, int dim, Context *ctx,
                                 const bf16 *gate, const void *tree_rows,
                                 HistoryCodes *codes) {
  int group = qheads / kvheads;
  if (tree_rows && rows > TREE_ROWS) {
    snprintf(error_text, sizeof(error_text), "a draft tree has at most %d rows",
             TREE_ROWS);
    return -1;
  }
  ChunkTree tree = chunk_tree(tree_rows);
  if (dim != PA_DIM || qheads % kvheads || PA_ROWS % group) {
    snprintf(error_text, sizeof(error_text),
             "prefill attention requires head dim %d and grouped heads "
             "dividing %d",
             PA_DIM, PA_ROWS);
    return -1;
  }
  // Quantizing the history first does not pay for a few rows over a short one.
  // Pages hold the only copy of theirs.
  if ((rows > 16 || std::min(pos, window) >= 4096 || (codes && codes->pages)) &&
      qheads == CA_KV_HEADS * CA_HEADS && kvheads == CA_KV_HEADS) {
    ChunkAttention a{};
    a.q = (const bf16 *)q, a.k = (const bf16 *)k, a.v = (const bf16 *)v;
    a.kc = (const bf16 *)kc, a.vc = (const bf16 *)vc;
    a.pos = pos, a.rows = rows, a.capacity = capacity, a.window = window;
    a.tree = tree;
    CU(launch_chunk_attention(ctx, a, (bf16 *)out, gate, codes));
    return 0;
  }
  int tokens = PA_ROWS / group;
  int blocks = (rows + tokens - 1) / tokens;
  // A full verification block launches only eight CTAs on the 170-SM 5090.
  // Borrow the idle cuBLAS workspace on the same stream between projections.
  int splits = std::min(32, std::min(pos, window) / 64);
  size_t count = size_t(rows) * qheads * splits;
  auto qp = (const bf16 *)q, kp = (const bf16 *)k, vp = (const bf16 *)v;
  auto kcp = (const bf16 *)kc, vcp = (const bf16 *)vc;
  if (rows <= 16 && splits > 1 &&
      count * (PA_DIM + 2) * sizeof(float) <= ctx->workspace_bytes) {
    float *ml = (float *)ctx->workspace, *partial = ml + count * 2;
    launch_prefill_attention<true>(
        dim3(blocks, kvheads, splits),
        attention_divisions(blocks * kvheads * splits, rows, ctx->sms), qp, kp,
        vp, kcp, vcp, (bf16 *)out, pos, rows, capacity, window, qheads, kvheads,
        ml, partial, tree);
    CU(cudaGetLastError());
    launch_combine<16>(rows * qheads, splits, ml, partial, (bf16 *)out, gate);
  } else {
    launch_prefill_attention<false>(
        dim3(blocks, kvheads),
        attention_divisions(blocks * kvheads, rows, ctx->sms), qp, kp, vp, kcp,
        vcp, (bf16 *)out, pos, rows, capacity, window, qheads, kvheads, nullptr,
        nullptr, tree);
    if (gate)
      return gl_element(out, gate, out, rows * qheads * dim, 2, 1.f);
  }
  CU(cudaGetLastError());
  return 0;
}
extern "C" int gl_prefill_attention(const void *q, const void *k, const void *v,
                                    const void *kc, const void *vc, void *out,
                                    int pos, int rows, int capacity, int window,
                                    int qheads, int kvheads, int dim,
                                    Context *ctx, const bf16 *gate = nullptr) {
  return gl_tree_attention(q, k, v, kc, vc, out, pos, rows, capacity, window,
                           qheads, kvheads, dim, ctx, gate, nullptr, nullptr);
}

// Encodes the keys and values of a chunk whose queries nothing needs.
extern "C" int gl_encode_history(const void *k, const void *v, const void *kc,
                                 const void *vc, int pos, int rows,
                                 int capacity, int window, Context *ctx,
                                 HistoryCodes *codes) {
  ChunkAttention a{};
  a.k = (const bf16 *)k, a.v = (const bf16 *)v;
  a.kc = (const bf16 *)kc, a.vc = (const bf16 *)vc;
  a.pos = pos, a.rows = rows, a.capacity = capacity, a.window = window;
  CU(launch_history_codes(a, *codes, ctx->sms));
  return 0;
}

// Moves the kept rows of a verify pass to the front of its chunk in every
// buffer. Kept rows ascend, so a thread never reads a slot it has written.
constexpr int KEEP_BUFFERS = 128;
struct KeptRows {
  bf16 *rows[KEEP_BUFFERS];
  int slots[KEEP_BUFFERS];
  uint8_t kept[TREE_ROWS];
  int count, pos, width;
};
__global__ void keep_rows(KeptRows a) {
  bf16 *x = a.rows[blockIdx.y];
  int slots = a.slots[blockIdx.y], j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= a.width)
    return;
  for (int i = 0; i < a.count; i++)
    if (a.kept[i] != i)
      x[size_t((a.pos + i) % slots) * a.width + j] =
          x[size_t((a.pos + a.kept[i]) % slots) * a.width + j];
}
extern "C" int gl_keep_rows(void *const *buffers, const int *slots, int count,
                            int pos, int width, const uint8_t *kept, int rows) {
  if (count > KEEP_BUFFERS || rows > TREE_ROWS) {
    snprintf(error_text, sizeof(error_text),
             "keeping %d rows of %d buffers is unsupported", rows, count);
    return -1;
  }
  KeptRows a{};
  for (int i = 0; i < count; i++)
    a.rows[i] = (bf16 *)buffers[i], a.slots[i] = slots[i];
  memcpy(a.kept, kept, rows);
  a.count = rows, a.pos = pos, a.width = width;
  keep_rows<<<dim3((width + 255) / 256, count), 256>>>(a);
  CU(cudaGetLastError());
  return 0;
}

// Greedy id per logits row. Softcapping is monotonic, so the maximum raw
// logit is the maximum capped one. Ties go to the highest id, as in the
// host-side greedy sampler.
template <bool Partition>
__global__ void argmax_rows(const bf16 *logits, int *ids, int width,
                            const int *candidates = nullptr,
                            int *host_id = nullptr) {
  __shared__ float best_v[32];
  __shared__ int best_i[32];
  const bf16 *x = logits + size_t(blockIdx.y) * width;
  float v = -INFINITY;
  int i = -1;
  int start = Partition ? blockIdx.x * blockDim.x : 0;
  int step = Partition ? gridDim.x * blockDim.x : blockDim.x;
  int count = Partition ? width : blockDim.x;
  for (int j = start + threadIdx.x; j < count; j += step) {
    int token = Partition ? j : candidates[blockIdx.y * blockDim.x + j];
    if (token < 0)
      continue;
    auto c = float(x[token]);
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
    if (lane == 0) {
      ids[blockIdx.y * gridDim.x + blockIdx.x] = i;
      if (!Partition && host_id)
        *host_id = i;
    }
  }
}

extern "C" int gl_copy_strided(void *dst, size_t dst_pitch, const void *src,
                               size_t src_pitch, size_t bytes, size_t rows) {
  CU(cudaMemcpy2DAsync(dst, dst_pitch, src, src_pitch, bytes, rows,
                       cudaMemcpyDeviceToDevice));
  return 0;
}

extern "C" int gl_argmax(Context *ctx, const void *logits, void *ids, int width,
                         int slot) {
  constexpr int partitions = 256;
  int *winners = (int *)ctx->workspace;
  argmax_rows<true><<<partitions, 256>>>((const bf16 *)logits, winners, width);
  CU(cudaGetLastError());
  argmax_rows<false><<<1, partitions>>>((const bf16 *)logits, (int *)ids, width,
                                        winners, ctx->host_ids + slot);
  CU(cudaGetLastError());
  CU(cudaEventRecord(ctx->ready[slot]));
  return 0;
}
extern "C" int gl_wait_argmax(Context *ctx, int slot, int *id) {
  CU(cudaEventSynchronize(ctx->ready[slot]));
  *id = ctx->host_ids[slot];
  return 0;
}
#include "w4a16_gemm.cuh"
#include "draft.cuh"
#include "verify.cuh"
#include "lowbit.cuh"
#include "screen.cuh"
#include "sampling.cuh"

// W4A16 products on the FP4 Tensor Cores. Each activation row becomes the sum
// of two NVFP4 rows, the second one the encoding of what the first left over.
// term_gemm.cuh multiplies both and adds their products.
//
// A row is first scaled by a power of two that moves its largest magnitude to
// [2^10, 2^11), so that the E4M3 group scales reach far below it.
//
// Adapted from Infernix's src/ops/linear/nvfp4/nvfp4_column_terms.cuh
// (Apache-2.0).
constexpr int TERM_THREADS = 256;

// The row of the first second term. Scales are tiled in blocks of 128 rows.
__host__ __device__ __forceinline__ int second_terms(int rows) {
  return (rows + 127) / 128 * 128;
}

// Encodes the 16 values of a group and leaves the remainder in `x`.
__device__ __forceinline__ uint2 encode_term(float (&x)[16], uint8_t *scale) {
  float amax = 0;
#pragma unroll
  for (float i : x)
    amax = fmaxf(amax, fabsf(i));
  const __nv_fp8_e4m3 rounded(fminf(448.f, fmaxf(0x1p-9f, amax / 6)));
  const float s = float(rounded), inverse = 1 / s;
  *scale = rounded.__x;
  uint2 packed;
#pragma unroll
  for (int i = 0; i < 16; i += 2) {
    const __nv_fp4x2_storage_t pair = __nv_cvt_float2_to_fp4x2(
        make_float2(x[i] * inverse, x[i + 1] * inverse), __NV_E2M1,
        cudaRoundNearest);
    reinterpret_cast<uint8_t *>(&packed)[i / 2] = pair;
    const float2 code =
        __bfloat1622float2(__nv_cvt_fp4x2_to_bf162raw(pair, __NV_E2M1));
    x[i] = __fmaf_rn(-code.x, s, x[i]);
    x[i + 1] = __fmaf_rn(-code.y, s, x[i + 1]);
  }
  return packed;
}

// A block encodes one row, a thread up to `Most` groups of it. Second terms
// start at row `second`.
template <int Most>
__global__ void __launch_bounds__(TERM_THREADS)
    quant4_terms(const bf16 *x, uint8_t *packed, uint8_t *scales,
                 float *inverse, int second, int groups) {
  release_dependents();
  __shared__ unsigned tops[TERM_THREADS / 32];
  const int row = blockIdx.x, tid = threadIdx.x;
  uint4 data[Most][2];
  unsigned top = 0; // BF16 magnitudes order as integers
#pragma unroll
  for (int g = 0; g < Most; g++) {
    const int group = tid + g * TERM_THREADS;
    if (group >= groups)
      continue;
    const uint4 *src =
        reinterpret_cast<const uint4 *>(x + size_t(row) * groups * 16) +
        2 * group;
    data[g][0] = src[0], data[g][1] = src[1];
#pragma unroll
    for (int i = 0; i < 16; i++)
      top = max(top, reinterpret_cast<const uint16_t *>(data[g])[i] & 0x7fffu);
  }
#pragma unroll
  for (int delta = 16; delta; delta /= 2)
    top = max(top, __shfl_xor_sync(0xffffffff, top, delta));
  if (tid % 32 == 0)
    tops[tid / 32] = top;
  __syncthreads();
#pragma unroll
  for (unsigned int i : tops)
    top = max(top, i);
  const int exponent = min(max(int(top >> 7), 11), 254);
  const float up = __int_as_float((264 - exponent) << 23);
  if (tid == 0)
    inverse[row] = __int_as_float((exponent - 10) << 23);
#pragma unroll
  for (int g = 0; g < Most; g++) {
    const int group = tid + g * TERM_THREADS;
    if (group >= groups)
      continue;
    float values[16];
#pragma unroll
    for (int i = 0; i < 16; i++)
      values[i] = float(reinterpret_cast<const bf16 *>(data[g])[i]) * up;
#pragma unroll
    for (int term = 0; term < 2; term++) {
      const int to = row + term * second;
      reinterpret_cast<uint2 *>(packed)[size_t(to) * groups + group] =
          encode_term(values, scales + scale_idx(to, group, groups));
    }
  }
}
extern "C" int gl_quant4_terms(const void *x, void *packed, void *scales,
                               void *inverse, int rows, int width) {
  constexpr int hidden = 2, taps = 9; // for 8,192 and 36,864 columns
  const int groups = width / 16;
  if (width % 64 || groups > taps * TERM_THREADS) {
    snprintf(error_text, sizeof(error_text), "invalid term width %d", width);
    return -1;
  }
  const auto kernel = groups <= hidden * TERM_THREADS ? quant4_terms<hidden>
                                                      : quant4_terms<taps>;
  kernel<<<rows, TERM_THREADS>>>((const bf16 *)x, (uint8_t *)packed,
                                 (uint8_t *)scales, (float *)inverse,
                                 second_terms(rows), groups);
  CU(cudaGetLastError());
  return 0;
}

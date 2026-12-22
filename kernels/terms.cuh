// W4A16 products on the FP4 Tensor Cores. Each activation row becomes the sum
// of two NVFP4 rows, the second one the encoding of what the first left over.
// Both go through one NVFP4 product as separate rows, and add_terms adds
// their outputs.
//
// A row is first scaled by a power of two that moves its largest magnitude to
// [2^10, 2^11), so that the E4M3 group scales reach far below it.
constexpr int TERM_THREADS = 256;

// Encodes the 16 values of a group and leaves the remainder in `x`.
__device__ __forceinline__ uint2 encode_term(float (&x)[16], uint8_t *scale) {
  float amax = 0;
#pragma unroll
  for (int i = 0; i < 16; i++)
    amax = fmaxf(amax, fabsf(x[i]));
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
    x[i] = __fmaf_rn(-float(fp4(pair & 15)), s, x[i]);
    x[i + 1] = __fmaf_rn(-float(fp4(pair >> 4)), s, x[i + 1]);
  }
  return packed;
}

// A block encodes one row. Its second term is row `rows + blockIdx.x`.
__global__ void __launch_bounds__(TERM_THREADS)
    quant4_terms(const bf16 *x, uint8_t *packed, uint8_t *scales,
                 float *inverse, int rows, int groups) {
  __shared__ unsigned tops[TERM_THREADS / 32];
  constexpr int most = 2; // groups of a thread, for up to 8192 columns
  const int row = blockIdx.x, tid = threadIdx.x;
  uint4 data[most][2];
  unsigned top = 0; // BF16 magnitudes order as integers
#pragma unroll
  for (int g = 0; g < most; g++) {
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
  for (int i = 0; i < TERM_THREADS / 32; i++)
    top = max(top, tops[i]);
  const int exponent = min(max(int(top >> 7), 11), 254);
  const float up = __int_as_float((264 - exponent) << 23);
  if (tid == 0)
    inverse[row] = __int_as_float((exponent - 10) << 23);
#pragma unroll
  for (int g = 0; g < most; g++) {
    const int group = tid + g * TERM_THREADS;
    if (group >= groups)
      continue;
    float values[16];
#pragma unroll
    for (int i = 0; i < 16; i++)
      values[i] = float(reinterpret_cast<const bf16 *>(data[g])[i]) * up;
#pragma unroll
    for (int term = 0; term < 2; term++) {
      const int to = row + term * rows;
      reinterpret_cast<uint2 *>(packed)[size_t(to) * groups + group] =
          encode_term(values, scales + scale_idx(to, group, groups));
    }
  }
}
extern "C" int gl_quant4_terms(const void *x, void *packed, void *scales,
                               void *inverse, int rows, int width) {
  if (width % 64 || width > 2 * TERM_THREADS * 16) {
    snprintf(error_text, sizeof(error_text), "invalid term width %d", width);
    return -1;
  }
  quant4_terms<<<rows, TERM_THREADS>>>((const bf16 *)x, (uint8_t *)packed,
                                       (uint8_t *)scales, (float *)inverse,
                                       rows, width / 16);
  CU(cudaGetLastError());
  return 0;
}

__global__ void add_terms(const uint4 *terms, uint4 *out, const float *inverse,
                          int rows, int vectors) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * vectors)
    return;
  const uint4 part[2] = {terms[i], terms[size_t(rows) * vectors + i]};
  const float scale = inverse[i / vectors];
  uint4 sum;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const float2 a =
        __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 *>(&part[0])[j]);
    const float2 b =
        __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 *>(&part[1])[j]);
    reinterpret_cast<__nv_bfloat162 *>(&sum)[j] =
        __floats2bfloat162_rn((a.x + b.x) * scale, (a.y + b.y) * scale);
  }
  out[i] = sum;
}
extern "C" int gl_add_terms(const void *terms, void *out, const void *inverse,
                            int rows, int width) {
  const int vectors = width / 8;
  add_terms<<<(rows * vectors + 255) / 256, 256>>>(
      (const uint4 *)terms, (uint4 *)out, (const float *)inverse, rows,
      vectors);
  CU(cudaGetLastError());
  return 0;
}

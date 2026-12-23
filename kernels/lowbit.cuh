#pragma once

// Low-bit copies of the drafter's matrices and of the output head. Included
// after draft.cuh, whose helpers it shares.
//
// The target checks every drafted token, so a copy that streams fewer bytes
// costs at most an accepted draft. The format (signed codes with a scale per
// 64 weights) and its fit follow Infernix's screened head (Apache-2.0,
// src/ops/screened_head).
//
// A record holds 64 weights of 16 rows as the A operands of two m16n8k32 INT8
// MMAs. Lane l's words of low code bits lie at byte 8l, one per MMA: bits
// 8c + 2j of a word belong to byte c of the lane's operand register j. The
// words of the higher bits follow, then a word of two BF16 scales for each
// pair of rows q and q + 8. Codes are stored plus 2^(Bits - 1).
constexpr int LB_WARPS = 8, LB_COLUMNS = 16, LB_TERMS = 3;
template <int Bits> constexpr int lowbit_record = 128 * Bits + 32;

struct LowbitTerm {
  const uint8_t *records;
  void *out;
  int rows;
};
struct LowbitTerms {
  LowbitTerm terms[LB_TERMS];
  int first[LB_TERMS + 1]; // block of each term
};

// One thread fits the 64 weights of rows q and q + 8 of a record: codes times
// the scale of least squared error among fractions of the largest weight in
// either sign, then stretched to the weights' norm. `scales` is null for BF16
// weights.
template <int Bits>
__global__ void lowbit_fit(const uint8_t *w, const uint8_t *scales, float global,
                           uint8_t *records, int rows, int k) {
  constexpr int half = 1 << (Bits - 1);
  const int groups = k / 64;
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x, item = i / (8 * groups);
  int quad = i % 8, group = i / 8 % groups;
  if (item * 16 >= size_t(rows))
    return;
  uint8_t *record = records + (item * groups + group) * lowbit_record<Bits>;
  uint32_t low[4][2] = {}, high[4][2] = {}, fitted = 0;
  for (int h = 0; h < 2; h++) {
    size_t row = item * 16 + quad + h * 8;
    float x[64], top = 0, energy = 0;
    for (int n = 0; n < 64; n++) {
      size_t at = row * k + group * 64 + n;
      x[n] = scales ? fp4(w[at / 2] >> (n % 2 * 4) & 15) * fp8(scales[at / 16]) * global
                    : float(((const bf16 *)w)[at]);
      top = fmaxf(top, fabsf(x[n]));
      energy += x[n] * x[n];
    }
    // A row without weights keeps scale 0, whatever its codes.
    if (top == 0)
      continue;
    auto code = [&](float value, float step) {
      return fminf(fmaxf(rintf(value / step), float(-half)), float(half - 1));
    };
    float best = INFINITY, step = 0;
    for (int f = 0; f < 34; f++) {
      float candidate = (f % 2 ? -1.f : 1.f) * (.3f + .05f * (f / 2)) * top / half;
      float error = 0;
      for (int n = 0; n < 64; n++) {
        float d = code(x[n], candidate) * candidate - x[n];
        error += d * d;
      }
      if (error < best)
        best = error, step = candidate;
    }
    float squares = 0;
    for (int n = 0; n < 64; n++) {
      float c = code(x[n], step);
      squares += c * c;
      uint32_t bits = int(c) + half;
      int in = n % 32, mma = n / 32, j = h + in / 16 * 2, byte = 8 * (in % 4);
      uint32_t *lows = low[in % 16 / 4], *highs = high[in % 16 / 4];
      lows[mma] |= (bits & 3) << (byte + 2 * j);
      if (Bits == 3)
        highs[0] |= (bits >> 2) << (byte + 4 * mma + j);
      else
        highs[mma] |= (bits >> 2) << (byte + 2 * j);
    }
    bf16 stretched = bf16(copysignf(sqrtf(energy / squares), step));
    fitted |= uint32_t(*reinterpret_cast<const uint16_t *>(&stretched)) << (16 * h);
  }
  for (int t = 0; t < 4; t++) {
    int lane = quad * 4 + t;
    *(uint2 *)(record + lane * 8) = make_uint2(low[t][0], low[t][1]);
    for (int j = 0; j < Bits - 2; j++)
      ((uint32_t *)(record + 256))[lane * (Bits - 2) + j] = high[t][j];
  }
  *(uint32_t *)(record + 128 * Bits + quad * 4) = fitted;
}

// BF16 columns as the B operands of a copy's MMAs, INT8 by one scale a column.
// Group g takes 1,024 bytes: lane l's operands for columns 0-7 at byte 32l and
// for columns 8-15 after them, the first MMA's two registers before the
// second's. The columns' scales follow the groups.
__global__ void lowbit_encode(const bf16 *x, int8_t *operands, int columns, int k) {
  __shared__ float tops[32];
  int column = blockIdx.x, lane = threadIdx.x % 32;
  const bf16 *source = x + size_t(column) * k;
  float top = 0;
  if (column < columns)
    for (int i = threadIdx.x; i < k; i += blockDim.x)
      top = fmaxf(top, fabsf(float(source[i])));
  for (int delta = 16; delta; delta /= 2)
    top = fmaxf(top, __shfl_xor_sync(0xffffffff, top, delta));
  if (lane == 0)
    tops[threadIdx.x / 32] = top;
  __syncthreads();
  top = lane < blockDim.x / 32 ? tops[lane] : 0.f;
  for (int delta = 16; delta; delta /= 2)
    top = fmaxf(top, __shfl_xor_sync(0xffffffff, top, delta));
  float scale = top > 0 ? 127 / top : 0.f;
  for (int i = threadIdx.x; i < k; i += blockDim.x) {
    int in = i % 64, to = column % 8 * 4 + in % 16 / 4;
    operands[i / 64 * 1024 + to * 32 + column / 8 * 16 + in / 16 * 4 + in % 4] =
        column < columns ? int8_t(__float2int_rn(float(source[i]) * scale)) : 0;
  }
  if (threadIdx.x == 0)
    ((float *)(operands + k / 64 * 1024))[column] = top / 127;
}

template <int Bits> struct LowbitWords {
  uint2 low;
  uint32_t high[Bits > 2 ? Bits - 2 : 1], scales;
  __device__ __forceinline__ void load(const uint8_t *record, int lane) {
    low = __ldcs((const uint2 *)(record + lane * 8));
    if constexpr (Bits == 3) {
      high[0] = __ldcs((const uint32_t *)(record + 256) + lane);
    } else if constexpr (Bits == 4) {
      uint2 pair = __ldcs((const uint2 *)(record + 256) + lane);
      high[0] = pair.x, high[1] = pair.y;
    }
    scales = __ldg((const uint32_t *)(record + 128 * Bits) + lane / 4);
  }
  __device__ __forceinline__ uint32_t operand(int mma, int j) const {
    uint32_t bits = (mma ? low.y : low.x) >> (2 * j) & 0x03030303u;
    if constexpr (Bits == 3)
      bits |= (high[0] >> (4 * mma + j) & 0x01010101u) << 2;
    else if constexpr (Bits == 4)
      bits |= (high[mma] >> (2 * j) & 0x03030303u) << 2;
    constexpr uint32_t offset = 0x80 - (1 << (Bits - 1));
    return (bits + offset * 0x01010101u) ^ 0x80808080u;
  }
};

// out[column][row] of up to three matrices of the same width. A block takes
// `Runs` runs of 16 rows and its warps split K. A warp loads each run's records
// two steps ahead.
template <int Bits, int Runs, int PerSm, typename Out>
__global__ void __launch_bounds__(LB_WARPS * 32, PerSm)
    lowbit_rows(const __grid_constant__ LowbitTerms list,
                const uint4 *__restrict__ columns, int k, int count) {
  constexpr int record = lowbit_record<Bits>;
  const int groups = k / 64, block = blockIdx.x;
  const int term = (block >= list.first[1]) + (block >= list.first[2]);
  const LowbitTerm &m = list.terms[term];
  const int run0 = (block - list.first[term]) * Runs, runs = m.rows / 16;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, quad = lane / 4;
  const uint8_t *records[Runs];
#pragma unroll
  for (int r = 0; r < Runs; r++)
    records[r] = m.records +
                 (size_t(run0 + r < runs ? run0 + r : run0) * groups + warp) * record;
  using Words = LowbitWords<Bits>;
  const auto load = [&](Words(&to)[Runs]) {
#pragma unroll
    for (int r = 0; r < Runs; r++) {
      to[r].load(records[r], lane);
      records[r] += LB_WARPS * record;
    }
  };
  Words now[Runs], next[2][Runs];
  load(next[0]);
  load(next[1]);
  float acc[Runs][2][4]{};
  const uint4 *operands = columns + warp * 64 + lane * 2;
  for (int g = warp; g < groups; g += LB_WARPS) {
#pragma unroll
    for (int r = 0; r < Runs; r++) {
      now[r] = next[0][r];
      next[0][r] = next[1][r];
    }
    if (g + 2 * LB_WARPS < groups)
      load(next[1]);
    const uint4 b[2] = {__ldg(operands), __ldg(operands + 1)};
    operands += LB_WARPS * 64;
#pragma unroll
    for (int r = 0; r < Runs; r++) {
      int c[2][4]{};
#pragma unroll
      for (int mma = 0; mma < 2; mma++) {
        uint32_t a[4];
#pragma unroll
        for (int j = 0; j < 4; j++)
          a[j] = now[r].operand(mma, j);
#pragma unroll
        for (int tile = 0; tile < 2; tile++)
          ca_mma_s8(c[tile], a, mma ? b[tile].z : b[tile].x,
                    mma ? b[tile].w : b[tile].y);
      }
      const float scale[2] = {__uint_as_float(now[r].scales << 16),
                              __uint_as_float(now[r].scales & 0xffff0000u)};
#pragma unroll
      for (int tile = 0; tile < 2; tile++)
#pragma unroll
        for (int i = 0; i < 4; i++)
          acc[r][tile][i] += float(c[tile][i]) * scale[i / 2];
    }
  }

  __shared__ float partial[LB_WARPS][LB_COLUMNS][16];
  const float *scales = (const float *)(columns + groups * 64);
  const int column = threadIdx.x / 16, row = threadIdx.x % 16;
#pragma unroll
  for (int r = 0; r < Runs; r++) {
    if (r)
      __syncthreads();
#pragma unroll
    for (int tile = 0; tile < 2; tile++)
#pragma unroll
      for (int i = 0; i < 4; i++)
        partial[warp][tile * 8 + lane % 4 * 2 + i % 2][quad + i / 2 * 8] = acc[r][tile][i];
    __syncthreads();
    if (column < count && run0 + r < runs) {
      float sum = 0;
#pragma unroll
      for (int i = 0; i < LB_WARPS; i++)
        sum += partial[i][column][row];
      ((Out *)m.out)[size_t(column) * m.rows + (run0 + r) * 16 + row] =
          Out(sum * scales[column]);
    }
  }
}
template <int Bits, int Runs, int PerSm, typename Out>
static void launch_lowbit_runs(const LowbitTerm *terms, int count,
                               const void *operands, int columns, int k) {
  LowbitTerms list{};
  for (int i = 0; i < LB_TERMS; i++) {
    if (i < count)
      list.terms[i] = terms[i];
    list.first[i + 1] = list.first[i] + (list.terms[i].rows / 16 + Runs - 1) / Runs;
  }
  lowbit_rows<Bits, Runs, PerSm, Out><<<list.first[LB_TERMS], LB_WARPS * 32>>>(
      list, (const uint4 *)operands, k, columns);
}
// Blocks of two runs read the operands half as often, but leave SMs idle when
// there are few rows.
template <int Bits, typename Out>
static void launch_lowbit_rows(const LowbitTerm *terms, int count,
                               const void *operands, int columns, int k) {
  int rows = 0;
  for (int i = 0; i < count; i++)
    rows += terms[i].rows;
  if (rows < 4096)
    launch_lowbit_runs<Bits, 1, 4, Out>(terms, count, operands, columns, k);
  else
    launch_lowbit_runs<Bits, 2, 3, Out>(terms, count, operands, columns, k);
}

static int lowbit_shape(int bits, int rows, int k) {
  if (bits >= 2 && bits <= 4 && rows > 0 && rows % 16 == 0 &&
      k >= 2 * 64 * LB_WARPS && k % (64 * LB_WARPS) == 0)
    return 0;
  snprintf(error_text, sizeof(error_text), "unsupported %d-bit copy of %d x %d",
           bits, rows, k);
  return -1;
}
extern "C" size_t dr_lowbit_bytes(int bits, int rows, int k) {
  return size_t(rows) / 16 * (k / 64) * (128 * bits + 32);
}
extern "C" int dr_lowbit_fit(int bits, const void *w, const void *scales,
                             float global, void *records, int rows, int k) {
  if (lowbit_shape(bits, rows, k))
    return -1;
  size_t threads = size_t(rows) / 16 * (k / 64) * 8;
  auto fit = bits == 2 ? lowbit_fit<2> : bits == 3 ? lowbit_fit<3> : lowbit_fit<4>;
  fit<<<unsigned((threads + 255) / 256), 256>>>(
      (const uint8_t *)w, (const uint8_t *)scales, global, (uint8_t *)records,
      rows, k);
  CU(cudaGetLastError());
  return 0;
}
static size_t lowbit_operand_bytes(int k) {
  return k / 64 * 1024 + LB_COLUMNS * sizeof(float);
}
extern "C" size_t dr_lowbit_operand_bytes(int k) { return lowbit_operand_bytes(k); }
// BF16 products of up to 16 columns, `columns` x `k` at `x`, with up to three
// copies of the same width.
extern "C" int dr_lowbit_multiply(int bits, const LowbitTerm *terms, int count,
                                  const void *x, void *operands, int columns,
                                  int k) {
  if (count < 1 || count > LB_TERMS || columns < 1 || columns > LB_COLUMNS) {
    snprintf(error_text, sizeof(error_text),
             "unsupported low-bit product of %d columns with %d copies", columns,
             count);
    return -1;
  }
  for (int i = 0; i < count; i++)
    if (lowbit_shape(bits, terms[i].rows, k))
      return -1;
  lowbit_encode<<<LB_COLUMNS, 256>>>((const bf16 *)x, (int8_t *)operands, columns, k);
  CU(cudaGetLastError());
  auto launch = bits == 2   ? launch_lowbit_rows<2, bf16>
                : bits == 3 ? launch_lowbit_rows<3, bf16>
                            : launch_lowbit_rows<4, bf16>;
  launch(terms, count, operands, columns, k);
  CU(cudaGetLastError());
  return 0;
}

#pragma once

// Low-bit copies of the drafter's matrices and of the output head. Included
// after draft.cuh, whose helpers it shares.
//
// The target checks every drafted token, so a copy that streams fewer bytes
// costs at most an accepted draft. The format (signed codes with a scale per
// 64 weights) and its fit are adapted from Infernix's screened head
// (Apache-2.0, src/ops/screened_head), after Basalt's; the 1-bit head is
// Loopy's idea.
//
// A record holds 64 weights of 16 rows as the A operands of two m16n8k32 INT8
// MMAs: four registers j a lane and MMA, a code in each byte c. Codes of two
// bits and more are stored plus 2^(Bits - 1), one bit stands for -1 or 1. Bit
// pairs of a code lie at bits 8c + 2j of a word for each MMA, a bit left over
// at bit 8c + 4 * mma + j of one word for both. The lanes' words of the low
// pair come first, then those of the rest, then a word of two BF16 scales for
// each pair of rows q and q + 8.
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

template <int Bits> struct LowbitWords {
  static constexpr int rest_words = Bits == 1 ? 1 : Bits - 2;
  static constexpr int rest_bytes = Bits == 1 ? 0 : 256; // where they start
  uint2 low;
  uint32_t rest[2], scales;
  __device__ __forceinline__ void load(const uint8_t *record, int lane) {
    if constexpr (Bits > 1)
      low = __ldcs((const uint2 *)record + lane);
    if constexpr (rest_words == 1)
      rest[0] = __ldcs((const uint32_t *)(record + rest_bytes) + lane);
    if constexpr (rest_words == 2) {
      uint2 pair = __ldcs((const uint2 *)(record + rest_bytes) + lane);
      rest[0] = pair.x, rest[1] = pair.y;
    }
    scales = __ldg((const uint32_t *)(record + 128 * Bits) + lane / 4);
  }
  __device__ __forceinline__ uint32_t operand(int mma, int j) const {
    uint32_t bits = 0;
    if constexpr (rest_words == 1)
      bits = rest[0] >> (4 * mma + j) & 0x01010101u;
    if constexpr (rest_words == 2)
      bits = rest[mma] >> (2 * j) & 0x03030303u;
    if constexpr (Bits == 1)
      return (bits * 2 + 0x7f7f7f7fu) ^ 0x80808080u;
    bits = bits << 2 | ((mma ? low.y : low.x) >> (2 * j) & 0x03030303u);
    constexpr uint32_t offset = 0x80 - (1 << (Bits - 1));
    return (bits + offset * 0x01010101u) ^ 0x80808080u;
  }
};

// One thread fits the 64 weights of rows q and q + 8 of a record: codes times
// the scale of least squared error among fractions of the largest weight in
// either sign, then stretched to the weights' norm. `scales` is null for BF16
// weights.
template <int Bits>
__global__ void lowbit_fit(const uint8_t *w, const uint8_t *scales,
                           float global, uint8_t *records, int rows, int k) {
  using Words = LowbitWords<Bits>;
  constexpr int half = 1 << (Bits - 1);
  const int groups = k / 64;
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x,
         item = i / (8 * groups);
  int quad = int(i % 8), group = int(i / 8 % groups);
  if (item * 16 >= size_t(rows))
    return;
  uint8_t *record = records + (item * groups + group) * lowbit_record<Bits>;
  uint32_t low[4][2] = {}, rest[4][2] = {}, fitted = 0;
  for (int h = 0; h < 2; h++) {
    size_t row = item * 16 + quad + h * 8;
    float x[64], top = 0, energy = 0;
    for (int n = 0; n < 64; n++) {
      size_t at = row * k + group * 64 + n;
      x[n] = scales ? fp4(w[at / 2] >> (n % 2 * 4) & 15) *
                          fp8(scales[at / 16]) * global
                    : float(((const bf16 *)w)[at]);
      top = fmaxf(top, fabsf(x[n]));
      energy += x[n] * x[n];
    }
    // A row without weights keeps scale 0, whatever its codes.
    if (top == 0)
      continue;
    auto code = [&](float value, float step) {
      if (Bits == 1)
        return copysignf(1.f, value);
      return fminf(fmaxf(rintf(value / step), float(-half)), float(half - 1));
    };
    float best = INFINITY, step = 0;
    for (int f = 0; f < (Bits == 1 ? 1 : 34); f++) {
      float candidate =
          (f % 2 ? -1.f : 1.f) * (.3f + .05f * (f / 2)) * top / half;
      float error = 0;
      for (float &n : x) {
        float d = code(n, candidate) * candidate - n;
        error += d * d;
      }
      if (error < best)
        best = error, step = candidate;
    }
    float squares = 0;
    for (int n = 0; n < 64; n++) {
      float c = code(x[n], step);
      squares += c * c;
      uint32_t bits = Bits == 1 ? c > 0 : int(c) + half;
      int in = n % 32, mma = n / 32, j = h + in / 16 * 2, byte = 8 * (in % 4);
      if (Bits > 1) {
        low[in % 16 / 4][mma] |= (bits & 3) << (byte + 2 * j);
        bits >>= 2;
      }
      if (Bits % 2)
        rest[in % 16 / 4][0] |= bits << (byte + 4 * mma + j);
      else
        rest[in % 16 / 4][mma] |= bits << (byte + 2 * j);
    }
    bf16 stretched = bf16(copysignf(sqrtf(energy / squares), step));
    fitted |= uint32_t(*reinterpret_cast<const uint16_t *>(&stretched))
              << (16 * h);
  }
  for (int t = 0; t < 4; t++) {
    int lane = quad * 4 + t;
    if (Bits > 1)
      *(uint2 *)(record + lane * 8) = make_uint2(low[t][0], low[t][1]);
    for (int i = 0; i < Words::rest_words; i++)
      ((uint32_t *)(record + Words::rest_bytes))[lane * Words::rest_words + i] =
          rest[t][i];
  }
  *(uint32_t *)(record + 128 * Bits + quad * 4) = fitted;
}

// Vectors that the operands of LB_COLUMNS columns take.
__host__ __device__ constexpr size_t lowbit_set(int k) {
  return k + k / 64 * LB_COLUMNS / 4;
}

// BF16 columns as the B operands of a copy's MMAs, INT8 by a scale for each 64
// values of a column. A group takes 1,024 bytes: lane l's operands for columns
// 0-7 at byte 32l and for columns 8-15 after them, the first MMA's two
// registers before the second's. The groups' 16 scales each follow the last
// group. A thread writes the 16 bytes of one lane and column. Every LB_COLUMNS
// columns have operands of their own.
__global__ void lowbit_encode(const bf16 *x, uint4 *operands, int columns,
                              int k) {
  x += size_t(blockIdx.y) * LB_COLUMNS * k;
  operands += blockIdx.y * lowbit_set(k);
  columns -= blockIdx.y * LB_COLUMNS;
  const int i = blockIdx.x * blockDim.x + threadIdx.x, group = i / 64;
  const int column = i % 64 / 4, part = i % 4;
  if (group >= k / 64)
    return;
  float value[4][4]{}, top = 0;
  if (column < columns) {
    const bf16 *source = x + size_t(column) * k + group * 64 + part * 4;
#pragma unroll
    for (int r = 0; r < 4; r++) {
      uint2 four = __ldg((const uint2 *)(source + r * 16));
      value[r][0] = __uint_as_float(four.x << 16);
      value[r][1] = __uint_as_float(four.x & 0xffff0000u);
      value[r][2] = __uint_as_float(four.y << 16);
      value[r][3] = __uint_as_float(four.y & 0xffff0000u);
#pragma unroll
      for (int c = 0; c < 4; c++)
        top = fmaxf(top, fabsf(value[r][c]));
    }
  }
  top = fmaxf(top, __shfl_xor_sync(0xffffffff, top, 1));
  top = fmaxf(top, __shfl_xor_sync(0xffffffff, top, 2));
  const float scale = top > 0 ? 127 / top : 0.f;
  uint32_t words[4]{};
#pragma unroll
  for (int r = 0; r < 4; r++)
#pragma unroll
    for (int c = 0; c < 4; c++)
      words[r] |= uint32_t(__float2int_rn(value[r][c] * scale) & 255)
                  << (8 * c);
  operands[group * 64 + (column % 8 * 4 + part) * 2 + column / 8] =
      make_uint4(words[0], words[1], words[2], words[3]);
  if (part == 0)
    ((float *)(operands + k))[group * LB_COLUMNS + column] = top / 127;
}

// out[column][row] of up to three matrices of the same width. A block takes
// `Runs` runs of 16 rows and its warps split K. A warp loads each run's records
// two steps ahead. `Sets` is how many times LB_COLUMNS columns it takes.
template <int Bits, int Sets, int Runs, int PerSm, typename Out, class = void>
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
    records[r] =
        m.records +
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
  constexpr int tiles = 2 * Sets;
  float acc[Runs][tiles][4]{};
  const uint4 *operands = columns + warp * 64 + lane * 2;
  const float2 *scales = (const float2 *)(columns + k) + warp * 8 + lane % 4;
  for (int g = warp; g < groups; g += LB_WARPS) {
#pragma unroll
    for (int r = 0; r < Runs; r++) {
      now[r] = next[0][r];
      next[0][r] = next[1][r];
    }
    if (g + 2 * LB_WARPS < groups)
      load(next[1]);
    uint4 b[tiles];
    float2 column[tiles];
#pragma unroll
    for (int tile = 0; tile < tiles; tile++) {
      const size_t set = tile / 2 * lowbit_set(k);
      b[tile] = __ldg(operands + set + tile % 2);
      column[tile] =
          __ldg((const float2 *)((const uint4 *)scales + set) + tile % 2 * 4);
    }
    operands += LB_WARPS * 64;
    scales += LB_WARPS * 8;
#pragma unroll
    for (int r = 0; r < Runs; r++) {
      int c[tiles][4]{};
#pragma unroll
      for (int mma = 0; mma < 2; mma++) {
        uint32_t a[4];
#pragma unroll
        for (int j = 0; j < 4; j++)
          a[j] = now[r].operand(mma, j);
#pragma unroll
        for (int tile = 0; tile < tiles; tile++)
          ca_mma_s8(c[tile], a, mma ? b[tile].z : b[tile].x,
                    mma ? b[tile].w : b[tile].y);
      }
      const float row[2] = {__uint_as_float(now[r].scales << 16),
                            __uint_as_float(now[r].scales & 0xffff0000u)};
#pragma unroll
      for (int tile = 0; tile < tiles; tile++)
#pragma unroll
        for (int i = 0; i < 4; i++)
          acc[r][tile][i] +=
              float(c[tile][i]) *
              (row[i / 2] * (i % 2 ? column[tile].y : column[tile].x));
    }
  }

  __shared__ float partial[LB_WARPS][Sets * LB_COLUMNS][16];
#pragma unroll
  for (int r = 0; r < Runs; r++) {
    if (r)
      __syncthreads();
#pragma unroll
    for (int tile = 0; tile < tiles; tile++)
#pragma unroll
      for (int i = 0; i < 4; i++)
        partial[warp][tile * 8 + lane % 4 * 2 + i % 2][quad + i / 2 * 8] =
            acc[r][tile][i];
    __syncthreads();
#pragma unroll
    for (int set = 0; set < Sets; set++) {
      const int column = set * LB_COLUMNS + threadIdx.x / 16,
                row = threadIdx.x % 16;
      if (column >= count || run0 + r >= runs)
        continue;
      float sum = 0;
#pragma unroll
      for (auto &part : partial)
        sum += part[column][row];
      ((Out *)m.out)[size_t(column) * m.rows + (run0 + r) * 16 + row] =
          Out(sum);
    }
  }
}
template <int Bits, int Sets, int Runs, int PerSm, typename Out>
static void launch_lowbit_runs(const LowbitTerm *terms, int count,
                               const void *operands, int columns, int k) {
  LowbitTerms list{};
  for (int i = 0; i < LB_TERMS; i++) {
    if (i < count)
      list.terms[i] = terms[i];
    list.first[i + 1] =
        list.first[i] + (list.terms[i].rows / 16 + Runs - 1) / Runs;
  }
  // 4.6% faster for the head's 1-bit copy with 17 to 32 columns, 3.3% for its
  // 3-bit one with up to 16, and up to 11% slower for others.
  constexpr bool faster = std::is_same_v<Out, float> && Runs == 2 &&
                          (Sets == 2 ? Bits == 1 : Bits == 3);
  constexpr auto kernel =
      lowbit_rows<Bits, Sets, Runs, PerSm, Out,
                  std::conditional_t<faster, cutlass, void>>;
  kernel<<<list.first[LB_TERMS], LB_WARPS * 32>>>(list, (const uint4 *)operands,
                                                  k, columns);
}
// Blocks of more runs read the operands less often, but leave SMs idle when
// there are few rows. Up to LB_MOST columns share one reading of the records.
constexpr int LB_MOST = 4 * LB_COLUMNS;
template <int Bits, int Sets, typename Out>
static void launch_lowbit_sets(const LowbitTerm *terms, int count, int rows,
                               const void *operands, int columns, int k) {
  constexpr int most = std::is_same_v<Out, float> ? 4 : 3; // a head has more
  if (rows < 4096)
    launch_lowbit_runs<Bits, Sets, 2, 1, Out>(terms, count, operands, columns,
                                              k);
  else
    launch_lowbit_runs<Bits, Sets, most, 1, Out>(terms, count, operands,
                                                 columns, k);
}
template <int Bits, typename Out>
static void launch_lowbit_rows(const LowbitTerm *terms, int count,
                               const void *operands, int columns, int k) {
  int rows = 0;
  for (int i = 0; i < count; i++)
    rows += terms[i].rows;
  if (columns > 3 * LB_COLUMNS)
    launch_lowbit_sets<Bits, 4, Out>(terms, count, rows, operands, columns, k);
  else if (columns > 2 * LB_COLUMNS)
    launch_lowbit_sets<Bits, 3, Out>(terms, count, rows, operands, columns, k);
  else if (columns > LB_COLUMNS)
    launch_lowbit_runs<Bits, 2, 2, 2, Out>(terms, count, operands, columns, k);
  else if (rows < 4096)
    launch_lowbit_runs<Bits, 1, 1, 4, Out>(terms, count, operands, columns, k);
  else
    launch_lowbit_runs<Bits, 1, 2, 3, Out>(terms, count, operands, columns, k);
}

static int lowbit_shape(int bits, int rows, int k) {
  if (bits >= 1 && bits <= 4 && rows > 0 && rows % 16 == 0 &&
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
  auto fit = bits == 1   ? lowbit_fit<1>
             : bits == 2 ? lowbit_fit<2>
             : bits == 3 ? lowbit_fit<3>
                         : lowbit_fit<4>;
  fit<<<unsigned((threads + 255) / 256), 256>>>((const uint8_t *)w,
                                                (const uint8_t *)scales, global,
                                                (uint8_t *)records, rows, k);
  CU(cudaGetLastError());
  return 0;
}
static size_t lowbit_operand_bytes(int columns, int k) {
  return (columns + LB_COLUMNS - 1) / LB_COLUMNS * lowbit_set(k) *
         sizeof(uint4);
}
static void launch_lowbit_encode(const void *x, void *operands, int columns,
                                 int k) {
  lowbit_encode<<<
      dim3((k + 255) / 256, (columns + LB_COLUMNS - 1) / LB_COLUMNS), 256>>>(
      (const bf16 *)x, (uint4 *)operands, columns, k);
}
extern "C" size_t dr_lowbit_operand_bytes(int columns, int k) {
  return lowbit_operand_bytes(columns, k);
}
// BF16 products of up to LB_MOST columns, `columns` x `k` at `x`, with up to
// three copies of the same width.
extern "C" int dr_lowbit_multiply(int bits, const LowbitTerm *terms, int count,
                                  const void *x, void *operands, int columns,
                                  int k) {
  if (count < 1 || count > LB_TERMS || columns < 1 || columns > LB_MOST) {
    snprintf(error_text, sizeof(error_text),
             "unsupported low-bit product of %d columns with %d copies",
             columns, count);
    return -1;
  }
  for (int i = 0; i < count; i++)
    if (lowbit_shape(bits, terms[i].rows, k))
      return -1;
  launch_lowbit_encode(x, operands, columns, k);
  CU(cudaGetLastError());
  auto launch = bits == 1   ? launch_lowbit_rows<1, bf16>
                : bits == 2 ? launch_lowbit_rows<2, bf16>
                : bits == 3 ? launch_lowbit_rows<3, bf16>
                            : launch_lowbit_rows<4, bf16>;
  launch(terms, count, operands, columns, k);
  CU(cudaGetLastError());
  return 0;
}

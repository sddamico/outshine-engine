#pragma once

// The drafter's screened head. Included after draft.cuh, whose Tensor Core
// helpers it shares.
//
// The drafter needs the best few rows of the output head for each drafted
// position, not every logit. A 2-bit copy of the head scores every row, and
// only the rows that score best there get exact logits: the copy streams half
// the head's bytes. The copy's format (codes -2..1 with a scale per 64
// weights) and its fit follow Infernix's screened head (Apache-2.0,
// src/ops/screened_head).
//
// A record of the copy holds 64 weights of 16 head rows as the A operands of
// two m16n8k32 INT8 MMAs: lane l's two words at byte 8l, one per MMA, then a
// word of two BF16 scales for each pair of rows q and q + 8. Bits 8c + 2j of a
// word are byte c of the lane's operand register j: a code plus 2.
constexpr int SC_K = 6656, SC_GROUPS = SC_K / 64, SC_RECORD = 256 + 32,
              SC_RUN = 64, SC_LISTS = 64, SC_DEPTH = 16, SC_LISTED = 256,
              SC_RANKED = 128;

// One thread fits the 64 weights of rows q and q + 8 of a record: codes times
// the scale of least squared error among fractions of the largest weight in
// either sign, then stretched to the weights' norm.
__global__ void screen_fit(const uint8_t *w, const uint8_t *scales, float global,
                           uint8_t *screen, int rows) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x, item = i / (8 * SC_GROUPS);
  int quad = i % 8, group = i / 8 % SC_GROUPS;
  if (item * 16 >= size_t(rows))
    return;
  uint8_t *record = screen + (item * SC_GROUPS + group) * SC_RECORD;
  uint32_t words[4][2] = {}, fitted = 0;
  for (int h = 0; h < 2; h++) {
    size_t row = item * 16 + quad + h * 8;
    const uint8_t *packed = w + row * (SC_K / 2) + group * 32;
    const uint8_t *scale = scales + row * (SC_K / 16) + group * 4;
    float x[64], top = 0, energy = 0;
    for (int k = 0; k < 64; k++) {
      x[k] = fp4(packed[k / 2] >> (k % 2 * 4) & 15) * fp8(scale[k / 16]) * global;
      top = fmaxf(top, fabsf(x[k]));
      energy += x[k] * x[k];
    }
    // A row without weights keeps scale 0, whatever its codes.
    if (top == 0)
      continue;
    const float fractions[] = {.3f, .4f, .5f, .6f, .7f, .85f, 1.f};
    float best = INFINITY, step = 0;
    for (int f = 0; f < 14; f++) {
      float candidate = (f % 2 ? -.5f : .5f) * fractions[f / 2] * top, error = 0;
      for (int k = 0; k < 64; k++) {
        float d = fminf(fmaxf(rintf(x[k] / candidate), -2.f), 1.f) * candidate - x[k];
        error += d * d;
      }
      if (error < best)
        best = error, step = candidate;
    }
    float squares = 0;
    for (int k = 0; k < 64; k++) {
      int code = int(fminf(fmaxf(rintf(x[k] / step), -2.f), 1.f)), in = k % 32;
      squares += code * code;
      words[in % 16 / 4][k / 32] |= uint32_t(code + 2) << (8 * (in % 4) + 2 * (h + in / 16 * 2));
    }
    bf16 stretched = bf16(copysignf(sqrtf(energy / squares), step));
    fitted |= uint32_t(*reinterpret_cast<const uint16_t *>(&stretched)) << (16 * h);
  }
  for (int t = 0; t < 4; t++)
    *(uint2 *)(record + (quad * 4 + t) * 8) = make_uint2(words[t][0], words[t][1]);
  *(uint32_t *)(record + 256 + quad * 4) = fitted;
}

// The drafted columns as the B operands of the copy's MMAs: int8 by one scale
// a column, which the order of a column's scores does not depend on. Group g
// takes 1,024 bytes: lane l's operands for columns 0-7 at byte 32l and for
// columns 8-15 after them, the first MMA's two registers before the second's.
__global__ void screen_columns(const bf16 *x, int8_t *operands, int columns) {
  __shared__ float tops[32];
  int column = blockIdx.x, lane = threadIdx.x % 32;
  const bf16 *source = x + size_t(column) * SC_K;
  float top = 0;
  if (column < columns)
    for (int k = threadIdx.x; k < SC_K; k += blockDim.x)
      top = fmaxf(top, fabsf(float(source[k])));
  for (int delta = 16; delta; delta /= 2)
    top = fmaxf(top, __shfl_xor_sync(0xffffffff, top, delta));
  if (lane == 0)
    tops[threadIdx.x / 32] = top;
  __syncthreads();
  top = lane < blockDim.x / 32 ? tops[lane] : 0.f;
  for (int delta = 16; delta; delta /= 2)
    top = fmaxf(top, __shfl_xor_sync(0xffffffff, top, delta));
  float scale = top > 0 ? 127 / top : 0.f;
  for (int k = threadIdx.x; k < SC_K; k += blockDim.x) {
    int in = k % 64, to = column % 8 * 4 + in % 16 / 4;
    operands[k / 64 * 1024 + to * 32 + column / 8 * 16 + in / 16 * 4 + in % 4] =
        column < columns ? int8_t(__float2int_rn(float(source[k]) * scale)) : 0;
  }
}

// Scores of every head row from the copy: out[column][row]. A block takes WM
// runs of 16 rows. Its warps split the groups four ways, as
// draft_gemm4_tile's split K, and the WM warps of a split share the column
// operands of G groups at a time through shared memory. A warp keeps AHEAD
// records in flight.
template <int WM, int AHEAD, int G>
__global__ void __launch_bounds__(WM * 128)
    screen_scores(const uint8_t *__restrict__ screen,
                  const uint4 *__restrict__ columns, float *__restrict__ out,
                  int rows, int count) {
  constexpr int RECORDS = SC_GROUPS / DG_WARPS, STEPS = RECORDS / G, PITCH = 20;
  static_assert(RECORDS % G == 0);
  union Shared {
    uint4 columns[2][DG_WARPS][G * 64];
    float sum[WM][DG_WARPS][16][PITCH];
  };
  __shared__ __align__(16) Shared shared;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, quad = lane >> 2;
  const int split = warp & 3, run = warp >> 2, local = run << 5 | lane;
  const size_t item = size_t(blockIdx.x) * WM + run;
  const bool valid = item * 16 < size_t(rows);
  const uint8_t *records =
      screen + ((valid ? item : 0) * SC_GROUPS + split) * SC_RECORD;

  auto sync_split = [&]() {
    if constexpr (WM == 1) {
      __syncwarp();
    } else {
      int barrier = split + 1;
      asm volatile("bar.sync %0, %1;\n" : : "r"(barrier), "n"(WM * 32) : "memory");
    }
  };
  auto stage_columns = [&](int stage, int step) {
#pragma unroll
    for (int i = local; i < G * 64; i += WM * 32)
      dg_cp_async_ca_16(
          &shared.columns[stage][split][i],
          columns + ((step * G + i / 64) * DG_WARPS + split) * 64 + i % 64);
    cp_async_commit();
  };
  // Codes leave the caches first; the scales' 32 bytes serve the whole warp.
  auto load = [&](int r, unsigned long long &codes, uint32_t &scales) {
    const uint8_t *record = records + size_t(r) * DG_WARPS * SC_RECORD;
    codes = __ldcs((const unsigned long long *)(record + lane * 8));
    scales = __ldg((const uint32_t *)(record + 256 + quad * 4));
  };

  float acc[2][4] = {};
  unsigned long long codes[AHEAD];
  uint32_t scales[AHEAD];
  stage_columns(0, 0);
#pragma unroll
  for (int a = 0; a < AHEAD; a++)
    load(a, codes[a], scales[a]);
  cp_async_wait<0>();
  sync_split();
#pragma unroll 2
  for (int step = 0; step < STEPS; step++) {
    if (step + 1 < STEPS)
      stage_columns(~step & 1, step + 1);
#pragma unroll
    for (int g = 0; g < G; g++) {
      unsigned long long now = codes[0];
      uint32_t scale = scales[0];
#pragma unroll
      for (int a = 0; a + 1 < AHEAD; a++) {
        codes[a] = codes[a + 1];
        scales[a] = scales[a + 1];
      }
      if (step * G + g + AHEAD < RECORDS)
        load(step * G + g + AHEAD, codes[AHEAD - 1], scales[AHEAD - 1]);

      const uint4 *operands = &shared.columns[step & 1][split][g * 64 + lane * 2];
      uint4 b[2] = {operands[0], operands[1]};
      int c[2][4] = {};
#pragma unroll
      for (int half = 0; half < 2; half++) {
        uint32_t word = uint32_t(now >> (32 * half)), a[4];
#pragma unroll
        for (int j = 0; j < 4; j++)
          a[j] = ((word >> (2 * j) & 0x03030303u) + 0x7e7e7e7eu) ^ 0x80808080u;
        ca_mma_s8(c[0], a, half ? b[0].z : b[0].x, half ? b[0].w : b[0].y);
        ca_mma_s8(c[1], a, half ? b[1].z : b[1].x, half ? b[1].w : b[1].y);
      }
      float low = __uint_as_float(scale << 16);
      float high = __uint_as_float(scale & 0xffff0000u);
#pragma unroll
      for (int tile = 0; tile < 2; tile++) {
        acc[tile][0] += float(c[tile][0]) * low;
        acc[tile][1] += float(c[tile][1]) * low;
        acc[tile][2] += float(c[tile][2]) * high;
        acc[tile][3] += float(c[tile][3]) * high;
      }
    }
    if (step + 1 < STEPS) {
      cp_async_wait<0>();
      sync_split();
    }
  }

  __syncthreads();
#pragma unroll
  for (int tile = 0; tile < 2; tile++) {
    int column = tile * 8 + (lane & 3) * 2;
    shared.sum[run][split][column][quad] = acc[tile][0];
    shared.sum[run][split][column + 1][quad] = acc[tile][1];
    shared.sum[run][split][column][quad + 8] = acc[tile][2];
    shared.sum[run][split][column + 1][quad + 8] = acc[tile][3];
  }
  __syncthreads();
  if (valid)
#pragma unroll
    for (int e = split << 5 | lane; e < 256; e += 128) {
      int column = e >> 4, row = e & 15;
      if (column >= count)
        continue;
      float value = 0;
#pragma unroll
      for (int i = 0; i < DG_WARPS; i++)
        value += shared.sum[run][i][column][row];
      out[size_t(column) * rows + item * 16 + row] = value;
    }
}

struct Pick {
  float value;
  int index;
};
__device__ bool pick_before(Pick a, Pick b) {
  return a.value > b.value || (a.value == b.value && a.index < b.index);
}
__device__ __forceinline__ Pick warp_winner(Pick p) {
  // Ordered integer keys let REDUX find the largest score, then the
  // earliest index with that score. Preserve the winning zero's sign.
  int bits = __float_as_int(p.value);
  int key = p.value == 0.f ? 0 : bits ^ ((bits >> 31) & INT_MAX);
  int best = __reduce_max_sync(0xffffffff, key);
  int index = __reduce_min_sync(0xffffffff, key == best ? p.index : INT_MAX);
  unsigned owners = __ballot_sync(0xffffffff, p.index == index);
  return {__shfl_sync(0xffffffff, p.value, __ffs(owners) - 1), index};
}
__device__ __forceinline__ Pick block_winner(Pick p) {
  __shared__ Pick winners[32];
  int lane = threadIdx.x % 32;
  p = warp_winner(p);
  __syncthreads();
  if (lane == 0)
    winners[threadIdx.x / 32] = p;
  __syncthreads();
  return warp_winner(lane < blockDim.x / 32 ? winners[lane]
                                            : Pick{-INFINITY, INT_MAX});
}

// The best SC_DEPTH rows of each of SC_LISTS lists of a column's scores, best
// first. Runs of SC_RUN rows go to the lists in turn: neighbouring tokens score
// alike, and a list of one stretch of the vocabulary would not hold its best.
// Each thread keeps its own best in order; every round the block takes the
// best list head and its thread pops it.
__global__ void screen_lists(const float *scores, int rows, int vocab,
                             float *values, int *indices) {
  int column = blockIdx.x, list = blockIdx.y;
  const float *x = scores + size_t(column) * rows;
  Pick best[SC_DEPTH];
#pragma unroll
  for (int j = 0; j < SC_DEPTH; j++)
    best[j] = {-INFINITY, INT_MAX};
  for (int i = (list + threadIdx.x / SC_RUN * SC_LISTS) * SC_RUN + threadIdx.x % SC_RUN;
       i < vocab; i += blockDim.x * SC_LISTS) {
    Pick carry = {x[i], i};
    if (!pick_before(carry, best[SC_DEPTH - 1]))
      continue;
#pragma unroll
    for (int j = 0; j < SC_DEPTH; j++)
      if (pick_before(carry, best[j])) {
        Pick t = best[j];
        best[j] = carry;
        carry = t;
      }
  }
  for (int round = 0; round < SC_DEPTH; round++) {
    Pick winner = block_winner(best[0]);
    if (threadIdx.x == 0) {
      size_t out = (size_t(column) * SC_LISTS + list) * SC_DEPTH + round;
      values[out] = winner.value;
      indices[out] = winner.index;
    }
    if (best[0].index == winner.index && winner.index != INT_MAX) {
#pragma unroll
      for (int j = 0; j + 1 < SC_DEPTH; j++)
        best[j] = best[j + 1];
      best[SC_DEPTH - 1] = {-INFINITY, INT_MAX};
    }
  }
}

// The best `keep` of a column's `count` picks, best first, ties to the lower
// index. A block ranks SC_RANKED of them against all. `out_values` may be null.
__global__ void screen_rank(const float *values, const int *indices, int count,
                            int keep, float *out_values, int *out_indices) {
  __shared__ Pick picks[SC_LISTS * SC_DEPTH];
  size_t first = size_t(blockIdx.x) * count;
  for (int i = threadIdx.x; i < count; i += blockDim.x)
    picks[i] = {values[first + i], indices[first + i]};
  __syncthreads();
  Pick mine = picks[blockIdx.y * blockDim.x + threadIdx.x];
  int rank = 0;
  for (int j = 0; j < count; j++)
    rank += pick_before(picks[j], mine);
  if (rank >= keep)
    return;
  out_indices[blockIdx.x * keep + rank] = mine.index;
  if (out_values)
    out_values[blockIdx.x * keep + rank] = mine.value;
}

// Exact logits of each column's listed rows, a warp a row: BF16 weights and
// FP32 sums, as dr_gemm4 multiplies.
__global__ void screen_exact(const uint8_t *w, const uint8_t *scales, float global,
                             const bf16 *x, const int *listed, float *exact) {
  int column = blockIdx.y, lane = threadIdx.x % 32;
  int slot = column * SC_LISTED + blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  size_t row = listed[slot];
  auto packed = (const uint4 *)(w + row * (SC_K / 2));
  auto scale = (const uint16_t *)(scales + row * (SC_K / 16));
  auto input = (const uint4 *)(x + size_t(column) * SC_K);
  float sum = 0;
  for (int i = lane; i < SC_K / 32; i += 32) {
    uint4 nibbles = packed[i];
    float2 pair = dg_fp8x2_to_float2(scale[i]);
    const uint32_t words[4] = {nibbles.x, nibbles.y, nibbles.z, nibbles.w};
#pragma unroll
    for (int word = 0; word < 4; word++) {
      float s = (word < 2 ? pair.x : pair.y) * global;
      uint4 values = input[i * 4 + word];
      const uint32_t in[4] = {values.x, values.y, values.z, values.w};
      const uint32_t weights[4] = {dg_dequant_byte_e2m1x2<0>(words[word], s),
                                   dg_dequant_byte_e2m1x2<1>(words[word], s),
                                   dg_dequant_byte_e2m1x2<2>(words[word], s),
                                   dg_dequant_byte_e2m1x2<3>(words[word], s)};
#pragma unroll
      for (int j = 0; j < 4; j++)
        sum += __uint_as_float(weights[j] << 16) * __uint_as_float(in[j] << 16) +
               __uint_as_float(weights[j] & 0xffff0000u) *
                   __uint_as_float(in[j] & 0xffff0000u);
    }
  }
  for (int delta = 16; delta; delta /= 2)
    sum += __shfl_xor_sync(0xffffffff, sum, delta);
  if (lane == 0)
    exact[slot] = sum;
}

extern "C" size_t dr_screen_bytes(int rows) {
  return size_t(rows) / 16 * SC_GROUPS * SC_RECORD;
}
extern "C" int dr_screen_fit(const void *w, const void *scales, float global,
                             void *screen, int rows, int k) {
  if (rows % 16 || k != SC_K) {
    snprintf(error_text, sizeof(error_text),
             "screened head requires rows %% 16 and width %d, got %dx%d", SC_K,
             rows, k);
    return -1;
  }
  size_t threads = size_t(rows) / 16 * SC_GROUPS * 8;
  screen_fit<<<unsigned((threads + 255) / 256), 256>>>(
      (const uint8_t *)w, (const uint8_t *)scales, global, (uint8_t *)screen,
      rows);
  CU(cudaGetLastError());
  return 0;
}
// Column operands, the lists' picks, the listed rows and their exact logits.
extern "C" size_t dr_screen_workspace(int columns) {
  return SC_GROUPS * 1024 + size_t(columns) * (SC_LISTS * SC_DEPTH + SC_LISTED) * 8;
}
// The `top_k` best rows below `vocab` for each of `columns` rows of `x`, best
// first with their exact logits, among the SC_LISTED rows the copy scores
// best. Without a copy the head itself scores the rows. `scores` holds
// `columns` x `rows` floats.
extern "C" int dr_screen_topk(const void *screen, const void *w,
                              const void *scales, float global, const void *x,
                              int columns, int rows, int vocab, int top_k,
                              void *scores, void *workspace, void *out_values,
                              void *out_indices) {
  if (columns < 1 || columns > 16 || rows % 16 || vocab > rows ||
      vocab < SC_LISTS * SC_RUN || top_k < 1 || top_k > SC_LISTED) {
    snprintf(error_text, sizeof(error_text),
             "unsupported screened head: %d columns, %d of %d rows, top %d",
             columns, vocab, rows, top_k);
    return -1;
  }
  auto operands = (int8_t *)workspace;
  auto values = (float *)(operands + SC_GROUPS * 1024);
  auto indices = (int *)(values + size_t(columns) * SC_LISTS * SC_DEPTH);
  auto listed = indices + size_t(columns) * SC_LISTS * SC_DEPTH;
  auto exact = (float *)(listed + size_t(columns) * SC_LISTED);
  auto input = (const bf16 *)x;
  if (screen) {
    screen_columns<<<16, 256>>>(input, operands, columns);
    CU(cudaGetLastError());
    screen_scores<4, 2, 1><<<(rows / 16 + 3) / 4, 512>>>(
        (const uint8_t *)screen, (const uint4 *)operands, (float *)scores, rows,
        columns);
    CU(cudaGetLastError());
  } else if (dr_gemm4(w, scales, global, x, scores, rows, columns, SC_K, 1)) {
    return -1;
  }
  screen_lists<<<dim3(columns, SC_LISTS), 256>>>((const float *)scores, rows,
                                                 vocab, values, indices);
  CU(cudaGetLastError());
  screen_rank<<<dim3(columns, SC_LISTS * SC_DEPTH / SC_RANKED), SC_RANKED>>>(
      values, indices, SC_LISTS * SC_DEPTH, SC_LISTED, nullptr, listed);
  CU(cudaGetLastError());
  screen_exact<<<dim3(SC_LISTED / 8, columns), 256>>>(
      (const uint8_t *)w, (const uint8_t *)scales, global, input, listed, exact);
  CU(cudaGetLastError());
  screen_rank<<<dim3(columns, SC_LISTED / SC_RANKED), SC_RANKED>>>(
      exact, listed, SC_LISTED, top_k, (float *)out_values, (int *)out_indices);
  CU(cudaGetLastError());
  return 0;
}

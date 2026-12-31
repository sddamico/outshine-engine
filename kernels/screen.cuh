#pragma once

// The screened head. Included after lowbit.cuh, whose copies it scores.
//
// Drafting and sampling need the best few rows of the output head for each
// position, not every logit. A low-bit copy of the head scores every row, and
// only the rows that score best there get exact logits: a 1-bit copy streams a
// quarter of the head's bytes, a 3-bit one three quarters.
constexpr int SC_K = 6656, SC_RUN = 64, SC_LISTS = 64, SC_DEPTH = 16,
              SC_PICKS = SC_LISTS * SC_DEPTH, SC_RANKED = 128,
              SC_COLUMNS = LB_MOST; // of one product

struct ScreenedHead {
  const uint8_t *copy; // null to list by the head itself
  int bits;
  const uint8_t *w, *scales;
  float global;
  int rows, vocab;
};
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
  for (auto &pick : best)
    pick = {-INFINITY, INT_MAX};
  for (int i = (list + threadIdx.x / SC_RUN * SC_LISTS) * SC_RUN +
               threadIdx.x % SC_RUN;
       i < vocab; i += blockDim.x * SC_LISTS) {
    Pick carry = {x[i], i};
    if (!pick_before(carry, best[SC_DEPTH - 1]))
      continue;
#pragma unroll
    for (auto &pick : best)
      if (pick_before(carry, pick)) {
        Pick t = pick;
        pick = carry;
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
// index, and the value of the one after them. A block ranks SC_RANKED of them
// against all. `out_values` and `next` may be null.
__global__ void screen_rank(const float *values, const int *indices, int count,
                            int keep, float *out_values, int *out_indices,
                            float *next) {
  __shared__ Pick picks[SC_PICKS];
  size_t first = size_t(blockIdx.x) * count;
  for (int i = threadIdx.x; i < count; i += blockDim.x)
    picks[i] = {values[first + i], indices[first + i]};
  __syncthreads();
  Pick mine = picks[blockIdx.y * blockDim.x + threadIdx.x];
  int rank = 0;
  for (int j = 0; j < count; j++)
    rank += pick_before(picks[j], mine);
  if (rank == keep && next)
    next[blockIdx.x] = mine.value;
  if (rank >= keep)
    return;
  out_indices[blockIdx.x * keep + rank] = mine.index;
  if (out_values)
    out_values[blockIdx.x * keep + rank] = mine.value;
}

// What the logit of a row that was not listed can be at most: the best score
// among those, plus the copy's largest error, `error` times the length of the
// column, plus what rounding to BF16 adds. `limits` holds the scores that
// screen_rank found after the listed ones; a row that is in no list scores at
// most as the last pick of its list.
__global__ void screen_limits(const float *values, const bf16 *x, float error,
                              float *limits) {
  __shared__ float parts[SC_LISTS][2];
  const int column = blockIdx.x;
  const float last =
      values[(size_t(column) * SC_LISTS + threadIdx.x) * SC_DEPTH + SC_DEPTH -
             1];
  float squares = 0;
  for (int i = threadIdx.x; i < SC_K; i += SC_LISTS) {
    const auto value = float(x[size_t(column) * SC_K + i]);
    squares += value * value;
  }
  parts[threadIdx.x][0] = last, parts[threadIdx.x][1] = squares;
  __syncthreads();
  if (threadIdx.x)
    return;
  float score = limits[column], sum = 0;
  for (auto &part : parts)
    score = fmaxf(score, part[0]), sum += part[1];
  const float limit = score + error * sqrtf(sum);
  limits[column] = limit + fabsf(limit) / 256;
}

// Exact logits of each column's `listed` rows, a warp a row: BF16 weights and
// FP32 sums, as dr_gemm4 multiplies.
__global__ void screen_exact(const __grid_constant__ ScreenedHead h,
                             const bf16 *x, const int *rows, int listed,
                             float *exact, bool rounded) {
  int column = blockIdx.y, lane = threadIdx.x % 32;
  int slot =
      column * listed + blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  size_t row = rows[slot];
  // Scores that are not numbers leave the lists empty.
  if (row >= size_t(h.vocab)) {
    if (lane == 0)
      exact[slot] = INFINITY;
    return;
  }
  const auto *w = h.w, *scales = h.scales;
  const auto *packed = (const uint4 *)(w + row * (SC_K / 2));
  const auto *scale = (const uint16_t *)(scales + row * (SC_K / 16));
  const auto *input = (const uint4 *)(x + size_t(column) * SC_K);
  float sum = 0;
  for (int i = lane; i < SC_K / 32; i += 32) {
    uint4 nibbles = packed[i];
    float2 pair = dg_fp8x2_to_float2(scale[i]);
    const uint32_t words[4] = {nibbles.x, nibbles.y, nibbles.z, nibbles.w};
#pragma unroll
    for (int word = 0; word < 4; word++) {
      float s = (word < 2 ? pair.x : pair.y) * h.global;
      uint4 values = input[i * 4 + word];
      const uint32_t in[4] = {values.x, values.y, values.z, values.w};
      const uint32_t weights[4] = {dg_dequant_byte_e2m1x2<0>(words[word], s),
                                   dg_dequant_byte_e2m1x2<1>(words[word], s),
                                   dg_dequant_byte_e2m1x2<2>(words[word], s),
                                   dg_dequant_byte_e2m1x2<3>(words[word], s)};
#pragma unroll
      for (int j = 0; j < 4; j++)
        sum +=
            __uint_as_float(weights[j] << 16) * __uint_as_float(in[j] << 16) +
            __uint_as_float(weights[j] & 0xffff0000u) *
                __uint_as_float(in[j] & 0xffff0000u);
    }
  }
  for (int delta = 16; delta; delta /= 2)
    sum += __shfl_xor_sync(0xffffffff, sum, delta);
  if (lane == 0)
    exact[slot] = rounded ? float(bf16(sum)) : sum;
}

// Column operands, the lists' picks, the listed rows and their exact logits.
static size_t screen_workspace(int columns, int listed) {
  return lowbit_operand_bytes(columns, SC_K) +
         size_t(columns) * (SC_PICKS + listed) * 8;
}
// The `keep` best rows below `vocab` for each of `columns` rows of `x`, best
// first with their exact logits, among the `listed` rows the copy scores best.
// `scores` holds `columns` x `rows` floats. With `limits`, the logits are
// rounded to BF16 as the head's are, and a column's limit is what no other row
// exceeds while scores are off by at most `error` times the column's length.
static int launch_screen(const ScreenedHead &h, const bf16 *x, int columns,
                         int listed, int keep, float *scores, void *workspace,
                         float *out_values, int *out_indices, float error,
                         float *limits) {
  if (columns < 1 || columns > SC_COLUMNS || h.rows % 16 || h.vocab > h.rows ||
      h.vocab < SC_LISTS * SC_RUN || keep < 1 || keep >= listed ||
      listed >= SC_PICKS || listed % SC_RANKED || h.bits < 1 || h.bits > 3) {
    snprintf(
        error_text, sizeof(error_text),
        "unsupported screened head: %d columns, %d of %d rows, top %d of %d",
        columns, h.vocab, h.rows, keep, listed);
    return -1;
  }
  auto *operands = (int8_t *)workspace;
  auto *values = (float *)(operands + lowbit_operand_bytes(columns, SC_K));
  auto *indices = (int *)(values + size_t(columns) * SC_PICKS);
  auto *rows = indices + size_t(columns) * SC_PICKS;
  auto *exact = (float *)(rows + size_t(columns) * listed);
  if (h.copy) {
    launch_lowbit_encode(x, operands, columns, SC_K);
    CU(cudaGetLastError());
    const LowbitTerm head{h.copy, scores, h.rows};
    (h.bits == 1 ? launch_lowbit_rows<1, float>
     : h.bits == 2
         ? launch_lowbit_rows<2, float>
         : launch_lowbit_rows<3, float>)(&head, 1, operands, columns, SC_K);
    CU(cudaGetLastError());
  } else if (dr_gemm4(h.w, h.scales, h.global, x, scores, h.rows, columns, SC_K,
                      1)) {
    return -1;
  }
  screen_lists<<<dim3(columns, SC_LISTS), 256>>>(scores, h.rows, h.vocab,
                                                 values, indices);
  CU(cudaGetLastError());
  screen_rank<<<dim3(columns, SC_PICKS / SC_RANKED), SC_RANKED>>>(
      values, indices, SC_PICKS, listed, nullptr, rows, limits);
  CU(cudaGetLastError());
  if (limits)
    screen_limits<<<columns, SC_LISTS>>>(values, x, error, limits);
  CU(cudaGetLastError());
  screen_exact<<<dim3(listed / 8, columns), 256>>>(h, x, rows, listed, exact,
                                                   limits != nullptr);
  CU(cudaGetLastError());
  screen_rank<<<dim3(columns, listed / SC_RANKED), SC_RANKED>>>(
      exact, rows, listed, keep, out_values, out_indices, nullptr);
  CU(cudaGetLastError());
  return 0;
}

constexpr int SC_DRAFTED = 256; // rows listed for a drafted token
extern "C" size_t dr_screen_workspace(int columns) {
  return screen_workspace(columns, SC_DRAFTED);
}
extern "C" int dr_screen_topk(const ScreenedHead *head, const void *x,
                              int columns, int top_k, void *scores,
                              void *workspace, void *out_values,
                              void *out_indices) {
  return launch_screen(*head, (const bf16 *)x, columns, SC_DRAFTED, top_k,
                       (float *)scores, workspace, (float *)out_values,
                       (int *)out_indices, 0, nullptr);
}

constexpr int SC_SAMPLED = 512, SC_KEEP = 64; // rows listed and kept for a draw
extern "C" size_t gl_screen_workspace(int columns) {
  return screen_workspace(SC_COLUMNS, SC_SAMPLED) +
         size_t(columns) * (SC_KEEP * 8 + 4);
}
// The 64 best rows of each of `columns` rows of `x` and what no other row's
// logit exceeds, into host memory: `columns` x 64 logits, as many ids, the
// limits. `scores` holds SC_COLUMNS x `rows` floats.
extern "C" int gl_screen_top64(const ScreenedHead *head, const void *x,
                               int columns, float error, void *scores,
                               void *workspace, void *host) {
  auto *logits =
      (float *)((char *)workspace + screen_workspace(SC_COLUMNS, SC_SAMPLED));
  auto *ids = (int *)(logits + size_t(columns) * SC_KEEP);
  auto *limits = (float *)(ids + size_t(columns) * SC_KEEP);
  for (int first = 0; first < columns; first += SC_COLUMNS)
    if (launch_screen(*head, (const bf16 *)x + size_t(first) * SC_K,
                      std::min(SC_COLUMNS, columns - first), SC_SAMPLED,
                      SC_KEEP, (float *)scores, workspace,
                      logits + first * SC_KEEP, ids + first * SC_KEEP, error,
                      limits + first))
      return -1;
  CU(cudaMemcpy(host, logits, size_t(columns) * (SC_KEEP * 8 + 4),
                cudaMemcpyDeviceToHost));
  return 0;
}

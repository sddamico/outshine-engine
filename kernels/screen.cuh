#pragma once

// The drafter's screened head. Included after lowbit.cuh, whose copies it
// scores.
//
// The drafter needs the best few rows of the output head for each drafted
// position, not every logit. A 2-bit copy of the head scores every row, and
// only the rows that score best there get exact logits: the copy streams half
// the head's bytes.
constexpr int SC_K = 6656, SC_BITS = 2, SC_RUN = 64, SC_LISTS = 64, SC_DEPTH = 16,
              SC_LISTED = 256, SC_RANKED = 128;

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

// Column operands, the lists' picks, the listed rows and their exact logits.
extern "C" size_t dr_screen_workspace(int columns) {
  return lowbit_operand_bytes(SC_K) + size_t(columns) * (SC_LISTS * SC_DEPTH + SC_LISTED) * 8;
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
  auto values = (float *)(operands + lowbit_operand_bytes(SC_K));
  auto indices = (int *)(values + size_t(columns) * SC_LISTS * SC_DEPTH);
  auto listed = indices + size_t(columns) * SC_LISTS * SC_DEPTH;
  auto exact = (float *)(listed + size_t(columns) * SC_LISTED);
  auto input = (const bf16 *)x;
  if (screen) {
    lowbit_encode<<<LB_COLUMNS, 256>>>(input, operands, columns, SC_K);
    CU(cudaGetLastError());
    const LowbitTerm head{(const uint8_t *)screen, scores, rows};
    launch_lowbit_rows<SC_BITS, float>(&head, 1, operands, columns, SC_K);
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

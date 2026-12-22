// Keep the 64 highest raw BF16 logits per verification row. Softcapping
// is monotone. The host applies it to just the winners before sampling.
#include <cub/block/block_radix_sort.cuh>

namespace sampling {
constexpr int keep = 64, threads = 256, items = 8;
struct Candidate {
  float logit;
  unsigned id;
};

// Blocked input and stable radix passes break ties by ascending token ID.
// Each pass can discard all but its local top 64 without losing a winner.
template <int Items, bool First>
__global__ void select(const bf16 *logits, int vocab, const unsigned *in,
                       int count, unsigned *out, Candidate *result = nullptr) {
  using Sort = cub::BlockRadixSort<uint16_t, threads, Items, unsigned>;
  __shared__ typename Sort::TempStorage scratch;
  const int row = blockIdx.y;
  logits += row * vocab;
  unsigned ids[Items];
  uint16_t keys[Items];
#pragma unroll
  for (int j = 0; j < Items; j++) {
    int i = (blockIdx.x * threads + threadIdx.x) * Items + j;
    unsigned id = i >= count ? unsigned(vocab)
                  : First    ? i
                             : in[row * count + i];
    ids[j] = id;
    keys[j] = 0;
    if (id < vocab) {
      uint16_t bits = __bfloat16_as_ushort(logits[id]);
      // Surface non-finite values for validation on the host.
      keys[j] = (bits & 0x7f80) == 0x7f80 ? 0xffff
                : bits & 0x8000           ? uint16_t(~bits)
                                          : bits ^ 0x8000;
    }
  }
  Sort(scratch).SortDescendingBlockedToStriped(keys, ids);
  if (threadIdx.x < keep) {
    int slot = (row * gridDim.x + blockIdx.x) * keep + threadIdx.x;
    if (result)
      result[slot] = {__bfloat162float(logits[ids[0]]), ids[0]};
    else
      out[slot] = ids[0];
  }
}

extern "C" int gl_top64(Context *ctx, const bf16 *logits, int vocab, int rows,
                        Candidate *host) {
  constexpr int tile = threads * items;
  int first = (vocab + tile - 1) / tile;
  int second = (first * keep + tile - 1) / tile;
  size_t entries = size_t(rows) * keep;
  size_t bytes = entries * sizeof(Candidate);
  if (rows < 1 || rows > verify_rows || vocab < keep ||
      second * keep > threads ||
      entries * (first + second) * sizeof(unsigned) + bytes >
          ctx->workspace_bytes) {
    snprintf(error_text, sizeof(error_text), "unsupported top-64 shape %d x %d",
             rows, vocab);
    return -1;
  }
  auto *a = static_cast<unsigned *>(ctx->workspace);
  auto *b = a + entries * first;
  auto *winners = reinterpret_cast<Candidate *>(b + entries * second);
  select<items, true>
      <<<dim3(first, rows), threads>>>(logits, vocab, nullptr, vocab, a);
  CU(cudaGetLastError());
  select<items, false>
      <<<dim3(second, rows), threads>>>(logits, vocab, a, first * keep, b);
  CU(cudaGetLastError());
  select<1, false><<<dim3(1, rows), threads>>>(logits, vocab, b, second * keep,
                                               nullptr, winners);
  CU(cudaGetLastError());
  CU(cudaMemcpy(host, winners, bytes, cudaMemcpyDeviceToHost));
  return 0;
}
} // namespace sampling

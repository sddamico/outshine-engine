// DFlash target verification.
constexpr int verify_rows = 16;

// The W4A16 vocabulary head over up to 8 or 16 rows. Its logits are not the bits
// of gemv4, which scores single tokens, but at least as close to the exact ones.
constexpr int HEAD_TILES = 4; // of 16 tokens a block
template <bool N8>
__global__ void __launch_bounds__(HEAD_TILES * 128, 2)
    head_rows(const uint8_t *__restrict__ w, const uint8_t *__restrict__ scales,
              float global, const bf16 *__restrict__ x,
              bf16 *__restrict__ logits, int vocab, int n, int width) {
  draft_gemm4_tile<HEAD_TILES, 1, N8, bf16, true, true>(w, scales, global, x,
                                                        logits, vocab, n, width);
}

extern "C" int gl_greedy_rows(Context *ctx, const uint8_t *w,
                              const uint8_t *scales, float global,
                              const bf16 *x, bf16 *logits, int *ids, int vocab,
                              int width, int n) {
  if (width % 256 || vocab % 16 || n < 1 || n > verify_rows) {
    snprintf(error_text, sizeof(error_text),
             "expected a width divisible by 256, a vocabulary divisible by 16 "
             "and 1..%d tokens, got %d/%d/%d",
             verify_rows, width, vocab, n);
    return -1;
  }
  constexpr int block = HEAD_TILES * 16;
  (n <= 8 ? head_rows<true> : head_rows<false>)
      <<<(vocab + block - 1) / block, HEAD_TILES * 128>>>(
          w, scales, global, x, logits, vocab, n, width);
  CU(cudaGetLastError());
  return select_rows<128>(ctx, logits, ids, vocab, n);
}

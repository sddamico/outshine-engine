// Times the single-pass draft top-k segment kernel against the per-round one
// and checks the segment and merged picks are bit-identical, including ties,
// -inf and NaN logits.
// nvcc -std=c++17 -O3 -gencode arch=compute_120a,code=sm_120a tools/draft_topk_bench.cu -lcublasLt -lcublas \
//   -o draft_topk_bench && ./draft_topk_bench [rows] [vocab]
#include "../kernels/engine.cu"
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CK(x)                                                                  \
  do {                                                                         \
    auto e = (x);                                                              \
    if (e != cudaSuccess) {                                                    \
      printf("%s: %s\n", #x, cudaGetErrorString(e));                           \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

int main(int argc, char **argv) {
  int rows = argc > 1 ? atoi(argv[1]) : 15;
  int vocab = argc > 2 ? atoi(argv[2]) : 202048;
  constexpr int K = DT_MAX_K;
  size_t stride = vocab + 64, n = size_t(rows) * stride;
  std::vector<float> host(n);
  std::mt19937 rng(7);
  std::normal_distribution<float> normal(0, 4);
  for (size_t i = 0; i < n; i++) {
    float v = normal(rng);
    switch (rng() % 64) {
    case 0: v = std::round(v); break; // ties
    case 1: v = -INFINITY; break;
    case 2: v = NAN; break;
    case 3: v = -0.0f; break;
    }
    host[i] = v;
  }
  // One row with fewer finite entries than K per segment.
  for (int i = 0; i < vocab; i++)
    host[i] = i % 500 ? NAN : float(i % 3);

  float *logits, *values[2], *out_values[2];
  int *indices[2], *out_indices[2];
  size_t seg = size_t(rows) * DT_SEGMENTS * K;
  CK(cudaMalloc(&logits, n * 4));
  CK(cudaMemcpy(logits, host.data(), n * 4, cudaMemcpyHostToDevice));
  for (int v = 0; v < 2; v++) {
    CK(cudaMalloc(&values[v], seg * 4));
    CK(cudaMalloc(&indices[v], seg * 4));
    CK(cudaMalloc(&out_values[v], rows * K * 4));
    CK(cudaMalloc(&out_indices[v], rows * K * 4));
  }
  auto run = [&](int v) {
    if (v)
      draft_topk_segments_listed<K><<<dim3(rows, DT_SEGMENTS), 256>>>(
          logits, stride, vocab, values[v], indices[v]);
    else
      draft_topk_segments<<<dim3(rows, DT_SEGMENTS), 256>>>(
          logits, stride, vocab, K, values[v], indices[v]);
    if (v)
      draft_topk_merge<<<rows, DT_SEGMENTS * DT_MAX_K>>>(
          values[v], indices[v], K, out_values[v], out_indices[v]);
    else
      draft_topk_merge<false><<<rows, DT_SEGMENTS * DT_MAX_K>>>(
          values[v], indices[v], K, out_values[v], out_indices[v]);
  };
  const char *names[2] = {"rounds", "listed"};
  float ms[2];
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  for (int v = 0; v < 2; v++) {
    for (int i = 0; i < 20; i++)
      run(v);
    CK(cudaEventRecord(a));
    for (int i = 0; i < 200; i++)
      run(v);
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    CK(cudaEventElapsedTime(&ms[v], a, b));
    printf("%-7s %8.2f us\n", names[v], ms[v] * 1000 / 200);
  }
  bool same = true;
  auto compare = [&](const void *x, const void *y, size_t bytes, const char *what) {
    std::vector<char> hx(bytes), hy(bytes);
    CK(cudaMemcpy(hx.data(), x, bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hy.data(), y, bytes, cudaMemcpyDeviceToHost));
    if (memcmp(hx.data(), hy.data(), bytes)) {
      printf("MISMATCH %s\n", what);
      same = false;
    }
  };
  compare(values[0], values[1], seg * 4, "segment values");
  compare(indices[0], indices[1], seg * 4, "segment indices");
  compare(out_values[0], out_values[1], rows * K * 4, "values");
  compare(out_indices[0], out_indices[1], rows * K * 4, "indices");
  printf("rows %d vocab %d speedup %.2fx %s\n", rows, vocab, ms[0] / ms[1],
         same ? "bit-identical" : "DIFFERENT");
  return same ? 0 : 1;
}

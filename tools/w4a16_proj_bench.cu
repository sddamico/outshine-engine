// Standalone microbenchmark comparing direct W4A16 Tensor Core projection
// (gl_gemm4_n16) against dequant + cuBLAS (gl_dequant + gl_matmul16) on target
// 16-row attention projections. Requires byte-identical output.
//
// Build and run:
//   nvcc -std=c++17 -O3 -gencode arch=compute_120a,code=sm_120a \
//     tools/w4a16_proj_bench.cu -lcublasLt -lcublas -o w4a16_proj_bench && \
//     ./w4a16_proj_bench
#include "../kernels/engine.cu"
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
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

#define GL(x)                                                                  \
  do {                                                                         \
    if ((x) != 0) {                                                            \
      printf("%s: %s\n", #x, gl_error());                                      \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

struct Shape {
  const char *name;
  int m, k, n, copies;
};

static uint16_t to_bf16(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  return uint16_t((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

static float from_bf16(uint16_t h) {
  uint32_t u = uint32_t(h) << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

static int bf16_ulp_diff(uint16_t a, uint16_t b) {
  auto ord = [](uint16_t h) -> int32_t {
    return (h & 0x8000u) ? -int32_t(h & 0x7fffu) : int32_t(h);
  };
  return std::abs(ord(a) - ord(b));
}

struct Accuracy {
  int exact_matches, total, max_ulp;
  float max_abs, max_rel;
};

static Accuracy compare_bf16(const std::vector<uint16_t> &ref,
                             const std::vector<uint16_t> &got) {
  Accuracy a{0, int(ref.size()), 0, 0.f, 0.f};
  for (size_t i = 0; i < ref.size(); ++i) {
    if (ref[i] == got[i])
      ++a.exact_matches;
    int ulp = bf16_ulp_diff(ref[i], got[i]);
    if (ulp > a.max_ulp)
      a.max_ulp = ulp;
    float rv = from_bf16(ref[i]), gv = from_bf16(got[i]);
    float diff = fabsf(rv - gv);
    if (diff > a.max_abs)
      a.max_abs = diff;
    float rel = diff / fmaxf(fabsf(rv), 1e-3f);
    if (rel > a.max_rel)
      a.max_rel = rel;
  }
  return a;
}

static float time_us(int copies, int iters,
                     const std::function<void(int)> &fn) {
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  for (int i = 0; i < copies; ++i)
    fn(i);
  CK(cudaDeviceSynchronize());
  CK(cudaEventRecord(a));
  for (int i = 0; i < iters; ++i)
    fn(i % copies);
  CK(cudaEventRecord(b));
  CK(cudaEventSynchronize(b));
  float ms = 0.f;
  CK(cudaEventElapsedTime(&ms, a, b));
  cudaEventDestroy(a);
  cudaEventDestroy(b);
  return ms * 1e3f / iters;
}

int main(int argc, char **argv) {
  int reps = argc > 1 ? atoi(argv[1]) : 10;

  Context *ctx = nullptr;
  GL(gl_init(&ctx));

  float global = 3.1f / (448 * 6);

  Shape shapes[] = {
      {"q/gate_proj", 4096, 6656, 16, 52},
      {"k/v_proj", 256, 6656, 16, 120},
      {"o_proj", 6656, 4096, 16, 52},
  };

  std::mt19937 rng(1234);
  std::vector<uint8_t> scale_codes;
  for (int b = 0; b < 256; ++b) {
    int e = (b >> 3) & 15;
    if ((b & 127) != 127 && e >= 4 && e <= 11)
      scale_codes.push_back(uint8_t(b));
  }
  std::normal_distribution<float> nd(0.f, 1.f);

  for (const auto &s : shapes) {
    size_t wbytes = size_t(s.m) * s.k / 2;
    size_t sbytes = size_t(s.m) * s.k / 16;
    size_t xelems = size_t(s.n) * s.k;
    size_t oelems = size_t(s.n) * s.m;
    std::vector<uint8_t> hw(wbytes), hs(sbytes);
    for (auto &b : hw)
      b = uint8_t(rng());
    for (auto &b : hs)
      b = scale_codes[rng() % scale_codes.size()];
    std::vector<uint16_t> hx(xelems);
    for (auto &v : hx)
      v = to_bf16(nd(rng));

    uint8_t *dw, *ds;
    bf16 *dx, *ddense, *dref, *dgot;
    CK(cudaMalloc(&dw, wbytes * s.copies));
    CK(cudaMalloc(&ds, sbytes * s.copies));
    for (int c = 0; c < s.copies; ++c) {
      CK(cudaMemcpy(dw + wbytes * c, hw.data(), wbytes,
                    cudaMemcpyHostToDevice));
      CK(cudaMemcpy(ds + sbytes * c, hs.data(), sbytes,
                    cudaMemcpyHostToDevice));
    }
    CK(cudaMalloc(&dx, xelems * 2));
    CK(cudaMemcpy(dx, hx.data(), xelems * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&ddense, size_t(s.m) * s.k * 2));
    CK(cudaMalloc(&dref, oelems * 2));
    CK(cudaMalloc(&dgot, oelems * 2));

    auto run_dequant = [&](int c) {
      GL(gl_dequant(dw + wbytes * c, ds + sbytes * c, ddense, size_t(s.m) * s.k,
                    s.k, 0, global));
    };
    auto run_cublas = [&](int) {
      GL(gl_matmul16(ctx, ddense, dx, dref, s.m, s.n, s.k));
    };
    auto run_baseline = [&](int c) {
      run_dequant(c);
      run_cublas(c);
    };
    auto run_direct = [&](int c) {
      GL(gl_gemm4_n16(ctx, dw + wbytes * c, ds + sbytes * c, global, dx, dgot,
                      s.m, s.n, s.k));
    };

    run_baseline(0);
    run_direct(0);
    CK(cudaDeviceSynchronize());
    std::vector<uint16_t> href(oelems), hgot(oelems);
    CK(cudaMemcpy(href.data(), dref, oelems * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hgot.data(), dgot, oelems * 2, cudaMemcpyDeviceToHost));
    Accuracy acc = compare_bf16(href, hgot);

    if (acc.exact_matches != acc.total) {
      printf("%d mismatched outputs\n", acc.total - acc.exact_matches);
      return 1;
    }
    // Use the server's cuBLAS build here. PyTorch bundles a different
    // version whose BF16 kernel can choose a different split-K order.
    for (int n = s.m == 256 ? 1 : 9; n < s.n; ++n) {
      GL(gl_matmul16(ctx, ddense, dx, dref, s.m, n, s.k));
      CK(cudaMemcpy(href.data(), dref, n * s.m * sizeof(bf16), cudaMemcpyDeviceToHost));
      if (memcmp(href.data(), hgot.data(), n * s.m * sizeof(bf16))) {
        printf("%s mismatched at %d rows\n", s.name, n);
        return 1;
      }
    }
    int iters = std::max(100, reps * s.copies);
    float us_deq = time_us(s.copies, iters, run_dequant);
    float us_blas = time_us(s.copies, iters, run_cublas);
    float us_base = time_us(s.copies, iters, run_baseline);
    float us_dir = time_us(s.copies, iters, run_direct);
    double mb = (wbytes + sbytes) / 1e6;

    printf("\n%-12s M=%4d K=%4d N=%2d (%.2f MB W+S)\n", s.name, s.m, s.k, s.n,
           mb);
    printf("  dequant+cuBLAS : %7.2f us  (deq %6.2f + cublas %6.2f)\n", us_base,
           us_deq, us_blas);
    printf("  gl_gemm4_n16   : %7.2f us  (%6.1f GB/s)  %.2fx vs deq+cuBLAS  "
           "exact=%d/%d max_ulp=%d max_abs=%.5f\n",
           us_dir, mb / us_dir * 1e3, us_base / us_dir, acc.exact_matches,
           acc.total, acc.max_ulp, acc.max_abs);

    cudaFree(dw);
    cudaFree(ds);
    cudaFree(dx);
    cudaFree(ddense);
    cudaFree(dref);
    cudaFree(dgot);
  }

  gl_destroy(ctx);
  return 0;
}

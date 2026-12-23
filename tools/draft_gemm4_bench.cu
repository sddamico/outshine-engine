// Standalone bitwise verification and performance microbenchmark for
// draft_gemm4 (n=1..16), comparing dr_gemm4 against the baseline WMMA kernel.
// Exits nonzero on any single-bit mismatch.
//
// Build and run:
//   /opt/cuda/bin/nvcc -std=c++17 -O3 -gencode arch=compute_120a,code=sm_120a \
//     tools/draft_gemm4_bench.cu -lcublasLt -lcublas -o
//     artifacts/draft_gemm4_bench
//   ./artifacts/draft_gemm4_bench [reps] [--sweep]
#include "../kernels/engine.cu"
#include <cmath>
#include <cstdint>
#include <cstdio>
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

#define DR(x)                                                                  \
  do {                                                                         \
    if ((x) != 0) {                                                            \
      printf("%s: %s\n", #x, gl_error());                                      \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

static uint16_t to_bf16(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

static void launch_baseline(const uint8_t *w, const uint8_t *scales,
                            float global, const bf16 *x, void *out, int m,
                            int n, int k, bool float_out) {
  dim3 grid(m / 16, 1);
  if (float_out)
    draft_gemm4<1, float>
        <<<grid, DG_WARPS * 32>>>(w, scales, global, x, (float *)out, m, n, k);
  else
    draft_gemm4<1, bf16>
        <<<grid, DG_WARPS * 32>>>(w, scales, global, x, (bf16 *)out, m, n, k);
  CK(cudaGetLastError());
}

template <int WM, int MR, typename Out>
static void launch_shape(const uint8_t *w, const uint8_t *scales, float global,
                         const bf16 *x, Out *out, int m, int n, int k) {
  if (n <= 8)
    launch_draft_gemm4_reg<WM, MR, true, Out>(w, scales, global, x, out, m, n,
                                              k);
  else
    launch_draft_gemm4_reg<WM, MR, false, Out>(w, scales, global, x, out, m, n,
                                               k);
  CK(cudaGetLastError());
}

struct Variant {
  const char *name;
  std::function<void(const uint8_t *, const uint8_t *, float, const bf16 *,
                     void *, int, int, int, bool)>
      fn;
};

static std::vector<Variant> all_variants() {
  auto wrap = [](auto tag_wm, auto tag_mr) {
    constexpr int WM = decltype(tag_wm)::value;
    constexpr int MR = decltype(tag_mr)::value;
    return [](const uint8_t *w, const uint8_t *s, float g, const bf16 *x,
              void *out, int m, int n, int k, bool fo) {
      if (fo)
        launch_shape<WM, MR, float>(w, s, g, x, (float *)out, m, n, k);
      else
        launch_shape<WM, MR, bf16>(w, s, g, x, (bf16 *)out, m, n, k);
    };
  };
  return {
      {"1x1 (BM=16)", wrap(std::integral_constant<int, 1>{},
                           std::integral_constant<int, 1>{})},
      {"2x1 (BM=32)", wrap(std::integral_constant<int, 2>{},
                           std::integral_constant<int, 1>{})},
      {"4x1 (BM=64)", wrap(std::integral_constant<int, 4>{},
                           std::integral_constant<int, 1>{})},
      {"2x2 (BM=64)", wrap(std::integral_constant<int, 2>{},
                           std::integral_constant<int, 2>{})},
      {"4x2 (BM=128)", wrap(std::integral_constant<int, 4>{},
                            std::integral_constant<int, 2>{})},
      {"8x1 (BM=128)", wrap(std::integral_constant<int, 8>{},
                            std::integral_constant<int, 1>{})},
      {"8x2 (BM=256)", wrap(std::integral_constant<int, 8>{},
                            std::integral_constant<int, 2>{})},
  };
}

static bool compare_exact(const char *label, const void *ref_dev,
                          const void *got_dev, size_t elems, bool float_out) {
  size_t elem_bytes = float_out ? 4 : 2;
  size_t bytes = elems * elem_bytes;
  std::vector<uint8_t> href(bytes), hgot(bytes);
  CK(cudaMemcpy(href.data(), ref_dev, bytes, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(hgot.data(), got_dev, bytes, cudaMemcpyDeviceToHost));
  if (memcmp(href.data(), hgot.data(), bytes) == 0)
    return true;
  size_t mismatches = 0;
  size_t first_idx = 0;
  uint32_t first_ref = 0, first_got = 0;
  for (size_t i = 0; i < elems; i++) {
    uint32_t rb = 0, gb = 0;
    memcpy(&rb, href.data() + i * elem_bytes, elem_bytes);
    memcpy(&gb, hgot.data() + i * elem_bytes, elem_bytes);
    if (rb != gb) {
      if (mismatches == 0) {
        first_idx = i;
        first_ref = rb;
        first_got = gb;
      }
      mismatches++;
    }
  }
  printf(
      "MISMATCH %-28s: %zu/%zu elems (first idx=%zu ref=0x%0*x got=0x%0*x)\n",
      label, mismatches, elems, first_idx, float_out ? 8 : 4, first_ref,
      float_out ? 8 : 4, first_got);
  return false;
}

static void check_case(const char *tag, int m, int n, int k, float global,
                       bool float_out, const std::vector<uint8_t> &hw,
                       const std::vector<uint8_t> &hs,
                       const std::vector<uint16_t> &hx, bool check_all_shapes) {
  uint8_t *dw, *ds;
  bf16 *dx;
  void *dref, *dgot;
  size_t oelems = size_t(n) * m;
  size_t obytes = oelems * (float_out ? 4 : 2);
  CK(cudaMalloc(&dw, hw.size()));
  CK(cudaMalloc(&ds, hs.size()));
  CK(cudaMalloc(&dx, hx.size() * 2));
  CK(cudaMalloc(&dref, obytes));
  CK(cudaMalloc(&dgot, obytes));
  CK(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(ds, hs.data(), hs.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));

  CK(cudaMemset(dref, 0x5a, obytes));
  launch_baseline(dw, ds, global, dx, dref, m, n, k, float_out);
  CK(cudaMemset(dgot, 0xa5, obytes));
  DR(dr_gemm4(dw, ds, global, dx, dgot, m, n, k, float_out ? 1 : 0));
  CK(cudaDeviceSynchronize());
  if (!compare_exact(tag, dref, dgot, oelems, float_out))
    exit(1);

  if (check_all_shapes) {
    for (const auto &v : all_variants()) {
      CK(cudaMemset(dgot, 0xa5, obytes));
      v.fn(dw, ds, global, dx, dgot, m, n, k, float_out);
      CK(cudaDeviceSynchronize());
      char label[96];
      snprintf(label, sizeof(label), "%s [%s]", tag, v.name);
      if (!compare_exact(label, dref, dgot, oelems, float_out))
        exit(1);
    }
  }

  (void)cudaFree(dw);
  (void)cudaFree(ds);
  (void)cudaFree(dx);
  (void)cudaFree(dref);
  (void)cudaFree(dgot);
}

static void run_bitwise_suite() {
  printf("Running exact bitwise verification...\n");
  std::mt19937 rng(42);
  std::normal_distribution<float> nd(0.0f, 1.0f);

  // Finite E4M3 codes (both signs, including subnormals and -0.0).
  std::vector<uint8_t> finite_scales;
  for (int b = 0; b < 256; b++)
    if ((b & 127) != 127)
      finite_scales.push_back(uint8_t(b));

  // 1) Exhaustive adversarial bit-pattern tests: all 256 FP4 packed bytes,
  //    all 256 FP8 scale codes (with and without NaNs), subnormal/neg-zero/Inf
  //    BF16 activations, extreme global scales, all block shapes.
  const float globals[] = {
      3.1f / (448.0f * 6.0f), -0.125f, 1.0f, 1e-38f, 1e30f, -0.0f, 0.0f,
  };
  const uint16_t special_bf16[] = {
      0x0000, 0x8000, // +0.0, -0.0
      0x0001, 0x007f, // positive subnormals
      0x8001, 0x807f, // negative subnormals
      0x3f80, 0xbf80, // +1.0, -1.0
      0x3f81, 0x3f7f, // tie neighbors
      0x7f7f, 0xff7f, // max finite
      0x7f80, 0xff80, // +Inf, -Inf
      0x7fc0,         // qNaN
  };

  for (int mode = 0; mode < 3; mode++) {
    int m = 144, n = 15, k = 320;
    std::vector<uint8_t> hw(size_t(m) * k / 2), hs(size_t(m) * k / 16);
    std::vector<uint16_t> hx(size_t(n) * k);
    if (mode == 0) {
      // Every FP4 byte 0..255 and every finite FP8 scale byte 0..255.
      for (size_t i = 0; i < hw.size(); i++)
        hw[i] = uint8_t((i * 131 + 17) & 255);
      for (size_t i = 0; i < hs.size(); i++)
        hs[i] = finite_scales[i % finite_scales.size()];
      for (size_t i = 0; i < hx.size(); i++)
        hx[i] = (i % 19 == 0) ? special_bf16[i % 12] : to_bf16(nd(rng));
    } else if (mode == 1) {
      // Negative-zero cancellation: all -0.0 E2M1 (0x88) and -0.0 BF16
      // (0x8000).
      std::fill(hw.begin(), hw.end(), 0x88);
      std::fill(hs.begin(), hs.end(), 0x80);
      std::fill(hx.begin(), hx.end(), 0x8000);
    } else {
      // Include FP8 NaNs (0x7f, 0xff) and BF16 Inf/NaN.
      for (unsigned char &i : hw)
        i = uint8_t(rng());
      for (size_t i = 0; i < hs.size(); i++)
        hs[i] = uint8_t(i & 255);
      for (size_t i = 0; i < hx.size(); i++)
        hx[i] = (i % 17 == 0) ? special_bf16[i % 15] : to_bf16(nd(rng));
    }
    for (float g : globals) {
      for (bool fo : {true, false}) {
        char tag[64];
        snprintf(tag, sizeof(tag), "adv-m%d-g%.1e-%s", mode, g,
                 fo ? "f32" : "bf16");
        check_case(tag, m, n, k, g, fo, hw, hs, hx, true);
      }
    }
  }

  // 2) Every n in 1..16 across tricky K (including non-multiples of 256)
  //    and tricky M (including non-multiples of 32/64/128), both float & bf16.
  const int ks[] = {64, 128, 192, 256, 320, 384, 448, 512, 768};
  const int ms[] = {16, 48, 80, 144, 256};
  for (int k : ks) {
    int m = ms[(k / 64) % 5];
    for (int n = 1; n <= 16; n++) {
      std::vector<uint8_t> hw(size_t(m) * k / 2), hs(size_t(m) * k / 16);
      std::vector<uint16_t> hx(size_t(n) * k);
      for (auto &b : hw)
        b = uint8_t(rng());
      for (auto &b : hs)
        b = finite_scales[rng() % finite_scales.size()];
      for (auto &v : hx)
        v = to_bf16(nd(rng));
      for (bool fo : {true, false}) {
        char tag[64];
        snprintf(tag, sizeof(tag), "m%d-n%d-k%d-%s", m, n, k,
                 fo ? "f32" : "bf16");
        check_case(
            tag, m, n, k, 3.1f / (448.0f * 6.0f), fo, hw, hs, hx,
            (n == 1 || n == 7 || n == 8 || n == 9 || n == 15 || n == 16));
      }
    }
  }

  printf(
      "All adversarial and edge-case bitwise checks PASSED (bit-identical).\n");
}

static float time_us(int copies, int iters,
                     const std::function<void(int)> &fn) {
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  for (int i = 0; i < std::max(copies, 4); i++)
    fn(i % copies);
  CK(cudaDeviceSynchronize());
  CK(cudaEventRecord(a));
  for (int i = 0; i < iters; i++)
    fn(i % copies);
  CK(cudaEventRecord(b));
  CK(cudaEventSynchronize(b));
  float ms = 0.0f;
  CK(cudaEventElapsedTime(&ms, a, b));
  (void)cudaEventDestroy(a);
  (void)cudaEventDestroy(b);
  return ms * 1e3f / iters;
}

struct BenchShape {
  const char *name;
  int m, k, n;
  bool float_out;
  int copies;
};

int main(int argc, char **argv) {
  int reps = 20;
  bool sweep = false;
  for (int i = 1; i < argc; i++) {
    if (strcmp(argv[i], "--sweep") == 0)
      sweep = true;
    else
      reps = atoi(argv[i]);
  }

  run_bitwise_suite();

  // Rotate copies past the 96 MB L2 cache so DRAM streaming matches runtime.
  BenchShape shapes[] = {
      {"lm_head_n15", 202048, 6656, 15, true, 1},
      {"lm_head_n16", 202048, 6656, 16, true, 1},
      {"lm_head_n8", 202048, 6656, 8, true, 1},
      {"lm_head_n1", 202048, 6656, 1, true, 1},
      {"gate/up_n16", 19968, 6656, 16, false, 4},
      {"down_n16", 6656, 19968, 16, false, 4},
      {"fc_n16", 6656, 33280, 16, false, 2},
      {"o_proj_n16", 6656, 4096, 16, false, 10},
      {"q_proj_n16", 4096, 6656, 16, false, 10},
      {"k/v_n16", 1024, 6656, 16, false, 40},
      {"k/v_n4", 1024, 6656, 4, false, 40},
  };

  std::mt19937 rng(1234);
  std::vector<uint8_t> scale_codes;
  for (int b = 0; b < 256; b++) {
    int e = (b >> 3) & 15;
    if ((b & 127) != 127 && e >= 4 && e <= 11)
      scale_codes.push_back(uint8_t(b));
  }
  std::normal_distribution<float> nd(0.0f, 1.0f);
  float global = 3.1f / (448.0f * 6.0f);

  printf("\n%-13s %6s %5s %2s %-4s  %9s  %9s  %7s  %6s  %s\n", "shape", "M",
         "K", "N", "out", "base us", "new us", "GB/s", "speed", "bitwise");
  printf("---------------------------------------------------------------------"
         "------------------\n");

  auto variants = all_variants();
  for (const auto &s : shapes) {
    size_t wbytes = size_t(s.m) * s.k / 2;
    size_t sbytes = size_t(s.m) * s.k / 16;
    size_t xelems = size_t(s.n) * s.k;
    size_t oelems = size_t(s.n) * s.m;
    size_t obytes = oelems * (s.float_out ? 4 : 2);

    std::vector<uint8_t> hw(wbytes), hs(sbytes);
    for (auto &b : hw)
      b = uint8_t(rng());
    for (auto &b : hs)
      b = scale_codes[rng() % scale_codes.size()];
    std::vector<uint16_t> hx(xelems);
    for (auto &v : hx)
      v = to_bf16(nd(rng));

    uint8_t *dw, *ds;
    bf16 *dx;
    void *dref, *dgot;
    CK(cudaMalloc(&dw, wbytes * s.copies));
    CK(cudaMalloc(&ds, sbytes * s.copies));
    for (int c = 0; c < s.copies; c++) {
      CK(cudaMemcpy(dw + wbytes * c, hw.data(), wbytes,
                    cudaMemcpyHostToDevice));
      CK(cudaMemcpy(ds + sbytes * c, hs.data(), sbytes,
                    cudaMemcpyHostToDevice));
    }
    CK(cudaMalloc(&dx, xelems * 2));
    CK(cudaMemcpy(dx, hx.data(), xelems * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dref, obytes));
    CK(cudaMalloc(&dgot, obytes));

    auto run_base = [&](int c) {
      launch_baseline(dw + wbytes * c, ds + sbytes * c, global, dx, dref, s.m,
                      s.n, s.k, s.float_out);
    };
    auto run_new = [&](int c) {
      DR(dr_gemm4(dw + wbytes * c, ds + sbytes * c, global, dx, dgot, s.m, s.n,
                  s.k, s.float_out ? 1 : 0));
    };

    CK(cudaMemset(dref, 0x5a, obytes));
    CK(cudaMemset(dgot, 0xa5, obytes));
    run_base(0);
    run_new(0);
    CK(cudaDeviceSynchronize());
    if (!compare_exact(s.name, dref, dgot, oelems, s.float_out))
      return 1;

    int iters = std::max(40, reps * s.copies);
    float us_base = time_us(s.copies, iters, run_base);
    float us_new = time_us(s.copies, iters, run_new);
    double mb = (wbytes + sbytes + obytes) / 1e6;

    printf("%-13s %6d %5d %2d %-4s  %9.2f  %9.2f  %7.1f  %5.2fx  exact\n",
           s.name, s.m, s.k, s.n, s.float_out ? "f32" : "bf16", us_base, us_new,
           mb / us_new * 1e3, us_base / us_new);

    if (sweep) {
      for (const auto &v : variants) {
        auto run_v = [&](int c) {
          v.fn(dw + wbytes * c, ds + sbytes * c, global, dx, dgot, s.m, s.n,
               s.k, s.float_out);
        };
        CK(cudaMemset(dgot, 0xa5, obytes));
        run_v(0);
        CK(cudaDeviceSynchronize());
        char label[96];
        snprintf(label, sizeof(label), "%s [%s]", s.name, v.name);
        if (!compare_exact(label, dref, dgot, oelems, s.float_out))
          return 1;
        float us_v = time_us(s.copies, iters, run_v);
        printf("    %-14s                   %9.2f  %7.1f  %5.2fx  exact\n",
               v.name, us_v, mb / us_v * 1e3, us_base / us_v);
      }
    }

    (void)cudaFree(dw);
    (void)cudaFree(ds);
    (void)cudaFree(dx);
    (void)cudaFree(dref);
    (void)cudaFree(dgot);
  }
  return 0;
}

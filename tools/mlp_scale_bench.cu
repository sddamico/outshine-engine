// Streaming microbenchmark and exact bitwise check for n=1 NVFP4 MLP with
// 5-bit per-row packed weight scales (gl_matmul4_packed, gl_mlp_gate_up_packed)
// against baseline swizzled mlp_mma (gl_matmul4).
//
// Build and run:
//   /opt/cuda/bin/nvcc -std=c++17 -O3 -gencode arch=compute_120a,code=sm_120a \
//     tools/mlp_scale_bench.cu -lcublasLt -lcublas -o artifacts/mlp_scale_bench
//   ./artifacts/mlp_scale_bench [reps] [copies]
#include "../kernels/engine.cu"
#include <algorithm>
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

#define GL(x)                                                                  \
  do {                                                                         \
    if ((x) != 0) {                                                            \
      printf("%s: %s\n", #x, gl_error());                                      \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

static uint16_t to_bf16(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  return uint16_t((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

// Synthetic realistic Glimmer-1.5 scale distribution: centered around code 95
// within [62, 126], with per-row mean shift and rare extreme outliers (62, 126)
// plus explicit (base+31)x4 sentinel words.
static void fill_realistic_scales(std::vector<uint8_t> &hs, int rows,
                                  int blocks, std::mt19937 &rng) {
  std::normal_distribution<float> row_shift(93.f, 3.0f);
  std::normal_distribution<float> local_delta(0.f, 4.2f);
  for (int r = 0; r < rows; r++) {
    float mu = std::clamp(row_shift(rng), 78.f, 108.f);
    uint8_t *rp = hs.data() + size_t(r) * blocks;
    for (int c = 0; c < blocks; c++) {
      int v = int(std::lround(mu + local_delta(rng)));
      rp[c] = uint8_t(std::clamp(v, 62, 126));
    }
    // Inject occasional extreme outliers matching measured span=65 layers.
    if (r % 97 == 0 && blocks >= 8) {
      rp[0] = 62;
      rp[blocks - 1] = 126;
    }
    // Inject a row with exact 32-wide span and (min+31)x4 sentinel word.
    if (r == 17 && blocks >= 8) {
      for (int c = 0; c < blocks; c++)
        rp[c] = uint8_t(80 + (c % 31));
      rp[4] = rp[5] = rp[6] = rp[7] = 111;
    }
  }
}

static size_t count_sentinels(const std::vector<unsigned> &packed, int rows,
                              int k) {
  size_t tiles = size_t(rows / 8) * (k / 64);
  size_t hits = 0;
  for (size_t t = 0; t < tiles; t++) {
    const unsigned *u = packed.data() + t * 5;
    for (int r = 0; r < 8; r++) {
      int bit_pos = r * 20;
      int wi = bit_pos >> 5;
      int bo = bit_pos & 31;
      unsigned v20;
      if (bo == 0)
        v20 = u[wi] & 0xFFFFFu;
      else if (bo <= 12)
        v20 = (u[wi] >> bo) & 0xFFFFFu;
      else
        v20 = ((u[wi] >> bo) | (u[wi + 1] << (32 - bo))) & 0xFFFFFu;
      if (v20 == 0xFFFFFu)
        hits++;
    }
  }
  return hits;
}

static float time_us(int warmup, int iters,
                     const std::function<void(int)> &fn) {
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  for (int i = 0; i < warmup; i++)
    fn(i);
  CK(cudaDeviceSynchronize());
  CK(cudaEventRecord(a));
  for (int i = 0; i < iters; i++)
    fn(i);
  CK(cudaEventRecord(b));
  CK(cudaEventSynchronize(b));
  float ms = 0.f;
  CK(cudaEventElapsedTime(&ms, a, b));
  (void)cudaEventDestroy(a);
  (void)cudaEventDestroy(b);
  return ms * 1e3f / iters;
}

static void check_regime(Context *ctx, const char *label, int m, int k,
                         const uint8_t *dw, const uint8_t *hs_host,
                         const uint8_t *dxp, const uint8_t *dxs, float alpha,
                         bool check_fused) {
  size_t sbytes = size_t(m) * (k / 16);
  size_t pbytes = size_t(m / 8) * (k / 64) * 20;
  uint8_t *ds_raw = nullptr, *ds_swiz = nullptr, *ds_bases = nullptr;
  unsigned *ds_pack = nullptr;
  bf16 *dref = nullptr, *dgot = nullptr, *dref2 = nullptr, *dgot2 = nullptr;

  CK(cudaMalloc(&ds_raw, sbytes));
  CK(cudaMalloc(&ds_swiz, sbytes));
  CK(cudaMalloc(&ds_pack, pbytes));
  CK(cudaMalloc(&ds_bases, m));
  CK(cudaMalloc(&dref, size_t(m) * 2));
  CK(cudaMalloc(&dgot, size_t(m) * 2));
  CK(cudaMemcpy(ds_raw, hs_host, sbytes, cudaMemcpyHostToDevice));

  GL(gl_swizzle(ds_raw, ds_swiz, m, k / 16));
  GL(gl_pack_scales5(ds_raw, ds_pack, ds_bases, m, k));

  GL(gl_matmul4(ctx, dw, ds_swiz, dxp, dxs, dref, m, 1, k, alpha));
  PackedMlp pm{(const unsigned *)dw,      ds_pack, ds_bases,
               (const unsigned *)ds_swiz, dgot,    alpha};
  GL(gl_matmul4_packed(&pm, dxp, dxs, m, k));
  CK(cudaDeviceSynchronize());

  std::vector<uint16_t> href(m), hgot(m);
  CK(cudaMemcpy(href.data(), dref, size_t(m) * 2, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(hgot.data(), dgot, size_t(m) * 2, cudaMemcpyDeviceToHost));
  int bad = 0;
  for (int i = 0; i < m; i++)
    bad += href[i] != hgot[i];

  int tiled_bad = 0;
  if (m == down_rows && k == down_width) {
    unsigned *tiled;
    CK(cudaMalloc(&tiled, size_t(m) * k / 2));
    GL(gl_tile_down(pm.w, tiled));
    pm.w = tiled;
    CK(cudaMemset(dgot, 0, size_t(m) * 2));
    GL(gl_tiled_down(&pm, (const unsigned *)dxp, (const unsigned *)dxs));
    CK(cudaMemcpy(hgot.data(), dgot, size_t(m) * 2, cudaMemcpyDeviceToHost));
    for (int i = 0; i < m; i++)
      tiled_bad += href[i] != hgot[i];
    CK(cudaFree(tiled));
  }

  int fused_bad = 0;
  if (check_fused) {
    CK(cudaMalloc(&dref2, size_t(m) * 2));
    CK(cudaMalloc(&dgot2, size_t(m) * 2));
    float alpha2 = alpha * 1.37f;
    GL(gl_matmul4(ctx, dw, ds_swiz, dxp, dxs, dref2, m, 1, k, alpha2));
    PackedMlp pair[2] = {
        {(const unsigned *)dw, ds_pack, ds_bases, (const unsigned *)ds_swiz,
         dgot, alpha},
        {(const unsigned *)dw, ds_pack, ds_bases, (const unsigned *)ds_swiz,
         dgot2, alpha2},
    };
    CK(cudaMemset(dgot, 0, size_t(m) * 2));
    CK(cudaMemset(dgot2, 0, size_t(m) * 2));
    GL(gl_mlp_gate_up_packed(pair, dxp, dxs, m, 1, k));
    CK(cudaDeviceSynchronize());
    std::vector<uint16_t> href2(m), hgot2(m);
    CK(cudaMemcpy(hgot.data(), dgot, size_t(m) * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(href2.data(), dref2, size_t(m) * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hgot2.data(), dgot2, size_t(m) * 2, cudaMemcpyDeviceToHost));
    for (int i = 0; i < m; i++) {
      fused_bad += (href[i] != hgot[i]) + (href2[i] != hgot2[i]);
    }
    (void)cudaFree(dref2);
    (void)cudaFree(dgot2);
  }

  std::vector<unsigned> hpack(pbytes / 4);
  CK(cudaMemcpy(hpack.data(), ds_pack, pbytes, cudaMemcpyDeviceToHost));
  size_t sentinels = count_sentinels(hpack, m, k);
  size_t total_sw = size_t(m) * (k / 64);

  printf(
      "  check %-14s %5dx%-5d  single_bad=%d/%d  fused_bad=%d  tiled_bad=%d  "
      "fallback=%.4f%% (%zu/%zu)\n",
      label, m, k, bad, m, fused_bad, tiled_bad, 100.0 * sentinels / total_sw,
      sentinels, total_sw);
  if (bad != 0 || fused_bad != 0 || tiled_bad != 0) {
    printf("FAIL: bitwise mismatch detected!\n");
    exit(1);
  }

  (void)cudaFree(ds_raw);
  (void)cudaFree(ds_swiz);
  (void)cudaFree(ds_pack);
  (void)cudaFree(ds_bases);
  (void)cudaFree(dref);
  (void)cudaFree(dgot);
}

// Alternate inputs without host synchronization. A consumer reading the
// previous invocation's packed activations can pass a fixed-input test.
static void check_swiglu_down(PackedMlp pm, const bf16 *gate, uint8_t *packed,
                              uint8_t *scales, float input_scale) {
  constexpr int trials = 128;
  unsigned *tiles;
  bf16 *reference, *outputs, *alternate;
  CK(cudaMalloc(&alternate, down_width * sizeof(bf16)));
  CK(cudaMemset(alternate, 0, down_width * sizeof(bf16)));
  CK(cudaMalloc(&tiles, size_t(down_rows) * down_width / 2));
  CK(cudaMalloc(&reference, 2 * down_rows * sizeof(bf16)));
  CK(cudaMalloc(&outputs, trials * down_rows * sizeof(bf16)));
  GL(gl_tile_down(pm.w, tiles));

  auto produce = [&](int i) {
    const bf16 *up = i % 2 ? gate : alternate;
    GL(gl_quant4(gate, packed, scales, 1, down_width, input_scale, up));
  };
  for (int i = 0; i < 2; i++) {
    produce(i);
    CK(cudaDeviceSynchronize());
    pm.out = reference + i * down_rows;
    GL(gl_matmul4_packed(&pm, packed, scales, down_rows, down_width));
  }
  pm.w = tiles;
  for (int i = 0; i < trials; i++) {
    pm.out = outputs + i * down_rows;
    produce(i);
    GL(gl_tiled_down(&pm, (const unsigned *)packed, (const unsigned *)scales));
  }
  std::vector<uint16_t> expected(2 * down_rows), actual(trials * down_rows);
  CK(cudaMemcpy(expected.data(), reference, expected.size() * sizeof(bf16),
                cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(actual.data(), outputs, actual.size() * sizeof(bf16),
                cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < actual.size(); i++) {
    if (actual[i] != expected[i % expected.size()]) {
      fprintf(stderr, "SwiGLU/down mismatch at trial %zu row %zu\n",
              i / down_rows, i % down_rows);
      exit(1);
    }
  }
  CK(cudaFree(alternate));
  CK(cudaFree(outputs));
  CK(cudaFree(reference));
  CK(cudaFree(tiles));
}

int main(int argc, char **argv) {
  int reps = argc > 1 ? atoi(argv[1]) : 8;
  // 16 copies per shape = ~1.28 GB (>13x 96 MB L2) so every launch streams
  // cold from GDDR7 just like rotating through 52 decoder layers.
  int copies = argc > 2 ? atoi(argv[2]) : 16;
  if (copies < 2 || (copies & 1))
    copies += (copies < 2 ? 2 - copies : 1);

  Context *ctx = nullptr;
  GL(gl_init(&ctx));

  std::mt19937 rng(42);
  std::normal_distribution<float> nd(0.f, 1.f);
  float input_scale = 0.125f;
  float alpha = 0.013f;

  struct ShapeResult {
    float base_us;
    float pack_us;
    float fused_us;
  };
  ShapeResult gate_up_res{}, down_res{};

  struct Shape {
    const char *name;
    int m, k;
    bool fused;
  };
  Shape shapes[2] = {
      {"gate/up", 19968, 6656, true},
      {"down", 6656, 19968, false},
  };

  printf("=== Bitwise verification & streaming benchmark (copies=%d, reps=%d) "
         "===\n",
         copies, reps);

  for (const auto &s : shapes) {
    size_t wbytes = size_t(s.m) * s.k / 2;
    size_t sbytes = size_t(s.m) * s.k / 16;
    size_t pbytes = size_t(s.m / 8) * (s.k / 64) * 20;
    auto bbytes = size_t(s.m);

    std::vector<uint8_t> hw(wbytes), hs_real(sbytes), hs_wide(sbytes),
        hs_narrow(sbytes), hs_ext(sbytes);
    for (auto &b : hw)
      b = uint8_t(rng());
    fill_realistic_scales(hs_real, s.m, s.k / 16, rng);
    for (auto &b : hs_wide)
      b = uint8_t(
          rng() &
          0x7Fu); // valid E4M3 codes 0..127 (0x7f included for raw byte test)
    for (unsigned char &i : hs_wide)
      if (i == 127)
        i = 126;
    for (auto &b : hs_narrow)
      b = uint8_t(88 + (rng() % 16));
    for (size_t i = 0; i < hs_ext.size(); i++)
      hs_ext[i] = (i % 7 == 0) ? 0 : ((i % 7 == 1) ? 126 : 96);

    std::vector<uint16_t> hx(s.k);
    for (auto &v : hx)
      v = to_bf16(nd(rng));

    bf16 *dx = nullptr, *dout0 = nullptr, *dout1 = nullptr;
    uint8_t *dxp = nullptr, *dxs = nullptr;
    CK(cudaMalloc(&dx, size_t(s.k) * 2));
    CK(cudaMemcpy(dx, hx.data(), size_t(s.k) * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dxp, size_t(s.k) / 2));
    CK(cudaMalloc(&dxs, 128 * size_t(s.k / 16)));
    GL(gl_quant4(dx, dxp, dxs, 1, s.k, input_scale));
    CK(cudaMalloc(&dout0, size_t(s.m) * 2));
    CK(cudaMalloc(&dout1, size_t(s.m) * 2));

    uint8_t *dw = nullptr, *ds_raw = nullptr, *ds_swiz = nullptr,
            *ds_bases = nullptr;
    unsigned *ds_pack = nullptr;
    CK(cudaMalloc(&dw, wbytes * copies));
    CK(cudaMalloc(&ds_raw, sbytes));
    CK(cudaMalloc(&ds_swiz, sbytes * copies));
    CK(cudaMalloc(&ds_pack, pbytes * copies));
    CK(cudaMalloc(&ds_bases, bbytes * copies));

    for (int c = 0; c < copies; c++) {
      CK(cudaMemcpy(dw + wbytes * c, hw.data(), wbytes,
                    cudaMemcpyHostToDevice));
    }

    // 1. Exact bitwise verification across all scale regimes before timing.
    check_regime(ctx, "realistic", s.m, s.k, dw, hs_real.data(), dxp, dxs,
                 alpha, s.fused);
    check_regime(ctx, "narrow_16", s.m, s.k, dw, hs_narrow.data(), dxp, dxs,
                 alpha, s.fused);
    check_regime(ctx, "wide_0_126", s.m, s.k, dw, hs_wide.data(), dxp, dxs,
                 alpha, s.fused);
    check_regime(ctx, "extremes", s.m, s.k, dw, hs_ext.data(), dxp, dxs, alpha,
                 s.fused);

    // 2. Populate all streaming copies with realistic Glimmer-like scales.
    CK(cudaMemcpy(ds_raw, hs_real.data(), sbytes, cudaMemcpyHostToDevice));
    GL(gl_swizzle(ds_raw, ds_swiz, s.m, s.k / 16));
    GL(gl_pack_scales5(ds_raw, ds_pack, ds_bases, s.m, s.k));
    for (int c = 1; c < copies; c++) {
      CK(cudaMemcpy(ds_swiz + sbytes * c, ds_swiz, sbytes,
                    cudaMemcpyDeviceToDevice));
      CK(cudaMemcpy(ds_pack + (pbytes / 4) * c, ds_pack, pbytes,
                    cudaMemcpyDeviceToDevice));
      CK(cudaMemcpy(ds_bases + bbytes * c, ds_bases, bbytes,
                    cudaMemcpyDeviceToDevice));
    }
    CK(cudaDeviceSynchronize());

    int iters = std::max(64, reps * copies);
    float us_base = time_us(copies, iters, [&](int step) {
      int c = step % copies;
      GL(gl_matmul4(ctx, dw + wbytes * c, ds_swiz + sbytes * c, dxp, dxs, dout0,
                    s.m, 1, s.k, alpha));
    });
    float us_pack = time_us(copies, iters, [&](int step) {
      int c = step % copies;
      PackedMlp pm{(const unsigned *)(dw + wbytes * c),
                   ds_pack + (pbytes / 4) * c,
                   ds_bases + bbytes * c,
                   (const unsigned *)(ds_swiz + sbytes * c),
                   dout0,
                   alpha};
      GL(gl_matmul4_packed(&pm, dxp, dxs, s.m, s.k));
    });

    if (s.m == down_rows && s.k == down_width) {
      PackedMlp pm{(const unsigned *)dw,      ds_pack, ds_bases,
                   (const unsigned *)ds_swiz, dout0,   alpha};
      check_swiglu_down(pm, dx, dxp, dxs, input_scale);
    }

    double mb_base = (wbytes + sbytes) / 1e6;
    double mb_pack = (wbytes + pbytes + bbytes) / 1e6;
    printf("%-8s %5dx%-5d  baseline %6.2f us (%6.1f GB/s)  packed5 %6.2f us "
           "(%6.1f GB/s)  %.3fx\n",
           s.name, s.m, s.k, us_base, mb_base / us_base * 1e3, us_pack,
           mb_pack / us_pack * 1e3, us_base / us_pack);

    float us_fused = 0.f;
    if (s.fused) {
      int pairs = copies / 2;
      int pair_iters = std::max(32, reps * pairs);
      float us_base2 = time_us(pairs, pair_iters, [&](int step) {
        int c0 = (step % pairs) * 2;
        int c1 = c0 + 1;
        GL(gl_matmul4(ctx, dw + wbytes * c0, ds_swiz + sbytes * c0, dxp, dxs,
                      dout0, s.m, 1, s.k, alpha));
        GL(gl_matmul4(ctx, dw + wbytes * c1, ds_swiz + sbytes * c1, dxp, dxs,
                      dout1, s.m, 1, s.k, alpha));
      });
      us_fused = time_us(pairs, pair_iters, [&](int step) {
        int c0 = (step % pairs) * 2;
        int c1 = c0 + 1;
        PackedMlp pair[2] = {
            {(const unsigned *)(dw + wbytes * c0), ds_pack + (pbytes / 4) * c0,
             ds_bases + bbytes * c0, (const unsigned *)(ds_swiz + sbytes * c0),
             dout0, alpha},
            {(const unsigned *)(dw + wbytes * c1), ds_pack + (pbytes / 4) * c1,
             ds_bases + bbytes * c1, (const unsigned *)(ds_swiz + sbytes * c1),
             dout1, alpha},
        };
        GL(gl_mlp_gate_up_packed(pair, dxp, dxs, s.m, 1, s.k));
      });
      printf("%-8s 2x%-10s  2xbase   %6.2f us (%6.1f GB/s)  fused5  %6.2f us "
             "(%6.1f GB/s)  %.3fx\n",
             "gate+up", "19968x6656", us_base2, 2.0 * mb_base / us_base2 * 1e3,
             us_fused, 2.0 * mb_pack / us_fused * 1e3, us_base2 / us_fused);
      gate_up_res = {us_base, us_pack, us_fused};
    } else {
      unsigned *tile;
      CK(cudaMalloc(&tile, wbytes));
      GL(gl_tile_down((const unsigned *)dw, tile));
      for (int c = 0; c < copies; ++c)
        CK(cudaMemcpy(dw + wbytes * c, tile, wbytes, cudaMemcpyDeviceToDevice));
      CK(cudaFree(tile));
      float us_tiled = time_us(copies, iters, [&](int step) {
        int c = step % copies;
        PackedMlp pm{(const unsigned *)(dw + wbytes * c),
                     ds_pack + (pbytes / 4) * c,
                     ds_bases + bbytes * c,
                     (const unsigned *)(ds_swiz + sbytes * c),
                     dout0,
                     alpha};
        GL(gl_tiled_down(&pm, (const unsigned *)dxp, (const unsigned *)dxs));
      });
      printf("down tiled %6.2f us (%6.1f GB/s)  %.3fx vs packed5\n", us_tiled,
             mb_pack / us_tiled * 1e3, us_pack / us_tiled);
      down_res = {us_base, us_pack, 0.f};
    }

    (void)cudaFree(dw);
    (void)cudaFree(ds_raw);
    (void)cudaFree(ds_swiz);
    (void)cudaFree(ds_pack);
    (void)cudaFree(ds_bases);
    (void)cudaFree(dx);
    (void)cudaFree(dxp);
    (void)cudaFree(dxs);
    (void)cudaFree(dout0);
    (void)cudaFree(dout1);
  }

  float tot_base = 2.f * gate_up_res.base_us + down_res.base_us;
  float tot_pack_sep = 2.f * gate_up_res.pack_us + down_res.pack_us;
  float tot_pack_fused = gate_up_res.fused_us + down_res.pack_us;

  double extra_vram_52 =
      52.0 * (2.0 * ((19968 / 8) * (6656 / 64) * 20.0 + 19968.0) +
              ((6656 / 8) * (19968 / 64) * 20.0 + 6656.0));
  printf("\n=== Per-layer MLP total (2x gate/up + down) ===\n");
  printf("  Baseline (swizzled mlp_mma)       : %6.2f us  (2x %.2f + %.2f)\n",
         tot_base, gate_up_res.base_us, down_res.base_us);
  printf("  Packed-5 separate                 : %6.2f us  (2x %.2f + %.2f)  "
         "delta %+.2f us  %.3fx\n",
         tot_pack_sep, gate_up_res.pack_us, down_res.pack_us,
         tot_pack_sep - tot_base, tot_base / tot_pack_sep);
  printf("  Packed-5 fused gate/up + down     : %6.2f us  (%.2f + %.2f)  "
         "delta %+.2f us  %.3fx\n",
         tot_pack_fused, gate_up_res.fused_us, down_res.pack_us,
         tot_pack_fused - tot_base, tot_base / tot_pack_fused);
  printf("  Extra VRAM across 52 layers       : %.2f MB (%.3f GB)\n",
         extra_vram_52 / 1e6, extra_vram_52 / 1e9);

  gl_destroy(ctx);
  return 0;
}

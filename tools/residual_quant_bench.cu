// n=1 decode residual RMSNorm (6656) followed by NVFP4 activation
// quantization. Checks every variant bitwise against the previous kernels
// (rms_hidden<true, true, true> and quant4) and times each kernel alone and
// the norm -> quant pair inside CUDA graphs.
//
// Build and run:
//   /opt/cuda/bin/nvcc -std=c++17 -O3 -gencode arch=compute_120a,code=sm_120a \
//     --default-stream per-thread tools/residual_quant_bench.cu -lcublasLt
//     -lcublas -o artifacts/residual_quant_bench
//   ./artifacts/residual_quant_bench [reps] [graph_launches]
#include "../kernels/engine.cu"
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#define CK(x)                                                                  \
  do {                                                                         \
    auto e = (x);                                                              \
    if (e != cudaSuccess) {                                                    \
      printf("%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e)); \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

constexpr int W = 6656;
// Built with per-thread default stream so the gl_* entry points can be
// captured.
static cudaStream_t stream = cudaStreamPerThread;

template <typename... Params, typename... Args>
static void launch(bool pdl, void (*kernel)(Params...), int grid, int block,
                   Args... args) {
  cudaLaunchAttribute overlap{};
  overlap.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  overlap.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = grid;
  config.blockDim = block;
  config.stream = stream;
  config.attrs = &overlap;
  config.numAttrs = pdl ? 1 : 0;
  CK(cudaLaunchKernelEx(&config, kernel, Params(args)...));
}

static std::vector<bf16> random_bf16(size_t n, std::mt19937 &rng, float scale) {
  std::normal_distribution<float> d(0.f, scale);
  std::uniform_real_distribution<float> u(0.f, 1.f);
  std::vector<bf16> v(n);
  for (auto &x : v) {
    float f = d(rng);
    if (u(rng) < 0.002f)
      f *= 40.f;
    x = __float2bfloat16(f);
  }
  return v;
}
template <typename T> static T *upload(const std::vector<T> &v) {
  T *p;
  CK(cudaMalloc(&p, v.size() * sizeof(T)));
  CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  return p;
}
template <typename T> static std::vector<T> download(const T *p, size_t n) {
  std::vector<T> v(n);
  CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
  return v;
}
static bool same(const void *a, const void *b, size_t bytes) {
  return memcmp(a, b, bytes) == 0;
}

// Norm variants: same signature as residual_norm_v2.
struct Norm {
  std::string name;
  std::function<void(const bf16 *, const bf16 *, bf16 *, const bf16 *, bf16 *)>
      run;
};
// Quant variants for one row: x, packed, scales, width, global.
struct Quant {
  std::string name;
  std::function<void(const bf16 *, uint8_t *, uint8_t *, int, float)> run;
};

static const float eps = 1e-6f, next_eps = 1e-6f;

static std::vector<Norm> norms() {
  return {
      {"rms_hidden<256> (old)",
       [](auto x, auto w, auto y, auto nw, auto n) {
         launch(false, rms_hidden<true, true, true>, 1, 256, x, w, y, eps, nw,
                n, next_eps);
       }},
      {"v2 preload<128>",
       [](auto x, auto w, auto y, auto nw, auto n) {
         launch(false, residual_norm_v2<true>, 1, 128, x, w, y, eps, nw, n,
                next_eps, nullptr);
       }},
      {"v2 plain<128>",
       [](auto x, auto w, auto y, auto nw, auto n) {
         launch(false, residual_norm_v2<false>, 1, 128, x, w, y, eps, nw, n,
                next_eps, nullptr);
       }},
  };
}

template <int Lanes> static Quant lanes(int block, bool pdl) {
  return {"lanes" + std::to_string(Lanes) + " t" + std::to_string(block) +
              (pdl ? " pdl" : " plain"),
          [=](auto x, auto p, auto s, int width, float g) {
            int threads = width * Lanes / 16;
            launch(pdl, quant4_lanes<Lanes>, (threads + block - 1) / block,
                   block, x, p, s, threads, width / 16, g);
          }};
}
static std::vector<Quant> quants() {
  std::vector<Quant> q = {
      {"quant4 t256 (old)", [](auto x, auto p, auto s, int width, float g) {
         launch(false, quant4, (width / 16 + 255) / 256, 256, x, p, s, 1, width,
                g);
       }}};
  for (bool pdl : {false, true})
    for (int block : {64, 128, 256}) {
      q.push_back(lanes<8>(block, pdl));
      q.push_back(lanes<4>(block, pdl));
      q.push_back(lanes<2>(block, pdl));
    }
  return q;
}

static size_t scale_bytes(int width) {
  return 128 * ((width / 16 + 3) / 4 * 4);
}

static float time_graph(const std::function<void()> &body, int reps,
                        int launches) {
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  for (int i = 0; i < reps; i++)
    body();
  CK(cudaStreamEndCapture(stream, &graph));
  CK(cudaGraphInstantiate(&exec, graph, 0));
  for (int i = 0; i < 3; i++)
    CK(cudaGraphLaunch(exec, stream));
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  CK(cudaEventRecord(a, stream));
  for (int i = 0; i < launches; i++)
    CK(cudaGraphLaunch(exec, stream));
  CK(cudaEventRecord(b, stream));
  CK(cudaEventSynchronize(b));
  float ms;
  CK(cudaEventElapsedTime(&ms, a, b));
  CK(cudaGraphExecDestroy(exec));
  CK(cudaGraphDestroy(graph));
  return ms * 1000.f / (reps * launches);
}

int main(int argc, char **argv) {
  int reps = argc > 1 ? atoi(argv[1]) : 200;
  int launches = argc > 2 ? atoi(argv[2]) : 50;
  auto ns = norms();
  auto qs = quants();
  bool ok = true;

  // Norm: bitwise residual and next against rms_hidden.
  for (int seed = 0; seed < 4; seed++) {
    std::mt19937 rng(seed);
    auto hx = random_bf16(W, rng, seed == 3 ? 30.f : 1.f);
    auto hy = random_bf16(W, rng, 4.f);
    auto hw = random_bf16(W, rng, 0.3f);
    auto hnw = random_bf16(W, rng, 0.3f);
    bf16 *x = upload(hx), *w = upload(hw), *nw = upload(hnw), *y, *n;
    CK(cudaMalloc(&y, W * 2));
    CK(cudaMalloc(&n, W * 2));
    std::vector<bf16> ref_y, ref_n;
    for (size_t v = 0; v < ns.size(); v++) {
      CK(cudaMemcpy(y, hy.data(), W * 2, cudaMemcpyHostToDevice));
      CK(cudaMemset(n, 0x7f, W * 2));
      ns[v].run(x, w, y, nw, n);
      CK(cudaStreamSynchronize(stream));
      auto oy = download(y, W), on = download(n, W);
      if (!v) {
        ref_y = oy, ref_n = on;
      } else if (!same(oy.data(), ref_y.data(), W * 2) ||
                 !same(on.data(), ref_n.data(), W * 2)) {
        printf("MISMATCH norm %s seed %d\n", ns[v].name.c_str(), seed);
        ok = false;
      }
    }
    cudaFree(x), cudaFree(w), cudaFree(nw), cudaFree(y), cudaFree(n);
  }

  // Quant: bitwise packed and swizzled scales against quant4, several widths
  // and global scales, including an all-zero block and a NaN.
  for (int width : {6656, 4096, 8192, 1040, 16384})
    for (float g : {1.f, 0.01f, 3e-4f}) {
      std::mt19937 rng(width ^ int(g * 1e4f));
      auto hx = random_bf16(width, rng, 2.f);
      for (int i = 32; i < 48; i++)
        hx[i] = __float2bfloat16(0.f);
      hx[100] = __float2bfloat16(NAN);
      bf16 *x = upload(hx);
      uint8_t *p, *s;
      size_t sb = scale_bytes(width);
      CK(cudaMalloc(&p, width / 2));
      CK(cudaMalloc(&s, sb));
      std::vector<uint8_t> ref_p, ref_s;
      for (size_t v = 0; v < qs.size(); v++) {
        CK(cudaMemset(p, 0xa5, width / 2));
        CK(cudaMemset(s, 0x5a, sb));
        qs[v].run(x, p, s, width, g);
        CK(cudaStreamSynchronize(stream));
        auto op = download(p, width / 2), os = download(s, sb);
        if (!v) {
          ref_p = op, ref_s = os;
        } else if (!same(op.data(), ref_p.data(), width / 2) ||
                   !same(os.data(), ref_s.data(), sb)) {
          printf("MISMATCH quant %s width %d global %g\n", qs[v].name.c_str(),
                 width, g);
          ok = false;
        }
      }
      cudaFree(x), cudaFree(p), cudaFree(s);
    }

  // Shipped entry points against the old pair, end to end.
  {
    std::mt19937 rng(7);
    auto hx = random_bf16(W, rng, 1.f), hy = random_bf16(W, rng, 4.f);
    auto hw = random_bf16(W, rng, 0.3f), hnw = random_bf16(W, rng, 0.3f);
    bf16 *x = upload(hx), *w = upload(hw), *nw = upload(hnw), *y, *n;
    uint8_t *p, *s;
    CK(cudaMalloc(&y, W * 2));
    CK(cudaMalloc(&n, W * 2));
    CK(cudaMalloc(&p, W / 2));
    CK(cudaMalloc(&s, scale_bytes(W)));
    std::vector<uint8_t> out[2];
    for (int v = 0; v < 2; v++) {
      CK(cudaMemcpy(y, hy.data(), W * 2, cudaMemcpyHostToDevice));
      CK(cudaMemset(s, 0, scale_bytes(W)));
      if (v) {
        CK(cudaStreamSynchronize(stream));
        if (gl_residual_norm(x, w, y, 1, eps, nw, n, next_eps) ||
            gl_quant4(n, p, s, 1, W, 0.01f)) {
          printf("%s\n", gl_error());
          return 1;
        }
        CK(cudaDeviceSynchronize());
      } else {
        ns[0].run(x, w, y, nw, n);
        qs[0].run(n, p, s, W, 0.01f);
        CK(cudaStreamSynchronize(stream));
      }
      auto oy = download((uint8_t *)y, W * 2), op = download(p, W / 2),
           os = download(s, scale_bytes(W));
      out[v] = oy;
      out[v].insert(out[v].end(), op.begin(), op.end());
      out[v].insert(out[v].end(), os.begin(), os.end());
    }
    if (out[0] != out[1]) {
      printf("MISMATCH gl_residual_norm + gl_quant4\n");
      ok = false;
    }
    cudaFree(x), cudaFree(w), cudaFree(nw), cudaFree(y), cudaFree(n);
    cudaFree(p), cudaFree(s);
  }
  printf("bitwise: %s\n\n", ok ? "all variants match" : "FAILED");

  // Timing. Inputs are L2 resident, as in decode.
  std::mt19937 rng(11);
  bf16 *x = upload(random_bf16(W, rng, 1.f)),
       *w = upload(random_bf16(W, rng, 0.3f));
  bf16 *nw = upload(random_bf16(W, rng, 0.3f)),
       *y = upload(random_bf16(W, rng, 4.f));
  bf16 *n;
  uint8_t *p, *s;
  CK(cudaMalloc(&n, W * 2));
  CK(cudaMalloc(&p, W / 2));
  CK(cudaMalloc(&s, scale_bytes(W)));
  const float g = 0.01f;
  // Keep y bounded across thousands of in-place residual adds.
  CK(cudaMemset(x, 0, W * 2));

  printf("%-24s %8s\n", "norm alone", "us");
  std::vector<float> norm_us;
  for (auto &v : ns) {
    norm_us.push_back(
        time_graph([&] { v.run(x, w, y, nw, n); }, reps, launches));
    printf("%-24s %8.3f\n", v.name.c_str(), norm_us.back());
  }
  printf("\n%-24s %8s %8s %10s\n", "quant (6656)", "alone", "pair", "pair-old");
  float old_pair = 0, best = 1e9;
  std::string best_name;
  for (size_t q = 0; q < qs.size(); q++) {
    float alone = time_graph([&] { qs[q].run(n, p, s, W, g); }, reps, launches);
    auto &normv = q ? ns[1] : ns[0];
    float pair = time_graph(
        [&] {
          normv.run(x, w, y, nw, n);
          qs[q].run(n, p, s, W, g);
        },
        reps, launches);
    if (!q)
      old_pair = pair;
    else if (pair < best)
      best = pair, best_name = qs[q].name;
    printf("%-24s %8.3f %8.3f %+10.3f\n", qs[q].name.c_str(), alone, pair,
           pair - old_pair);
  }
  float shipped = time_graph(
      [&] {
        gl_residual_norm(x, w, y, 1, eps, nw, n, next_eps);
        gl_quant4(n, p, s, 1, W, g);
      },
      reps, launches);
  printf("\npairs use the old norm for the old quant, v2 preload otherwise\n");
  printf("old pair %.3f us, best %s %.3f us (%+.3f)\n", old_pair,
         best_name.c_str(), best, best - old_pair);
  printf("shipped gl_residual_norm + gl_quant4 %.3f us (%+.3f)\n", shipped,
         shipped - old_pair);
  return ok ? 0 : 1;
}

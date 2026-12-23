// Times gl_gemv4 against the generic gemv4 kernel on the model's W4A16 shapes
// and checks the outputs are bit-identical.
// nvcc -std=c++17 -O3 -gencode arch=compute_120a,code=sm_120a
// tools/gemv4_bench.cu -lcublasLt -lcublas \
//   -o gemv4_bench && ./gemv4_bench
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

struct Shape {
  const char *name;
  int rows, width, copies;
};

static uint16_t to_bf16(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  return uint16_t((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

int main(int argc, char **argv) {
  int reps = argc > 1 ? atoi(argv[1]) : 10;
  // Decode streams each projection once per layer, so copies rotate through
  // more than the 96 MB L2 like the 52 layers do.
  Shape shapes[] = {
      {"lm_head", 202048, 6656, 1},
      {"q/gate_proj", 4096, 6656, 52},
      {"k/v_proj", 256, 6656, 52},
      {"o_proj", 6656, 4096, 52},
  };
  std::mt19937 rng(1234);
  // E4M3 scale codes between 2^-3 and 2^4, both signs, no NaN.
  std::vector<uint8_t> scale_codes;
  for (int b = 0; b < 256; b++) {
    int e = (b >> 3) & 15;
    if ((b & 127) != 127 && e >= 4 && e <= 11)
      scale_codes.push_back(b);
  }
  float global = 3.1f / (448 * 6);
  for (auto &s : shapes) {
    size_t wbytes = size_t(s.rows) * s.width / 2,
           sbytes = size_t(s.rows) * s.width / 16;
    std::vector<uint8_t> hw(wbytes), hs(sbytes);
    for (auto &b : hw)
      b = rng();
    for (auto &b : hs)
      b = scale_codes[rng() % scale_codes.size()];
    std::vector<uint16_t> hx(s.width);
    std::normal_distribution<float> nd(0, 1);
    for (auto &v : hx)
      v = to_bf16(nd(rng));
    uint8_t *dw, *ds;
    bf16 *dx, *dout[2];
    CK(cudaMalloc(&dw, wbytes * s.copies));
    CK(cudaMalloc(&ds, sbytes * s.copies));
    for (int c = 0; c < s.copies; c++) {
      CK(cudaMemcpy(dw + wbytes * c, hw.data(), wbytes,
                    cudaMemcpyHostToDevice));
      CK(cudaMemcpy(ds + sbytes * c, hs.data(), sbytes,
                    cudaMemcpyHostToDevice));
    }
    CK(cudaMalloc(&dx, s.width * 2));
    CK(cudaMemcpy(dx, hx.data(), s.width * 2, cudaMemcpyHostToDevice));
    for (auto &o : dout)
      CK(cudaMalloc(&o, s.rows * 2));
    auto launch = [&](int v, int c) {
      const uint8_t *w = dw + wbytes * c, *sc = ds + sbytes * c;
      if (v == 0)
        gemv4<<<s.rows, 256>>>(w, sc, global, dx, dout[0], s.width);
      else if (gl_gemv4(w, sc, global, dx, dout[1], s.rows, s.width))
        printf("%s\n", gl_error()), exit(1);
    };
    launch(0, 0);
    launch(1, 0);
    CK(cudaDeviceSynchronize());
    std::vector<uint16_t> ref(s.rows), got(s.rows);
    CK(cudaMemcpy(ref.data(), dout[0], s.rows * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(got.data(), dout[1], s.rows * 2, cudaMemcpyDeviceToHost));
    int mismatches = 0;
    for (int r = 0; r < s.rows; r++)
      mismatches += got[r] != ref[r];
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    float us[2];
    for (int v = 0; v < 2; v++) {
      int n = std::max(50, reps * s.copies);
      for (int i = 0; i < s.copies; i++)
        launch(v, i);
      CK(cudaEventRecord(a));
      for (int i = 0; i < n; i++)
        launch(v, i % s.copies);
      CK(cudaEventRecord(b));
      CK(cudaEventSynchronize(b));
      float ms;
      CK(cudaEventElapsedTime(&ms, a, b));
      us[v] = ms * 1e3f / n;
    }
    double mb = (wbytes + sbytes) / 1e6;
    printf("%-12s %6dx%-5d generic %8.2f us (%6.1f GB/s)  gl_gemv4 %8.2f us "
           "(%6.1f GB/s)  %.2fx  bit mismatches %d/%d\n",
           s.name, s.rows, s.width, us[0], mb / us[0] * 1e3, us[1],
           mb / us[1] * 1e3, us[0] / us[1], mismatches, s.rows);
    (void)cudaFree(dw);
    (void)cudaFree(ds);
    (void)cudaFree(dx);
    for (auto *o : dout)
      (void)cudaFree(o);
  }
}

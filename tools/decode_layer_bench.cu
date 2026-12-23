#include "../kernels/engine.cu"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(op)                                                                 \
  do {                                                                         \
    auto status = (op);                                                        \
    if (status != cudaSuccess) {                                               \
      fprintf(stderr, "%s %s\n", #op, cudaGetErrorString(status));             \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
#define GL(op)                                                                 \
  do {                                                                         \
    if ((op) != 0) {                                                           \
      fprintf(stderr, "%s %s\n", #op, gl_error());                             \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

static constexpr int H = 6656, M = 19968, Q = 4096, KV = 256, CAP = 2048;
static constexpr size_t W = size_t(M) * H / 2;
static constexpr float eps = 1e-6f;
constexpr int depth = 8;
template <typename T> static T *alloc(size_t n) {
  T *ptr;
  CK(cudaMalloc(&ptr, n * sizeof(T)));
  CK(cudaMemset(ptr, 0, n * sizeof(T)));
  return ptr;
}
__device__ unsigned mix(unsigned v) {
  v ^= v >> 16;
  v *= 0x7feb352du;
  v ^= v >> 15;
  v *= 0x846ca68bu;
  v ^= v >> 16;
  return v;
}
__global__ void randomize(unsigned *u, int n, unsigned seed) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    // As in the checkpoint, all FP4 zeroes use the positive encoding.
    unsigned v = mix(i + seed);
    unsigned low = v & 0x77777777u;
    u[i] = v & (((low + 0x77777777u) & 0x88888888u) | 0x77777777u);
  }
}
__global__ void randomize_bf(bf16 *u, int n, unsigned seed, float sigma) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    u[i] = bf16(int(mix(i + seed)) * (sigma * 0x1p-31f));
}
__global__ void randomize_scales(unsigned char *u, int n, unsigned seed) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    unsigned v = mix(i + seed);
    // Gate and up scales mostly fit a 15-code window. Exercise both
    // the inline and spilled exception paths without making every tile spill.
    u[i] = uint8_t(88 + (v & 7) - ((v >> 4) & 7) + ((v >> 24) < 3 ? 11 : 0) +
                   ((v & 65535) == 65535 ? 18 : 0));
  }
}
static bf16 *bf(int count, int seed = 0, float sigma = 1) {
  auto *u = alloc<bf16>(count);
  if (seed)
    randomize_bf<<<(count + 255) / 256, 256>>>(u, count, seed, sigma);
  return u;
}
static unsigned *weights(int bytes, int seed) {
  auto *u = alloc<unsigned>(bytes / 4);
  randomize<<<(bytes / 4 + 255) / 256, 256>>>(u, bytes / 4, seed);
  return u;
}
static uint8_t *scales(int bytes, int seed) {
  auto *u = alloc<uint8_t>(bytes);
  randomize_scales<<<(bytes + 255) / 256, 256>>>(u, bytes, seed);
  return u;
}

struct Layer {
  Projection p[4], o;
  PackedMlp gu[2], down, radix_down;
  NibbleMlp nibble[2], radix[2];
  bf16 *kc, *vc, *norm[4];
};
struct Buffers {
  bf16 *res = bf(H, 17), *normed = bf(H), *proj = bf(H, 21), *att = bf(Q);
  bf16 *q = bf(Q), *k = bf(KV), *v = bf(KV), *g = bf(Q), *gate = bf(M),
       *up = bf(M);
  unsigned *x = alloc<unsigned>(M / 8), *xs = alloc<unsigned>(128 * M / 64);
  void *ws = alloc<uint8_t>(gl_attention_workspace(32));

  void init(Layer &l, int i) const {
    unsigned seed = 11 + unsigned(i) * 0x1234567;
    auto p = [&](int m, int cols, bf16 *y) {
      seed += 17239;
      return Projection{(uint8_t *)weights(m * cols / 2, seed),
                        scales(m * cols / 16, seed + 173), y, 0.00021f};
    };
    auto packed = [&](int m, int cols, bf16 *y) {
      auto w = p(m, cols, y);
      auto *sw = alloc<unsigned>(m * cols / 64);
      auto *pack = alloc<unsigned>((m / 8) * (cols / 64) * 5);
      auto *bases = alloc<uint8_t>(m);
      GL(gl_swizzle(w.scales, sw, m, cols / 16));
      GL(gl_pack_scales5(w.scales, pack, bases, m, cols));
      CK(cudaFree((void *)w.scales));
      return PackedMlp{(const unsigned *)w.w, pack, bases, sw, y,
                       w.global * 0.001f};
    };
    l.p[0] = p(Q, H, q);
    l.p[1] = p(Q, H, g);
    l.p[2] = p(KV, H, k);
    l.p[3] = p(KV, H, v);
    l.o = p(H, Q, proj);
    l.gu[0] = packed(M, H, up);
    l.gu[1] = packed(M, H, gate);
    auto *invalid = alloc<unsigned>(1);
    for (int r = 0; r < 2; r++) {
      const auto &matrix = l.gu[r];
      auto *body = alloc<unsigned short>(M * nibble::Iters);
      auto *side = alloc<unsigned>(M / 8 * nibble::Words);
      GL(gl_pack_nibble_scales(matrix.ws_swizzled, body, side, M));
      l.nibble[r] = {matrix.w,           body,       side,
                     matrix.ws_swizzled, matrix.out, matrix.alpha};
      auto *stream = alloc<unsigned>(W / 4 / 64 * 63);
      GL(gl_pack_radix15(matrix.w, stream, invalid));
      l.radix[r] = l.nibble[r];
      l.radix[r].w = stream;
    }
    l.down = packed(H, M, proj);
    auto *stream = alloc<unsigned>(W / 4 / 64 * 63);
    GL(gl_pack_down_radix15(l.down.w, stream, invalid));
    l.radix_down = l.down;
    l.radix_down.w = stream;
    unsigned failed;
    CK(cudaMemcpy(&failed, invalid, sizeof(failed), cudaMemcpyDeviceToHost));
    CK(cudaFree(invalid));
    if (failed) {
      fprintf(stderr, "packed weights failed round trip\n");
      exit(2);
    }
    auto *tiles = alloc<unsigned>(W / 4);
    GL(gl_tile_down(l.down.w, tiles));
    CK(cudaFree((void *)l.down.w));
    l.down.w = tiles;
    l.kc = bf(KV * CAP, seed + 10);
    l.vc = bf(KV * CAP, seed + 11);
    for (int j = 0; j < 4; j++)
      l.norm[j] = bf(H, seed + 3 + j, 0.1f);
  }
  void norm(Layer &l, int i, const uint8_t *weights = nullptr,
            bool before_attention = false) const {
    GL(gl_residual_norm(proj, l.norm[i], res, 1, eps, l.norm[i + 1], normed,
                        eps, weights, before_attention));
  }
  void qkv(Layer &l) const { GL(gl_project_attention(normed, l.p)); }
  void attention(Layer &l, int pos) const {
    GL(gl_decode_attention(q, k, v, l.kc, l.vc, att, ws, g, pos, CAP, CAP, 32,
                           2, 128, eps, 1e6f, 3.87f));
  }
  void output(Layer &l) const {
    GL(gl_gemv4(l.o.w, l.o.scales, l.o.global, att, proj, H, Q));
  }
  void quant() const { GL(gl_quant4(normed, x, xs, 1, H, 0.001f)); }
  void gu(Layer &l) const { GL(gl_mlp_gate_up_packed(l.gu, x, xs, M, 1, H)); }
  void down(Layer &l) const { GL(gl_tiled_down(&l.down, x, xs)); }
  void step(Layer &l, Layer &next, int pos, int mode) const {
    bool prefetch = mode != 0, use_nibble = mode >= 2, use_radix = mode >= 3;
    const auto *matrices = use_radix ? l.radix : l.nibble;
    norm(l, 0, mode >= 5 ? (const uint8_t *)matrices[0].w : nullptr, true);
    qkv(l);
    attention(l, pos);
    if (prefetch)
      GL(gl_decode_output(att, &l.o, matrices[0].w, matrices[1].w));
    else
      output(l);
    norm(l, 2, use_nibble ? (const uint8_t *)matrices[0].w : nullptr);
    quant();
    if (use_radix)
      GL(gl_mlp_gate_up_radix15(l.radix, x, xs));
    else if (use_nibble)
      GL(gl_mlp_gate_up_nibble(l.nibble, x, xs, M));
    else
      gu(l);
    if (mode >= 4) {
      GL(gl_swiglu_radix15(gate, up, (uint8_t *)x, (uint8_t *)xs, 0.001f,
                           (const uint8_t *)l.radix_down.w));
      GL(gl_down_radix15(&l.radix_down, x, xs, next.p[0].w));
      return;
    }
    GL(gl_quant4(gate, x, xs, 1, M, 0.001f, up,
                 prefetch ? (const uint8_t *)l.down.w : nullptr));
    if (prefetch)
      GL(gl_tiled_down(&l.down, x, xs, next.p[0].w));
    else
      down(l);
  }
  [[nodiscard]] std::vector<uint16_t> snapshot() const {
    std::vector<uint16_t> data;
    auto append = [&](const bf16 *from, size_t n) {
      std::vector<bf16> h(n);
      CK(cudaMemcpy(h.data(), from, n * sizeof(bf16), cudaMemcpyDeviceToHost));
      size_t nz = 0;
      for (auto val : h) {
        if (!std::isfinite(float(val))) {
          fprintf(stderr, "nonfinite output\n");
          exit(2);
        }
        nz += float(val) != 0;
        data.push_back(__bfloat16_as_ushort(val));
      }
      if (!nz) {
        fprintf(stderr, "all-zero output\n");
        exit(2);
      }
    };
    append(proj, H);
    append(res, H);
    append(normed, H);
    append(att, Q);
    append(q, Q);
    append(g, Q);
    append(k, KV);
    append(v, KV);
    append(gate, M);
    append(up, M);
    return data;
  }
  void reset() const {
    randomize_bf<<<H / 256, 256>>>(res, H, 17, 1);
    randomize_bf<<<H / 256, 256>>>(proj, H, 21, 1);
  }
};

template <class F> float timed(F op, int reps) {
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  for (int i = 0; i < 32; i++)
    op(i);
  CK(cudaEventRecord(a));
  for (int i = 0; i < reps; i++)
    op(i);
  CK(cudaEventRecord(b));
  CK(cudaEventSynchronize(b));
  float ms;
  CK(cudaEventElapsedTime(&ms, a, b));
  CK(cudaEventDestroy(a));
  CK(cudaEventDestroy(b));
  return ms * 1000.f / reps;
}
int main(int argc, char **argv) {
  int reps = argc > 1 ? atoi(argv[1]) : 128;
  if (argc > 2 || reps <= 0) {
    fprintf(stderr, "usage: %s [iterations]\n", argv[0]);
    return 1;
  }
  Layer layers[depth];
  Buffers buf;
  for (int i = 0; i < depth; i++)
    buf.init(layers[i], i);
  for (int pos : {152, 536}) {
    auto full = [&](int i, int mode) {
      buf.step(layers[i % depth], layers[(i + 1) % depth], pos, mode);
    };
    // Decode overwrites the current KV slot. Only the two residual inputs
    // carry state into the next run at the same position.
    auto check = [&](int mode) {
      buf.reset();
      for (int i = 0; i < 4 * depth; i++)
        full(i, mode);
      return buf.snapshot();
    };
    auto reference = check(0);
    constexpr int variants = 6;
    for (int mode = 1; mode < variants; ++mode) {
      if (check(mode) != reference) {
        fprintf(stderr, "mode %d changed output bits at position %d\n", mode,
                pos);
        return 2;
      }
    }
    std::vector<float> times[variants];
    constexpr int rounds = 7;
    for (int r = 0; r < rounds; r++) {
      for (int j = 0; j < variants; j++) {
        int kind = (r + j) % variants;
        buf.reset();
        times[kind].push_back(timed([&](int i) { full(i, kind); }, reps));
      }
    }
    for (auto &samples : times)
      std::sort(samples.begin(), samples.end());
    printf("position %d: %zu BF16 values exact, median of %d x %d layers, "
           "baseline %.3f us, prefetch %.3f us, nibble %.3f us, "
           "radix gate/up %.3f us, radix all %.3f us, early up %.3f us\n",
           pos, reference.size(), rounds, reps, times[0][rounds / 2],
           times[1][rounds / 2], times[2][rounds / 2], times[3][rounds / 2],
           times[4][rounds / 2], times[5][rounds / 2]);
  }
}

// Fused verification attention projections (Q, gate, K, V in one launch, O
// alone, split-K reductions folded into the last partition) against the
// kernels of 1fdbf5f (separate projection and reduce launches). Every variant
// must match the reference bitwise on all 16 rows, for every row count 1..16
// with garbage in the padded rows, and on repeated runs (counter reset).
//
// Build and run:
//   nvcc -std=c++17 -O3 -gencode arch=compute_120a,code=sm_120a \
//     tools/w4a16_fused_bench.cu -lcublasLt -lcublas -o w4a16_fused_bench && \
//     ./w4a16_fused_bench [iterations]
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

// Verbatim kernels from 1fdbf5f kernels/w4a16_gemm.cuh.
namespace ref {
// CUDA 13.5 accumulates each 16-wide slice of a 128-wide K tile
// independently, then adds the eight accumulators in order. Assigning
// one slice per warp keeps the 256-output projection parallel.
__global__ void verify_kv(const uint8_t *w, const uint8_t *scales, float global,
                          const bf16 *x, float *partial) {
  using namespace nvcuda;
  constexpr int m = 256, k = 6656;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int base = blockIdx.x * 16, row = lane / 2, col = lane % 2 * 8;
  const int split = blockIdx.y;
  __shared__ __align__(32) bf16 inputs[8][16][24], weights[8][16][24];
  __shared__ float results[8][16][16];
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
  wmma::fill_fragment(acc, 0.f);
#pragma unroll
  for (int j = 0; j < 4; j++) {
    int kk = (split + j * 16) * 128 + warp * 16 + col;
    if (kk >= k)
      break;
    int offset = (base + row) * k + kk;
    unsigned packed = *(const unsigned *)(w + offset / 2);
    float scale = fp8(scales[offset / 16]);
    *(uint4 *)&inputs[warp][row][col] = *(const uint4 *)(x + row * k + kk);
    uint4 data;
#pragma unroll
    for (int r = 0; r < 4; r++) {
      float2 q = __bfloat1622float2(
          __nv_cvt_fp4x2_to_bf162raw((uint8_t)(packed >> (r * 8)), __NV_E2M1));
      ((__nv_bfloat162 *)&data)[r] =
          __floats2bfloat162_rn(q.x * scale * global, q.y * scale * global);
    }
    *(uint4 *)&weights[warp][row][col] = data;
    __syncwarp();
    wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> b;
    wmma::load_matrix_sync(a, &inputs[warp][0][0], 24);
    wmma::load_matrix_sync(b, &weights[warp][0][0], 24);
    wmma::mma_sync(acc, a, b, acc);
    __syncwarp();
  }
  wmma::store_matrix_sync(&results[warp][0][0], acc, 16, wmma::mem_row_major);
  __syncthreads();
  int y = threadIdx.x / 16, z = threadIdx.x % 16;
  float sum = results[0][y][z];
#pragma unroll
  for (int i = 1; i < 8; i++)
    sum += results[i][y][z];
  partial[(split * 16 + y) * m + base + z] = sum;
}
template <int SPLITS>
__global__ void __launch_bounds__(256)
    w4a16_splitk_reduce(const float *__restrict__ partials,
                        bf16 *__restrict__ out, int total_elems) {
  int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  if (idx >= total_elems)
    return;
  float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
  for (int s = 0; s < SPLITS; ++s) {
    float4 v = *reinterpret_cast<const float4 *>(partials +
                                                 size_t(s) * total_elems + idx);
    sum.x += v.x;
    sum.y += v.y;
    sum.z += v.z;
    sum.w += v.w;
  }

  __nv_bfloat162 lo = __floats2bfloat162_rn(sum.x, sum.y);
  __nv_bfloat162 hi = __floats2bfloat162_rn(sum.z, sum.w);
  uint2 packed = make_uint2(*reinterpret_cast<const uint32_t *>(&lo),
                            *reinterpret_cast<const uint32_t *>(&hi));
  *reinterpret_cast<uint2 *>(out + idx) = packed;
}

// Verification uses the same K partitions as the server's 16-row BF16 GEMM.
template <int M, int K, int Splits, int Tile, int warps>
__global__ void verify_projection(const uint8_t *w, const uint8_t *scales,
                                  float global, const bf16 *x,
                                  float *partials) {
  using namespace nvcuda;
  constexpr int stride = Tile + 8;

  __shared__ __align__(32) bf16 weights[warps][16][stride];
  __shared__ __align__(32) bf16 inputs[16][stride];
  const int warp = threadIdx.x / 32;
  const int first = (blockIdx.x * warps + warp) * 16;
  const int lane = threadIdx.x % 32;
  const int split = blockIdx.y;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[Tile == 128 ? 3 : 1];
  for (auto &fragment : acc)
    wmma::fill_fragment(fragment, 0.f);
  for (int k0 = split * Tile; k0 < K; k0 += Splits * Tile) {
#pragma unroll
    for (int idx = threadIdx.x; idx < 16 * Tile / 8; idx += warps * 32) {
      int r = idx / (Tile / 8), c = idx % (Tile / 8) * 8;
      *(uint4 *)&inputs[r][c] = *(const uint4 *)(x + r * K + k0 + c);
    }
    int row = lane / 2;
    int col = (lane % 2) * 32;
#pragma unroll
    for (int j = 0; j < Tile; j += 64) {
      int offset = (first + row) * K + k0 + col + j;
      uint4 packed = *(const uint4 *)(w + offset / 2);
      uint16_t sc = *(const uint16_t *)(scales + offset / 16);
      float sa = fp8(sc & 255), sb = fp8(sc >> 8);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        float s = i < 2 ? sa : sb;
        uint4 group;
#pragma unroll
        for (int r = 0; r < 4; r++) {
          uint8_t pair = ((uint32_t *)&packed)[i] >> (r * 8);
          __nv_bfloat162 q = __nv_cvt_fp4x2_to_bf162raw(pair, __NV_E2M1);
          float2 v;
          if constexpr (Tile == 64) {
            // E2M1 times E4M3 fits exactly in BF16. The paired multiply
            // helps O, while Q and gate run faster with scalar multiplies.
            v = __bfloat1622float2(__hmul2(q, __float2bfloat162_rn(s)));
          } else {
            v = __bfloat1622float2(q);
            v.x *= s;
            v.y *= s;
          }
          ((__nv_bfloat162 *)&group)[r] =
              __floats2bfloat162_rn(v.x * global, v.y * global);
        }
        *(uint4 *)&weights[warp][row][col + j + i * 8] = group;
      }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Tile; j += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> a;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> b;
      wmma::load_matrix_sync(a, &inputs[0][j], stride);
      wmma::load_matrix_sync(b, &weights[warp][0][j], stride);
      int group = Tile == 128 ? (j / 16) % 3 : 0;
      wmma::mma_sync(acc[group], a, b, acc[group]);
    }
    __syncthreads();
  }
  if constexpr (Tile == 128) {
#pragma unroll
    for (int i = 0; i < acc[0].num_elements; i++) {
      // Match the SM120 cuBLAS reduction in each 8-row by 16-column quadrant.
      // A different addition order can change greedy draft acceptance.
      float a = acc[0].x[i], b = acc[1].x[i], c = acc[2].x[i];
      bool right = first & 16;
      acc[0].x[i] = i & 2 ? (right ? a + b + c : a + c + b)
                          : (right ? b + c + a : a + b + c);
    }
  }
  wmma::store_matrix_sync(partials + split * 16 * M + first, acc[0], M,
                          wmma::mem_row_major);
}
template <int M, int K, int Splits, int Tile>
static void project(float *buf, const void *w, const void *scales,
                    float global, const void *x, void *out) {
  constexpr int warps = Tile == 128 ? 4 : 2;
  verify_projection<M, K, Splits, Tile, warps>
      <<<dim3(M / (16 * warps), Splits), warps * 32>>>(
          (const uint8_t *)w, (const uint8_t *)scales, global, (const bf16 *)x,
          buf);
  w4a16_splitk_reduce<Splits><<<M / 64, 256>>>(buf, (bf16 *)out, M * 16);
}
static void gemm4_n16(float *buf, const void *w, const void *scales,
                      float global, const void *x, void *out, int m, int k) {
  if (m == 256 && k == 6656) {
    verify_kv<<<dim3(16, 16), 256>>>((const uint8_t *)w,
                                     (const uint8_t *)scales, global,
                                     (const bf16 *)x, buf);
    w4a16_splitk_reduce<16><<<16, 64>>>(buf, (bf16 *)out, 4096);
  } else if (m == 4096 && k == 6656)
    project<4096, 6656, 10, 128>(buf, w, scales, global, x, out);
  else
    project<6656, 4096, 5, 64>(buf, w, scales, global, x, out);
}
} // namespace ref

static uint16_t to_bf16(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  return uint16_t((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

struct Mat {
  int m, k;
  uint8_t *w, *s;
  float global;
  size_t wbytes, sbytes;
};

// Matrix order: Q, gate, K, V, O. Weights repeat across `copies` layers so a
// timed chain streams from DRAM like the server instead of hitting L2.
enum { Q, G, K, V, O, NM };
static const int MS[NM] = {4096, 4096, 256, 256, 6656},
                 KS[NM] = {6656, 6656, 6656, 6656, 4096};

int main(int argc, char **argv) {
  int iters = argc > 1 ? atoi(argv[1]) : 200;
  const int copies = 4;
  Context *ctx = nullptr;
  GL(gl_init(&ctx));
  std::mt19937 rng(1234);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<uint8_t> codes;
  for (int b = 0; b < 256; ++b) {
    int e = (b >> 3) & 15;
    if ((b & 127) != 127 && e >= 4 && e <= 11)
      codes.push_back(uint8_t(b));
  }

  Mat mats[NM];
  for (int i = 0; i < NM; i++) {
    Mat &a = mats[i];
    a.m = MS[i];
    a.k = KS[i];
    a.global = (2.f + i * 0.37f) / (448 * 6);
    a.wbytes = size_t(a.m) * a.k / 2;
    a.sbytes = size_t(a.m) * a.k / 16;
    std::vector<uint8_t> hw(a.wbytes * copies), hs(a.sbytes * copies);
    for (auto &b : hw)
      b = uint8_t(rng());
    for (auto &b : hs)
      b = codes[rng() % codes.size()];
    CK(cudaMalloc(&a.w, hw.size()));
    CK(cudaMalloc(&a.s, hs.size()));
    CK(cudaMemcpy(a.w, hw.data(), hw.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(a.s, hs.data(), hs.size(), cudaMemcpyHostToDevice));
  }
  auto W = [&](int i, int c) { return mats[i].w + mats[i].wbytes * c; };
  auto S = [&](int i, int c) { return mats[i].s + mats[i].sbytes * c; };

  // Inputs: normalized rows (16 x 6656) and attention output (16 x 4096).
  size_t xin = 16 * 6656, xo = 16 * 4096;
  std::vector<uint16_t> hx(xin), hxo(xo);
  for (auto &v : hx)
    v = to_bf16(nd(rng));
  for (auto &v : hxo)
    v = to_bf16(nd(rng));
  bf16 *dx, *dxo;
  CK(cudaMalloc(&dx, xin * 2));
  CK(cudaMalloc(&dxo, xo * 2));
  bf16 *outs[2][NM];
  for (int r = 0; r < 2; r++)
    for (int i = 0; i < NM; i++)
      CK(cudaMalloc(&outs[r][i], size_t(16) * MS[i] * 2));
  float *ref_buf;
  CK(cudaMalloc(&ref_buf, 32 << 20));

  auto run_ref = [&](int c, bf16 **out) {
    for (int i = 0; i < NM; i++)
      ref::gemm4_n16(ref_buf, W(i, c), S(i, c), mats[i].global,
                     i == O ? dxo : dx, out[i], MS[i], KS[i]);
  };
  auto mat = [&](int i, int c, bf16 **out) {
    return W16Matrix{W(i, c), S(i, c), mats[i].global, out[i]};
  };
  auto buf = (float *)ctx->workspace;

  struct Variant {
    std::string name;
    std::function<void(int, bf16 **)> run;
  };
  std::vector<Variant> variants;
  variants.push_back({"gl_gemm4_n16 x5 (fused reduce)", [&](int c, bf16 **out) {
                        for (int i = 0; i < NM; i++)
                          GL(gl_gemm4_n16(ctx, W(i, c), S(i, c), mats[i].global,
                                          i == O ? dxo : dx, out[i], MS[i], 16,
                                          KS[i]));
                      }});
  auto o_solo = [&](auto warps, int c, bf16 **out) {
    constexpr int Wp = decltype(warps)::value;
    w16_projection<6656, 4096, W16_O_SPLITS, 64, Wp>
        <<<dim3(6656 / (16 * Wp), W16_O_SPLITS), Wp * 32>>>(mat(O, c, out),
                                                             dxo, buf);
  };
  auto add_qkvg = [&](auto warps, auto kv_first, auto o_warps) {
    constexpr int Wp = decltype(warps)::value;
    constexpr bool KF = decltype(kv_first)::value;
    std::string name = "qkvg<" + std::to_string(Wp) + (KF ? ",kv first" : "") +
                       "> + O<" + std::to_string(decltype(o_warps)::value) +
                       ">";
    variants.push_back({name, [=, &mat, &o_solo](int c, bf16 **out) {
                          w16_qkvg<Wp, KF><<<W16Qkvg<Wp>::blocks, Wp * 32>>>(
                              mat(Q, c, out), mat(G, c, out), mat(K, c, out),
                              mat(V, c, out), dx, buf);
                          o_solo(o_warps, c, out);
                        }});
  };
  using std::integral_constant;
  using I2 = integral_constant<int, 2>;
  using I4 = integral_constant<int, 4>;
  using I8 = integral_constant<int, 8>;
  using T = std::true_type;
  using F = std::false_type;
  add_qkvg(I4{}, F{}, I2{});
  add_qkvg(I4{}, T{}, I2{});
  add_qkvg(I8{}, F{}, I2{});
  add_qkvg(I8{}, T{}, I2{});
  add_qkvg(I4{}, T{}, I4{});
  add_qkvg(I8{}, T{}, I4{});
  variants.push_back({"gl_qkvg_n16 + gl_gemm4_n16 O (server)",
                      [&](int c, bf16 **out) {
                        const void *w[4], *s[4];
                        float g[4];
                        void *o[4];
                        for (int i = 0; i < 4; i++) {
                          w[i] = W(i, c);
                          s[i] = S(i, c);
                          g[i] = mats[i].global;
                          o[i] = out[i];
                        }
                        GL(gl_qkvg_n16(ctx, w, s, g, dx, o));
                        GL(gl_gemm4_n16(ctx, W(O, c), S(O, c), mats[O].global,
                                        dxo, out[O], 6656, 16, 4096));
                      }});

  auto fetch = [&](bf16 **out) {
    std::vector<std::vector<uint16_t>> h(NM);
    CK(cudaDeviceSynchronize());
    for (int i = 0; i < NM; i++) {
      h[i].resize(size_t(16) * MS[i]);
      CK(cudaMemcpy(h[i].data(), out[i], h[i].size() * 2,
                    cudaMemcpyDeviceToHost));
    }
    return h;
  };
  auto upload = [&](int n, uint32_t seed) {
    std::mt19937 g(seed);
    std::vector<uint16_t> a = hx, b = hxo;
    for (size_t i = size_t(n) * 6656; i < a.size(); i++)
      a[i] = to_bf16(nd(g) * 50.f);
    for (size_t i = size_t(n) * 4096; i < b.size(); i++)
      b[i] = to_bf16(nd(g) * 50.f);
    CK(cudaMemcpy(dx, a.data(), xin * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dxo, b.data(), xo * 2, cudaMemcpyHostToDevice));
  };

  // Correctness: full 16-row equality with the reference for each row count
  // (padded rows hold garbage), equality of the valid rows with the clean
  // 16-row reference, and repeat runs on every weight copy.
  upload(16, 0);
  run_ref(0, outs[0]);
  auto clean = fetch(outs[0]);
  const char *names[NM] = {"q", "gate", "k", "v", "o"};
  bool ok = true;
  for (auto &v : variants) {
    int bad = 0;
    for (int n = 1; n <= 16 && !bad; n++) {
      upload(n, 100 + n);
      for (int c = 0; c < copies && !bad; c++) {
        run_ref(c, outs[0]);
        auto want = fetch(outs[0]);
        for (int rep = 0; rep < 2 && !bad; rep++) {
          for (int i = 0; i < NM; i++)
            CK(cudaMemset(outs[1][i], 0xff, size_t(16) * MS[i] * 2));
          v.run(c, outs[1]);
          auto got = fetch(outs[1]);
          for (int i = 0; i < NM && !bad; i++) {
            if (got[i] != want[i]) {
              printf("  %s: %s differs from reference at n=%d copy=%d rep=%d\n",
                     v.name.c_str(), names[i], n, c, rep);
              bad = 1;
            }
            if (c == 0 && memcmp(got[i].data(), clean[i].data(),
                                 size_t(n) * MS[i] * 2)) {
              printf("  %s: %s valid rows depend on padding at n=%d\n",
                     v.name.c_str(), names[i], n);
              bad = 1;
            }
          }
        }
      }
    }
    printf("%-42s %s\n", v.name.c_str(), bad ? "MISMATCH" : "bitwise equal");
    ok &= !bad;
  }
  if (!ok)
    return 1;

  // Timing: one layer's five projections, cycling through weight copies.
  auto time_us = [&](const std::function<void(int)> &fn) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    for (int i = 0; i < 2 * copies; i++)
      fn(i % copies);
    CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(a));
    for (int i = 0; i < iters; i++)
      fn(i % copies);
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    float ms;
    CK(cudaEventElapsedTime(&ms, a, b));
    return ms * 1e3f / iters;
  };
  double mb = 0;
  for (auto &m : mats)
    mb += (m.wbytes + m.sbytes) / 1e6;
  printf("\nper layer, Q+gate+K+V+O (%.1f MB weights+scales), %d iters:\n", mb,
         iters);
  float base = time_us([&](int c) { run_ref(c, outs[0]); });
  printf("  %-42s %7.2f us  %6.0f GB/s\n", "1fdbf5f (10 launches)", base,
         mb / base * 1e3);
  for (auto &v : variants) {
    float t = time_us([&](int c) { v.run(c, outs[1]); });
    printf("  %-42s %7.2f us  %6.0f GB/s  %.2fx\n", v.name.c_str(), t,
           mb / t * 1e3, base / t);
  }
  printf("\nQ+gate+K+V only:\n");
  float qb = time_us([&](int c) {
    for (int i = 0; i < O; i++)
      ref::gemm4_n16(ref_buf, W(i, c), S(i, c), mats[i].global, dx,
                     outs[0][i], MS[i], KS[i]);
  });
  printf("  %-42s %7.2f us\n", "1fdbf5f (8 launches)", qb);
  printf("O only:\n");
  float ob = time_us([&](int c) {
    ref::gemm4_n16(ref_buf, W(O, c), S(O, c), mats[O].global, dxo, outs[0][O],
                   6656, 4096);
  });
  float o2 = time_us([&](int c) { o_solo(I2{}, c, outs[1]); });
  float o4 = time_us([&](int c) { o_solo(I4{}, c, outs[1]); });
  printf("  %-42s %7.2f us\n  %-42s %7.2f us\n  %-42s %7.2f us\n",
         "1fdbf5f (2 launches)", ob, "w16_projection<2 warps>", o2,
         "w16_projection<4 warps>", o4);
  gl_destroy(ctx);
  return 0;
}

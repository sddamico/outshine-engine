// Checks the verification head against the kernel it replaced (d279f36) on
// every logit for 2..16 tokens, then times both.
// nvcc -std=c++17 -O3 -gencode arch=compute_120a,code=sm_120a \
//   tools/verify_head_bench.cu -lcublasLt -lcublas -o verify_head_bench
// ./verify_head_bench [reps]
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

namespace ref {
__device__ __forceinline__ void sync_pair(int barrier_id) {
  asm volatile("bar.sync %0, 64;\n" : : "r"(barrier_id) : "memory");
}
// Each pair of warps works on four vocabulary rows. The order 0,2,1,3
// reproduces the single-token reduction across the eight original warps.
// All pairs reuse the same transposed activations for each 64-column slice.
template <int N_MAX, int M_PASSES>
__global__ void __launch_bounds__(512, N_MAX <= 8 ? 2 : 1)
    gemv4_rows(const uint8_t *__restrict__ w,
               const uint8_t *__restrict__ scales, float global,
               const bf16 *__restrict__ x, bf16 *__restrict__ out, int rows,
               int width, int n) {
  constexpr int K_WIDTH = 6656;
  constexpr int K_ITERS = 26;
  constexpr int W_ROW_BYTES = 3328;
  constexpr int S_ROW_BYTES = 416;
  constexpr int WARP_PAIRS = 8;
  constexpr int CHUNK_I = 8;
  constexpr int ROWS_PER_CTA = WARP_PAIRS * M_PASSES * head_tile;
  constexpr int SLOT_W = (N_MAX == 4) ? 4 : 8;
  constexpr int N_GROUPS = N_MAX / SLOT_W;

  extern __shared__ __align__(16) uint8_t smem[];
  auto xs = reinterpret_cast<uint16_t (*)[N_GROUPS][64][SLOT_W]>(smem);
  size_t xs_bytes = sizeof(uint16_t) * K_ITERS * N_GROUPS * 64 * SLOT_W;
  auto scratch = reinterpret_cast<float (*)[N_MAX][4]>(smem + xs_bytes);
  size_t scratch_bytes = sizeof(float) * ROWS_PER_CTA * N_MAX * 4;
  auto w_stage = reinterpret_cast<uint8_t (*)[2][head_tile][CHUNK_I][32]>(
      smem + xs_bytes + scratch_bytes);

  const int tid = threadIdx.x;
  const int pair_id = tid >> 6;
  const int local_tid = tid & 63;
  const int sub_warp = local_tid >> 5;
  const int lane = local_tid & 31;
  const int row_base = blockIdx.x * ROWS_PER_CTA;

  const int cp_half = local_tid & 1;
  const int cp_di = (local_tid >> 1) & 7;
  const int cp_ri = local_tid >> 4;
  const int byte_idx = local_tid >> 1;
  const int scale_off = local_tid >> 4;
  const int nib_shift = (local_tid & 1) * 4;
  const int nib_shift_hi = 4 - nib_shift;
  const int barrier_id = pair_id + 1;

  constexpr int pair_order[4] = {0, 2, 1, 3};

  for (int p_idx = 0; p_idx < 4; ++p_idx) {
    const int pair = pair_order[p_idx];

    // Cooperatively load and transpose x for this 64-column pair into SMEM.
    constexpr int TOTAL_X_U4 = K_ITERS * N_MAX * 8;
    for (int idx = tid; idx < TOTAL_X_U4; idx += 512) {
      int c_grp = idx & 7;
      int ir = idx >> 3;
      int i = ir / N_MAX;
      int r = ir - i * N_MAX;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (r < n) {
        v = *reinterpret_cast<const uint4 *>(x + size_t(r) * K_WIDTH + i * 256 +
                                             pair * 64 + c_grp * 8);
      }
      const uint16_t *h = reinterpret_cast<const uint16_t *>(&v);
      int grp = r / SLOT_W;
      int slot = r - grp * SLOT_W;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        int k_rot = (k + c_grp) & 7;
        xs[i][grp][c_grp * 8 + k_rot][slot] = h[k_rot];
      }
    }
    __syncthreads();

#pragma unroll
    for (int pass = 0; pass < M_PASSES; ++pass) {
      const int row_local0 = (pair_id * M_PASSES + pass) * head_tile;
      const int r0 = row_base + row_local0;
      if (r0 < rows) {
        const uint8_t *w_cp_base =
            w + size_t(r0 + cp_ri) * W_ROW_BYTES + pair * 32 + cp_half * 16;
        const uint8_t *s_row[head_tile];
#pragma unroll
        for (int ri = 0; ri < head_tile; ++ri)
          s_row[ri] =
              scales + size_t(r0 + ri) * S_ROW_BYTES + pair * 4 + scale_off;

        float acc[head_tile][N_MAX] = {};

        // Prefetch chunk 0 (i = 0..7).
        cp_async_cg_16(&w_stage[pair_id][0][cp_ri][cp_di][cp_half * 16],
                       w_cp_base + cp_di * 128);
        cp_async_commit();

        for (int chunk = 0; chunk < 4; ++chunk) {
          const int i0 = chunk * CHUNK_I;
          const int cur = chunk & 1;
          const int nxt = cur ^ 1;
          if (chunk < 3) {
            const int i_next = (chunk + 1) * CHUNK_I + cp_di;
            if (i_next < K_ITERS) {
              cp_async_cg_16(&w_stage[pair_id][nxt][cp_ri][cp_di][cp_half * 16],
                             w_cp_base + i_next * 128);
            }
            cp_async_commit();
            cp_async_wait<1>();
          } else {
            cp_async_wait<0>();
          }
          sync_pair(barrier_id);

          const int di_end = (chunk < 3) ? CHUNK_I : (K_ITERS - 3 * CHUNK_I);
          for (int di = 0; di < di_end; ++di) {
            const int i = i0 + di;
            uint32_t b0 = w_stage[pair_id][cur][0][di][byte_idx];
            uint32_t b1 = w_stage[pair_id][cur][1][di][byte_idx];
            uint32_t b2 = w_stage[pair_id][cur][2][di][byte_idx];
            uint32_t b3 = w_stage[pair_id][cur][3][di][byte_idx];
            uint32_t s0 = __ldg(s_row[0] + i * 16);
            uint32_t s1 = __ldg(s_row[1] + i * 16);
            uint32_t s2 = __ldg(s_row[2] + i * 16);
            uint32_t s3 = __ldg(s_row[3] + i * 16);

            uint32_t nib01 =
                ((b0 >> nib_shift) & 0x0fu) | ((b1 << nib_shift_hi) & 0xf0u);
            uint32_t nib23 =
                ((b2 >> nib_shift) & 0x0fu) | ((b3 << nib_shift_hi) & 0xf0u);
            uint32_t sc01 = __byte_perm(s0, s1, 0x0040);
            uint32_t sc23 = __byte_perm(s2, s3, 0x0040);

            float weights[head_tile];
            decode_nvfp4_pair(nib01, sc01, global, weights[0], weights[1]);
            decode_nvfp4_pair(nib23, sc23, global, weights[2], weights[3]);

            if constexpr (N_MAX == 4) {
              uint2 xv = *reinterpret_cast<const uint2 *>(xs[i][0][local_tid]);
              uint32_t words[2] = {xv.x, xv.y};
#pragma unroll
              for (int w_i = 0; w_i < 2; ++w_i) {
                float v0 = __uint_as_float(words[w_i] << 16);
                float v1 = __uint_as_float(words[w_i] & 0xffff0000u);
#pragma unroll
                for (int ri = 0; ri < head_tile; ++ri) {
                  acc[ri][w_i * 2] += weights[ri] * v0;
                  acc[ri][w_i * 2 + 1] += weights[ri] * v1;
                }
              }
            } else {
#pragma unroll
              for (int g = 0; g < N_GROUPS; ++g) {
                uint4 xv =
                    *reinterpret_cast<const uint4 *>(xs[i][g][local_tid]);
                uint32_t words[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                for (int w_i = 0; w_i < 4; ++w_i) {
                  float v0 = __uint_as_float(words[w_i] << 16);
                  float v1 = __uint_as_float(words[w_i] & 0xffff0000u);
#pragma unroll
                  for (int ri = 0; ri < head_tile; ++ri) {
                    acc[ri][g * 8 + w_i * 2] += weights[ri] * v0;
                    acc[ri][g * 8 + w_i * 2 + 1] += weights[ri] * v1;
                  }
                }
              }
            }
          }
          // Both warps must finish reading before either reuses the slot.
          if (chunk < 3 || pass + 1 < M_PASSES)
            sync_pair(barrier_id);
        }

        // Exact single-token warp reduction and 8-warp tree accumulation.
#pragma unroll
        for (int ri = 0; ri < head_tile; ++ri) {
#pragma unroll
          for (int r = 0; r < N_MAX; ++r) {
            float v = acc[ri][r];
            for (int d = 16; d; d >>= 1)
              v += __shfl_down_sync(0xffffffff, v, d);
            if (lane == 0) {
              // Match sum_block's d=16 and d=8 additions with 0.f (normalizes
              // -0.f).
              v = __fadd_rn(v, 0.0f);
              float *sc = scratch[row_local0 + ri][r];
              if (p_idx == 0) {
                sc[sub_warp] = v;
              } else if (p_idx == 1) {
                sc[sub_warp] = sc[sub_warp] + v;
              } else if (p_idx == 2) {
                sc[2 + sub_warp] = v;
              } else {
                float a_hi = sc[2 + sub_warp] + v;
                sc[2 + sub_warp] = sc[sub_warp] + a_hi;
              }
            }
          }
        }
      }
    }
    __syncthreads();
  }

  // Coalesced final reduction (b0 + b1) and BF16 output store.
  const int total_out = ROWS_PER_CTA * n;
  for (int k = tid; k < total_out; k += 512) {
    int r = k / ROWS_PER_CTA;
    int row_local = k - r * ROWS_PER_CTA;
    int row_global = row_base + row_local;
    if (row_global < rows) {
      out[size_t(r) * rows + row_global] =
          bf16(scratch[row_local][r][2] + scratch[row_local][r][3]);
    }
  }
}

template <int N_MAX, int M_PASSES>
static int launch_gemv4_rows(const uint8_t *w, const uint8_t *scales,
                             float global, const bf16 *x, bf16 *out, int rows,
                             int width, int n) {
  constexpr int K_ITERS = 26;
  constexpr int WARP_PAIRS = 8;
  constexpr int CHUNK_I = 8;
  constexpr int ROWS_PER_CTA = WARP_PAIRS * M_PASSES * head_tile;
  constexpr int SLOT_W = (N_MAX == 4) ? 4 : 8;
  constexpr int N_GROUPS = N_MAX / SLOT_W;
  constexpr size_t smem_bytes =
      sizeof(uint16_t) * K_ITERS * N_GROUPS * 64 * SLOT_W +
      sizeof(float) * ROWS_PER_CTA * N_MAX * 4 +
      sizeof(uint8_t) * WARP_PAIRS * 2 * head_tile * CHUNK_I * 32;
  static thread_local bool configured = false;
  if (!configured && smem_bytes > 49152) {
    CU(cudaFuncSetAttribute(gemv4_rows<N_MAX, M_PASSES>,
                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                            static_cast<int>(smem_bytes)));
    configured = true;
  }
  int grid = (rows + ROWS_PER_CTA - 1) / ROWS_PER_CTA;
  gemv4_rows<N_MAX, M_PASSES>
      <<<grid, 512, smem_bytes>>>(w, scales, global, x, out, rows, width, n);
  CU(cudaGetLastError());
  return 0;
}

static int run(const uint8_t *w, const uint8_t *s, float g, const bf16 *x,
               bf16 *out, int rows, int n) {
  if (n <= 4)
    return launch_gemv4_rows<4, 1>(w, s, g, x, out, rows, 6656, n);
  if (n <= 8)
    return launch_gemv4_rows<8, 1>(w, s, g, x, out, rows, 6656, n);
  return launch_gemv4_rows<16, 2>(w, s, g, x, out, rows, 6656, n);
}
} // namespace ref

template <int R, int WARPS, int CI, int STAGES>
static int variant(Context *ctx, const uint8_t *w, const uint8_t *s, float g, const bf16 *x,
                   bf16 *out, int rows, int n) {
  using namespace verify_head;
  if (n <= 4)
    return launch<4, R, WARPS, CI, STAGES>(w, s, g, x, out, rows, n, (float *)ctx->workspace);
  if (n <= 8)
    return launch<8, R, WARPS, CI, STAGES>(w, s, g, x, out, rows, n, (float *)ctx->workspace);
  if (n <= 12)
    return launch<12, R, WARPS, CI, STAGES>(w, s, g, x, out, rows, n, (float *)ctx->workspace);
  return launch<16, R, WARPS, CI, STAGES>(w, s, g, x, out, rows, n, (float *)ctx->workspace);
}

using Run = int (*)(Context *, const uint8_t *, const uint8_t *, float, const bf16 *,
                    bf16 *, int, int);
struct Candidate {
  const char *name;
  Run run;
  bool cached = false;
};

static uint16_t to_bf16(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  return uint16_t((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

int main(int argc, char **argv) {
  Context *ctx = nullptr;
  if (gl_init(&ctx)) return 1;
  int reps = argc > 1 ? atoi(argv[1]) : 20;
  constexpr int width = 6656, vocab = 202048;
  // The first entry is what gl_greedy_rows dispatches.
  Candidate candidates[] = {
      {"engine", nullptr},
      {"cached", nullptr, true},
      {"r4w16c2s8", variant<4, 16, 2, 8>},
      {"r4w16c2s12", variant<4, 16, 2, 12>},
      {"r4w16c13s2", variant<4, 16, 13, 2>},
      {"r4w8c2s8", variant<4, 8, 2, 8>},
      {"r8w8c2s8", variant<8, 8, 2, 8>},
      {"r8w8c13s2", variant<8, 8, 13, 2>},
  };
  std::mt19937 rng(1234);
  // E4M3 scale codes between 2^-3 and 2^4, both signs, no NaN.
  std::vector<uint8_t> scale_codes;
  for (int b = 0; b < 256; b++) {
    int e = (b >> 3) & 15;
    if ((b & 127) != 127 && e >= 4 && e <= 11)
      scale_codes.push_back(b);
  }
  size_t wbytes = size_t(vocab) * width / 2, sbytes = size_t(vocab) * width / 16;
  std::vector<uint8_t> hw(wbytes), hs(sbytes);
  for (auto &b : hw)
    b = rng();
  for (auto &b : hs)
    b = scale_codes[rng() % scale_codes.size()];
  // Signed zeros in the activations exercise the -0.f normalization.
  std::vector<uint16_t> hx(size_t(verify_rows) * width);
  std::normal_distribution<float> nd(0, 1);
  for (auto &v : hx) {
    uint32_t r = rng() % 64;
    v = r == 0 ? 0x0000 : r == 1 ? 0x8000 : to_bf16(nd(rng));
  }
  float global = 3.1f / (448 * 6);
  uint8_t *dw, *ds, *packed;
  bf16 *dx, *dref, *dout;
  int *dids;
  CK(cudaMalloc(&dw, wbytes));
  CK(cudaMalloc(&packed, gl_verify_head_bytes(vocab)));
  CK(cudaMalloc(&ds, sbytes));
  CK(cudaMalloc(&dx, hx.size() * 2));
  CK(cudaMalloc(&dref, size_t(verify_rows) * vocab * 2));
  CK(cudaMalloc(&dout, size_t(verify_rows) * vocab * 2));
  CK(cudaMalloc(&dids, verify_rows * 4));
  CK(cudaMemcpy(dw, hw.data(), wbytes, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(ds, hs.data(), sbytes, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));

  if (gl_pack_verify_head(dw, ds, vocab, packed))
    printf("pack: %s\n", gl_error()), exit(1);
  auto launch = [&](const Candidate &c, bf16 *out, int rows, int n) {
    int rc;
    if (c.cached && n >= 13)
      rc = gl_verify_packed(ctx, packed, global, dx, out, dids, rows, n);
    else if (c.run)
      rc = c.run(ctx, dw, ds, global, dx, out, rows, n);
    else
      rc = gl_greedy_rows(ctx, dw, ds, global, dx, out, dids, rows, width, n);
    if (rc)
      printf("%s: %s\n", c.name, gl_error()), exit(1);
  };

  // Full vocabulary, a partial last tile and a single tile.
  int shapes[] = {vocab, 64 * 64 + 4, 4};
  long long failures = 0;
  std::vector<uint16_t> want(size_t(verify_rows) * vocab),
      got(size_t(verify_rows) * vocab);
  for (int rows : shapes) {
    for (int n = 2; n <= verify_rows; n++) {
      size_t count = size_t(n) * rows;
      // Different fill bytes expose any logit a kernel leaves unwritten.
      CK(cudaMemset(dref, 0x11, count * 2));
      if (ref::run(dw, ds, global, dx, dref, rows, n))
        printf("ref: %s\n", gl_error()), exit(1);
      CK(cudaMemcpy(want.data(), dref, count * 2, cudaMemcpyDeviceToHost));
      for (auto &c : candidates) {
        CK(cudaMemset(dout, 0x22, count * 2));
        launch(c, dout, rows, n);
        CK(cudaMemcpy(got.data(), dout, count * 2, cudaMemcpyDeviceToHost));
        long long bad = 0;
        size_t first = 0;
        for (size_t k = 0; k < count; k++)
          if (got[k] != want[k] && !bad++)
            first = k;
        if (bad) {
          printf("MISMATCH %-11s rows %6d n %2d: %lld of %zu, first token %zu "
                 "row %zu got %04x want %04x\n",
                 c.name, rows, n, bad, count, first / rows, first % rows,
                 got[first], want[first]);
          failures += bad;
        }
      }
    }
    printf("checked rows %d for n = 2..%d\n", rows, verify_rows);
  }
  printf("%s: %lld mismatched logits\n", failures ? "FAIL" : "PASS", failures);
  if (failures)
    return 1;

  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  auto time_ms = [&](auto &&fn) {
    for (int i = 0; i < 3; i++)
      fn();
    CK(cudaEventRecord(a));
    for (int i = 0; i < reps; i++)
      fn();
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    float ms;
    CK(cudaEventElapsedTime(&ms, a, b));
    return ms / reps;
  };
  printf("\nms per call, %d x %d head, %d reps (engine and cached include argmax)\n",
         vocab, width, reps);
  printf("%3s %9s", "n", "d279f36");
  for (auto &c : candidates)
    printf(" %11s", c.name);
  printf("\n");
  for (int n : {16, 15, 13, 12, 9, 8, 5, 4, 2}) {
    printf("%3d %9.3f", n, time_ms([&] {
             ref::run(dw, ds, global, dx, dref, vocab, n);
           }));
    for (auto &c : candidates)
      printf(" %11.3f", time_ms([&] { launch(c, dout, vocab, n); }));
    printf("\n");
  }
  gl_destroy(ctx);
  return 0;
}

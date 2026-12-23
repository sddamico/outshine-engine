// Times 16-row verification attention (split-KV kernel plus combine) against
// the kernel it replaced, and checks every output and split partial is
// bit-identical, including partial blocks, sliding-ring wraparound, the
// unsplit short-prompt path and 64- and 1024-row prefill chunks.
//
// nvcc -std=c++17 -O3 -gencode arch=compute_120a,code=sm_120a \
//   tools/verify_attention_bench.cu -lcublasLt -lcublas -o
//   verify_attention_bench
// ./verify_attention_bench [cached tokens...]   (default 152 536 1024 2304)
//
// "hot" repeats one layer back to back, so its KV stays in L2. "cold" writes
// a buffer larger than L2 before each timed launch, as the 51 other layers'
// weights would between two visits to a layer's cache in a verify pass.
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

// The kernel as of 071a578, renamed, so the comparison does not depend on
// building two revisions.
constexpr int REF_DIM = 128, REF_ROWS = 64, REF_KEYS = 32, REF_THREADS = 256;
constexpr int REF_PAD = REF_DIM + 8, REF_SPAD = REF_KEYS + 4;
template <bool Split>
__global__ void __launch_bounds__(REF_THREADS)
    reference_attention(const bf16 *q, const bf16 *k, const bf16 *v,
                        const bf16 *kc, const bf16 *vc, bf16 *out, int pos,
                        int rows, int capacity, int qheads, int kvheads,
                        float *ml, float *partial) {
  using namespace nvcuda;
  __shared__ __align__(32) bf16 qs[REF_ROWS * REF_PAD];
  __shared__ __align__(32) bf16 ks[REF_KEYS * REF_PAD];
  __shared__ __align__(32) bf16 vs[REF_KEYS * REF_PAD];
  __shared__ __align__(32) float ss[REF_ROWS * REF_SPAD];
  int group = qheads / kvheads, tokens = REF_ROWS / group;
  int kh = blockIdx.y, first = blockIdx.x * tokens, tid = threadIdx.x;
  int width = kvheads * REF_DIM, warp = tid / 32;
  for (int e = tid; e < REF_ROWS * REF_DIM / 8; e += REF_THREADS) {
    int r = e / (REF_DIM / 8), c = e % (REF_DIM / 8) * 8;
    int token = first + r / group, head = kh * group + r % group;
    uint4 value = make_uint4(0, 0, 0, 0);
    if (token < rows)
      value =
          *(const uint4 *)(q + (size_t(token) * qheads + head) * REF_DIM + c);
    *(uint4 *)(qs + r * REF_PAD + c) = value;
  }
  int r = tid / 4, part = tid % 4, token = first + r / group;
  int head = kh * group + r % group, query = pos + token;
  bool active = token < rows;
  float maximum = -INFINITY, denom = 0, acc[32];
  for (float &i : acc)
    i = 0;
  int last = pos + min(first + tokens, rows) - 1;
  int begin = max(0, pos + first - capacity + 1);
  if constexpr (Split) {
    int tiles = (last - begin + REF_KEYS) / REF_KEYS;
    int end = begin + REF_KEYS * ((blockIdx.z + 1) * tiles / gridDim.z);
    begin += REF_KEYS * (blockIdx.z * tiles / gridDim.z);
    last = min(last, end - 1);
  }
  float scale = rsqrtf(float(REF_DIM));
  for (int base = begin; base <= last; base += REF_KEYS) {
    __syncthreads();
    for (int e = tid; e < REF_KEYS * REF_DIM / 8; e += REF_THREADS) {
      int j = e / (REF_DIM / 8), c = e % (REF_DIM / 8) * 8, t = base + j;
      uint4 kv = make_uint4(0, 0, 0, 0), vv = kv;
      if (t <= last) {
        size_t offset = kh * REF_DIM + c;
        if (t >= pos) {
          offset += size_t(t - pos) * width;
          kv = *(const uint4 *)(k + offset);
          vv = *(const uint4 *)(v + offset);
        } else {
          offset += size_t(t % capacity) * width;
          kv = *(const uint4 *)(kc + offset);
          vv = *(const uint4 *)(vc + offset);
        }
      }
      *(uint4 *)(ks + j * REF_PAD + c) = kv;
      *(uint4 *)(vs + j * REF_PAD + c) = vv;
    }
    __syncthreads();
    {
      int row_tile = warp / 2, key_tile = warp % 2;
      wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> a;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> b;
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> s;
      wmma::fill_fragment(s, 0.f);
      for (int d = 0; d < REF_DIM; d += 16) {
        wmma::load_matrix_sync(a, qs + row_tile * 16 * REF_PAD + d, REF_PAD);
        wmma::load_matrix_sync(b, ks + key_tile * 16 * REF_PAD + d, REF_PAD);
        wmma::mma_sync(s, a, b, s);
      }
      wmma::store_matrix_sync(ss + row_tile * 16 * REF_SPAD + key_tile * 16, s,
                              REF_SPAD, wmma::mem_row_major);
    }
    __syncthreads();
    float score[REF_KEYS / 4], tile_max = -INFINITY;
    for (int i = 0; i < REF_KEYS / 4; i++) {
      int t = base + part * (REF_KEYS / 4) + i;
      bool valid = active && t <= query && t > query - capacity;
      score[i] = valid ? ss[r * REF_SPAD + part * (REF_KEYS / 4) + i] * scale
                       : -INFINITY;
      tile_max = fmaxf(tile_max, score[i]);
    }
    tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffff, tile_max, 1));
    tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffff, tile_max, 2));
    float next = fmaxf(maximum, tile_max);
    float old = next == -INFINITY ? 1.f : expf(maximum - next), sum = 0;
    for (int i = 0; i < REF_KEYS / 4; i++) {
      float weight = score[i] == -INFINITY ? 0.f : expf(score[i] - next);
      ss[r * REF_SPAD + part * (REF_KEYS / 4) + i] = weight;
      sum += weight;
    }
    sum += __shfl_xor_sync(0xffffffff, sum, 1);
    sum += __shfl_xor_sync(0xffffffff, sum, 2);
    denom = denom * old + sum;
    maximum = next;
    for (float &i : acc)
      i *= old;
    __syncwarp();
    for (int j = 0; j < REF_KEYS; j++) {
      float weight = ss[r * REF_SPAD + j];
      const auto *value = (const __nv_bfloat162 *)(vs + j * REF_PAD);
      for (int i = 0; i < 16; i++) {
        float2 pair = __bfloat1622float2(value[part + 4 * i]);
        acc[2 * i] += weight * pair.x;
        acc[2 * i + 1] += weight * pair.y;
      }
    }
  }
  if constexpr (Split) {
    if (!active)
      return;
    size_t index = (size_t(token) * qheads + head) * gridDim.z + blockIdx.z;
    if (part == 0) {
      // Decode's shared combine kernel uses base-2 exponentials.
      ml[index * 2] = maximum * 1.4426950408889634f;
      ml[index * 2 + 1] = denom;
    }
    auto *dst = (float2 *)(partial + index * REF_DIM);
    for (int i = 0; i < 16; ++i)
      dst[part + 4 * i] = make_float2(acc[2 * i], acc[2 * i + 1]);
  } else if (active) {
    auto *o =
        (__nv_bfloat162 *)(out + (size_t(token) * qheads + head) * REF_DIM);
    for (int i = 0; i < 16; i++)
      o[part + 4 * i] =
          __floats2bfloat162_rn(acc[2 * i] / denom, acc[2 * i + 1] / denom);
  }
}

constexpr int QHEADS = 32, KVHEADS = 2, DIM = 128, MAX_ROWS = 1024;
constexpr int SLIDING = 2048, FULL = 8192, SLIDING_LAYERS = 39,
              FULL_LAYERS = 13;

struct Inputs {
  bf16 *q, *k, *v, *kc, *vc, *gate;
};
struct Outputs {
  bf16 *out;
  float *workspace;
};

static int split_count(int pos, int capacity) {
  return std::min(32, std::min(pos, capacity) / 64);
}

static void run_reference(const Inputs &in, const Outputs &o, int pos, int rows,
                          int capacity) {
  int blocks = (rows + 3) / 4, splits = split_count(pos, capacity);
  if (rows <= 16 && splits > 1) {
    float *ml = o.workspace, *partial = ml + size_t(rows) * QHEADS * splits * 2;
    reference_attention<true><<<dim3(blocks, KVHEADS, splits), REF_THREADS>>>(
        in.q, in.k, in.v, in.kc, in.vc, o.out, pos, rows, capacity, QHEADS,
        KVHEADS, ml, partial);
    attention_combine<<<rows * QHEADS, DIM>>>(ml, partial, o.out, splits,
                                              in.gate);
  } else {
    reference_attention<false><<<dim3(blocks, KVHEADS), REF_THREADS>>>(
        in.q, in.k, in.v, in.kc, in.vc, o.out, pos, rows, capacity, QHEADS,
        KVHEADS, nullptr, nullptr);
  }
}

// divisions 0 takes the engine's own choice through gl_prefill_attention.
static void run_candidate(Context *ctx, const Inputs &in, const Outputs &o,
                          int pos, int rows, int capacity, int divisions) {
  bool split = rows <= 16 && split_count(pos, capacity) > 1;
  if (divisions == 0) {
    void *saved = ctx->workspace;
    ctx->workspace = o.workspace;
    if (gl_prefill_attention(in.q, in.k, in.v, in.kc, in.vc, o.out, pos, rows,
                             capacity, capacity, QHEADS, KVHEADS, DIM, ctx,
                             split ? in.gate : nullptr)) {
      printf("gl_prefill_attention: %s\n", gl_error());
      exit(1);
    }
    ctx->workspace = saved;
    return;
  }
  int blocks = (rows + 3) / 4, splits = split_count(pos, capacity);
  if (rows <= 16 && splits > 1) {
    float *ml = o.workspace, *partial = ml + size_t(rows) * QHEADS * splits * 2;
    launch_prefill_attention<true>(dim3(blocks, KVHEADS, splits), divisions,
                                   in.q, in.k, in.v, in.kc, in.vc, o.out, pos,
                                   rows, capacity, capacity, QHEADS, KVHEADS,
                                   ml, partial, ChunkTree{});
    attention_combine<<<rows * QHEADS, DIM>>>(ml, partial, o.out, splits,
                                              in.gate);
  } else {
    launch_prefill_attention<false>(dim3(blocks, KVHEADS), divisions, in.q,
                                    in.k, in.v, in.kc, in.vc, o.out, pos, rows,
                                    capacity, capacity, QHEADS, KVHEADS,
                                    nullptr, nullptr, ChunkTree{});
  }
}

static bool same_bytes(const void *a, const void *b, size_t bytes) {
  std::vector<char> x(bytes), y(bytes);
  CK(cudaMemcpy(x.data(), a, bytes, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(y.data(), b, bytes, cudaMemcpyDeviceToHost));
  return !memcmp(x.data(), y.data(), bytes);
}

static void fill(bf16 *dst, size_t n, float sigma, std::mt19937 &rng) {
  std::normal_distribution<float> normal(0, sigma);
  std::vector<bf16> host(n);
  for (auto &x : host)
    x = __float2bfloat16(normal(rng));
  CK(cudaMemcpy(dst, host.data(), n * sizeof(bf16), cudaMemcpyHostToDevice));
}

int main(int argc, char **argv) {
  std::vector<int> lengths;
  for (int i = 1; i < argc; i++)
    lengths.push_back(atoi(argv[i]));
  if (lengths.empty())
    lengths = {152, 536, 1024, 2304};
  Context *ctx;
  if (gl_init(&ctx)) {
    printf("gl_init: %s\n", gl_error());
    return 1;
  }
  size_t width = size_t(KVHEADS) * DIM;
  Inputs in;
  CK(cudaMalloc(&in.q, size_t(MAX_ROWS) * QHEADS * DIM * sizeof(bf16)));
  CK(cudaMalloc(&in.k, MAX_ROWS * width * sizeof(bf16)));
  CK(cudaMalloc(&in.v, MAX_ROWS * width * sizeof(bf16)));
  CK(cudaMalloc(&in.kc, FULL * width * sizeof(bf16)));
  CK(cudaMalloc(&in.vc, FULL * width * sizeof(bf16)));
  // Query rows are RMS-normalized and scaled by 3.87 in the model, which
  // gives peaked softmax rows; keys are RMS-normalized.
  std::mt19937 rng(7);
  fill(in.q, size_t(MAX_ROWS) * QHEADS * DIM, 3.87f, rng);
  fill(in.k, MAX_ROWS * width, 1, rng);
  fill(in.v, MAX_ROWS * width, 1, rng);
  fill(in.kc, FULL * width, 1, rng);
  fill(in.vc, FULL * width, 1, rng);
  CK(cudaMalloc(&in.gate, size_t(16) * QHEADS * DIM * sizeof(bf16)));
  fill(in.gate, size_t(16) * QHEADS * DIM, 1, rng);
  Outputs ref, cand;
  size_t out_bytes = size_t(MAX_ROWS) * QHEADS * DIM * sizeof(bf16);
  size_t ws_bytes = ctx->workspace_bytes;
  for (Outputs *o : {&ref, &cand}) {
    CK(cudaMalloc(&o->out, out_bytes));
    CK(cudaMalloc(&o->workspace, ws_bytes));
  }

  // Correctness: every (pos, rows, capacity) case through the reference, the
  // engine's choice and each forced division.
  struct Case {
    int pos, rows, capacity;
  };
  std::vector<Case> cases;
  for (int length : lengths)
    for (int capacity : {SLIDING, FULL})
      for (int rows : {16, 15, 9, 4, 1})
        cases.push_back({length, rows, capacity});
  for (Case c : std::vector<Case>{{2040, 16, SLIDING},
                                  {2047, 16, SLIDING},
                                  {4090, 13, SLIDING},
                                  {6000, 16, SLIDING},
                                  {8176, 16, FULL},
                                  {100, 16, SLIDING},
                                  {127, 7, FULL},
                                  {0, 16, SLIDING},
                                  {0, 64, SLIDING},
                                  {1500, 64, SLIDING},
                                  {0, 1024, SLIDING},
                                  {1500, 1024, SLIDING},
                                  {3000, 1000, SLIDING}})
    cases.push_back(c);
  // Cover each compiled combine size and both sides of the ring boundary.
  for (int splits = 2; splits <= 17; ++splits)
    cases.push_back({64 * splits + 31, 16, FULL});
  cases.push_back({SLIDING - 16, 16, SLIDING});
  cases.push_back({SLIDING - 15, 16, SLIDING});
  int failures = 0;
  for (Case c : cases) {
    int splits = split_count(c.pos, c.capacity);
    bool split = c.rows <= 16 && splits > 1;
    size_t out_n = size_t(c.rows) * QHEADS * DIM * sizeof(bf16);
    size_t ml_n = size_t(c.rows) * QHEADS * splits * 2 * sizeof(float);
    size_t partial_n = size_t(c.rows) * QHEADS * splits * DIM * sizeof(float);
    CK(cudaMemset(ref.out, 0xff, out_n));
    run_reference(in, ref, c.pos, c.rows, c.capacity);
    for (int divisions : {0, 1, 2, 4}) {
      if (divisions > 1 && c.rows > 16)
        continue;
      CK(cudaMemset(cand.out, 0xff, out_n));
      if (split)
        CK(cudaMemset(cand.workspace, 0xff, ml_n + partial_n));
      run_candidate(ctx, in, cand, c.pos, c.rows, c.capacity, divisions);
      CK(cudaDeviceSynchronize());
      bool ok = same_bytes(ref.out, cand.out, out_n);
      if (split)
        ok = ok && same_bytes(ref.workspace, cand.workspace, ml_n + partial_n);
      if (!ok) {
        failures++;
        printf("MISMATCH pos %d rows %d capacity %d divisions %d\n", c.pos,
               c.rows, c.capacity, divisions);
      }
    }
  }
  printf("%zu cases: %s\n\n", cases.size(),
         failures ? "DIFFERENT" : "bit-identical outputs and split partials");

  // Timing: 16 rows, attention plus combine, as in one verify layer.
  size_t flush_bytes = 256 << 20;
  void *flush;
  CK(cudaMalloc(&flush, flush_bytes));
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  auto hot = [&](auto launch) {
    for (int i = 0; i < 20; i++)
      launch();
    CK(cudaEventRecord(a));
    for (int i = 0; i < 500; i++)
      launch();
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    float ms;
    CK(cudaEventElapsedTime(&ms, a, b));
    return ms * 1000 / 500;
  };
  auto cold = [&](auto launch) {
    std::vector<float> samples;
    for (int i = 0; i < 60; i++) {
      CK(cudaMemsetAsync(flush, i, flush_bytes));
      CK(cudaEventRecord(a));
      launch();
      CK(cudaEventRecord(b));
      CK(cudaEventSynchronize(b));
      float ms;
      CK(cudaEventElapsedTime(&ms, a, b));
      if (i >= 10)
        samples.push_back(ms * 1000);
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
  };
  const char *names[] = {"before", "after", "64 rows", "32 rows", "16 rows"};
  printf("16-row verify attention + combine, microseconds per layer\n");
  printf("%6s %8s %6s %5s | %8s %8s %8s %8s %8s | %7s %7s\n", "tokens",
         "capacity", "splits", "mode", names[0], names[1], names[2], names[3],
         names[4], "speedup", "chosen");
  for (int length : lengths) {
    float pass[2][2] = {};
    for (int capacity : {SLIDING, FULL}) {
      int splits = split_count(length, capacity), blocks = 4;
      int chosen = attention_divisions(blocks * KVHEADS * std::max(splits, 1),
                                       16, ctx->sms);
      for (int mode = 0; mode < 2; mode++) {
        float t[5];
        for (int v = 0; v < 5; v++) {
          auto launch = [&] {
            if (v == 0)
              run_reference(in, ref, length, 16, capacity);
            else
              run_candidate(ctx, in, cand, length, 16, capacity,
                            v == 1 ? 0 : 1 << (v - 2));
          };
          t[v] = mode ? cold(launch) : hot(launch);
        }
        CK(cudaGetLastError());
        int layers = capacity == SLIDING ? SLIDING_LAYERS : FULL_LAYERS;
        pass[mode][0] += t[0] * layers;
        pass[mode][1] += t[1] * layers;
        printf("%6d %8d %6d %5s | %8.2f %8.2f %8.2f %8.2f %8.2f | %6.2fx %4d "
               "rows\n",
               length, capacity, splits, mode ? "cold" : "hot", t[0], t[1],
               t[2], t[3], t[4], t[0] / t[1], 64 / chosen);
      }
    }
    for (int mode = 0; mode < 2; mode++)
      printf("%6d  per verify pass (%d sliding + %d full layers, %s): %.1f -> "
             "%.1f us\n",
             length, SLIDING_LAYERS, FULL_LAYERS, mode ? "cold" : "hot",
             pass[mode][0], pass[mode][1]);
  }
  return failures ? 1 : 0;
}

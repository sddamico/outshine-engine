// Sweeps fused single-token decode attention variants (prepare_qk, cache
// append and attention in one launch) against c13194a's prepare_qk +
// attention_split + attention_combine, checking bit-identical outputs and
// cache rows, then times them alone and inside the decode layer chain
// post_norm -> project_attention -> attention -> O projection.
//
// nvcc -std=c++17 -O3 -gencode arch=compute_120a,code=sm_120a \
//   tools/decode_attention_bench.cu -lcublasLt -lcublas \
//   -o target/decode_attention_bench
// ./target/decode_attention_bench [--rotate] [positions...]
// --rotate cycles eight sets of weights and runs both residual norms
// so the timed chain sees successive layers instead of L2-resident weights.
//   (default: 1 100 152 256 384 536 600 768 1024 2047 4096)
#include "../kernels/engine.cu"
#include <algorithm>
#include <cstdlib>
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
#define GL(x)                                                                  \
  do {                                                                         \
    if (x) {                                                                   \
      printf("%s: %s\n", #x, gl_error());                                      \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

// Verbatim copies of c13194a's decode path, the bitwise reference.
namespace ref {
__global__ void prepare_qk(bf16 *q, bf16 *k, const bf16 *v, bf16 *kc, bf16 *vc,
                           int qh, int kvh, int pos, int capacity, float eps,
                           float theta, float multiplier) {
  int row = blockIdx.y, head = blockIdx.x, j = threadIdx.x;
  bool query = head < qh;
  int offset = query ? (row * qh + head) * 128 : (row * kvh + head - qh) * 128;
  bf16 *x = (query ? q : k) + offset;
  auto a = float(x[j]);
  float r = rsqrtf(sum_block(a * a) / 128 + eps);
  __shared__ float normalized[128];
  // Both roundings are visible to the rotary embedding.
  normalized[j] = float(bf16(float(bf16(a * r)) * (query ? multiplier : 1.f)));
  __syncthreads();
  bf16 *dst = x;
  if (!query && capacity) {
    int slot = (pos % capacity * kvh + head - qh) * 128;
    vc[slot + j] = v[offset + j];
    dst = kc + slot;
  }
  if (j < 64) {
    float angle =
        theta > 0 ? (pos + row) * powf(theta, -float(2 * j) / 128) : 0;
    float co = float(bf16(cosf(angle))), si = float(bf16(sinf(angle)));
    float lo = normalized[j], hi = normalized[j + 64];
    dst[j] = bf16(lo * co - hi * si);
    dst[j + 64] = bf16(hi * co + lo * si);
  }
}
__device__ void load16(const bf16 *p, float *out) {
  uint4 raw[2] = {reinterpret_cast<const uint4 *>(p)[0],
                  reinterpret_cast<const uint4 *>(p)[1]};
  const bf16 *h = reinterpret_cast<const bf16 *>(raw);
#pragma unroll
  for (int i = 0; i < 16; i++)
    out[i] = float(h[i]);
}
__device__ inline bf16 gated_attention_ref(bf16 x, const bf16 *gate,
                                           int offset) {
  if (!gate)
    return x;
  return {float(x) * float(bf16(1.f / (1.f + expf(-float(gate[offset])))))};
}
__global__ void __launch_bounds__(128)
    attention_split(const bf16 *q, const bf16 *kc, const bf16 *vc, bf16 *out,
                    float *partial_ml, float *partial_acc, AttentionPlan plan,
                    int capacity, int qheads, int kvheads, const bf16 *gate) {
  constexpr int dim = attention_dim;
  __shared__ float stream_m[attention_streams], stream_l[attention_streams],
      stream_acc[attention_streams][dim];
  int head = blockIdx.x, split = blockIdx.y, kh = head / (qheads / kvheads);
  int lane = threadIdx.x % 32, slot = lane / 8, part = lane % 8,
      stream = threadIdx.x / 32 * 4 + slot;
  unsigned mask = 0xffu << (slot * 8);
  float query[16], acc[16] = {}, m = -INFINITY, l = 0;
  load16(q + head * dim + part * 16, query);
  float scale = rsqrtf(float(dim)) * 1.4426950408889634f;
#pragma unroll
  for (float &i : query)
    i *= scale;
  int first = split * plan.chunk, last = min(plan.tokens, first + plan.chunk);
  for (int i = first + stream; i < last; i += attention_streams) {
    size_t row = size_t((plan.start + i) % capacity) * kvheads * dim +
                 kh * dim + part * 16;
    float key[16], value[16];
    load16(kc + row, key);
    load16(vc + row, value);
    float dot = 0;
#pragma unroll
    for (int d = 0; d < 16; d++)
      dot += query[d] * key[d];
    for (int delta = 4; delta; delta /= 2)
      dot += __shfl_xor_sync(mask, dot, delta);
    float next = fmaxf(m, dot), old = exp2f(m - next), p = exp2f(dot - next);
    l = l * old + p;
#pragma unroll
    for (int d = 0; d < 16; d++)
      acc[d] = acc[d] * old + p * value[d];
    m = next;
  }
  if (part == 0) {
    stream_m[stream] = m;
    stream_l[stream] = l;
  }
#pragma unroll
  for (int d = 0; d < 16; d++)
    stream_acc[stream][part * 16 + d] = acc[d];
  __syncthreads();
  int d = threadIdx.x;
  float block_m = -INFINITY;
  for (float s : stream_m)
    block_m = fmaxf(block_m, s);
  float block_l = 0, block_acc = 0;
  for (int s = 0; s < attention_streams; s++) {
    // Streams past the end of a short range saw no tokens.
    float w = stream_m[s] == -INFINITY ? 0.f : exp2f(stream_m[s] - block_m);
    block_l += stream_l[s] * w;
    block_acc += stream_acc[s][d] * w;
  }
  if (gridDim.y == 1) {
    out[head * dim + d] =
        gated_attention_ref(bf16(block_acc / block_l), gate, head * dim + d);
    return;
  }
  size_t index = size_t(head) * gridDim.y + split;
  partial_acc[index * dim + d] = block_acc;
  if (d == 0) {
    partial_ml[index * 2] = block_m;
    partial_ml[index * 2 + 1] = block_l;
  }
}
__global__ void attention_combine(const float *partial_ml,
                                  const float *partial_acc, bf16 *out,
                                  int splits, const bf16 *gate = nullptr) {
  release_dependents();
  constexpr int dim = attention_dim;
  int head = blockIdx.x, d = threadIdx.x;
  const float *ml = partial_ml + size_t(head) * splits * 2;
  const float *acc = partial_acc + size_t(head) * splits * dim;
  float m = -INFINITY;
  for (int s = 0; s < splits; s++)
    m = fmaxf(m, ml[s * 2]);
  float l = 0, a = 0;
  for (int s = 0; s < splits; s++) {
    float w = exp2f(ml[s * 2] - m);
    l += ml[s * 2 + 1] * w;
    a += acc[s * dim + d] * w;
  }
  out[head * dim + d] = gated_attention_ref(bf16(a / l), gate, head * dim + d);
}
__global__ void project_attention(const bf16 *x, Projection q, Projection gate,
                                  Projection k, Projection v) {
  int block = blockIdx.x;
  // Interleave the two short projections with the large ones in one grid.
  bool small = block >= 4096;
  int blocks = small ? 128 : 2048;
  Projection p = small ? (block < 4224 ? k : v) : (block < 2048 ? q : gate);
  gemv4_rows_warp<1, 26, 2>(block % blocks, p.w, p.scales, p.global * 0x1p36f,
                            x, p.out, blocks * 2);
}
} // namespace ref

struct Step {
  bf16 *q, *k, *v, *kc, *vc, *out, *gate;
  void *workspace;
  int pos, capacity, qh, kvh;
  float eps, theta, multiplier;
};

static void run_ref(const Step &s) {
  ref::prepare_qk<<<dim3(s.qh + s.kvh, 1), 128>>>(
      s.q, s.k, s.v, s.kc, s.vc, s.qh, s.kvh, s.pos, s.capacity, s.eps, s.theta,
      s.multiplier);
  AttentionPlan plan = attention_plan(s.pos, s.capacity);
  float *partial_ml = (float *)s.workspace,
        *partial_acc = partial_ml + size_t(s.qh) * plan.splits * 2;
  ref::attention_split<<<dim3(s.qh, plan.splits), 128>>>(
      s.q, s.kc, s.vc, s.out, partial_ml, partial_acc, plan, s.capacity, s.qh,
      s.kvh, s.gate);
  if (plan.splits > 1)
    ref::attention_combine<<<s.qh, attention_dim>>>(partial_ml, partial_acc,
                                                    s.out, plan.splits, s.gate);
}

static DecodeAttention args_of(const Step &s) {
  return decode_attention_args(s.q, s.k, s.v, s.kc, s.vc, s.out, s.workspace,
                               s.gate, s.pos, s.capacity, s.capacity, s.qh,
                               s.kvh, s.eps, s.theta, s.multiplier);
}

struct Variant {
  std::string name;
  // overlap: launch with programmatic dependent launch where the variant can.
  std::function<void(const Step &, bool)> run;
};

template <int G, int MAX_G, int MAX_FUSED, int PF>
static Variant fused(const char *name) {
  return {name, [](const Step &s, bool overlap) {
            CK((launch_attention<G, MAX_G, MAX_FUSED, PF, true>(args_of(s),
                                                                overlap)));
          }};
}

static std::vector<Variant> variants() {
  return {
      {"ref", [](const Step &s, bool) { run_ref(s); }},
      {"engine",
       [](const Step &s, bool) {
         GL(gl_decode_attention(s.q, s.k, s.v, s.kc, s.vc, s.out, s.workspace,
                                s.gate, s.pos, s.capacity, s.capacity, s.qh,
                                s.kvh, attention_dim, s.eps, s.theta,
                                s.multiplier));
       }},
      // c13194a's prepare_qk followed by the attention-only fused kernel.
      {"sep_fused",
       [](const Step &s, bool) {
         ref::prepare_qk<<<dim3(s.qh + s.kvh, 1), 128>>>(
             s.q, s.k, s.v, s.kc, s.vc, s.qh, s.kvh, s.pos, s.capacity, s.eps,
             s.theta, s.multiplier);
         GL(gl_attention(s.q, s.kc, s.vc, s.out, s.workspace, s.pos, s.capacity,
                         s.capacity, s.qh, s.kvh, attention_dim, s.gate));
       }},
      fused<1, 1, 7, 0>("g1_pf0"),
      fused<1, 1, 7, 1>("g1_pf1"),
      fused<1, 1, 7, 2>("g1_pf2"),
      fused<1, 1, 5, 2>("g1_f5"),
      fused<1, 1, 8, 2>("g1_f8"),
      fused<1, 1, 1, 2>("atomic"),
      fused<2, 4, 7, 0>("g2_pf0"),
      fused<2, 4, 7, 1>("g2_pf1"),
      fused<2, 4, 7, 2>("g2_pf2"),
      fused<2, 3, 7, 2>("g2_s3"),
      fused<2, 5, 7, 2>("g2_s5"),
  };
}

static void fill_normal(bf16 *dst, size_t n, float sigma, std::mt19937 &rng) {
  std::normal_distribution<float> normal(0.f, sigma);
  std::vector<bf16> host(n);
  for (auto &x : host)
    x = __float2bfloat16(normal(rng));
  CK(cudaMemcpy(dst, host.data(), n * sizeof(bf16), cudaMemcpyHostToDevice));
}

// Valid ring rows get random data; unwritten rows and the newest token's row
// hold NaN, so reading any of them from memory corrupts the output.
static void fill_ring(bf16 *kc, bf16 *vc, int pos, int capacity, int kvheads,
                      std::mt19937 &rng) {
  size_t row = size_t(kvheads) * attention_dim, total = capacity * row;
  std::vector<bf16> hk(total, __float2bfloat16(NAN)),
      hv(total, __float2bfloat16(NAN));
  std::normal_distribution<float> normal(0.f, 1.f);
  int start = std::max(0, pos - capacity + 1);
  for (int t = start; t < pos; t++) {
    size_t slot = size_t(t % capacity) * row;
    for (size_t e = 0; e < row; e++) {
      hk[slot + e] = __float2bfloat16(normal(rng));
      hv[slot + e] = __float2bfloat16(normal(rng));
    }
  }
  CK(cudaMemcpy(kc, hk.data(), total * sizeof(bf16), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(vc, hv.data(), total * sizeof(bf16), cudaMemcpyHostToDevice));
}

static bool same(const void *a, const void *b, size_t bytes) {
  std::vector<uint8_t> x(bytes), y(bytes);
  CK(cudaMemcpy(x.data(), a, bytes, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(y.data(), b, bytes, cudaMemcpyDeviceToHost));
  return x == y;
}

int main(int argc, char **argv) {
  std::vector<int> positions;
  bool rotate = argc > 1 && std::string(argv[1]) == "--rotate";
  for (int i = rotate ? 2 : 1; i < argc; i++)
    positions.push_back(atoi(argv[i]));
  if (positions.empty())
    positions = {1, 100, 152, 256, 384, 536, 600, 768, 1024, 2047, 4096};

  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  printf("Device: %s (SM %d.%d, %d SMs)\n", prop.name, prop.major, prop.minor,
         prop.multiProcessorCount);

  constexpr int MAX_QH = 32, MAX_KVH = 32, MAX_CAP = 32768;
  constexpr int SLIDING = 2048, FULL = 8192;
  size_t qn = size_t(MAX_QH) * attention_dim;
  size_t kvn = size_t(MAX_KVH) * attention_dim;
  size_t ringn = size_t(MAX_CAP) * MAX_KVH * attention_dim;
  size_t ws_bytes = gl_attention_workspace(MAX_QH);
  bf16 *q0, *k0, *v0, *kc0, *vc0, *gate;
  bf16 *q[2], *k[2], *v[2], *kc[2], *vc[2], *out[2];
  void *ws[2];
  // Prefill prepare_qk checks use nine rows.
  CK(cudaMalloc(&q0, qn * 2 * 9));
  CK(cudaMalloc(&k0, kvn * 2));
  CK(cudaMalloc(&v0, kvn * 2));
  CK(cudaMalloc(&kc0, ringn * 2));
  CK(cudaMalloc(&vc0, ringn * 2));
  CK(cudaMalloc(&gate, qn * 2));
  for (int i = 0; i < 2; i++) {
    CK(cudaMalloc(&q[i], qn * 2 * 9));
    CK(cudaMalloc(&k[i], kvn * 2));
    CK(cudaMalloc(&v[i], kvn * 2));
    CK(cudaMalloc(&kc[i], ringn * 2));
    CK(cudaMalloc(&vc[i], ringn * 2));
    CK(cudaMalloc(&out[i], qn * 2));
    CK(cudaMalloc(&ws[i], ws_bytes));
  }
  std::mt19937 rng(42);
  fill_normal(gate, qn, 1.5f, rng);
  auto vars = variants();

  struct Case {
    int pos, capacity, qh, kvh;
    float q_scale, theta;
  };
  std::vector<Case> cases = {
      {0, 5, 32, 2, 1.f, 1e6f},          {4, 5, 32, 2, 1.f, 1e6f},
      {5, 5, 32, 2, 1.f, 1e4f},          {11, 5, 32, 2, 1.f, 1e6f},
      {100, 17, 32, 2, 1.f, 1e6f},       {0, SLIDING, 32, 2, 1.f, 1e6f},
      {1, SLIDING, 32, 2, 1.f, 1e6f},    {7, SLIDING, 32, 2, 1.f, 0.f},
      {15, SLIDING, 32, 2, 1.f, 1e6f},   {16, SLIDING, 32, 2, 1.f, 1e6f},
      {127, SLIDING, 32, 2, 1.f, 1e6f},  {128, SLIDING, 32, 2, 1.f, 1e6f},
      {152, SLIDING, 32, 2, 1.f, 1e6f},  {255, SLIDING, 32, 2, 1.f, 1e4f},
      {256, SLIDING, 32, 2, 1.f, 1e6f},  {300, SLIDING, 32, 2, 3.f, 1e6f},
      {383, SLIDING, 32, 2, 1.f, 1e6f},  {384, SLIDING, 32, 2, 1.f, 1e6f},
      {511, SLIDING, 32, 2, 1.f, 1e6f},  {512, SLIDING, 32, 2, 1.f, 1e6f},
      {536, SLIDING, 32, 2, 1.f, 1e6f},  {600, SLIDING, 32, 2, 1.f, 0.f},
      {640, SLIDING, 32, 2, 1.f, 1e6f},  {767, SLIDING, 32, 2, 1.f, 1e6f},
      {768, SLIDING, 32, 2, 1.f, 1e6f},  {1023, SLIDING, 32, 2, 1.f, 1e6f},
      {1024, SLIDING, 32, 2, 1.f, 1e6f}, {2047, SLIDING, 32, 2, 1.f, 1e6f},
      {2048, SLIDING, 32, 2, 1.f, 1e6f}, {2049, SLIDING, 32, 2, 1.f, 1e6f},
      {3001, SLIDING, 32, 2, 3.f, 1e6f}, {8191, FULL, 32, 2, 1.f, 1e6f},
      {9500, FULL, 32, 2, 1.f, 1e6f},    {40000, MAX_CAP, 16, 2, 3.f, 1e6f},
      {536, SLIDING, 16, 2, 1.f, 1e6f},  {536, SLIDING, 32, 4, 1.f, 1e6f},
      {536, SLIDING, 32, 8, 1.f, 1e6f},  {536, SLIDING, 32, 32, 1.f, 1e6f},
      {536, SLIDING, 6, 2, 1.f, 1e6f},   {200, SLIDING, 6, 2, 1.f, 1e6f},
  };
  constexpr float eps = 1e-6f, multiplier = 3.87f;

  // Restores pristine inputs into slot i; returns a step over slot i.
  auto stage = [&](int i, const Case &c, const bf16 *g) {
    size_t ring = size_t(c.capacity) * c.kvh * attention_dim * 2;
    CK(cudaMemcpy(q[i], q0, qn * 2, cudaMemcpyDeviceToDevice));
    CK(cudaMemcpy(k[i], k0, kvn * 2, cudaMemcpyDeviceToDevice));
    CK(cudaMemcpy(v[i], v0, kvn * 2, cudaMemcpyDeviceToDevice));
    CK(cudaMemcpy(kc[i], kc0, ring, cudaMemcpyDeviceToDevice));
    CK(cudaMemcpy(vc[i], vc0, ring, cudaMemcpyDeviceToDevice));
    CK(cudaMemset(out[i], i ? 0x55 : 0xaa, qn * 2));
    CK(cudaMemset(ws[i], i ? 0x55 : 0xaa, ws_bytes));
    return Step{q[i],   k[i],      v[i],  kc[i],   vc[i],
                out[i], (bf16 *)g, ws[i], c.pos,   c.capacity,
                c.qh,   c.kvh,     eps,   c.theta, multiplier};
  };

  int failures = 0, checks = 0;
  for (const Case &c : cases) {
    fill_normal(q0, size_t(c.qh) * attention_dim, c.q_scale, rng);
    fill_normal(k0, size_t(c.kvh) * attention_dim, 1.f, rng);
    fill_normal(v0, size_t(c.kvh) * attention_dim, 1.f, rng);
    fill_ring(kc0, vc0, c.pos, c.capacity, c.kvh, rng);
    size_t out_n = size_t(c.qh) * attention_dim * 2;
    size_t ring = size_t(c.capacity) * c.kvh * attention_dim * 2;
    for (int gated = 0; gated < 2; gated++) {
      const bf16 *g = gated ? gate : nullptr;
      run_ref(stage(0, c, g));
      CK(cudaDeviceSynchronize());
      for (size_t vi = 1; vi < vars.size(); vi++) {
        vars[vi].run(stage(1, c, g), false);
        CK(cudaDeviceSynchronize());
        checks++;
        bool o = same(out[0], out[1], out_n), kk = same(kc[0], kc[1], ring),
             vv = same(vc[0], vc[1], ring);
        if (!(o && kk && vv)) {
          failures++;
          printf("MISMATCH %-10s pos=%d cap=%d qh=%d kvh=%d theta=%g gated=%d "
                 "out=%s kc=%s vc=%s\n",
                 vars[vi].name.c_str(), c.pos, c.capacity, c.qh, c.kvh, c.theta,
                 gated, o ? "ok" : "DIFF", kk ? "ok" : "DIFF",
                 vv ? "ok" : "DIFF");
        }
      }
    }
  }
  // The shared rounding helpers must leave prefill's prepare_qk unchanged.
  for (int pos : {0, 37, 5000}) {
    for (float theta : {0.f, 1e6f}) {
      constexpr int rows = 9, qh = 32, kvh = 2;
      fill_normal(q0, size_t(rows) * qh * attention_dim, 1.f, rng);
      fill_normal(k0, size_t(rows) * kvh * attention_dim, 1.f, rng);
      size_t nq = size_t(rows) * qh * attention_dim * 2,
             nk = size_t(rows) * kvh * attention_dim * 2;
      for (int i = 0; i < 2; i++) {
        CK(cudaMemcpy(q[i], q0, nq, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(k[i], k0, nk, cudaMemcpyDeviceToDevice));
      }
      ref::prepare_qk<<<dim3(qh + kvh, rows), 128>>>(
          q[0], k[0], nullptr, nullptr, nullptr, qh, kvh, pos, 0, eps, theta,
          multiplier);
      GL(gl_prepare_qk(q[1], k[1], nullptr, nullptr, nullptr, rows, qh, kvh,
                       pos, 0, eps, theta, multiplier));
      CK(cudaDeviceSynchronize());
      checks++;
      if (!same(q[0], q[1], nq) || !same(k[0], k[1], nk)) {
        failures++;
        printf("MISMATCH prefill prepare_qk pos=%d theta=%g\n", pos, theta);
      }
    }
  }
  printf("Bitwise verification: %d/%d checks %s\n\n", checks - failures, checks,
         failures ? "FAILED" : "passed");

  // Model decode shape: 32 query heads over 2 KV heads, gated.
  constexpr int QH = 32, KVH = 2, HIDDEN = 6656;
  fill_normal(q0, size_t(QH) * attention_dim, 1.f, rng);
  fill_normal(k0, size_t(KVH) * attention_dim, 1.f, rng);
  fill_normal(v0, size_t(KVH) * attention_dim, 1.f, rng);
  fill_normal(kc[1], size_t(FULL) * KVH * attention_dim, 1.f, rng);
  fill_normal(vc[1], size_t(FULL) * KVH * attention_dim, 1.f, rng);

  // Layer chain buffers: random NVFP4 weights, values irrelevant to timing.
  auto weights = [&](int rows, int width, Projection &p, bf16 *dst) {
    CK(cudaMalloc((void **)&p.w, size_t(rows) * width / 2));
    CK(cudaMalloc((void **)&p.scales, size_t(rows) * width / 16));
    CK(cudaMemset((void *)p.w, 0x21, size_t(rows) * width / 2));
    CK(cudaMemset((void *)p.scales, 0x30, size_t(rows) * width / 16));
    p.out = dst;
    p.global = 1e-3f;
  };
  struct Layer {
    Projection proj[4], o;
  };
  std::vector<Layer> layers(rotate ? 8 : 1);
  size_t layer = 0;
  bf16 *x, *normalized, *residual, *norm_w, *projected;
  CK(cudaMalloc(&x, HIDDEN * 2));
  CK(cudaMalloc(&normalized, HIDDEN * 2));
  CK(cudaMalloc(&residual, HIDDEN * 2));
  CK(cudaMalloc(&norm_w, HIDDEN * 2));
  CK(cudaMalloc(&projected, HIDDEN * 2));
  fill_normal(x, HIDDEN, 1.f, rng);
  fill_normal(normalized, HIDDEN, 1.f, rng);
  fill_normal(residual, HIDDEN, 1.f, rng);
  fill_normal(norm_w, HIDDEN, 0.1f, rng);
  for (auto &l : layers) {
    weights(QH * attention_dim, HIDDEN, l.proj[0], q[1]);
    weights(QH * attention_dim, HIDDEN, l.proj[1], gate);
    weights(KVH * attention_dim, HIDDEN, l.proj[2], k[1]);
    weights(KVH * attention_dim, HIDDEN, l.proj[3], v[1]);
    weights(HIDDEN, QH * attention_dim, l.o, projected);
  }
  CK(cudaMemset(projected, 0, HIDDEN * 2));

  size_t flush_bytes = 256 << 20;
  void *flush;
  CK(cudaMalloc(&flush, flush_bytes));
  cudaEvent_t ev_a, ev_b;
  CK(cudaEventCreate(&ev_a));
  CK(cudaEventCreate(&ev_b));
  auto hot = [&](const std::function<void()> &launch) {
    for (int i = 0; i < 50; i++)
      launch();
    CK(cudaEventRecord(ev_a));
    constexpr int n = 1000;
    for (int i = 0; i < n; i++)
      launch();
    CK(cudaEventRecord(ev_b));
    CK(cudaEventSynchronize(ev_b));
    float ms;
    CK(cudaEventElapsedTime(&ms, ev_a, ev_b));
    return ms * 1000.f / n;
  };
  auto cold = [&](const std::function<void()> &launch) {
    std::vector<float> samples;
    for (int i = 0; i < 70; i++) {
      CK(cudaMemsetAsync(flush, i, flush_bytes));
      CK(cudaEventRecord(ev_a));
      launch();
      CK(cudaEventRecord(ev_b));
      CK(cudaEventSynchronize(ev_b));
      float ms;
      CK(cudaEventElapsedTime(&ms, ev_a, ev_b));
      if (i >= 10)
        samples.push_back(ms * 1000.f);
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
  };
  auto post_norm = [&] {
    if (rotate)
      GL(gl_residual_norm(projected, norm_w, residual, 1, 1e-6f, norm_w,
                          normalized, 1e-6f));
    else
      GL(gl_post_norm(projected, norm_w, residual, 1, 1e-6f));
  };
  auto project = [&](bool released) {
    auto &proj = layers[layer].proj;
    if (released)
      GL(gl_project_attention(normalized, proj));
    else
      CK(launch_after(ref::project_attention, 4352, 64,
                      (const bf16 *)normalized, proj[0], proj[1], proj[2],
                      proj[3]));
  };
  auto output = [&] {
    auto &o = layers[layer].o;
    layer = (layer + 1) % layers.size();
    GL(gl_gemv4(o.w, o.scales, o.global, out[1], projected, HIDDEN,
                QH * attention_dim));
  };
  printf("Projection weight sets: %zu, fused residual norm: %s\n",
         layers.size(), rotate ? "yes" : "no");
  // Without attention, the chain's remainder for the effective-cost column.
  float base = hot([&] {
    post_norm();
    project(true);
    output();
  });

  printf("Times in us. alone: attention launches back to back without "
         "overlap. cold: alone after an L2 flush.\nchain: post_norm -> "
         "project_attention -> attention -> O per iteration (%.2f us without "
         "attention); eff = chain minus that.\n",
         base);
  printf("Variants other than ref/sep_fused launch with programmatic "
         "dependent launch in the chain. engine_norel uses c13194a's "
         "project_attention, which releases nothing early.\n\n");
  for (int pos : positions) {
    int cap = pos < SLIDING ? SLIDING : FULL;
    AttentionPlan plan = attention_plan(pos, cap);
    Step s{q[1], k[1], v[1], kc[1], vc[1], out[1], gate,      ws[1],
           pos,  cap,  QH,   KVH,   eps,   1e6f,   multiplier};
    CK(cudaMemcpy(q[1], q0, size_t(QH) * attention_dim * 2,
                  cudaMemcpyDeviceToDevice));
    printf("pos=%d splits=%d chunk=%d\n", pos, plan.splits, plan.chunk);
    printf("  %-12s %7s %7s %7s %7s\n", "variant", "alone", "cold", "chain",
           "eff");
    float ref_eff = 0, best_eff = 1e9;
    std::string best;
    auto row = [&](const std::string &name, const std::function<void()> &alone,
                   const std::function<void()> &chain) {
      float a = hot(alone), cl = cold(alone), ch = hot(chain), eff = ch - base;
      CK(cudaGetLastError());
      if (name == "ref")
        ref_eff = eff;
      else if (eff < best_eff) {
        best_eff = eff;
        best = name;
      }
      printf("  %-12s %7.2f %7.2f %7.2f %7.2f\n", name.c_str(), a, cl, ch, eff);
    };
    for (const Variant &var : vars) {
      bool engine = var.name == "engine", ref_path = var.name == "ref";
      row(
          var.name, [&] { var.run(s, false); },
          [&] {
            post_norm();
            project(!ref_path);
            var.run(s, !ref_path && !engine);
            output();
          });
    }
    row(
        "engine_norel", [&] { vars[1].run(s, false); },
        [&] {
          post_norm();
          project(false);
          vars[1].run(s, true);
          output();
        });
    printf("  best: %s eff %.2f us vs ref %.2f us (%.2fx)\n\n", best.c_str(),
           best_eff, ref_eff, ref_eff / best_eff);
  }
  return failures ? 1 : 0;
}

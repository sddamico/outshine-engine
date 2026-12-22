// Causal attention for prompt chunks, with both products on BF16 Tensor Cores.
//
// A block serves one KV head and `Warps` consecutive tokens. Warp w holds the
// 16 grouped heads of token w as the 16 rows of its MMAs, so every warp reads
// the same 64-key tiles and one load of the history feeds 16 * Warps rows. The
// K and V tiles take turns: one is copied in while the other is multiplied.
// Softmax runs online in base 2 on the score fragments, which already have the
// layout the weights need as the left operand of the value product.
//
// Key tiles are divided over `splits` blocks to fill the GPU's SMs. Each block
// publishes a maximum, a weight sum and a value sum per row, and
// attention_combine folds them.
constexpr int CA_DIM = 128, CA_HEADS = 16, CA_KV_HEADS = 2, CA_KEYS = 64;
constexpr int CA_VECS = CA_DIM / 8; // 16-byte vectors in a row
constexpr int CA_WARPS = 16;
constexpr size_t CA_WORKSPACE = size_t(128) << 20;
constexpr size_t CA_RECORD = (CA_DIM + 2) * sizeof(float);

struct ChunkAttention {
  const bf16 *q, *k, *v, *kc, *vc;
  float *ml, *partial;
  int pos, rows;
  int capacity; // slots of the KV ring
  int window;   // newest keys a query may read, itself included
  int splits;
};

// Tile rows are XOR-swizzled, so the eight lanes that load one 8x8 matrix
// read eight different shared-memory banks.
__device__ __forceinline__ unsigned ca_offset(int row, int vec) {
  return unsigned(row * CA_VECS + (vec ^ (row & 7))) * 16;
}
__device__ __forceinline__ unsigned ca_address(const void *p) {
  return unsigned(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void ca_copy(void *dst, const void *src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
               :: "r"(ca_address(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void ca_copies_done() {
  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
}
template <bool Transposed>
__device__ __forceinline__ void ca_load(uint32_t (&r)[4], unsigned address) {
  if constexpr (Transposed)
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
                 "{%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(address) : "memory");
  else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
                 "{%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(address) : "memory");
}
__device__ __forceinline__ void ca_mma(float (&c)[4], const uint32_t (&a)[4],
                                       uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%0, %1, %2, %3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t ca_pack(float lo, float hi) {
  __nv_bfloat162 pair = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t *>(&pair);
}

// Grid: [token blocks, KV heads, splits].
template <int Warps>
__global__ void __launch_bounds__(Warps * 32, 1)
    chunk_attention(ChunkAttention a) {
  extern __shared__ __align__(16) uint8_t tiles[];
  constexpr int threads = Warps * 32, q_rows = Warps * CA_HEADS;
  uint8_t *qs = tiles, *ks = qs + q_rows * CA_DIM * 2,
          *vs = ks + CA_KEYS * CA_DIM * 2;
  const int kh = blockIdx.y, first = blockIdx.x * Warps;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int group = lane / 4, part = lane % 4;
  const bool live = first + warp < a.rows;
  const int query = a.pos + first + warp;
  const int last = a.pos + min(first + Warps, a.rows) - 1;
  const int low = max(0, a.pos + first - a.window + 1);
  const int tile0 = low / CA_KEYS, count = last / CA_KEYS - tile0 + 1;
  const int begin = tile0 + int(blockIdx.z) * count / a.splits;
  const int end = tile0 + int(blockIdx.z + 1) * count / a.splits;

  auto stage = [&](uint8_t *tile, const bf16 *cache, const bf16 *chunk,
                   int index) {
    const int base = index * CA_KEYS, slot = base % a.capacity;
#pragma unroll
    for (int e = tid; e < CA_KEYS * CA_VECS; e += threads) {
      const int key = e / CA_VECS, vec = e % CA_VECS, t = base + key;
      uint8_t *dst = tile + ca_offset(key, vec);
      if (t < low || t > last) {
        *reinterpret_cast<uint4 *>(dst) = make_uint4(0, 0, 0, 0);
        continue;
      }
      const bf16 *src = t < a.pos ? cache + size_t(slot + key) * 2 * CA_DIM
                                  : chunk + size_t(t - a.pos) * 2 * CA_DIM;
      ca_copy(dst, src + kh * CA_DIM + vec * 8);
    }
  };
  for (int e = tid; e < q_rows * CA_VECS; e += threads) {
    const int row = e / CA_VECS, vec = e % CA_VECS;
    const int token = first + row / CA_HEADS;
    if (token >= a.rows)
      continue;
    const int head = kh * CA_HEADS + row % CA_HEADS;
    ca_copy(qs + ca_offset(row, vec),
            a.q + (size_t(token) * CA_KV_HEADS * CA_HEADS + head) * CA_DIM +
                vec * 8);
  }
  if (begin < end)
    stage(ks, a.kc, a.k, begin);

  // A lane's part of fragment n covers rows group and group + 8, and columns
  // 8n + 2 part and the next one.
  constexpr int key_tiles = CA_KEYS / 8, dim_tiles = CA_DIM / 8;
  constexpr float scale = 0.08838834764831845f * 1.4426950408889634f;
  const int mat = lane / 8, r8 = lane % 8;
  const unsigned q_base = ca_address(qs), k_base = ca_address(ks),
                 v_base = ca_address(vs);
  float maximum[2] = {-INFINITY, -INFINITY}, sum[2] = {0, 0};
  float acc[dim_tiles][4];
#pragma unroll
  for (int n = 0; n < dim_tiles; n++)
#pragma unroll
    for (int i = 0; i < 4; i++)
      acc[n][i] = 0;

  for (int tile = begin; tile < end; tile++) {
    const int base = tile * CA_KEYS;
    ca_copies_done();
    stage(vs, a.vc, a.v, tile);
    const bool reads =
        live && base <= query && base + CA_KEYS > query - a.window + 1;
    float s[key_tiles][4];
    if (reads) {
#pragma unroll
      for (int n = 0; n < key_tiles; n++)
#pragma unroll
        for (int i = 0; i < 4; i++)
          s[n][i] = 0;
#pragma unroll
      for (int d = 0; d < CA_VECS; d += 2) {
        uint32_t qf[4], kf[4];
        ca_load<false>(qf, q_base + ca_offset(warp * CA_HEADS + r8 +
                                                  mat % 2 * 8,
                                              d + mat / 2));
#pragma unroll
        for (int n = 0; n < key_tiles; n += 2) {
          ca_load<false>(
              kf, k_base + ca_offset(n * 8 + r8 + mat / 2 * 8, d + mat % 2));
          ca_mma(s[n], qf, kf[0], kf[1]);
          ca_mma(s[n + 1], qf, kf[2], kf[3]);
        }
      }
    }
    ca_copies_done();
    if (tile + 1 < end)
      stage(ks, a.kc, a.k, tile + 1);
    if (!reads)
      continue;
    if (base + CA_KEYS - 1 > query || base <= query - a.window) {
#pragma unroll
      for (int n = 0; n < key_tiles; n++)
#pragma unroll
        for (int i = 0; i < 2; i++) {
          const int t = base + 8 * n + 2 * part + i;
          if (t > query || t <= query - a.window)
            s[n][i] = s[n][i + 2] = -INFINITY;
        }
    }
    float top[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int n = 0; n < key_tiles; n++)
#pragma unroll
      for (int i = 0; i < 4; i++)
        top[i / 2] = fmaxf(top[i / 2], s[n][i]);
    float keep[2], added[2] = {0, 0};
#pragma unroll
    for (int h = 0; h < 2; h++) {
      top[h] = fmaxf(top[h], __shfl_xor_sync(0xffffffff, top[h], 1));
      top[h] = fmaxf(top[h], __shfl_xor_sync(0xffffffff, top[h], 2));
      // A tile that is read holds a key of every row, so `next` is finite.
      const float next = fmaxf(maximum[h], top[h] * scale);
      keep[h] = exp2f(maximum[h] - next);
      maximum[h] = next;
    }
    uint32_t weights[key_tiles / 2][4];
#pragma unroll
    for (int n = 0; n < key_tiles; n++) {
      float w[4];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        w[i] = exp2f(__fmaf_rn(s[n][i], scale, -maximum[i / 2]));
        added[i / 2] += w[i];
      }
      weights[n / 2][n % 2 * 2] = ca_pack(w[0], w[1]);
      weights[n / 2][n % 2 * 2 + 1] = ca_pack(w[2], w[3]);
    }
#pragma unroll
    for (int h = 0; h < 2; h++)
      sum[h] = __fmaf_rn(sum[h], keep[h], added[h]);
#pragma unroll
    for (int n = 0; n < dim_tiles; n++)
#pragma unroll
      for (int i = 0; i < 4; i++)
        acc[n][i] *= keep[i / 2];
#pragma unroll
    for (int j = 0; j < key_tiles / 2; j++)
#pragma unroll
      for (int n = 0; n < dim_tiles; n += 2) {
        uint32_t vf[4];
        ca_load<true>(
            vf, v_base + ca_offset(j * 16 + r8 + mat % 2 * 8, n + mat / 2));
        ca_mma(acc[n], weights[j], vf[0], vf[1]);
        ca_mma(acc[n + 1], weights[j], vf[2], vf[3]);
      }
  }
  if (!live)
    return;
#pragma unroll
  for (int h = 0; h < 2; h++) {
    sum[h] += __shfl_xor_sync(0xffffffff, sum[h], 1);
    sum[h] += __shfl_xor_sync(0xffffffff, sum[h], 2);
    const size_t head = size_t(first + warp) * CA_KV_HEADS * CA_HEADS +
                        kh * CA_HEADS + group + h * 8;
    const size_t record = head * a.splits + blockIdx.z;
    if (part == 0)
      *reinterpret_cast<float2 *>(a.ml + record * 2) =
          make_float2(maximum[h], sum[h]);
#pragma unroll
    for (int n = 0; n < dim_tiles; n++)
      *reinterpret_cast<float2 *>(a.partial + record * CA_DIM + 8 * n +
                                  2 * part) =
          make_float2(acc[n][2 * h], acc[n][2 * h + 1]);
  }
}

// The fewest splits that leave few SMs idle in the last round of blocks.
static int chunk_attention_splits(int blocks, int tiles, int rows, int sms) {
  const size_t split_bytes =
      size_t(rows) * CA_KV_HEADS * CA_HEADS * CA_RECORD;
  const int limit = std::min(
      {64, std::max(1, tiles / 2), int(CA_WORKSPACE / split_bytes)});
  int best = 1;
  float filled = 0;
  for (int s = 1; s <= limit; s++) {
    const int ctas = blocks * s, rounds = (ctas + sms - 1) / sms;
    const float fill = float(ctas) / float(rounds * sms);
    if (fill > filled + 0.02f)
      best = s, filled = fill;
  }
  return best;
}

static cudaError_t launch_chunk_attention(Context *c, ChunkAttention a,
                                          bf16 *out, const bf16 *gate) {
  if (!c->chunk_workspace)
    if (auto e = cudaMalloc(&c->chunk_workspace, CA_WORKSPACE))
      return e;
  const int blocks = (a.rows + CA_WARPS - 1) / CA_WARPS;
  const int keys = std::min(a.pos + CA_WARPS, a.window);
  a.splits = chunk_attention_splits(blocks * CA_KV_HEADS, keys / CA_KEYS,
                                    a.rows, c->sms);
  const int heads = a.rows * CA_KV_HEADS * CA_HEADS;
  a.ml = (float *)c->chunk_workspace;
  a.partial = a.ml + size_t(heads) * a.splits * 2;
  constexpr size_t smem =
      (CA_WARPS * CA_HEADS + 2 * CA_KEYS) * CA_DIM * sizeof(bf16);
  static const cudaError_t sized = cudaFuncSetAttribute(
      chunk_attention<CA_WARPS>, cudaFuncAttributeMaxDynamicSharedMemorySize,
      int(smem));
  if (sized != cudaSuccess)
    return sized;
  chunk_attention<CA_WARPS>
      <<<dim3(blocks, CA_KV_HEADS, a.splits), CA_WARPS * 32, smem>>>(a);
  launch_combine<16>(heads, a.splits, a.ml, a.partial, out, gate);
  return cudaGetLastError();
}

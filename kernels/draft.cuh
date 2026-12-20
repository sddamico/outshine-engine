#include <climits>

// DFlash2 drafter kernels. Included at the end of engine.cu, so it shares the
// error buffer, the CU macro and the FP4/FP8 decoders.

// W4A16 GEMM for short activation batches: out[n][m] = x[n][k] . W[m][k]^T.
// The NVFP4 weights are read once per 16*NT activation rows, expanded to BF16
// (the rounding gemv4 and the dense prefill path use) and multiplied on BF16
// Tensor Cores with FP32 accumulation. A block owns 16 output features; its
// four warps split K and are summed at the end.
constexpr int DG_WARPS = 4, DG_K = 64;
template <int NT, typename Out>
__global__ void __launch_bounds__(DG_WARPS * 32)
    draft_gemm4(const uint8_t *w, const uint8_t *scales, float global,
                const bf16 *x, Out *out, int m, int n, int k) {
  using namespace nvcuda;
  // A 64-element row maps every lane pair to the same shared banks.
  // Keep the wider four-tile batch below 48 KiB per block.
  constexpr int DG_STRIDE = NT == 1 ? 88 : 72;
  struct Tiles {
    bf16 w[DG_WARPS][16 * DG_STRIDE];
    bf16 x[DG_WARPS][NT][16 * DG_STRIDE];
  };
  union Shared {
    Tiles tiles;
    float sum[DG_WARPS][NT][16 * 16];
  };
  __shared__ __align__(32) Shared shared;
  int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  int m0 = blockIdx.x * 16, n0 = blockIdx.y * 16 * NT;
  int row = lane / 2, half = lane % 2;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[NT];
#pragma unroll
  for (int t = 0; t < NT; t++)
    wmma::fill_fragment(acc[t], 0.f);
  bf16 *wt = shared.tiles.w[warp];
  for (int k0 = warp * DG_K; k0 < k; k0 += DG_WARPS * DG_K) {
    size_t idx = size_t(m0 + row) * k + k0 + half * 32;
    uint4 packed = *(const uint4 *)(w + idx / 2);
    float s0 = fp8(scales[idx / 16]) * global,
          s1 = fp8(scales[idx / 16 + 1]) * global;
    // Store eight BF16 elements at once. Scalar writes here send the whole
    // warp to just two shared-memory banks.
    const uint32_t *words = (const uint32_t *)&packed;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      float s = i < 2 ? s0 : s1;
      uint4 group;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        uint8_t pair = words[i] >> (8 * j);
        float2 q =
            __bfloat1622float2(__nv_cvt_fp4x2_to_bf162raw(pair, __NV_E2M1));
        ((__nv_bfloat162 *)&group)[j] = __floats2bfloat162_rn(q.x * s, q.y * s);
      }
      ((uint4 *)(wt + row * DG_STRIDE + half * 32))[i] = group;
    }
#pragma unroll
    for (int t = 0; t < NT; t++) {
      int nrow = n0 + t * 16 + row;
      uint4 *dst = (uint4 *)(shared.tiles.x[warp][t] + row * DG_STRIDE + half * 32);
      const uint4 *src = (const uint4 *)(x + size_t(nrow) * k + k0 + half * 32);
#pragma unroll
      for (int i = 0; i < 4; i++)
        dst[i] = nrow < n ? src[i] : make_uint4(0, 0, 0, 0);
    }
    __syncwarp();
#pragma unroll
    for (int d = 0; d < DG_K; d += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> a;
      wmma::load_matrix_sync(a, wt + d, DG_STRIDE);
#pragma unroll
      for (int t = 0; t < NT; t++) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> b;
        wmma::load_matrix_sync(b, shared.tiles.x[warp][t] + d, DG_STRIDE);
        wmma::mma_sync(acc[t], a, b, acc[t]);
      }
    }
    __syncwarp();
  }
  __syncthreads();
#pragma unroll
  for (int t = 0; t < NT; t++)
    wmma::store_matrix_sync(shared.sum[warp][t], acc[t], 16,
                            wmma::mem_row_major);
  __syncthreads();
  for (int e = threadIdx.x; e < NT * 256; e += blockDim.x) {
    int t = e / 256, r = e % 256 / 16, c = e % 16, nrow = n0 + t * 16 + c;
    if (nrow >= n)
      continue;
    float value = 0;
#pragma unroll
    for (int i = 0; i < DG_WARPS; i++)
      value += shared.sum[i][t][r * 16 + c];
    out[size_t(nrow) * m + m0 + r] = Out(value);
  }
}
extern "C" int dr_gemm4(const void *w, const void *scales, float global,
                        const void *x, void *out, int m, int n, int k,
                        int float_out) {
  if (m % 16 || k % DG_K || n <= 0) {
    snprintf(error_text, sizeof(error_text),
             "draft GEMM requires M%%16 and K%%%d, got %dx%dx%d", DG_K, m, n,
             k);
    return -1;
  }
  auto u8 = (const uint8_t *)w;
  auto s8 = (const uint8_t *)scales;
  auto xb = (const bf16 *)x;
  if (n <= 16) {
    dim3 grid(m / 16, 1);
    if (float_out)
      draft_gemm4<1, float>
          <<<grid, DG_WARPS * 32>>>(u8, s8, global, xb, (float *)out, m, n, k);
    else
      draft_gemm4<1, bf16>
          <<<grid, DG_WARPS * 32>>>(u8, s8, global, xb, (bf16 *)out, m, n, k);
  } else {
    dim3 grid(m / 16, (n + 63) / 64);
    if (float_out)
      draft_gemm4<4, float>
          <<<grid, DG_WARPS * 32>>>(u8, s8, global, xb, (float *)out, m, n, k);
    else
      draft_gemm4<4, bf16>
          <<<grid, DG_WARPS * 32>>>(u8, s8, global, xb, (bf16 *)out, m, n, k);
  }
  CU(cudaGetLastError());
  return 0;
}

// Grouped dynamic convolution along the block. Tap t mixes in the row t
// positions earlier in the same block, weighted by the shared base kernel plus
// the row's projected per-group delta; taps before the block start add nothing.
__global__ void draft_conv(const bf16 *x, const bf16 *coeff, const bf16 *base,
                           bf16 *out, int rows, int width, int group, int taps,
                           int block, int side) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * width)
    return;
  int row = i / width, c = i % width, groups = width / group;
  int position = row % block;
  const bf16 *delta = coeff + size_t(row) * 2 * taps * groups;
  float acc = 0;
  for (int tap = 0; tap < taps && tap <= position; tap++) {
    int slot = side * taps + tap;
    float weight =
        float(base[size_t(slot) * width + c]) + float(delta[slot * groups + c / group]);
    acc += weight * float(x[size_t(row - tap) * width + c]);
  }
  out[i] = bf16(acc);
}
extern "C" int dr_conv(const void *x, const void *coeff, const void *base,
                       void *out, int rows, int width, int group, int taps,
                       int block, int side) {
  draft_conv<<<(rows * width + 255) / 256, 256>>>(
      (const bf16 *)x, (const bf16 *)coeff, (const bf16 *)base, (bf16 *)out,
      rows, width, group, taps, block, side);
  CU(cudaGetLastError());
  return 0;
}

// Bidirectional block attention. The block's queries at pos..pos+rows-1 see
// every key of the block and the context keys of the draft ring that lie
// inside their sliding window. Each block of the grid holds one KV head with
// its rows x grouped heads (at most 64) query rows over one key range; ranges
// are merged by draft_attention_combine.
constexpr int DA_DIM = 128, DA_ROWS = 64, DA_KEYS = 32, DA_THREADS = 256,
              DA_CHUNK = 128, DA_PAD = DA_DIM + 8;
__global__ void __launch_bounds__(DA_THREADS)
    draft_attention_split(const bf16 *q, const bf16 *k, const bf16 *v,
                          const bf16 *kc, const bf16 *vc, float *partial_ml,
                          float *partial_acc, int pos, int rows, int capacity,
                          int window, int qheads, int kvheads, int first) {
  __shared__ __align__(16) bf16 ks[DA_KEYS * DA_PAD];
  __shared__ __align__(16) bf16 vs[DA_KEYS * DA_PAD];
  int group = qheads / kvheads, kh = blockIdx.x, split = blockIdx.y;
  int tid = threadIdx.x, r = tid / 4, part = tid % 4;
  int token = r / group, head = kh * group + r % group, width = kvheads * DA_DIM;
  bool active = token < rows;
  int query = pos + token, last = pos + rows - 1;
  int begin = first + split * DA_CHUNK, end = min(last + 1, begin + DA_CHUNK);
  float scale = rsqrtf(float(DA_DIM)), query_part[32], acc[32];
  for (int d = 0; d < 32; d++) {
    query_part[d] =
        active ? float(q[(size_t(token) * qheads + head) * DA_DIM + part * 32 + d]) * scale
               : 0.f;
    acc[d] = 0;
  }
  float maximum = -INFINITY, denom = 0;
  for (int base = begin; base < end; base += DA_KEYS) {
    __syncthreads();
    for (int e = tid; e < DA_KEYS * DA_DIM / 8; e += DA_THREADS) {
      int j = e / (DA_DIM / 8), c = e % (DA_DIM / 8) * 8, t = base + j;
      uint4 kv = make_uint4(0, 0, 0, 0), vv = kv;
      if (t < end) {
        size_t offset = kh * DA_DIM + c;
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
      *(uint4 *)(ks + j * DA_PAD + c) = kv;
      *(uint4 *)(vs + j * DA_PAD + c) = vv;
    }
    __syncthreads();
    float score[DA_KEYS], tile_max = -INFINITY;
    for (int j = 0; j < DA_KEYS; j++) {
      const bf16 *key = ks + j * DA_PAD + part * 32;
      float dot = 0;
      for (int d = 0; d < 32; d++)
        dot += query_part[d] * float(key[d]);
      dot += __shfl_xor_sync(0xffffffff, dot, 1);
      dot += __shfl_xor_sync(0xffffffff, dot, 2);
      int t = base + j;
      bool valid = active && t < end && t > query - window;
      score[j] = valid ? dot : -INFINITY;
      tile_max = fmaxf(tile_max, score[j]);
    }
    float next = fmaxf(maximum, tile_max);
    if (next == -INFINITY)
      continue;
    float old = maximum == -INFINITY ? 0.f : expf(maximum - next);
    denom *= old;
    for (int d = 0; d < 32; d++)
      acc[d] *= old;
    for (int j = 0; j < DA_KEYS; j++) {
      if (score[j] == -INFINITY)
        continue;
      float weight = expf(score[j] - next);
      denom += weight;
      const bf16 *value = vs + j * DA_PAD + part * 32;
      for (int d = 0; d < 32; d++)
        acc[d] += weight * float(value[d]);
    }
    maximum = next;
  }
  size_t index = (size_t(kh) * gridDim.y + split) * DA_ROWS + r;
  if (part == 0) {
    partial_ml[index * 2] = maximum;
    partial_ml[index * 2 + 1] = denom;
  }
  for (int d = 0; d < 32; d++)
    partial_acc[index * DA_DIM + part * 32 + d] = acc[d];
}
__global__ void draft_attention_combine(const float *partial_ml,
                                        const float *partial_acc, bf16 *out,
                                        int qheads, int kvheads, int splits) {
  int token = blockIdx.x / qheads, head = blockIdx.x % qheads, d = threadIdx.x;
  int group = qheads / kvheads, kh = head / group, r = token * group + head % group;
  float m = -INFINITY;
  for (int s = 0; s < splits; s++)
    m = fmaxf(m, partial_ml[((size_t(kh) * splits + s) * DA_ROWS + r) * 2]);
  float l = 0, a = 0;
  for (int s = 0; s < splits; s++) {
    size_t index = (size_t(kh) * splits + s) * DA_ROWS + r;
    float ms = partial_ml[index * 2];
    if (ms == -INFINITY)
      continue;
    float w = expf(ms - m);
    l += partial_ml[index * 2 + 1] * w;
    a += partial_acc[index * DA_DIM + d] * w;
  }
  out[(size_t(token) * qheads + head) * DA_DIM + d] = bf16(a / l);
}
extern "C" size_t dr_attention_workspace(int kvheads, int window, int rows) {
  int splits = (window + rows + DA_CHUNK - 1) / DA_CHUNK;
  return size_t(kvheads) * splits * DA_ROWS * (DA_DIM + 2) * sizeof(float);
}
extern "C" int dr_attention(const void *q, const void *k, const void *v,
                            const void *kc, const void *vc, void *out,
                            void *workspace, int pos, int rows, int capacity,
                            int window, int qheads, int kvheads, int dim) {
  int group = qheads / kvheads;
  if (dim != DA_DIM || qheads % kvheads || rows * group > DA_ROWS ||
      window > capacity) {
    snprintf(error_text, sizeof(error_text),
             "draft attention requires head dim %d, at most %d query rows and "
             "a window inside the ring",
             DA_DIM, DA_ROWS);
    return -1;
  }
  int first = std::max(0, pos - window + 1);
  int splits = (pos + rows - first + DA_CHUNK - 1) / DA_CHUNK;
  float *partial_ml = (float *)workspace,
        *partial_acc = partial_ml + size_t(kvheads) * splits * DA_ROWS * 2;
  draft_attention_split<<<dim3(kvheads, splits), DA_THREADS>>>(
      (const bf16 *)q, (const bf16 *)k, (const bf16 *)v, (const bf16 *)kc,
      (const bf16 *)vc, partial_ml, partial_acc, pos, rows, capacity, window,
      qheads, kvheads, first);
  CU(cudaGetLastError());
  draft_attention_combine<<<rows * qheads, DA_DIM>>>(
      partial_ml, partial_acc, (bf16 *)out, qheads, kvheads, splits);
  CU(cudaGetLastError());
  return 0;
}

// Top-k of each logit row, highest first, ties to the lower token id. Each
// round of a block picks the best entry strictly below the previous pick.
struct Pick {
  float value;
  int index;
};
__device__ bool pick_before(Pick a, Pick b) {
  return a.value > b.value || (a.value == b.value && a.index < b.index);
}
__device__ Pick best_block(Pick p) {
  __shared__ Pick scratch[32];
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  for (int delta = 16; delta; delta /= 2) {
    Pick o = {__shfl_down_sync(0xffffffff, p.value, delta),
              __shfl_down_sync(0xffffffff, p.index, delta)};
    if (pick_before(o, p))
      p = o;
  }
  __syncthreads();
  if (lane == 0)
    scratch[warp] = p;
  __syncthreads();
  p = lane < blockDim.x / 32 ? scratch[lane] : Pick{-INFINITY, INT_MAX};
  if (warp == 0)
    for (int delta = 16; delta; delta /= 2) {
      Pick o = {__shfl_down_sync(0xffffffff, p.value, delta),
                __shfl_down_sync(0xffffffff, p.index, delta)};
      if (pick_before(o, p))
        p = o;
    }
  if (threadIdx.x == 0)
    scratch[0] = p;
  __syncthreads();
  return scratch[0];
}
constexpr int DT_SEGMENTS = 64, DT_MAX_K = 16;
__global__ void draft_topk_segments(const float *logits, size_t stride,
                                    int vocab, int top_k, float *values,
                                    int *indices) {
  int row = blockIdx.x, segment = blockIdx.y;
  int length = (vocab + DT_SEGMENTS - 1) / DT_SEGMENTS;
  int begin = segment * length, end = min(vocab, begin + length);
  const float *x = logits + row * stride;
  Pick previous = {INFINITY, -1};
  for (int round = 0; round < top_k; round++) {
    Pick best = {-INFINITY, INT_MAX};
    for (int i = begin + threadIdx.x; i < end; i += blockDim.x) {
      Pick p = {x[i], i};
      if (pick_before(previous, p) && pick_before(p, best))
        best = p;
    }
    best = best_block(best);
    if (threadIdx.x == 0) {
      size_t out = (size_t(row) * DT_SEGMENTS + segment) * top_k + round;
      values[out] = best.value;
      indices[out] = best.index;
    }
    previous = best;
  }
}
// Same picks as draft_topk_segments in one read of the segment: each thread
// keeps its own best K in order, and every round the block takes the best
// list head and the owning thread pops it.
template <int K>
__global__ void draft_topk_segments_listed(const float *logits, size_t stride,
                                           int vocab, float *values,
                                           int *indices) {
  int row = blockIdx.x, segment = blockIdx.y;
  int length = (vocab + DT_SEGMENTS - 1) / DT_SEGMENTS;
  int begin = segment * length, end = min(vocab, begin + length);
  const float *x = logits + row * stride;
  Pick list[K];
#pragma unroll
  for (int j = 0; j < K; j++)
    list[j] = {-INFINITY, INT_MAX};
  for (int i = begin + threadIdx.x; i < end; i += blockDim.x) {
    Pick carry = {x[i], i};
    if (!pick_before(carry, list[K - 1]))
      continue;
#pragma unroll
    for (int j = 0; j < K; j++)
      if (pick_before(carry, list[j])) {
        Pick t = list[j];
        list[j] = carry;
        carry = t;
      }
  }
  for (int round = 0; round < K; round++) {
    Pick best = best_block(list[0]);
    if (threadIdx.x == 0) {
      size_t out = (size_t(row) * DT_SEGMENTS + segment) * K + round;
      values[out] = best.value;
      indices[out] = best.index;
    }
    if (list[0].index == best.index && best.index != INT_MAX) {
#pragma unroll
      for (int j = 0; j + 1 < K; j++)
        list[j] = list[j + 1];
      list[K - 1] = {-INFINITY, INT_MAX};
    }
  }
}
__global__ void draft_topk_merge(const float *values, const int *indices,
                                 int top_k, float *out_values,
                                 int *out_indices) {
  int row = blockIdx.x, i = threadIdx.x;
  size_t base = size_t(row) * DT_SEGMENTS * top_k;
  Pick mine = i < DT_SEGMENTS * top_k
                  ? Pick{values[base + i], indices[base + i]}
                  : Pick{-INFINITY, INT_MAX};
  Pick previous = {INFINITY, -1};
  for (int round = 0; round < top_k; round++) {
    Pick p = pick_before(previous, mine) ? mine : Pick{-INFINITY, INT_MAX};
    Pick best = best_block(p);
    if (threadIdx.x == 0) {
      out_values[row * top_k + round] = best.value;
      out_indices[row * top_k + round] = best.index;
    }
    previous = best;
  }
}
extern "C" size_t dr_topk_workspace(int rows, int top_k) {
  return size_t(rows) * DT_SEGMENTS * top_k * (sizeof(float) + sizeof(int));
}
extern "C" int dr_topk(const void *logits, size_t stride, int rows, int vocab,
                       int top_k, void *workspace, void *out_values,
                       void *out_indices) {
  if (top_k > DT_MAX_K || top_k <= 0 || vocab < DT_SEGMENTS * top_k) {
    snprintf(error_text, sizeof(error_text), "unsupported draft top-k %d",
             top_k);
    return -1;
  }
  float *values = (float *)workspace;
  int *indices = (int *)(values + size_t(rows) * DT_SEGMENTS * top_k);
  if (top_k == DT_MAX_K)
    draft_topk_segments_listed<DT_MAX_K><<<dim3(rows, DT_SEGMENTS), 256>>>(
        (const float *)logits, stride, vocab, values, indices);
  else
    draft_topk_segments<<<dim3(rows, DT_SEGMENTS), 256>>>(
        (const float *)logits, stride, vocab, top_k, values, indices);
  CU(cudaGetLastError());
  draft_topk_merge<<<rows, DT_SEGMENTS * DT_MAX_K>>>(
      values, indices, top_k, (float *)out_values, (int *)out_indices);
  CU(cudaGetLastError());
  return 0;
}

// Greedy walk of the candidate lattice. Step s scores candidate c after
// predecessor p as unary[s][c] + sum_r P[p][r] * h[s][r] * S[c][r]; the first
// predecessor is the anchor token, later ones the previous step's choice.
// Ties go to the earlier (higher logit) candidate.
__global__ void draft_select(const bf16 *hidden, const int *candidates,
                             const float *unary, const bf16 *predecessor,
                             const bf16 *successor, int anchor, int steps,
                             int top_k, int rank, int *tokens) {
  __shared__ float scores[DT_MAX_K];
  __shared__ int chosen;
  int slots = blockDim.x / top_k, c = threadIdx.x / slots,
      lane = threadIdx.x % slots;
  if (threadIdx.x == 0)
    chosen = anchor;
  __syncthreads();
  for (int s = 0; s < steps; s++) {
    int previous = chosen;
    float sum = 0;
    if (c < top_k) {
      const bf16 *p = predecessor + size_t(previous) * rank;
      const bf16 *h = hidden + size_t(s) * rank;
      const bf16 *n =
          successor + size_t(candidates[s * top_k + c]) * rank;
      for (int r = lane; r < rank; r += slots)
        sum += float(bf16(float(p[r]) * float(h[r]))) * float(n[r]);
    }
    for (int delta = slots / 2; delta; delta /= 2)
      sum += __shfl_xor_sync(0xffffffff, sum, delta);
    if (c < top_k && lane == 0)
      scores[c] = unary[s * top_k + c] + sum;
    __syncthreads();
    if (threadIdx.x == 0) {
      int best = 0;
      for (int i = 1; i < top_k; i++)
        if (scores[i] > scores[best])
          best = i;
      chosen = candidates[s * top_k + best];
      tokens[s] = chosen;
    }
    __syncthreads();
  }
}
extern "C" int dr_select(const void *hidden, const void *candidates,
                         const void *unary, const void *predecessor,
                         const void *successor, int anchor, int steps,
                         int top_k, int rank, void *tokens) {
  if (top_k > DT_MAX_K || 256 % top_k || 256 / top_k > 32) {
    snprintf(error_text, sizeof(error_text), "unsupported selector top-k %d",
             top_k);
    return -1;
  }
  draft_select<<<1, 256>>>((const bf16 *)hidden, (const int *)candidates,
                           (const float *)unary, (const bf16 *)predecessor,
                           (const bf16 *)successor, anchor, steps, top_k, rank,
                           (int *)tokens);
  CU(cudaGetLastError());
  return 0;
}

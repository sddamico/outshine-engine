#include <climits>

// DFlash2 drafter kernels. Included at the end of engine.cu, so it shares the
// error buffer, the CU macro and the FP4/FP8 decoders.

// W4A16 GEMM for short activation batches: out[n][m] = x[n][k] . W[m][k]^T.
// The NVFP4 weights are read once per 16*NT activation rows, expanded to BF16
// (the rounding gemv4 and the dense prefill path use) and multiplied on BF16
// Tensor Cores with FP32 accumulation. A block owns 16 output features; its
// four warps split K and are summed at the end.
struct DraftKv {
  Projection matrices[10];
};

template <int WM, int MR, bool N8, typename Out,
          bool Unroll2 = (WM != 2 || MR != 2)>
__global__ void
__launch_bounds__(WM * 128, WM <= 1 ? 8 : (WM <= 2 ? 4 : (WM <= 4 ? 2 : 1)))
    draft_gemm4_reg(const uint8_t *__restrict__ w,
                    const uint8_t *__restrict__ scales, float global,
                    const bf16 *__restrict__ x, Out *__restrict__ out, int m,
                    int n, int k) {
  w4a16_tile<WM, MR, N8 ? 8 : 16, Out, Unroll2>(blockIdx.x, w, scales, global,
                                                x, out, m, n, k);
}

template <bool N8>
__global__ void __launch_bounds__(128, 8)
    draft_kv(const __grid_constant__ DraftKv kv, const bf16 *x, int n) {
  const auto &p = kv.matrices[blockIdx.y];
  w4a16_tile<1, 1, N8 ? 8 : 16, bf16>(blockIdx.x, p.w, p.scales, p.global, x,
                                      p.out, 1024, n, 6656);
}

template <int WM, int MR, bool N8, typename Out>
static void launch_draft_gemm4_reg(const uint8_t *w, const uint8_t *scales,
                                   float global, const bf16 *x, Out *out, int m,
                                   int n, int k) {
  constexpr int BM = WM * MR * 16;
  dim3 grid((m + BM - 1) / BM, 1);
  draft_gemm4_reg<WM, MR, N8, Out>
      <<<grid, WM * 128>>>(w, scales, global, x, out, m, n, k);
}

template <bool N8, typename Out>
static void dispatch_draft_gemm4_reg(const uint8_t *w, const uint8_t *scales,
                                     float global, const bf16 *x, Out *out,
                                     int m, int n, int k) {
  if (m > 4096)
    launch_draft_gemm4_reg<4, 1, N8, Out>(w, scales, global, x, out, m, n, k);
  else if (m >= 4096)
    launch_draft_gemm4_reg<2, 1, N8, Out>(w, scales, global, x, out, m, n, k);
  else
    launch_draft_gemm4_reg<1, 1, N8, Out>(w, scales, global, x, out, m, n, k);
}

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
    const auto *words = (const uint32_t *)&packed;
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
      auto *dst =
          (uint4 *)(shared.tiles.x[warp][t] + row * DG_STRIDE + half * 32);
      const auto *src = (const uint4 *)(x + size_t(nrow) * k + k0 + half * 32);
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
  const auto *u8 = (const uint8_t *)w;
  const auto *s8 = (const uint8_t *)scales;
  const auto *xb = (const bf16 *)x;
  if (n <= 8) {
    if (float_out)
      dispatch_draft_gemm4_reg<true, float>(u8, s8, global, xb, (float *)out, m,
                                            n, k);
    else
      dispatch_draft_gemm4_reg<true, bf16>(u8, s8, global, xb, (bf16 *)out, m,
                                           n, k);
  } else if (n <= 16) {
    if (float_out)
      dispatch_draft_gemm4_reg<false, float>(u8, s8, global, xb, (float *)out,
                                             m, n, k);
    else
      dispatch_draft_gemm4_reg<false, bf16>(u8, s8, global, xb, (bf16 *)out, m,
                                            n, k);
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

// All draft layers observe the same hidden rows. Grouping their small
// K/V matrices fills the SMs without changing the four-way reduction.
extern "C" int dr_kv(const Projection *p, int count, const void *x, int n) {
  if (count < 1 || count > 10 || n < 1 || n > 16) {
    snprintf(error_text, sizeof(error_text), "%d draft matrices with %d rows",
             count, n);
    return -1;
  }
  DraftKv args{};
  for (int i = 0; i < count; i++)
    args.matrices[i] = p[i];
  dim3 grid(1024 / 16, count);
  if (n <= 8)
    draft_kv<true><<<grid, 128>>>(args, (const bf16 *)x, n);
  else
    draft_kv<false><<<grid, 128>>>(args, (const bf16 *)x, n);
  CU(cudaGetLastError());
  return 0;
}

// Grouped dynamic convolution along the block. Tap t mixes in the row t
// positions earlier in the same block of 16, weighted by the shared base kernel
// plus the row's projected per-group delta; taps before the block start add
// nothing.
template <bool Residual>
__global__ void draft_conv(const bf16 *x, const bf16 *coeff, const bf16 *base,
                           bf16 *out) {
  constexpr int width = 6656, groups = width / 16, side = Residual ? 2 : 0;
  int row = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
  int i = row * width + c;
  const bf16 *delta = coeff + (row * 4 + side) * groups + c / 16;
  const bf16 *kernel = base + side * width + c;
  float acc = (float(kernel[0]) + float(delta[0])) * float(x[i]);
  if (row % 16)
    acc += (float(kernel[width]) + float(delta[groups])) * float(x[i - width]);
  // Match the BF16 intermediate consumed by the residual addition.
  bf16 mixed = bf16(acc);
  out[i] = Residual ? bf16(float(out[i]) + float(mixed)) : mixed;
}
extern "C" int dr_conv(const void *x, const void *coeff, const void *base,
                       void *out, int rows, int side) {
  auto kernel = side ? draft_conv<true> : draft_conv<false>;
  kernel<<<dim3(6656 / 256, rows), 256>>>((const bf16 *)x, (const bf16 *)coeff,
                                          (const bf16 *)base, (bf16 *)out);
  CU(cudaGetLastError());
  return 0;
}

// Bidirectional block attention. The block's queries at pos..pos+rows-1 see
// every key of the block and the context keys of the draft ring that lie
// inside their sliding window: the attention of a tree whose rows all read
// each other.
constexpr int DA_SPLITS = 32;
static int draft_attention_splits(int keys) {
  return std::min(DA_SPLITS, (keys + PA_KEYS - 1) / PA_KEYS);
}
// Scores of the candidates of every step after each candidate of the step
// before, or after the anchor at the first:
// `transitions[step][previous][candidate]` is `sum_r P[previous][r] h[step][r]
// S[candidate][r]`, with `P h` a BF16 product as in the reference selector. A
// block takes a step, a thread one pair.
constexpr int DS_RANK = 256, DS_TOP = 16;
__global__ void __launch_bounds__(DS_TOP *DS_TOP)
    draft_transitions(const uint32_t *__restrict__ predecessor,
                      const uint32_t *__restrict__ successor, int vocab,
                      const uint32_t *__restrict__ hidden,
                      const int *__restrict__ candidates, int anchor,
                      float *__restrict__ transitions) {
  constexpr int words = DS_RANK / 2;
  __shared__ float2 gate[DS_TOP][words], next[DS_TOP][words];
  const int step = blockIdx.x, tid = threadIdx.x;
  const auto *mine = candidates + step * DS_TOP;
  if (tid < words) {
    // Tokens past the codebooks share their last row.
    const auto value = [&](const uint32_t *codebook, int token) {
      const uint32_t word =
          codebook[size_t(min(token, vocab - 1)) * words + tid];
      return __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 &>(word));
    };
    const uint32_t word = hidden[step * words + tid];
    const float2 h =
        __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 &>(word));
    float2 before[DS_TOP], after[DS_TOP];
#pragma unroll
    for (int c = 0; c < DS_TOP; c++) {
      before[c] = value(predecessor, step ? mine[c - DS_TOP] : anchor);
      after[c] = value(successor, mine[c]);
    }
#pragma unroll
    for (int c = 0; c < DS_TOP; c++) {
      gate[c][tid] = __bfloat1622float2(
          __floats2bfloat162_rn(before[c].x * h.x, before[c].y * h.y));
      next[c][tid] = after[c];
    }
  }
  __syncthreads();
  const int previous = tid / DS_TOP, candidate = tid % DS_TOP;
  float sum = 0;
  for (int i = 0; i < words; i++) {
    const float2 a = gate[previous][i], b = next[candidate][i];
    sum += a.x * b.x + a.y * b.y;
  }
  transitions[step * DS_TOP * DS_TOP + tid] = sum;
}
extern "C" int dr_transitions(const void *predecessor, const void *successor,
                              int vocab, int rank, const void *hidden,
                              const void *candidates, int top_k, int steps,
                              int anchor, void *transitions) {
  if (rank != DS_RANK || top_k != DS_TOP || steps < 1) {
    snprintf(error_text, sizeof(error_text),
             "unsupported selector: rank %d, top %d", rank, top_k);
    return -1;
  }
  draft_transitions<<<steps, DS_TOP * DS_TOP>>>(
      (const uint32_t *)predecessor, (const uint32_t *)successor, vocab,
      (const uint32_t *)hidden, (const int *)candidates, anchor,
      (float *)transitions);
  CU(cudaGetLastError());
  return 0;
}
extern "C" size_t dr_attention_workspace(int kvheads, int window, int rows) {
  return size_t(kvheads) * draft_attention_splits(window + rows) * PA_ROWS *
         (PA_DIM + 2) * sizeof(float);
}
extern "C" int dr_attention(const void *q, const void *k, const void *v,
                            const void *kc, const void *vc, void *out,
                            void *workspace, int pos, int rows, int capacity,
                            int window, int low, int qheads, int kvheads,
                            int dim) {
  if (dim != PA_DIM || qheads % kvheads || rows > TREE_ROWS ||
      rows * (qheads / kvheads) > PA_ROWS || window > capacity) {
    snprintf(error_text, sizeof(error_text),
             "draft attention requires head dim %d, at most %d query rows and "
             "a window inside the ring",
             PA_DIM, PA_ROWS);
    return -1;
  }
  ChunkTree block{};
  block.on = true;
  block.first = low;
  for (int i = 0; i < rows; i++) {
    block.reads[i] = ~0u >> (32 - rows);
    block.depth[i] = i;
  }
  int splits =
      draft_attention_splits(pos + rows - std::max(low, pos - window + 1));
  auto *ml = (float *)workspace;
  float *partial = ml + size_t(rows) * qheads * splits * 2;
  launch_prefill_attention<true>(
      dim3(1, kvheads, splits), 1, (const bf16 *)q, (const bf16 *)k,
      (const bf16 *)v, (const bf16 *)kc, (const bf16 *)vc, (bf16 *)out, pos,
      rows, capacity, window, qheads, kvheads, ml, partial, block);
  CU(cudaGetLastError());
  launch_combine<16>(rows * qheads, splits, ml, partial, (bf16 *)out, nullptr);
  CU(cudaGetLastError());
  return 0;
}

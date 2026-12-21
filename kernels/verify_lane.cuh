// 16-token verification head with lane-permuted accumulators.
//
// Same FMA chains, lane tree and slice tree as verify_head::head<16, 8, ...>,
// so every BF16 logit is identical. Lane l stores logical row ri ^ 4 * (l >> 4)
// and logical token t ^ (l & 15) in accumulator [ri][t]. The halving exchange
// then splits row bit 2 at lane mask 16 and token bits 3..0 at masks 8..1, and
// every lane keeps the entries whose physical bit is clear, so the exchange
// needs no lane-dependent selects. Each lane ends with logical token l & 15
// and rows 4 * (l >> 4) + 0..3.
//
// Each lane's eight FP4 weights are packed into one word in a contiguous
// stage with the scales for all eight warps.
namespace verify_lane {
using verify_head::blocks;
using verify_head::s_row_bytes;
using verify_head::slices;
using verify_head::steps;
using verify_head::w_row_bytes;
using verify_head::width;

constexpr int tokens = 16;
constexpr int rows_per_warp = 8;
constexpr int warps = 8;
constexpr int tile_rows = warps * rows_per_warp;
constexpr int x_step_bytes = 32 * tokens * 4;

__device__ __forceinline__ uint32_t e2m1x2(uint32_t word, int byte) {
  uint32_t d;
  switch (byte) {
  case 0:
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %1; "
        "cvt.rn.f16x2.e2m1x2 %0, b0; }"
        : "=r"(d)
        : "r"(word));
    break;
  case 1:
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %1; "
        "cvt.rn.f16x2.e2m1x2 %0, b1; }"
        : "=r"(d)
        : "r"(word));
    break;
  case 2:
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %1; "
        "cvt.rn.f16x2.e2m1x2 %0, b2; }"
        : "=r"(d)
        : "r"(word));
    break;
  default:
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %1; "
        "cvt.rn.f16x2.e2m1x2 %0, b3; }"
        : "=r"(d)
        : "r"(word));
    break;
  }
  return d;
}

// BF16 rounding of x, returned as the FP32 with that value: packing x with a
// zero low half leaves exactly the bits decode_nvfp4_pair unpacks.
__device__ __forceinline__ float round_bf16(float x) {
  uint32_t d;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(x), "f"(0.0f));
  return __uint_as_float(d);
}

// Two FP16 products of E2M1 and E4M3 codes scaled into BF16-rounded FP32
// weights, the same values decode_nvfp4_pair produces.
__device__ __forceinline__ void scale_pair(uint32_t q, uint32_t s, float global,
                                           float &w0, float &w1) {
  __half2 h = __hmul2(*reinterpret_cast<__half2 *>(&q),
                      *reinterpret_cast<__half2 *>(&s));
  float2 f = __half22float2(h);
  w0 = round_bf16(f.x * global);
  w1 = round_bf16(f.y * global);
}

// Logical token t of lane l is stored at physical slot t ^ (l & 15). Quads
// keep the bank swizzle of verify_head::widen_x.
__global__ void __launch_bounds__(256)
    widen_x(const bf16 *__restrict__ x, int n, float *xt) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= width)
    return;
  int col = c & 255;
  int lane = col & 31;
  int step = (col >> 5) * blocks + (c >> 8);
  int perm = lane & 15;
  int swz = verify_head::quad_swizzle<tokens>(lane);
  float v[tokens];
#pragma unroll
  for (int f = 0; f < tokens; ++f) {
    int t = f ^ perm;
    v[f] = t < n ? __bfloat162float(x[size_t(t) * width + c]) : 0.0f;
  }
  float4 *dst = reinterpret_cast<float4 *>(xt + (step * 32 + lane) * tokens);
#pragma unroll
  for (int q = 0; q < tokens / 4; ++q)
    dst[q ^ swz] =
        make_float4(v[4 * q], v[4 * q + 1], v[4 * q + 2], v[4 * q + 3]);
}

// Keeps the K / 2 entries with bit B clear and adds the partner lane's entry
// with bit B set, compacting the kept entries in place.
template <int K, int B, int MASK>
__device__ __forceinline__ void halve(float *v) {
  constexpr int bit = 1 << B;
#pragma unroll
  for (int k = 0; k < K / 2; ++k) {
    constexpr int low = bit - 1;
    const int keep = ((k >> B) << (B + 1)) | (k & low);
    v[k] = v[keep] + __shfl_xor_sync(0xffffffff, v[keep | bit], MASK);
  }
}

// acc[ri][t] flattened as ri * 16 + t. Row bit 2 goes at mask 16, token bits
// 3, 2, 1, 0 at masks 8, 4, 2, 1, leaving four rows per lane.
__device__ __forceinline__ void lane_tree(float *v) {
  halve<128, 6, 16>(v);
  halve<64, 3, 8>(v);
  halve<32, 2, 4>(v);
  halve<16, 1, 2>(v);
  halve<8, 0, 1>(v);
}

__device__ __forceinline__ void fma_step(float (&acc)[rows_per_warp][tokens],
                                         const float (&wt)[rows_per_warp],
                                         const float *xs, int swz) {
  const float4 *xv = reinterpret_cast<const float4 *>(xs);
#pragma unroll
  for (int q = 0; q < tokens / 4; ++q) {
    float4 v = xv[q ^ swz];
#pragma unroll
    for (int ri = 0; ri < rows_per_warp; ++ri) {
      acc[ri][4 * q + 0] += wt[ri] * v.x;
      acc[ri][4 * q + 1] += wt[ri] * v.y;
      acc[ri][4 * q + 2] += wt[ri] * v.z;
      acc[ri][4 * q + 3] += wt[ri] * v.w;
    }
  }
}

// Reduces a finished slice into part and, after the last slice, returns true
// with the four logits of this lane in logit.
__device__ __forceinline__ bool
finish_slice(float (&acc)[rows_per_warp][tokens], float (&part)[4][4],
             int slice, float (&logit)[4]) {
  float *v = &acc[0][0];
  lane_tree(v);
#pragma unroll
  for (int p = 0; p < 4; ++p)
    v[p] = __fadd_rn(v[p], 0.0f);
#pragma unroll
  for (int s = 0; s < 4; ++s)
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      if (slice == s)
        part[s][p] = v[p];
      else if (slice == s + 4)
        part[s][p] = part[s][p] + v[p];
    }
#pragma unroll
  for (int ri = 0; ri < rows_per_warp; ++ri)
#pragma unroll
    for (int t = 0; t < tokens; ++t)
      acc[ri][t] = 0.0f;
  if (slice != slices - 1)
    return false;
#pragma unroll
  for (int p = 0; p < 4; ++p)
    logit[p] = (part[0][p] + part[2][p]) + (part[1][p] + part[3][p]);
  return true;
}

// Lane-ordered layout. Each tile of 64 rows holds 208 step records in slice
// then block order. A record is [warp][lane] words, where nibble p of lane l
// is the FP4 code of warp row p ^ 4 * (l >> 4) at column
// slice * 32 + l + 256 * block, followed by [warp][half][8] scales for the
// same rows and the 16-column group of that half, widened to FP16.
struct LaneLayout {
  static constexpr int scale_bytes = warps * 2 * rows_per_warp * 2;
  static constexpr int record_bytes = warps * 32 * 4 + scale_bytes;
  static constexpr size_t tile_bytes = size_t(steps) * record_bytes;
  static size_t bytes(int rows) {
    return size_t((rows + tile_rows - 1) / tile_rows) * tile_bytes;
  }
};

__global__ void __launch_bounds__(256)
    pack_lane(const uint8_t *__restrict__ w, const uint8_t *__restrict__ scales,
              int rows, uint8_t *__restrict__ packed) {
  using L = LaneLayout;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int step = blockIdx.x, tile = blockIdx.y;
  const int slice = step / blocks, i = step - slice * blocks;
  const int c = slice * 32 + lane + 256 * i;
  const int row0 = tile * tile_rows + warp * rows_per_warp;
  const int upper = lane >> 4;
  uint8_t *rec =
      packed + size_t(tile) * L::tile_bytes + size_t(step) * L::record_bytes;
  uint32_t word = 0;
#pragma unroll
  for (int p = 0; p < rows_per_warp; ++p) {
    int row = row0 + (p ^ (4 * upper));
    uint32_t nib = 0;
    if (row < rows)
      nib = (w[size_t(row) * w_row_bytes + c / 2] >> ((c & 1) * 4)) & 15u;
    word |= nib << (4 * p);
  }
  reinterpret_cast<uint32_t *>(rec)[warp * 32 + lane] = word;
  if ((lane & 15) < rows_per_warp) {
    const int p = lane & 7;
    const int row = row0 + (p ^ (4 * upper));
    const int group = slice * 2 + upper + 16 * i;
    uint8_t code = row < rows ? scales[size_t(row) * s_row_bytes + group] : 0;
    const int e = (warp * 2 + upper) * rows_per_warp + p;
    __half_raw h = __nv_cvt_fp8_to_halfraw(code, __NV_E4M3);
    reinterpret_cast<uint16_t *>(rec + warps * 128)[e] = h.x;
  }
}

static int pack(const uint8_t *w, const uint8_t *scales, int rows,
                uint8_t *packed) {
  dim3 grid(steps, (rows + tile_rows - 1) / tile_rows);
  pack_lane<<<grid, 256>>>(w, scales, rows, packed);
  CU(cudaGetLastError());
  return 0;
}

__device__ __forceinline__ uint32_t smem_addr(const void *p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mbar_init(uint64_t *bar, int count) {
  asm volatile(
      "mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_addr(bar)),
      "r"(count)
      : "memory");
}
__device__ __forceinline__ void mbar_expect(uint64_t *bar, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(
                   smem_addr(bar)),
               "r"(bytes)
               : "memory");
}
__device__ __forceinline__ bool mbar_try(uint64_t *bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n"
               ".reg .pred done;\n"
               "mbarrier.try_wait.parity.shared::cta.b64 done, [%1], %2;\n"
               "selp.u32 %0, 1, 0, done;\n"
               "}\n"
               : "=r"(ok)
               : "r"(smem_addr(bar)), "r"(parity)
               : "memory");
  return ok;
}
// The vote keeps the loop warp-uniform, so the shuffles of the lane tree
// need no reconvergence.
__device__ __forceinline__ void mbar_wait(uint64_t *bar, uint32_t parity) {
  while (!__all_sync(0xffffffff, mbar_try(bar, parity)))
    ;
}
__device__ __forceinline__ void bulk_copy(void *dst, const void *src, int bytes,
                                          uint64_t *bar) {
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::"
               "bytes [%0], [%1], %2, [%3];\n" ::"r"(smem_addr(dst)),
               "l"(src), "r"(bytes), "r"(smem_addr(bar))
               : "memory");
}

// Half a 26-step reduction chain fits beside the following stage in SM120
// shared memory.
constexpr int steps_per_stage = 13, stages = 2;
struct LaneConfig {
  static_assert(blocks % steps_per_stage == 0 && stages >= 2);
  using L = LaneLayout;
  static constexpr int chunks_per_tile = steps / steps_per_stage;
  static constexpr int x_bytes = steps_per_stage * x_step_bytes;
  static constexpr int w_bytes = steps_per_stage * L::record_bytes;
  static constexpr int stage_bytes = x_bytes + w_bytes;
  static_assert(stage_bytes % 16 == 0 && w_bytes % 16 == 0);
  static constexpr size_t smem_bytes =
      size_t(stages) * stage_bytes + stages * (8 + 4);
};

// Every warp waits on the stage's transaction barrier, and the last warp to
// finish a stage refills it, so warps drift apart by up to stages chunks
// instead of meeting at a block barrier each chunk.
__global__ void __launch_bounds__(256, 1)
    head_lane(const uint8_t *__restrict__ packed, float global,
              bf16 *__restrict__ out, int rows, int n, const float *xt) {
  using C = LaneConfig;
  using L = typename C::L;
  constexpr int R = rows_per_warp;
  extern __shared__ __align__(16) uint8_t smem[];
  auto full =
      reinterpret_cast<uint64_t *>(smem + size_t(stages) * C::stage_bytes);
  auto done = reinterpret_cast<unsigned *>(full + stages);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int upper = lane >> 4;
  const int tiles = (rows + tile_rows - 1) / tile_rows;
  const int my_tiles =
      int(blockIdx.x) < tiles ? (tiles - 1 - blockIdx.x) / gridDim.x + 1 : 0;
  const int total = my_tiles * C::chunks_per_tile;

  auto issue = [&](int slot, int chunk) {
    const int tile = blockIdx.x + (chunk / C::chunks_per_tile) * gridDim.x;
    const int step = (chunk % C::chunks_per_tile) * steps_per_stage;
    uint8_t *st = smem + slot * C::stage_bytes;
    mbar_expect(&full[slot], C::stage_bytes);
    bulk_copy(st, xt + size_t(step) * 32 * tokens, C::x_bytes, &full[slot]);
    bulk_copy(st + C::x_bytes,
              packed + size_t(tile) * L::tile_bytes +
                  size_t(step) * L::record_bytes,
              C::w_bytes, &full[slot]);
  };

  if (tid == 0) {
    for (int s = 0; s < stages; ++s) {
      mbar_init(&full[s], 1);
      done[s] = 0;
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (tid == 0)
    for (int s = 0; s < stages && s < total; ++s)
      issue(s, s);
  __syncwarp();

  const int swz = verify_head::quad_swizzle<tokens>(lane);
  float acc[R][tokens];
  float part[4][4];
#pragma unroll
  for (int ri = 0; ri < R; ++ri)
#pragma unroll
    for (int t = 0; t < tokens; ++t)
      acc[ri][t] = 0.0f;

  int tile = blockIdx.x, slice = 0, i0 = 0;
  for (int c = 0; c < total; ++c) {
    const int slot = c % stages;
    mbar_wait(&full[slot], (c / stages) & 1);
    const uint8_t *st = smem + slot * C::stage_bytes;
    const float *xs = reinterpret_cast<const float *>(st) + lane * tokens;
    const uint8_t *rec = st + C::x_bytes;

#pragma unroll
    for (int j = 0; j < steps_per_stage; ++j) {
      const uint8_t *r = rec + j * L::record_bytes;
      const uint32_t word =
          reinterpret_cast<const uint32_t *>(r)[warp * 32 + lane];
      uint4 v =
          reinterpret_cast<const uint4 *>(r + warps * 128)[warp * 2 + upper];
      uint32_t sc[] = {v.x, v.y, v.z, v.w};
      float wt[R];
#pragma unroll
      for (int k = 0; k < 4; ++k)
        scale_pair(e2m1x2(word, k), sc[k], global, wt[2 * k], wt[2 * k + 1]);
      fma_step(acc, wt, xs + j * 32 * tokens, swz);
    }

    __syncwarp();
    if (lane == 0) {
      __threadfence_block();
      unsigned prior = atomicAdd(&done[slot], 1u);
      if (prior % warps == warps - 1 && c + stages < total) {
        __threadfence_block();
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        issue(slot, c + stages);
      }
    }
    __syncwarp();

    i0 += steps_per_stage;
    if (i0 == blocks) {
      float logit[4];
      if (finish_slice(acc, part, slice, logit)) {
        const int t = lane & 15;
        const int row = tile * tile_rows + warp * R + upper * 4;
        if (t < n && row < rows) {
          __nv_bfloat162 a = __floats2bfloat162_rn(logit[0], logit[1]);
          __nv_bfloat162 b = __floats2bfloat162_rn(logit[2], logit[3]);
          uint2 v = make_uint2(*reinterpret_cast<uint32_t *>(&a),
                               *reinterpret_cast<uint32_t *>(&b));
          *reinterpret_cast<uint2 *>(out + size_t(t) * rows + row) = v;
        }
      }
      i0 = 0;
      if (++slice == slices) {
        slice = 0;
        tile += gridDim.x;
      }
    }
  }
}

template <typename Kernel>
static int grid_for(Kernel kernel, size_t smem, int &cap) {
  if (!cap) {
    CU(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            static_cast<int>(smem)));
    int device, sms, per_sm;
    CU(cudaGetDevice(&device));
    CU(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel,
                                                     warps * 32, smem));
    if (per_sm < 1) {
      snprintf(error_text, sizeof(error_text),
               "verification head does not fit an SM");
      return -1;
    }
    cap = sms * per_sm;
  }
  return 0;
}

static int launch_lane(const uint8_t *packed, float global, const bf16 *x,
                       bf16 *out, int rows, int n, float *xt) {
  using C = LaneConfig;
  auto kernel = head_lane;
  static thread_local int cap = 0;
  if (grid_for(kernel, C::smem_bytes, cap))
    return -1;
  widen_x<<<(width + 255) / 256, 256>>>(x, n, xt);
  CU(cudaGetLastError());
  int tiles = (rows + tile_rows - 1) / tile_rows;
  kernel<<<std::min(tiles, cap), warps * 32, C::smem_bytes>>>(packed, global,
                                                              out, rows, n, xt);
  CU(cudaGetLastError());
  return 0;
}
} // namespace verify_lane

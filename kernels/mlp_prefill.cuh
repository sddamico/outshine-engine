// The feed-forward products of long passes. One kernel multiplies the tokens
// with both the up and the gate matrix and encodes their SwiGLU product, so
// that neither output is ever written: moving data takes over a third of the
// energy of a prefill, whose speed the power limit sets.
//
// A tile is a range of tokens times a range of weight rows, over all columns,
// as in term_gemm.cuh. One thread keeps the ring of stages full, which leaves
// its warps' registers to those that compute. That split, too, follows
// Infernix's src/ops/linear/nvfp4/nvfp4_a4_tma.cuh (Apache-2.0).
constexpr int MP_TOKENS = 3;                // of 16 rows, in a warp
constexpr int MP_TILE = 4 * 16 * MP_TOKENS; // tokens
constexpr int MP_WARPS = 8, MP_THREADS = 32 * (MP_WARPS + 4);
// __launch_bounds__ gives each of 12 warps 168 registers, which setmaxnreg
// moves to the 8.
constexpr int MP_REGISTERS = 240, MP_FILL_REGISTERS = 24;
static_assert(MP_WARPS * MP_REGISTERS + 4 * MP_FILL_REGISTERS <= 12 * 168);

struct alignas(128) MlpProduct {
  CUtensorMap x, w[2];
  const uint8_t *xs, *ws[2]; // scales, swizzled as cuBLASLt wants them
  float alpha[2];
  void *out;       // BF16 or, of up and gate, NVFP4 codes
  uint8_t *scales; // of the codes
  float global;
  int rows, tokens, columns, tiles;
};

// Four pairs of warps take a quarter of the tokens each. The warps of a pair
// cover `Rows` weight rows each, of every matrix.
template <int Matrices, int Rows> struct MlpTile {
  static constexpr int rows = 2 * Rows;
  static constexpr int row_blocks = rows % 128 ? 2 : 1;
  struct Stage {
    alignas(512) uint8_t x[MP_TILE * TG_BYTES];
    alignas(512) uint8_t w[Matrices][rows * TG_BYTES];
    alignas(16) uint8_t xs[2][TG_SCALES], ws[Matrices][row_blocks][TG_SCALES];
  };
  static constexpr int stages = 3;
  struct Shared {
    Stage stage[stages];
    BulkRing<stages> ring;
    LeftStages<stages, MP_WARPS> left;
  };
  static constexpr int bytes = sizeof(Stage::x) + sizeof(Stage::w) +
                               sizeof(Stage::xs) + sizeof(Stage::ws);
};

// Fills `step` of the ring with stage `k` of the tile at `token` and `row`.
// The weights leave L2 first: they do not fit, and would evict the tokens.
template <class Tile, int Matrices>
__device__ __forceinline__ void
mp_fill(const MlpProduct &p, typename Tile::Shared &shared, int token, int row,
        int k, int step, uint64_t evict_first) {
  auto &to = shared.stage[step % Tile::stages];
  const unsigned barrier = shared.ring.barrier(step);
  // Every stage has the same number of bytes, so a block of scales past the
  // end is read as the last one.
  const auto block = [&](const uint8_t *scales, int at, int rows) {
    return scales + min(at, (rows - 1) / 128) * (size_t(8) * p.columns) +
           k * TG_SCALES;
  };
  shared.ring.expect(step, Tile::bytes);
#pragma unroll
  for (int m = 0; m < Matrices; m++) {
    tg_copy_tile(to.w[m], &p.w[m], k * TG_BYTES, row, barrier, evict_first);
#pragma unroll
    for (int b = 0; b < Tile::row_blocks; b++)
      bulk_copy(to.ws[m][b], block(p.ws[m], row / 128 + b, p.rows), TG_SCALES,
                barrier, evict_first);
  }
  tg_copy_tile(to.x, &p.x, k * TG_BYTES, token, barrier);
#pragma unroll
  for (int b = 0; b < 2; b++)
    bulk_copy(to.xs[b], block(p.xs, token / 128 + b, p.tokens), TG_SCALES,
              barrier);
}

// A block takes every `gridDim.x`-th tile. They count tokens fastest, so that
// blocks which share weights run together and memory delivers them once.
template <int Matrices, int Rows, class = void>
__global__ void __launch_bounds__(MP_THREADS, 1)
    mlp_prefill(const __grid_constant__ MlpProduct p) {
  using Tile = MlpTile<Matrices, Rows>;
  extern __shared__ __align__(1024) uint8_t mlp_prefill_smem[];
  auto &shared = *reinterpret_cast<typename Tile::Shared *>(mlp_prefill_smem);
  constexpr int columns = Rows / 8, groups = columns / 2,
                words = (groups + 1) / 2;
  const int stages_of_tile = p.columns / TG_COLUMNS;
  const int across = (p.tokens + MP_TILE - 1) / MP_TILE;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  int step = 0;

  if (threadIdx.x == 0) {
    shared.left.init();
    shared.ring.init();
  }
  __syncthreads();
  if (warp >= MP_WARPS) {
    asm volatile(
        "setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(MP_FILL_REGISTERS));
    if (threadIdx.x != 32 * MP_WARPS)
      return;
    uint64_t evict_first;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;"
                 : "=l"(evict_first));
    for (int tile = blockIdx.x; tile < p.tiles; tile += gridDim.x)
      for (int k = 0; k < stages_of_tile; k++, step++) {
        if (step >= Tile::stages)
          shared.left.wait(step - Tile::stages);
        mp_fill<Tile, Matrices>(p, shared, tile % across * MP_TILE,
                                tile / across * Tile::rows, k, step,
                                evict_first);
      }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(MP_REGISTERS));

  const int side = warp % 2, first_token = warp / 2 * 16 * MP_TOKENS;
  const int tokens_at =
      tg_offset(first_token + lane % 8 + lane / 8 % 2 * 8, lane / 16 * 16);
  const int weights_at =
      tg_offset(side * Rows + lane % 8 + lane / 16 * 8, lane / 8 % 2 * 16);
  for (int tile = blockIdx.x; tile < p.tiles; tile += gridDim.x) {
    const int token = tile % across * MP_TILE + first_token;
    const int row = tile / across * Tile::rows + side * Rows;
    const bool live = token < p.tokens && row < p.rows;
    // Two groups of 16 tokens share a word of scales, and four B tiles do.
    int token_scales_at[(MP_TOKENS + 1) / 2], weight_scales_at[words];
#pragma unroll
    for (int i = 0; i < (MP_TOKENS + 1) / 2; i++)
      token_scales_at[i] =
          tg_scale_offset((token - first_token) % 128 + first_token +
                          16 * min(2 * i + lane % 4 / 2, MP_TOKENS - 1) +
                          lane % 2 * 8 + lane / 4);
#pragma unroll
    for (int i = 0; i < words; i++)
      weight_scales_at[i] = tg_scale_offset(
          (Tile::row_blocks > 1 ? (row - side * Rows) % 128 : 0) + side * Rows +
          8 * min(4 * i + lane % 4, columns - 1) + lane / 4);
    float acc[Matrices][MP_TOKENS][columns][4] = {};

    for (int k = 0; k < stages_of_tile; k++, step++) {
      const auto &stage = shared.stage[step % Tile::stages];
      shared.ring.wait(step);
      if (!live) {
        shared.left.leave(step);
        continue;
      }
      unsigned a[MP_TOKENS][4], sa[(MP_TOKENS + 1) / 2], b[2][4], sb[2];
      const auto load_tokens = [&](int m, int segment) {
        tg_load(a[m],
                stage.x + (tokens_at ^ (segment * 32)) + 16 * m * TG_BYTES);
        // The second of two groups replaces the word they share.
        if (m % 2 || m == MP_TOKENS - 1)
          sa[m / 2] =
              tg_scales(stage.xs, segment * 512 + token_scales_at[m / 2]);
      };
      // Products take the matrices in turn, and in each the groups of two B
      // tiles. Their weights are loaded one product ahead.
      constexpr int products = 2 * groups * Matrices;
      const auto scale_word = [](int i) {
        return Matrices > 1 ? i % Matrices
                            : (i / groups * words + i % groups / 2) % 2;
      };
      const auto load_weights = [&](int i) {
        const int segment = i / (products / 2), g = i / Matrices % groups;
        const int matrix = i % Matrices;
        if (g % 2 == 0)
          sb[scale_word(i)] = tg_scales(
              stage.ws[matrix], segment * 512 + weight_scales_at[g / 2]);
        tg_load(b[i % 2], stage.w[matrix] + (weights_at ^ (segment * 32)) +
                              16 * g * TG_BYTES);
      };
#pragma unroll
      for (int m = 0; m < MP_TOKENS; m++)
        load_tokens(m, 0);
      load_weights(0);
#pragma unroll
      for (int i = 0; i < products; i++) {
        const int g = i / Matrices % groups;
        if (i + 1 < products)
          load_weights(i + 1);
        if (i + 2 == products)
          shared.left.leave(step);
#pragma unroll
        for (int m = 0; m < MP_TOKENS; m++) {
#pragma unroll
          for (int j = 0; j < 2; j++)
            tg_mma(acc[i % Matrices][m][2 * g + j], a[m], b[i % 2][2 * j],
                   b[i % 2][2 * j + 1], sa[m / 2], m % 2, sb[scale_word(i)],
                   (2 * g + j) % 4);
          if (i + 1 == products / 2)
            load_tokens(m, 1);
        }
      }
    }

    // Of matrix `m`, two neighboring outputs of a token as BF16 rounds them.
    const auto output = [&](int matrix, const float *sums) {
      return __floats2bfloat162_rn(sums[0] * p.alpha[matrix],
                                   sums[1] * p.alpha[matrix]);
    };
#pragma unroll
    for (int half = 0; half < 2 * MP_TOKENS; half++) {
      const int m = half / 2, i = half % 2 * 2;
      const int to = token + 8 * half + lane / 4;
      if constexpr (Matrices == 1) {
        bf16 *out = static_cast<bf16 *>(p.out) + size_t(to) * p.rows + row +
                    lane % 4 * 2;
#pragma unroll
        for (int n = 0; n < columns; n++)
          if (to < p.tokens && row + 8 * n < p.rows)
            *reinterpret_cast<__nv_bfloat162 *>(out + 8 * n) =
                output(0, acc[0][m][n] + i);
      } else {
        // Four lanes hold a token's 64 columns, which have 4 scales. Each lane
        // stores the codes of one, and the first lane the scales.
        static_assert(groups == 4);
        uint2 codes;
        unsigned scales = 0;
        const auto gather = [](unsigned byte, int at) {
          unsigned word = byte << (8 * at);
          word |= __shfl_xor_sync(0xffffffff, word, 1, 4);
          return word | __shfl_xor_sync(0xffffffff, word, 2, 4);
        };
#pragma unroll
        for (int g = 0; g < groups; g++) {
          float2 values[2];
          float amax = 0;
#pragma unroll
          for (int j = 0; j < 2; j++) {
            values[j] = swiglu(output(1, acc[1][m][2 * g + j] + i),
                               output(0, acc[0][m][2 * g + j] + i));
            amax = fmaxf(amax, fmaxf(fabsf(values[j].x), fabsf(values[j].y)));
          }
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1, 4));
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2, 4));
          const __nv_fp8_e4m3 scale = nvfp4_scale(amax, p.global);
          const float s = float(scale) * p.global;
          const uint2 words = {gather(nvfp4_codes(values[0], s), lane % 4),
                               gather(nvfp4_codes(values[1], s), lane % 4)};
          if (lane % 4 == g)
            codes = words;
          scales |= unsigned(scale.__x) << (8 * g);
        }
        if (to < p.tokens) {
          reinterpret_cast<uint2 *>(
              p.out)[(size_t(to) * p.rows + row) / 16 + lane % 4] = codes;
          if (lane % 4 == 0)
            *reinterpret_cast<unsigned *>(
                p.scales + scale_idx(to, row / 16, p.rows / 16)) = scales;
        }
      }
    }
  }
}

template <int Matrices, int Rows>
static int launch_mlp_prefill(Context *c, MlpProduct p, const void *x,
                              const void *const *w) {
  using Tile = MlpTile<Matrices, Rows>;
  // 2% faster for one matrix and 2% slower for two.
  constexpr auto kernel =
      mlp_prefill<Matrices, Rows,
                  std::conditional_t<Matrices == 1, cutlass, void>>;
  constexpr int smem = sizeof(typename Tile::Shared);
  static_assert(smem <= TG_SMEM);
  static const cudaError_t sized = cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  CU(sized);
  if (tg_map(&p.x, x, p.columns, p.tokens, MP_TILE))
    return -1;
  for (int m = 0; m < Matrices; m++)
    if (tg_map(&p.w[m], w[m], p.columns, p.rows, Tile::rows))
      return -1;
  p.tiles = (p.rows + Tile::rows - 1) / Tile::rows *
            ((p.tokens + MP_TILE - 1) / MP_TILE);
  CU(launch_kernel(kernel, dim3(std::min(p.tiles, c->sms)), dim3(MP_THREADS),
                   smem, false, p));
  return 0;
}
// Encodes the SwiGLU product of `tokens` rows with the up and the gate matrix,
// whose `rows` are a multiple of 128, bit for bit as gl_matmul4 and gl_quant4
// do.
extern "C" int gl_prefill_gate_up(Context *c, const void *const *w,
                                  const uint8_t *const *ws, const float *alpha,
                                  const void *x, const uint8_t *xs, void *codes,
                                  uint8_t *scales, float global, int rows,
                                  int tokens, int columns) {
  MlpProduct p{};
  p.xs = xs, p.ws[0] = ws[0], p.ws[1] = ws[1];
  p.alpha[0] = alpha[0], p.alpha[1] = alpha[1];
  p.out = codes, p.scales = scales, p.global = global;
  p.rows = rows, p.tokens = tokens, p.columns = columns;
  return launch_mlp_prefill<2, 64>(c, p, x, w);
}
// gl_matmul4 for the down matrix.
extern "C" int gl_prefill_down(Context *c, const void *w, const uint8_t *ws,
                               float alpha, const void *x, const uint8_t *xs,
                               void *out, int rows, int tokens, int columns) {
  MlpProduct p{};
  p.xs = xs, p.ws[0] = ws, p.alpha[0] = alpha, p.out = out;
  p.rows = rows, p.tokens = tokens, p.columns = columns;
  return launch_mlp_prefill<1, 80>(c, p, x, &w);
}

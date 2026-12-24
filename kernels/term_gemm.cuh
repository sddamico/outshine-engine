// NVFP4 products of the two-term rows of terms.cuh with one or more matrices
// of the same width. The tiled copies are adapted from Infernix's
// src/ops/linear/nvfp4/nvfp4_a4_tma.cuh (Apache-2.0), which began in NInfer.
//
// A tile is a range of tokens times a range of weight rows, over all columns.
// Both terms of a token add into the same accumulators, so a weight is read
// once for the two of them. L2 delivers about 6.4 TB/s, which bounds these
// products as much as the Tensor Cores do.
#include <climits>
#include <cuda.h>

constexpr int TG_COLUMNS = 128,
              TG_BYTES = TG_COLUMNS / 2;  // of a row in a stage
constexpr int TG_SCALES = 8 * TG_COLUMNS; // scale bytes of 128 rows in a stage
constexpr int TG_SMEM = 99 * 1024;        // the most a kernel can ask for
constexpr int TG_PARTS = 4;

struct alignas(128) TermGemm {
  CUtensorMap x, w[TG_PARTS];
  const uint8_t *xs, *ws[TG_PARTS]; // scales, swizzled as cuBLASLt wants them
  bf16 *out[TG_PARTS];
  float alpha[TG_PARTS];
  int rows[TG_PARTS];
  const float *inverse; // of the tokens
  int parts, tokens, columns, tiles;
};

// Two warps side by side cover `Rows` weight rows each, and `TokenWarps` such
// pairs 16 * `Tokens` tokens each. `Splits` such groups take the stages in
// turn.
template <int TokenWarps, int Tokens, int Rows, int Splits> struct TermTile {
  static constexpr int tokens = TokenWarps * Tokens * 16, rows = 2 * Rows;
  static constexpr int warps = 2 * TokenWarps, threads = 32 * warps * Splits;
  static_assert(tokens <= 128 && 128 % tokens == 0 && Rows % 16 == 0);
  // Rows that do not divide the 128 of a scale block may lie in two of them.
  static constexpr int row_blocks = 128 % Rows ? 2 : 1;
  struct Stage {
    // The swizzle of a tile starts at a multiple of 512 bytes.
    alignas(512) uint8_t x[2][tokens * TG_BYTES];
    alignas(512) uint8_t w[2][Rows * TG_BYTES];
    alignas(16) uint8_t xs[2][TG_SCALES], ws[2][row_blocks][TG_SCALES];
  };
  static constexpr int fit =
      (TG_SMEM - 512 - (Splits - 1) * tokens * rows * 4) / sizeof(Stage);
  static constexpr int stages = fit < 4 ? fit : 4;
  static_assert(stages % Splits == 0);
  struct Shared {
    Stage stage[stages];
    BulkRing<stages> ring;
    float sums[Splits > 1 ? Splits - 1 : 1][Splits > 1 ? tokens : 1][rows];
  };
  static constexpr int bytes = sizeof(Stage::x) + sizeof(Stage::w) +
                               sizeof(Stage::xs) + sizeof(Stage::ws);
};
struct TermOrigin {
  int part, row, token;
};

__device__ __forceinline__ void tg_copy_tile(void *dst, const CUtensorMap *map,
                                             int column, int row,
                                             unsigned barrier) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile."
               "mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(
                   shared_address(dst)),
               "l"(map), "r"(column), "r"(row), "r"(barrier)
               : "memory");
}
// With a cache policy of `createpolicy`.
__device__ __forceinline__ void tg_copy_tile(void *dst, const CUtensorMap *map,
                                             int column, int row,
                                             unsigned barrier,
                                             uint64_t policy) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile."
               "mbarrier::complete_tx::bytes.L2::cache_hint "
               "[%0], [%1, {%2, %3}], [%4], %5;" ::"r"(shared_address(dst)),
               "l"(map), "r"(column), "r"(row), "r"(barrier), "l"(policy)
               : "memory");
}
// Where a stage has the 16 bytes from `byte` on of a row, undoing the 64-byte
// swizzle. Flipping bit 5 gives those of the other segment of 64 columns.
__device__ __forceinline__ int tg_offset(int row, int byte) {
  return row * TG_BYTES + ((byte / 16) ^ ((row >> 1) & 3)) * 16;
}
// Loads 16 bytes of eight rows, each lane giving the address of a row's half.
__device__ __forceinline__ void tg_load(unsigned (&r)[4], const uint8_t *from) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "r"(shared_address(from))
      : "memory");
}
// Where the scales of 64 columns are. `row` counts from the first of the
// tile's blocks, and the other segment follows 512 bytes later.
__device__ __forceinline__ int tg_scale_offset(int row) {
  return row / 128 * TG_SCALES + row % 32 * 16 + row % 128 / 32 * 4;
}
__device__ __forceinline__ unsigned
tg_scales(const uint8_t (*blocks)[TG_SCALES], int offset) {
  return *reinterpret_cast<const unsigned *>(blocks[0] + offset);
}
// The lanes of a quad hold the scales of two A tiles or of four B tiles, of
// which the product takes A tile `pair` and B tile `lane`.
__device__ __forceinline__ void tg_mma(float (&c)[4], const unsigned (&a)[4],
                                       unsigned b0, unsigned b1, unsigned sa,
                                       unsigned short pair, unsigned sb,
                                       unsigned short lane) {
  asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale."
               "scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
               "%10, {0,%11}, %12, {0,%13};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
                 "r"(sa), "h"(pair), "r"(sb), "h"(lane));
}

// Tiles count tokens fastest, so that blocks which share weights run together
// and memory delivers them once.
template <class Tile>
__device__ __forceinline__ TermOrigin tg_origin(const TermGemm &p, int tile) {
  const int across = (p.tokens + Tile::tokens - 1) / Tile::tokens;
  int row = tile / across, part = 0;
  while (part + 1 < p.parts && row * Tile::rows >= p.rows[part])
    row -= (p.rows[part++] + Tile::rows - 1) / Tile::rows;
  return {part, row * Tile::rows, tile % across * Tile::tokens};
}
// Fill `step` of the ring is stage `k` of a tile. Starts the copies of its
// weights.
template <class Tile>
__device__ __forceinline__ void
tg_fill_weights(const TermGemm &p, typename Tile::Shared &shared, TermOrigin at,
                int k, int step) {
  auto &to = shared.stage[step % Tile::stages];
  const unsigned barrier = shared.ring.barrier(step);
  const size_t block_bytes = size_t(8) * p.columns;
  shared.ring.expect(step, Tile::bytes);
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const int row = at.row + i * Tile::rows / 2;
    tg_copy_tile(to.w[i], &p.w[at.part], k * TG_BYTES, row, barrier);
    // Every stage has the same number of bytes, so a block past the end is
    // read as the last one.
#pragma unroll
    for (int b = 0; b < Tile::row_blocks; b++)
      bulk_copy(to.ws[i][b],
                p.ws[at.part] +
                    min(row / 128 + b, (p.rows[at.part] - 1) / 128) *
                        block_bytes +
                    k * TG_SCALES,
                TG_SCALES, barrier);
  }
}
// Starts the copies of its tokens.
template <class Tile>
__device__ __forceinline__ void tg_fill_tokens(const TermGemm &p,
                                               typename Tile::Shared &shared,
                                               TermOrigin at, int k, int step) {
  auto &to = shared.stage[step % Tile::stages];
  const unsigned barrier = shared.ring.barrier(step);
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const int token = at.token + i * second_terms(p.tokens);
    tg_copy_tile(to.x[i], &p.x, k * TG_BYTES, token, barrier);
    bulk_copy(to.xs[i],
              p.xs + token / 128 * (size_t(8) * p.columns) + k * TG_SCALES,
              TG_SCALES, barrier);
  }
}

// A block takes every `gridDim.x`-th tile. The copies of a tile start while
// the block computes the one before.
template <int TokenWarps, int Tokens, int Rows, int Splits>
__global__ void __launch_bounds__(64 * TokenWarps * Splits, 1)
    term_gemm(const __grid_constant__ TermGemm p) {
  using Tile = TermTile<TokenWarps, Tokens, Rows, Splits>;
  extern __shared__ __align__(1024) uint8_t term_gemm_smem[];
  auto &shared = *reinterpret_cast<typename Tile::Shared *>(term_gemm_smem);
  constexpr int stages = Tile::stages, columns = Rows / 8;
  const int stages_of_tile = p.columns / TG_COLUMNS;
  const int split = threadIdx.x / (32 * Tile::warps);
  const int warp = threadIdx.x / 32 % Tile::warps, lane = threadIdx.x % 32;
  const int side = warp % 2, first_token = warp / 2 * Tokens * 16;

  TermOrigin at = tg_origin<Tile>(p, blockIdx.x);
  // The kernel before is still encoding the tokens.
  if (threadIdx.x == 0) {
    shared.ring.init();
    for (int k = 0; k < stages; k++)
      tg_fill_weights<Tile>(p, shared, at, k, k);
  }
  await_prerequisites();
  if (threadIdx.x == 0)
    for (int k = 0; k < stages; k++)
      tg_fill_tokens<Tile>(p, shared, at, k, k);
  __syncthreads();

  int first = 0; // step of the tile
  for (int tile = blockIdx.x; tile < p.tiles;
       tile += gridDim.x, first += stages_of_tile) {
    const bool more = tile + int(gridDim.x) < p.tiles;
    const TermOrigin next = more ? tg_origin<Tile>(p, tile + gridDim.x) : at;
    const bool live = at.token + first_token < p.tokens;
    const int row = at.row + side * Rows;
    float acc[Tokens][columns][4];
#pragma unroll
    for (int m = 0; m < Tokens; m++)
#pragma unroll
      for (int n = 0; n < columns; n++)
#pragma unroll
        for (int i = 0; i < 4; i++)
          acc[m][n][i] = 0;

    for (int k = split; k < stages_of_tile; k += Splits) {
      const int step = first + k;
      const auto &stage = shared.stage[step % stages];
      shared.ring.wait(step);
#pragma unroll
      for (int segment = 0; segment < 2 && live; segment++) {
        unsigned a[2][Tokens][4], sa[2][(Tokens + 1) / 2];
#pragma unroll
        for (int t = 0; t < 2; t++) {
#pragma unroll
          for (int m = 0; m < Tokens; m++)
            tg_load(a[t][m],
                    stage.x[t] + tg_offset(first_token + 16 * m + lane % 8 +
                                               lane / 8 % 2 * 8,
                                           segment * 32 + lane / 16 * 16));
#pragma unroll
          for (int m = 0; m < Tokens; m += 2)
            sa[t][m / 2] = tg_scales(
                &stage.xs[t],
                segment * 512 +
                    tg_scale_offset(at.token % 128 + first_token +
                                    16 * min(m + lane % 4 / 2, Tokens - 1) +
                                    lane % 2 * 8 + lane / 4));
        }
        // Weights are loaded one group of two B tiles before their products,
        // so that the Tensor Cores do not wait for them.
        constexpr int groups = columns / 2;
        unsigned b[2][4], sb[2];
        const auto load = [&](int g) {
          if (g % 2 == 0)
            sb[g / 2 % 2] = tg_scales(
                stage.ws[side],
                segment * 512 +
                    tg_scale_offset(row % 128 +
                                    8 * min(2 * g + lane % 4, columns - 1) +
                                    lane / 4));
          tg_load(b[g % 2],
                  stage.w[side] + tg_offset(16 * g + lane % 8 + lane / 16 * 8,
                                            segment * 32 + lane / 8 % 2 * 16));
        };
        load(0);
#pragma unroll
        for (int g = 0; g < groups; g++) {
          if (g + 1 < groups)
            load(g + 1);
#pragma unroll
          for (int t = 0; t < 2; t++)
#pragma unroll
            for (int m = 0; m < Tokens; m++)
#pragma unroll
              for (int j = 0; j < 2; j++)
                tg_mma(acc[m][2 * g + j], a[t][m], b[g % 2][2 * j],
                       b[g % 2][2 * j + 1], sa[t][m / 2], m % 2, sb[g / 2 % 2],
                       (2 * g + j) % 4);
        }
      }
      if (shared.ring.leave(step, Tile::warps)) {
        const int ahead = k + stages;
        const bool same = ahead < stages_of_tile;
        if (same || more) {
          const TermOrigin from = same ? at : next;
          const int stage = same ? ahead : ahead - stages_of_tile;
          tg_fill_weights<Tile>(p, shared, from, stage, step + stages);
          tg_fill_tokens<Tile>(p, shared, from, stage, step + stages);
        }
      }
    }

    if constexpr (Splits > 1) {
      const auto sum = [&](int part, int m, int n, int i) -> float2 & {
        return *reinterpret_cast<float2 *>(
            &shared.sums[part][first_token + 16 * m + 8 * i + lane / 4]
                        [side * Rows + 8 * n + lane % 4 * 2]);
      };
      const auto exchange = [&](auto &&move) {
#pragma unroll
        for (int m = 0; m < Tokens; m++)
#pragma unroll
          for (int n = 0; n < columns; n++)
#pragma unroll
            for (int i = 0; i < 2; i++)
              move(acc[m][n] + 2 * i, m, n, i);
      };
      // The sums of the last tile have been read.
      __syncthreads();
      if (split)
        exchange([&](const float *mine, int m, int n, int i) {
          sum(split - 1, m, n, i) = {mine[0], mine[1]};
        });
      __syncthreads();
      if (split == 0)
        exchange([&](float *mine, int m, int n, int i) {
#pragma unroll
          for (int part = 0; part < Splits - 1; part++) {
            const float2 other = sum(part, m, n, i);
            mine[0] += other.x, mine[1] += other.y;
          }
        });
    }
#pragma unroll
    for (int m = 0; m < Tokens; m++)
#pragma unroll
      for (int i = 0; i < 2; i++) {
        const int token = at.token + first_token + 16 * m + 8 * i + lane / 4;
        if (split || token >= p.tokens)
          continue;
        const float scale = p.alpha[at.part] * p.inverse[token];
        const int width = p.rows[at.part];
        bf16 *out = p.out[at.part] + size_t(token) * width + row + lane % 4 * 2;
#pragma unroll
        for (int n = 0; n < columns; n++)
          if (row + 8 * n < width)
            *reinterpret_cast<__nv_bfloat162 *>(out + 8 * n) =
                __floats2bfloat162_rn(acc[m][n][2 * i] * scale,
                                      acc[m][n][2 * i + 1] * scale);
      }
    at = next;
  }
}

static int tg_map(CUtensorMap *map, const void *data, int columns, int rows,
                  int box_rows) {
  const cuuint64_t size[] = {cuuint64_t(columns / 2), cuuint64_t(rows)},
                   stride[] = {cuuint64_t(columns / 2)};
  const cuuint32_t box[] = {TG_BYTES, cuuint32_t(box_rows)}, step[] = {1, 1};
  // The driver's function, without linking against the driver.
  static void *encode;
  if (!encode)
    CU(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &encode,
                                        12000, cudaEnableDefault));
  const CUresult e = reinterpret_cast<decltype(&cuTensorMapEncodeTiled)>(
      encode)(map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void *>(data),
              size, stride, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE,
              CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
              CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (e == CUDA_SUCCESS)
    return 0;
  snprintf(error_text, sizeof(error_text), "tensor map of %d x %d: error %d",
           rows, columns, int(e));
  return -1;
}
struct TermShape {
  int tokens, rows, splits;
  int (*launch)(TermGemm, const void *x, const void *const *w, int sms);
};
static int tg_tiles(const TermGemm &p, int tokens, int rows) {
  int down = 0;
  for (int i = 0; i < p.parts; i++)
    down += (p.rows[i] + rows - 1) / rows;
  return down * ((p.tokens + tokens - 1) / tokens);
}
template <int TokenWarps, int Tokens, int Rows, int Splits>
static int launch_term_gemm(TermGemm p, const void *x, const void *const *w,
                            int sms) {
  using Tile = TermTile<TokenWarps, Tokens, Rows, Splits>;
  constexpr auto kernel = term_gemm<TokenWarps, Tokens, Rows, Splits>;
  constexpr int smem = sizeof(typename Tile::Shared);
  static_assert(smem <= TG_SMEM);
  static const cudaError_t sized = cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  CU(sized);
  if (tg_map(&p.x, x, p.columns, second_terms(p.tokens) + p.tokens,
             Tile::tokens))
    return -1;
  for (int i = 0; i < p.parts; i++)
    if (tg_map(&p.w[i], w[i], p.columns, p.rows[i], Rows))
      return -1;
  p.tiles = tg_tiles(p, Tile::tokens, Tile::rows);
  CU(launch_kernel(kernel, dim3(std::min(p.tiles, sms)), dim3(Tile::threads),
                   smem, true, p));
  return 0;
}
template <int TokenWarps, int Tokens, int Rows, int Splits = 1>
constexpr TermShape term_shape = {
    16 * TokenWarps * Tokens, 2 * Rows, Splits,
    launch_term_gemm<TokenWarps, Tokens, Rows, Splits>};
constexpr TermShape term_shapes[] = {
    term_shape<2, 1, 32, 2>, term_shape<4, 1, 32>, term_shape<4, 1, 64>,
    term_shape<4, 1, 80>,    term_shape<4, 2, 64>, term_shape<4, 2, 80>,
    term_shape<4, 2, 112>,   term_shape<4, 2, 160>};
// Relative time of a product: every round of blocks takes as long as a full
// one. Fitted to measurements of the wide shapes at 64 to 1,024 tokens. The one
// with splits adds in another order. It only wins up to its 32 tokens, and must
// not serve more, so that products round alike whatever is multiplied with
// them.
static int tg_cost(const TermGemm &p, const TermShape &s, int sms) {
  if (s.splits > 1 && p.tokens > s.tokens)
    return INT_MAX;
  const int rounds = (tg_tiles(p, s.tokens, s.rows) + sms - 1) / sms;
  return rounds * (7300 + s.tokens * s.rows);
}

// Multiplies the `n` rows that gl_quant4_terms encoded with `parts` matrices of
// `rows` by `columns`.
extern "C" int gl_multiply_terms(Context *c, const void *const *w,
                                 const void *const *ws, const float *alpha,
                                 const int *rows, void *const *out, int parts,
                                 const void *x, const void *xs,
                                 const void *inverse, int n, int columns) {
  if (parts > TG_PARTS || columns % TG_COLUMNS || columns < 4 * TG_COLUMNS) {
    snprintf(error_text, sizeof(error_text), "invalid term product: %d x %d",
             parts, columns);
    return -1;
  }
  TermGemm p{};
  p.xs = (const uint8_t *)xs, p.inverse = (const float *)inverse;
  p.parts = parts, p.tokens = n, p.columns = columns;
  for (int i = 0; i < parts; i++) {
    p.ws[i] = (const uint8_t *)ws[i], p.out[i] = (bf16 *)out[i];
    p.alpha[i] = alpha[i], p.rows[i] = rows[i];
  }
  const auto *const best =
      std::min_element(std::begin(term_shapes), std::end(term_shapes),
                       [&](const TermShape &a, const TermShape &b) {
                         return tg_cost(p, a, c->sms) < tg_cost(p, b, c->sms);
                       });
  return best->launch(p, x, w, c->sms);
}

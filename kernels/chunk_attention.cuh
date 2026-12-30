// Causal attention for prompt chunks, with both products on INT8 Tensor Cores,
// which multiply four times as fast as BF16's.
//
// chunk_codes first turns the keys and values a chunk reads into signed bytes,
// each against its own largest magnitude, laid out as the MMAs load them. A
// layer with HistoryCodes keeps them for later passes, which encode only what
// is new. The BF16 ring of a layer may then be shorter than its window: a pass
// reads it from the tile on that holds the first new position.
//
// A chunk_attention block serves one KV head and CA_WARPS consecutive tokens.
// Warp w holds the 16 grouped heads of token w as the 16 rows of its MMAs, so
// every warp reads the same 128-key tiles. A ring holds tiles, each with its
// keys and values, so that warps need not wait for each other at every tile.
// Softmax runs online in base 2 on the score fragments. A tile's weights, times
// the scales of their values, become unsigned bytes against the row's largest
// one in that tile, so keys far below the global maximum keep their precision.
//
// Key tiles are divided over `splits` blocks to fill the GPU's SMs. Without
// kept codes, a history whose own do not fit CA_CODES takes several launches.
// Each block publishes a maximum, a weight sum and a value sum per row, and
// attention_combine folds them. Rows whose sums do not fit CA_PARTIAL take
// turns.
constexpr int CA_DIM = 128, CA_HEADS = 16, CA_KV_HEADS = 2, CA_KEYS = 128;
constexpr int CA_WARPS = 8, CA_THREADS = CA_WARPS * 32;
constexpr int CA_STAGES = 2;
constexpr size_t CA_RECORD = (CA_DIM + 2) * sizeof(float);

// Keys by [key][dimension] or values by [dimension][column], both swizzled.
// ca_key orders the columns. A code of 1 stands for the key's scale.
struct ChunkTile {
  uint8_t codes[CA_KEYS * CA_DIM];
  float scales[CA_KEYS];
};
// Tile t takes slot t % slots, and slots are in pages that may lie anywhere.
constexpr int CA_PAGES = 512; // 1M positions in pages of 16 tiles
struct TilePages {
  ChunkTile *tiles; // [page][KV head][keys, values][slot in the page]
  int slots, page_slots;
  int stride; // tiles from one page to the next
  __host__ __device__ __forceinline__ size_t
  offset(int kind, int t, const uint16_t *pages) const {
    const int slot = t % slots;
    return size_t(pages[slot / page_slots]) * stride + kind * page_slots +
           slot % page_slots;
  }
};
// The kept codes of a layer cover positions `first` to `end`. Whoever
// overwrites one of these in the cache moves `end` back to it.
struct HistoryCodes {
  TilePages layout;
  int first, end;
  // The page of each run of slots, or null for one page.
  const uint16_t *pages;
};
struct ChunkAttention {
  const bf16 *q, *k, *v, *kc, *vc;
  TilePages tiles;
  uint16_t pages[CA_PAGES];
  float *ml, *partial;
  int pos, rows;
  int first_row;              // of this launch
  int capacity;               // slots of the KV ring
  int window;                 // newest keys a query may read, itself included
  int first_tile, tile_count; // those of this launch
  int splits, first_split, records; // records of a row over all launches
  ChunkTree tree;
};
// Conversations that share a launch. Their rows follow each other in the pass.
constexpr int CA_LANES = 8;
struct ChunkLanes {
  ChunkAttention lane[CA_LANES];
  int first[CA_LANES]; // row, tile or block of each lane, as the kernel counts
                       // them
  __device__ __forceinline__ int of(int i) const {
    int lane = 0;
    for (int j = 1; j < CA_LANES; j++)
      lane += i >= first[j];
    return lane;
  }
};

// Offset of 16 codes. The eight lanes that load one 8x8 matrix read eight
// different shared-memory banks.
__device__ __forceinline__ unsigned ca_codes(int row, int vec) {
  return unsigned(row * 8 + (vec ^ (row & 7))) * 16;
}
// Lane 4g + part holds the scores of keys 8n + 2 part and the next one, but an
// MMA takes four adjacent columns from it. Column 16b + 4 part + i of the value
// product is therefore this key.
__device__ __forceinline__ int ca_key(int b, int part, int i) {
  return 16 * b + 8 * (i / 2) + 2 * part + i % 2;
}
__device__ __forceinline__ void ca_load(uint32_t (&r)[4], unsigned address) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
               "{%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(address)
               : "memory");
}
__device__ __forceinline__ void ca_mma_s8(int (&c)[4], const uint32_t (&a)[4],
                                          uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
               "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%0, %1, %2, %3};"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ca_mma_u8(int (&c)[4], const uint32_t (&a)[4],
                                          uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
               "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%0, %1, %2, %3};"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// The low byte of the result is x * scale, rounded.
__device__ __forceinline__ uint32_t ca_code(float x, float scale) {
  return __float_as_uint(__fmaf_rn(x, scale, 12582912.f));
}
__device__ __forceinline__ uint32_t ca_bytes(uint32_t a, uint32_t b, uint32_t c,
                                             uint32_t d) {
  return __byte_perm(__byte_perm(a, b, 0x0040), __byte_perm(c, d, 0x0040),
                     0x5410);
}
__device__ __forceinline__ float ca_top(float x, int lanes) {
#pragma unroll
  for (int delta = lanes / 2; delta; delta /= 2)
    x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, delta));
  return x;
}

__device__ __forceinline__ void ca_read(float (&x)[4], const bf16 *p) {
  const uint2 data = *reinterpret_cast<const uint2 *>(p);
  const float2 low = __bfloat1622float2(
                   reinterpret_cast<const __nv_bfloat162 &>(data.x)),
               high = __bfloat1622float2(
                   reinterpret_cast<const __nv_bfloat162 &>(data.y));
  x[0] = low.x, x[1] = low.y, x[2] = high.x, x[3] = high.y;
}
__device__ __forceinline__ float ca_largest(const float (&x)[4]) {
  return fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])),
               fmaxf(fabsf(x[2]), fabsf(x[3])));
}

// Encodes the keys or values of one KV head, as `kind` counts them. A warp
// encodes the four keys of one MMA column group, a lane four dimensions of
// each.
template <int Warps>
__device__ __forceinline__ void encode_tile(const ChunkAttention &a, int index,
                                            int kind) {
  __shared__ __align__(16) uint8_t tile[CA_KEYS * CA_DIM];
  const int kh = kind / 2, lane = threadIdx.x % 32;
  const bool values = kind % 2;
  const int base = index * CA_KEYS;
  const int end = a.pos + a.rows;
  const bf16 *cache = values ? a.vc : a.kc, *chunk = values ? a.v : a.k;
  ChunkTile &out = a.tiles.tiles[a.tiles.offset(kind, index, a.pages)];
  for (int group = threadIdx.x / 32; group < CA_KEYS / 4; group += Warps) {
    uint32_t code[4][4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int key = ca_key(group / 4, group % 4, i), t = base + key;
      float x[4] = {0, 0, 0, 0};
      if (t < end) {
        const bf16 *row = t < a.pos
                              ? cache + size_t(t % a.capacity) * 2 * CA_DIM
                              : chunk + size_t(t - a.pos) * 2 * CA_DIM;
        ca_read(x, row + kh * CA_DIM + 4 * lane);
      }
      const float top = ca_top(ca_largest(x), 32);
      const float scale = top > 0 ? 127 / top : 0;
#pragma unroll
      for (int j = 0; j < 4; j++)
        code[i][j] = ca_code(x[j], scale);
      if (lane == i)
        out.scales[key] = top * (1.f / 127);
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const unsigned at =
          values ? ca_codes(4 * lane + i, group / 4) + group % 4 * 4
                 : ca_codes(ca_key(group / 4, group % 4, i), lane / 4) +
                       lane % 4 * 4;
      *reinterpret_cast<uint32_t *>(tile + at) =
          values ? ca_bytes(code[0][i], code[1][i], code[2][i], code[3][i])
                 : ca_bytes(code[i][0], code[i][1], code[i][2], code[i][3]);
    }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < int(sizeof(tile)) / 16; i += Warps * 32)
    reinterpret_cast<uint4 *>(out.codes)[i] =
        reinterpret_cast<const uint4 *>(tile)[i];
}
// Grid: [tiles, keys and values of each KV head].
template <int Warps>
__global__ void __launch_bounds__(Warps * 32)
    chunk_codes(const __grid_constant__ ChunkAttention a) {
  encode_tile<Warps>(a, a.first_tile + blockIdx.x, blockIdx.y);
}
template <int Warps>
__global__ void __launch_bounds__(Warps * 32)
    lane_codes(const __grid_constant__ ChunkLanes l) {
  const int i = l.of(blockIdx.x);
  const ChunkAttention &a = l.lane[i];
  encode_tile<Warps>(a, a.first_tile + blockIdx.x - l.first[i], blockIdx.y);
}

// One stage for both: waiting for keys and values apart takes twice the
// refills, whose latency stalls the warps ahead.
struct ChunkStage {
  ChunkTile keys, values;
};
struct ChunkShared {
  ChunkStage stages[CA_STAGES];
  BulkRing<CA_STAGES> ring;
};

template <bool Tree>
__device__ __forceinline__ void attend_chunk(const ChunkAttention &a, int block,
                                             int kh, int split) {
  extern __shared__ __align__(16) uint8_t chunk_smem[];
  auto &shared = *reinterpret_cast<ChunkShared *>(chunk_smem);
  const int first = a.first_row + block * CA_WARPS;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int group = lane / 4, part = lane % 4;
  const bool live = first + warp < a.rows, tree = Tree && live && a.tree.on;
  const int query = a.pos + first + warp;
  // Oldest position the row reads. A tree row can sit nearer the context
  // than its slot.
  const int oldest =
      (tree ? a.pos + a.tree.depth[first + warp] : query) - a.window + 1;
  const uint32_t reads = tree ? a.tree.reads[first + warp] : 0;
  const int last = a.pos + min(first + CA_WARPS, a.rows) - 1;
  const int low = max(0, a.pos + (Tree ? 0 : first) - a.window + 1);
  const int tile0 = max(low / CA_KEYS, a.first_tile);
  const int count =
      max(0, min(last / CA_KEYS + 1, a.first_tile + a.tile_count) - tile0);
  const int begin = tile0 + split * count / a.splits;
  const int end = tile0 + (split + 1) * count / a.splits;

  const int warps = min(CA_WARPS, a.rows - first), steps = end - begin;
  const auto fill = [&](int step) {
    ChunkStage &stage = shared.stages[step % CA_STAGES];
    const unsigned barrier = shared.ring.barrier(step);
    const auto copy = [&](ChunkTile &tile, int kind) {
      bulk_copy(&tile,
                &a.tiles.tiles[a.tiles.offset(kind, begin + step, a.pages)],
                sizeof(ChunkTile), barrier);
    };
    shared.ring.expect(step, sizeof(ChunkStage));
    copy(stage.keys, 2 * kh);
    copy(stage.values, 2 * kh + 1);
  };
  const auto leave = [&](int step) {
    if (shared.ring.leave(step, warps) && step + CA_STAGES < steps)
      fill(step + CA_STAGES);
  };
  if (tid == 0) {
    shared.ring.init();
    for (int step = 0; step < min(CA_STAGES, steps); step++)
      fill(step);
  }
  __syncthreads();
  if (!live)
    return;

  // A lane's part of an MMA covers rows group and group + 8.
  uint32_t qf[CA_DIM / 32][4] = {};
  float qs[2] = {0, 0};
#pragma unroll
  for (int h = 0; h < 2; h++) {
    const size_t head = size_t(first + warp) * CA_KV_HEADS * CA_HEADS +
                        kh * CA_HEADS + group + h * 8;
    float x[CA_DIM / 16][4], top = 0;
#pragma unroll
    for (int b = 0; b < CA_DIM / 16; b++) {
      ca_read(x[b], a.q + head * CA_DIM + 16 * b + 4 * part);
      top = fmaxf(top, ca_largest(x[b]));
    }
    top = ca_top(top, 4);
    const float scale = top > 0 ? 127 / top : 0;
#pragma unroll
    for (int b = 0; b < CA_DIM / 16; b++)
      qf[b / 2][b % 2 * 2 + h] =
          ca_bytes(ca_code(x[b][0], scale), ca_code(x[b][1], scale),
                   ca_code(x[b][2], scale), ca_code(x[b][3], scale));
    // Turns a product of codes and key scales into a score in units of log2,
    // divided by sqrt(CA_DIM). Not zero, for the sake of an infinite maximum.
    qs[h] =
        fmaxf(top, 1e-30f) * (0.08838834764831845f * 1.4426950408889634f / 127);
  }

  constexpr int key_tiles = CA_KEYS / 8, dim_tiles = CA_DIM / 8;
  // The row and the 16 codes a lane loads for its part of four 8x8 matrices.
  const int load_row = lane % 8 + lane / 16 * 8, load_vec = lane / 8 % 2;
  float maximum[2] = {-INFINITY, -INFINITY}; // in units of qs
  float sum[2] = {0, 0};
  float acc[dim_tiles][4];
#pragma unroll
  for (auto &row : acc)
#pragma unroll
    for (auto &sum : row)
      sum = 0;

  for (int step = 0; step < steps; step++) {
    const int base = (begin + step) * CA_KEYS;
    const auto &[keys, values] = shared.stages[step % CA_STAGES];
    shared.ring.wait(step);
    if (base > query || base + CA_KEYS <= oldest) {
      leave(step);
      continue;
    }
    float s[key_tiles][4], top[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int n = 0; n < key_tiles; n += 2) {
      int dot[2][4] = {};
#pragma unroll
      for (int d = 0; d < CA_DIM / 32; d++) {
        uint32_t kf[4];
        ca_load(kf, shared_address(keys.codes) +
                        ca_codes(n * 8 + load_row, 2 * d + load_vec));
        ca_mma_s8(dot[0], qf[d], kf[0], kf[1]);
        ca_mma_s8(dot[1], qf[d], kf[2], kf[3]);
      }
#pragma unroll
      for (int m = 0; m < 2; m++) {
        const float2 ks = *reinterpret_cast<const float2 *>(
            &keys.scales[8 * (n + m) + 2 * part]);
#pragma unroll
        for (int i = 0; i < 4; i++) {
          s[n + m][i] = float(dot[m][i]) * (i % 2 ? ks.y : ks.x);
          top[i / 2] = fmaxf(top[i / 2], s[n + m][i]);
        }
      }
    }
    const bool branches = tree && base + CA_KEYS > a.pos;
    if (base + CA_KEYS - 1 > query || base < oldest || branches) {
      top[0] = top[1] = -INFINITY;
#pragma unroll
      for (int n = 0; n < key_tiles; n++)
#pragma unroll
        for (int i = 0; i < 2; i++) {
          const int t = base + 8 * n + 2 * part + i;
          if (t > query || t < oldest ||
              (branches && t >= a.pos && !(reads >> (t - a.pos) & 1)))
            s[n][i] = s[n][i + 2] = -INFINITY;
          top[0] = fmaxf(top[0], s[n][i]);
          top[1] = fmaxf(top[1], s[n][i + 2]);
        }
    }
    float keep[2], largest[2] = {0, 0};
#pragma unroll
    for (int h = 0; h < 2; h++) {
      // A tile that is read holds a key of every row, so `next` is finite.
      const float next = fmaxf(maximum[h], ca_top(top[h], 4));
      keep[h] = fast_exp2((maximum[h] - next) * qs[h]);
      maximum[h] = next;
      sum[h] *= keep[h];
    }
#pragma unroll
    for (int n = 0; n < key_tiles; n++) {
      const float2 vs =
          *reinterpret_cast<const float2 *>(&values.scales[8 * n + 2 * part]);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float w = fast_exp2(
            __fmaf_rn(s[n][i], qs[i / 2], -maximum[i / 2] * qs[i / 2]));
        sum[i / 2] += w;
        s[n][i] = w * (i % 2 ? vs.y : vs.x);
        largest[i / 2] = fmaxf(largest[i / 2], s[n][i]);
      }
    }
    float unit[2], scale[2];
#pragma unroll
    for (int h = 0; h < 2; h++) {
      largest[h] = ca_top(largest[h], 4);
      scale[h] = largest[h] > 0 ? 255 / largest[h] : 0;
      unit[h] = largest[h] * (1.f / 255);
    }
    uint32_t weights[CA_KEYS / 32][4];
#pragma unroll
    for (int b = 0; b < CA_KEYS / 16; b++)
#pragma unroll
      for (int h = 0; h < 2; h++)
        weights[b / 2][b % 2 * 2 + h] =
            ca_bytes(ca_code(s[2 * b][2 * h], scale[h]),
                     ca_code(s[2 * b][2 * h + 1], scale[h]),
                     ca_code(s[2 * b + 1][2 * h], scale[h]),
                     ca_code(s[2 * b + 1][2 * h + 1], scale[h]));
#pragma unroll
    for (int n = 0; n < dim_tiles; n += 2) {
      int part_sum[2][4] = {};
#pragma unroll
      for (int j = 0; j < CA_KEYS / 32; j++) {
        uint32_t vf[4];
        ca_load(vf, shared_address(values.codes) +
                        ca_codes(n * 8 + load_row, 2 * j + load_vec));
        ca_mma_u8(part_sum[0], weights[j], vf[0], vf[1]);
        ca_mma_u8(part_sum[1], weights[j], vf[2], vf[3]);
      }
#pragma unroll
      for (int i = 0; i < 8; i++)
        acc[n + i / 4][i % 4] =
            __fmaf_rn(float(part_sum[i / 4][i % 4]), unit[i % 4 / 2],
                      acc[n + i / 4][i % 4] * keep[i % 4 / 2]);
    }
    leave(step);
  }
#pragma unroll
  for (int h = 0; h < 2; h++) {
    sum[h] += __shfl_xor_sync(0xffffffff, sum[h], 1);
    sum[h] += __shfl_xor_sync(0xffffffff, sum[h], 2);
    const size_t head =
        size_t(first - a.first_row + warp) * CA_KV_HEADS * CA_HEADS +
        kh * CA_HEADS + group + h * 8;
    const size_t record = head * a.records + a.first_split + split;
    if (part == 0)
      *reinterpret_cast<float2 *>(a.ml + record * 2) =
          make_float2(maximum[h] * qs[h], sum[h]);
#pragma unroll
    for (int n = 0; n < dim_tiles; n++)
      *reinterpret_cast<float2 *>(a.partial + record * CA_DIM + 8 * n +
                                  2 * part) =
          make_float2(acc[n][2 * h], acc[n][2 * h + 1]);
  }
}
// Grid: [token blocks, KV heads, splits], which lanes put in one dimension
// since each has its own splits. Prompts do without the tree's masks.
template <bool Tree>
__global__ void __launch_bounds__(CA_THREADS)
    chunk_attention(const __grid_constant__ ChunkAttention a) {
  attend_chunk<Tree>(a, blockIdx.x, blockIdx.y, blockIdx.z);
}
__global__ void __launch_bounds__(CA_THREADS)
    lane_attention(const __grid_constant__ ChunkLanes l) {
  const int i = l.of(blockIdx.x), block = blockIdx.x - l.first[i];
  const int blocks = (l.lane[i].rows + CA_WARPS - 1) / CA_WARPS;
  attend_chunk<true>(l.lane[i], block % blocks, block / blocks % CA_KV_HEADS,
                     block / (blocks * CA_KV_HEADS));
}

// What a launch reads for one conversation.
struct ChunkShare {
  int rows, tiles;
  int splits;
  [[nodiscard]] int blocks() const {
    return (rows + CA_WARPS - 1) / CA_WARPS * CA_KV_HEADS;
  }
  [[nodiscard]] size_t records() const {
    return size_t(rows) * CA_KV_HEADS * CA_HEADS * splits;
  }
};
// Chooses the fewest splits that leave few SMs idle in the last round of
// blocks. Those of each share follow its tiles, so that all blocks read about
// as many, and their records must fit `bytes`.
static void chunk_attention_splits(ChunkShare *shares, int count, size_t bytes,
                                   int sms) {
  int longest = 1;
  for (int i = 0; i < count; i++)
    longest = std::max(longest, shares[i].tiles);
  ChunkShare tried[CA_LANES];
  std::copy_n(shares, count, tried);
  float filled = 0;
  for (int s = 1; s <= std::min(128, longest); s++) {
    int blocks = 0;
    size_t records = 0;
    for (int i = 0; i < count; i++) {
      ChunkShare &share = tried[i];
      share.splits = std::max(1, (share.tiles * s + longest - 1) / longest);
      blocks += share.blocks() * share.splits;
      records += share.records();
    }
    if (records * CA_RECORD > bytes)
      break;
    const int rounds = (blocks + sms - 1) / sms;
    const float fill = float(blocks) / float(rounds * sms);
    if (fill > filled + 0.02f) {
      filled = fill;
      std::copy_n(tried, count, shares);
    }
  }
}

// Moves the ends of `codes` past a pass that reads `tiles` tiles from tile
// `first` on. Returns the first of them to encode.
static int extend_codes(HistoryCodes &codes, int end, int first, int tiles) {
  const int begin = first * CA_KEYS;
  if (begin < codes.first || begin > codes.end)
    codes.first = codes.end = begin;
  const int missing = codes.end / CA_KEYS;
  codes.end = end;
  codes.first =
      std::max(codes.first, (first + tiles - codes.layout.slots) * CA_KEYS);
  return missing;
}

// Has `a` read the kept codes, up to tile `last`.
static void read_codes(ChunkAttention &a, const HistoryCodes &codes, int last) {
  a.tiles = codes.layout;
  if (codes.pages)
    memcpy(a.pages, codes.pages,
           (last / a.tiles.page_slots + 1) * sizeof(uint16_t));
}

// Blocks that have an SM each finish sooner with all of its threads.
static void launch_chunk_codes(const ChunkAttention &a, int sms) {
  const dim3 grid(a.tile_count, 2 * CA_KV_HEADS);
  if (int(grid.x * grid.y) <= sms)
    chunk_codes<32><<<grid, 1024>>>(a);
  else
    chunk_codes<CA_WARPS><<<grid, CA_THREADS>>>(a);
}

// Encodes what attention over the rows of `a` would, for passes without
// queries.
static cudaError_t launch_history_codes(ChunkAttention a, HistoryCodes &codes,
                                        int sms) {
  const int first = std::max(0, a.pos - a.window + 1) / CA_KEYS;
  const int end = (a.pos + a.rows - 1) / CA_KEYS + 1;
  if (end - first > codes.layout.slots)
    return cudaErrorInvalidValue;
  a.first_tile = extend_codes(codes, a.pos + a.rows, first, end - first);
  a.tile_count = end - a.first_tile;
  read_codes(a, codes, end - 1);
  launch_chunk_codes(a, sms);
  return cudaGetLastError();
}

static cudaError_t launch_chunk_attention(Context *c, ChunkAttention a,
                                          bf16 *out, const bf16 *gate,
                                          HistoryCodes *codes) {
  constexpr int smem = sizeof(ChunkShared);
  const auto attend =
      a.tree.on ? chunk_attention<true> : chunk_attention<false>;
  if (auto e = cudaFuncSetAttribute(
          attend, cudaFuncAttributeMaxDynamicSharedMemorySize, smem))
    return e;

  constexpr int workspace = CA_CODES / (2 * CA_KV_HEADS * sizeof(ChunkTile));
  const int first = std::max(0, a.pos - a.window + 1) / CA_KEYS;
  const int tiles = (a.pos + a.rows - 1) / CA_KEYS - first + 1;
  const bool kept = codes && tiles <= codes->layout.slots;
  const int longest = kept ? tiles : workspace;
  const int launches = (tiles + longest - 1) / longest;
  // A block reads fewer tiles than the chunk once the window is full.
  const int read = std::min(a.pos + CA_WARPS, a.window) / CA_KEYS;
  constexpr int row_heads = CA_KV_HEADS * CA_HEADS;
  const int most_rows =
      int(CA_PARTIAL / (row_heads * CA_RECORD * launches)) & -CA_WARPS;
  // Without kept codes every launch encodes its own tiles.
  HistoryCodes scratch{
      {(ChunkTile *)c->chunk_workspace, workspace, workspace, 0},
      0,
      0,
      nullptr};
  int missing = first;
  if (kept) {
    missing = extend_codes(*codes, a.pos + a.rows, first, tiles);
  } else {
    codes = &scratch;
  }
  read_codes(a, *codes, first + tiles - 1);
  a.ml = (float *)((char *)c->chunk_workspace + CA_CODES);
  for (; a.first_row < a.rows; a.first_row += most_rows) {
    const int rows = std::min(most_rows, a.rows - a.first_row);
    const int blocks = (rows + CA_WARPS - 1) / CA_WARPS;
    const int heads = rows * row_heads;
    ChunkShare share{rows, read / launches, 1};
    chunk_attention_splits(&share, 1, CA_PARTIAL / launches, c->sms);
    a.splits = share.splits;
    a.records = a.splits * launches;
    a.partial = a.ml + size_t(heads) * a.records * 2;
    for (int i = 0; i < launches; i++) {
      a.first_split = i * a.splits;
      a.first_tile = first + i * longest;
      a.tile_count = std::min(longest, tiles - i * longest);
      ChunkAttention coded = a;
      coded.first_tile = std::max(a.first_tile, missing);
      coded.tile_count -= coded.first_tile - a.first_tile;
      if (coded.tile_count > 0)
        launch_chunk_codes(coded, c->sms);
      attend<<<dim3(blocks, CA_KV_HEADS, a.splits), CA_THREADS, smem>>>(a);
    }
    const size_t done = size_t(a.first_row) * row_heads * CA_DIM;
    launch_combine<16>(heads, a.records, a.ml, a.partial, out + done,
                       gate ? gate + done : nullptr);
  }
  return cudaGetLastError();
}

// Attention of several conversations in the launches of one. `lanes` hold the
// queries, keys, values and cache of each and count their rows from 0.
static cudaError_t launch_lane_attention(Context *c, ChunkLanes l, int count,
                                         HistoryCodes *const *codes, bf16 *out,
                                         const bf16 *gate) {
  constexpr int smem = sizeof(ChunkShared);
  if (auto e = cudaFuncSetAttribute(
          lane_attention, cudaFuncAttributeMaxDynamicSharedMemorySize, smem))
    return e;
  ChunkLanes coded = l;
  ChunkShare shares[CA_LANES];
  int missing = 0;
  for (int i = 0; i < CA_LANES; i++) {
    coded.first[i] = missing;
    if (i >= count)
      continue;
    ChunkAttention &a = l.lane[i];
    a.first_tile = std::max(0, a.pos - a.window + 1) / CA_KEYS;
    a.tile_count = (a.pos + a.rows - 1) / CA_KEYS - a.first_tile + 1;
    const int from =
        extend_codes(*codes[i], a.pos + a.rows, a.first_tile, a.tile_count);
    read_codes(a, *codes[i], a.first_tile + a.tile_count - 1);
    ChunkAttention &fresh = coded.lane[i] = a;
    fresh.first_tile = std::max(a.first_tile, from);
    fresh.tile_count -= fresh.first_tile - a.first_tile;
    missing += fresh.tile_count;
    shares[i] = {a.rows, a.tile_count, 1};
  }
  const dim3 tiles(missing, 2 * CA_KV_HEADS);
  if (int(tiles.x * tiles.y) <= c->sms)
    lane_codes<32><<<tiles, 1024>>>(coded);
  else
    lane_codes<CA_WARPS><<<tiles, CA_THREADS>>>(coded);

  chunk_attention_splits(shares, count, CA_PARTIAL, c->sms);
  size_t records = 0;
  for (int i = 0; i < count; i++)
    records += shares[i].records();
  auto *ml = (float *)((char *)c->chunk_workspace + CA_CODES);
  float *partial = ml + records * 2;
  int blocks = 0;
  for (int i = 0; i < CA_LANES; i++) {
    l.first[i] = blocks;
    if (i >= count)
      continue;
    ChunkAttention &a = l.lane[i];
    a.splits = a.records = shares[i].splits;
    a.ml = ml, a.partial = partial;
    ml += shares[i].records() * 2, partial += shares[i].records() * CA_DIM;
    blocks += shares[i].blocks() * shares[i].splits;
  }
  lane_attention<<<blocks, CA_THREADS, smem>>>(l);
  // Neighbours with as many splits share a launch.
  for (int i = 0; i < count;) {
    const ChunkAttention &a = l.lane[i];
    int heads = 0;
    for (; i < count && shares[i].splits == a.splits; i++)
      heads += shares[i].rows * CA_KV_HEADS * CA_HEADS;
    launch_combine<16>(heads, a.splits, a.ml, a.partial, out, gate);
    out += size_t(heads) * CA_DIM;
    gate = gate ? gate + size_t(heads) * CA_DIM : nullptr;
  }
  return cudaGetLastError();
}

// `prepare_qk` for the rows of every lane.
__global__ void lane_qk(const __grid_constant__ ChunkLanes l, float eps,
                        float theta, float multiplier) {
  const int i = l.of(blockIdx.y);
  const ChunkAttention &a = l.lane[i];
  prepare_head(blockIdx.y - l.first[i], blockIdx.x, const_cast<bf16 *>(a.q),
               const_cast<bf16 *>(a.k), a.v, const_cast<bf16 *>(a.kc),
               const_cast<bf16 *>(a.vc), CA_KV_HEADS * CA_HEADS, CA_KV_HEADS,
               a.pos, a.capacity, eps, theta, multiplier, a.tree);
}
// A conversation's part of a verify pass, as the engine declares it.
struct AttentionLane {
  void *kc, *vc;
  HistoryCodes *codes;
  const void *tree; // null for a chain
  int pos, rows, capacity, window;
};
// Prepares the queries and keys of several conversations, appends to their
// caches and attends, in as many launches as one takes. The rows of the lanes
// follow each other.
extern "C" int gl_lane_attention(Context *c, void *q, void *k, const void *v,
                                 const void *gate, void *out,
                                 const AttentionLane *lanes, int count,
                                 float eps, float theta, float multiplier) {
  ChunkLanes l{};
  HistoryCodes *codes[CA_LANES];
  bool fits = count > 0 && count <= CA_LANES;
  int rows = 0;
  for (int i = 0; i < CA_LANES; i++) {
    l.first[i] = rows;
    if (!fits || i >= count)
      continue;
    const AttentionLane &from = lanes[i];
    ChunkAttention &a = l.lane[i];
    const size_t keys = size_t(rows) * CA_KV_HEADS * CA_DIM;
    a.q = (const bf16 *)q + keys * CA_HEADS;
    a.k = (const bf16 *)k + keys, a.v = (const bf16 *)v + keys;
    a.kc = (const bf16 *)from.kc, a.vc = (const bf16 *)from.vc;
    a.pos = from.pos, a.rows = from.rows;
    a.capacity = from.capacity, a.window = from.window;
    a.tree = chunk_tree(from.tree);
    codes[i] = from.codes;
    rows += from.rows;
    const int oldest = std::max(0, from.pos - from.window + 1) / CA_KEYS;
    fits = from.rows > 0 && (!from.tree || from.rows <= TREE_ROWS) &&
           (from.pos + from.rows - 1) / CA_KEYS - oldest <
               from.codes->layout.slots;
  }
  if (!fits) {
    snprintf(error_text, sizeof(error_text),
             "unsupported lanes of a verify pass");
    return -1;
  }
  lane_qk<<<dim3(CA_KV_HEADS * CA_HEADS + CA_KV_HEADS, rows), 128>>>(
      l, eps, theta, multiplier);
  CU(cudaGetLastError());
  CU(launch_lane_attention(c, l, count, codes, (bf16 *)out,
                           (const bf16 *)gate));
  return 0;
}

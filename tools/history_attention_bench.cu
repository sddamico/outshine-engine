// Times global attention over histories of up to 1M tokens, one layer at a
// time, on random codes. With BASELINE it also times another version of the
// kernel by turns with this one and compares their outputs.
//
// nvcc -std=c++17 -O3 -gencode arch=compute_120a,code=sm_120a \
//   -DBASELINE='"/path/to/kernels/chunk_attention.cuh"' \
//   tools/history_attention_bench.cu -lcublasLt -lcublas -lnvidia-ml \
//   -o history_attention_bench
// ./history_attention_bench [-r rows,...] [history...]
// ./history_attention_bench 32@1048576+32@8192 (lanes of one verify pass)
//
// A history that fits L2 several times over would stay there from one launch
// to the next, which it does not between the layers of a pass. The launches
// therefore take turns on as many layers as 1M tokens of codes hold.
#include "../kernels/engine.cu"
#include <cstdlib>
#include <ctime>
#include <nvml.h>
#include <string>
#include <vector>

#define CK(x)                                                                  \
  do {                                                                         \
    auto e = (x);                                                              \
    if (e != cudaSuccess) {                                                    \
      printf("%s: %s\n", #x, cudaGetErrorString(e));                           \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

#ifdef BASELINE
// What an argument's type would find outside of the namespace, or C has once.
#define gl_lane_attention baseline_lane_attention
#define ca_read baseline_read
namespace baseline {
#include BASELINE
}
#undef gl_lane_attention
#undef ca_read
#endif

constexpr int MOST_ROWS = 1536, PAGE = 2048, HISTORY = 1 << 20, RING = 4096;
constexpr int HEADS = CA_KV_HEADS * CA_HEADS;

struct Inputs {
  bf16 *q, *k, *v, *kc, *vc;
  void *tiles;
  bf16 *out[2];
};

__device__ __forceinline__ unsigned mixed(unsigned x) {
  x = (x ^ (x >> 16)) * 0x7feb352du;
  x = (x ^ (x >> 15)) * 0x846ca68bu;
  return x ^ (x >> 16);
}
__device__ __forceinline__ float normal(unsigned i, unsigned seed) {
  const float u = (float(mixed(i * 2 + seed)) + 1) * 0x1p-32f,
              a = float(mixed(i * 2 + 1 + seed)) * 0x1p-32f;
  return sqrtf(-2 * logf(u)) * cospif(2 * a);
}
__global__ void fill_normal(bf16 *x, size_t count, float sigma, unsigned seed) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < count;
       i += size_t(gridDim.x) * blockDim.x)
    x[i] = bf16(sigma * normal(unsigned(i), seed));
}
// Bytes and scales as those of vectors of normal numbers, whose largest of 128
// is about 2.6.
__global__ void fill_tiles(ChunkTile *tiles) {
  ChunkTile &tile = tiles[blockIdx.x];
  for (int i = threadIdx.x; i < CA_KEYS * CA_DIM; i += blockDim.x)
    tile.codes[i] = uint8_t(int8_t(max(
        -127.f, min(127.f, rintf(normal(blockIdx.x * CA_KEYS * CA_DIM + i, 7) *
                                 (127 / 2.6f))))));
  for (int i = threadIdx.x; i < CA_KEYS; i += blockDim.x)
    tile.scales[i] = (2.6f + 0.2f * normal(blockIdx.x * CA_KEYS + i, 11)) / 127;
}

struct Part {
  int rows, history;
};
using Pass = std::vector<Part>;
static int pages_of(const Part &part) {
  return (part.history + PAGE - 1) / PAGE;
}
static int pages_of(const Pass &pass) {
  int pages = 0;
  for (const Part &part : pass)
    pages += pages_of(part);
  return pages;
}

// In a macro for the sake of both versions' types.
#define DEFINE_ATTEND                                                          \
  static void attend(Context *c, const Inputs &in, bf16 *out,                  \
                     const Pass &pass, int page) {                             \
    static uint16_t pages[CA_LANES][CA_PAGES];                                 \
    HistoryCodes codes[CA_LANES];                                              \
    HistoryCodes *kept[CA_LANES];                                              \
    ChunkLanes l{};                                                            \
    int row = 0, count = 0;                                                    \
    for (const Part &part : pass) {                                            \
      const int used = pages_of(part);                                         \
      for (int i = 0; i < used; i++)                                           \
        pages[count][i] = uint16_t(page++);                                    \
      codes[count] = {{(ChunkTile *)in.tiles, used * PAGE / CA_KEYS,           \
                       PAGE / CA_KEYS, PAGE / CA_KEYS * 2 * CA_KV_HEADS},      \
                      0,                                                       \
                      part.history - part.rows,                                \
                      pages[count]};                                           \
      kept[count] = &codes[count];                                             \
      ChunkAttention &a = l.lane[count++];                                     \
      a.q = in.q + size_t(row) * HEADS * CA_DIM;                               \
      a.k = in.k + size_t(row) * CA_KV_HEADS * CA_DIM;                         \
      a.v = in.v + size_t(row) * CA_KV_HEADS * CA_DIM;                         \
      a.kc = in.kc, a.vc = in.vc;                                              \
      a.pos = part.history - part.rows, a.rows = part.rows;                    \
      a.capacity = RING, a.window = HISTORY;                                   \
      a.tree.on = part.rows == TREE_ROWS;                                      \
      for (int i = 0; i < TREE_ROWS; i++) {                                    \
        a.tree.depth[i] = uint8_t(i);                                          \
        a.tree.reads[i] = i == 31 ? ~0u : (2u << i) - 1;                       \
      }                                                                        \
      row += part.rows;                                                        \
    }                                                                          \
    const bf16 *gate = nullptr;                                                \
    CK(count == 1 ? launch_chunk_attention(c, l.lane[0], out, gate, kept[0])   \
                  : launch_lane_attention(c, l, count, kept, out, gate));      \
  }
DEFINE_ATTEND
#ifdef BASELINE
namespace baseline {
DEFINE_ATTEND
}
#endif

static std::vector<int> numbers(const char *text) {
  std::vector<int> result;
  for (char *end = nullptr; *text; text = *end ? end + 1 : end)
    result.push_back(int(strtol(text, &end, 10)));
  return result;
}
// Lanes as in 32@1048576+32@8192.
static Pass lanes_of(const char *text) {
  Pass pass;
  const std::vector<int> n = numbers(text);
  for (size_t i = 0; i + 1 < n.size(); i += 2)
    pass.push_back({n[i], n[i + 1]});
  return pass;
}

int main(int argc, char **argv) {
  std::vector<int> rows_list{1, 32, 64, 128, 400, 1536}, histories;
  std::vector<Pass> passes;
  float budget = 400; // ms a turn
  int turns = 5;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "-r"))
      rows_list = numbers(argv[++i]);
    else if (!strcmp(argv[i], "-t"))
      turns = atoi(argv[++i]);
    else if (!strcmp(argv[i], "-m"))
      budget = float(atof(argv[++i]));
    else if (strchr(argv[i], '@'))
      passes.push_back(lanes_of(argv[i]));
    else
      histories.push_back(atoi(argv[i]));
  }
  if (histories.empty() && passes.empty())
    histories = {8192, 32768, 131072, 262144, 524288, 1048576};
  for (int history : histories)
    for (int rows : rows_list)
      passes.push_back({{rows, history}});
  for (const Pass &pass : passes) {
    int rows = 0;
    bool fits = !pass.empty() && pass.size() <= CA_LANES;
    for (const Part &part : pass) {
      rows += part.rows;
      fits = fits && part.rows > 0 && part.rows <= part.history &&
             part.history <= HISTORY;
    }
    if (!fits || rows > MOST_ROWS) {
      printf("a pass has 1 to %d lanes, %d rows and %d tokens of history\n",
             CA_LANES, MOST_ROWS, HISTORY);
      return 1;
    }
  }
  Context *c;
  if (gl_init(&c)) {
    printf("%s\n", gl_error());
    return 1;
  }
  nvmlDevice_t device;
  if (nvmlInit() != NVML_SUCCESS ||
      nvmlDeviceGetHandleByIndex(0, &device) != NVML_SUCCESS)
    return 1;
  Inputs in;
  const size_t width = CA_KV_HEADS * CA_DIM;
  const size_t out_count = size_t(MOST_ROWS) * HEADS * CA_DIM;
  const auto numbers_of = [](bf16 **p, size_t count, float sigma,
                             unsigned seed) {
    CK(cudaMalloc(p, count * sizeof(bf16)));
    fill_normal<<<1024, 256>>>(*p, count, sigma, seed);
  };
  numbers_of(&in.q, out_count, 3.87f, 1);
  numbers_of(&in.k, MOST_ROWS * width, 1, 2);
  numbers_of(&in.v, MOST_ROWS * width, 1, 3);
  numbers_of(&in.kc, RING * width, 1, 4);
  numbers_of(&in.vc, RING * width, 1, 5);
  for (auto &out : in.out)
    CK(cudaMalloc(&out, out_count * sizeof(bf16)));
  int pool = CA_PAGES;
  for (const Pass &pass : passes)
    pool = std::max(pool, pages_of(pass));
  const int tiles = pool * PAGE / CA_KEYS * 2 * CA_KV_HEADS;
  CK(cudaMalloc(&in.tiles, tiles * sizeof(ChunkTile)));
  fill_tiles<<<tiles, 256>>>((ChunkTile *)in.tiles);
  CK(cudaDeviceSynchronize());

  using Attend = void (*)(Context *, const Inputs &, bf16 *, const Pass &, int);
#ifdef BASELINE
  const Attend versions[] = {baseline::attend, attend};
#else
  const Attend versions[] = {attend};
#endif
  constexpr int count = sizeof(versions) / sizeof(versions[0]);
  cudaEvent_t begin, end;
  CK(cudaEventCreate(&begin));
  CK(cudaEventCreate(&end));
  printf("%-24s | %s\n", "rows@history",
         "us, mJ and MHz of each version, and largest difference");
  for (const Pass &pass : passes) {
    int rows = 0;
    std::string name;
    for (const Part &part : pass) {
      rows += part.rows;
      name += (name.empty() ? "" : "+") + std::to_string(part.rows) + "@" +
              std::to_string(part.history);
    }
    const int pages = pages_of(pass);
    const int layers = std::max(1, pool / std::max(1, pages));
    const auto run = [&](int version, int launches) {
      CK(cudaEventRecord(begin));
      for (int i = 0; i < launches; i++)
        versions[version](c, in, in.out[version], pass, i % layers * pages);
      CK(cudaEventRecord(end));
      // The clock halfway, once the power limit has settled it.
      unsigned clock = 0;
      const timespec pause{0, long(budget * 5e5f)};
      nanosleep(&pause, nullptr);
      nvmlDeviceGetClockInfo(device, NVML_CLOCK_SM, &clock);
      CK(cudaEventSynchronize(end));
      float ms;
      CK(cudaEventElapsedTime(&ms, begin, end));
      return std::make_pair(ms * 1000 / float(launches), clock);
    };
    int launches[count];
    for (int v = 0; v < count; v++) {
      run(v, 2);
      launches[v] = std::clamp(
          int(budget * 1000 / std::max(1.f, run(v, 3).first)), 3, 4000);
    }
    std::vector<float> us[count], mj[count];
    unsigned clock[count] = {};
    for (int turn = 0; turn < turns; turn++)
      for (int v = 0; v < count; v++) {
        unsigned long long before = 0, after = 0;
        nvmlDeviceGetTotalEnergyConsumption(device, &before);
        const auto [t, mhz] = run(v, launches[v]);
        nvmlDeviceGetTotalEnergyConsumption(device, &after);
        us[v].push_back(t), clock[v] = mhz;
        mj[v].push_back(float(after - before) / float(launches[v]));
      }
    printf("%-24s |", name.c_str());
    for (int v = 0; v < count; v++) {
      std::sort(us[v].begin(), us[v].end());
      std::sort(mj[v].begin(), mj[v].end());
      printf(" %9.1f %8.2f %5u |", us[v][turns / 2], mj[v][turns / 2],
             clock[v]);
    }
    if (count == 2) {
      const size_t bytes = size_t(rows) * HEADS * CA_DIM * sizeof(bf16);
      std::vector<bf16> x(bytes / sizeof(bf16)), y(x.size());
      for (int v = 0; v < count; v++)
        versions[v](c, in, in.out[v], pass, 0);
      CK(cudaMemcpy(x.data(), in.out[0], bytes, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(y.data(), in.out[count - 1], bytes,
                    cudaMemcpyDeviceToHost));
      float largest = 0, magnitude = 0;
      size_t differ = 0;
      for (size_t i = 0; i < x.size(); i++) {
        const auto a = float(x[i]), b = float(y[i]);
        differ += !(a == b);
        largest = std::max(largest, fabsf(a - b));
        magnitude = std::max(magnitude, fabsf(a));
      }
      printf(" %5.3fx, %zu of %zu differ, by %.2g of %.2g",
             us[0][turns / 2] / us[count - 1][turns / 2], differ, x.size(),
             largest, magnitude);
    }
    printf("\n");
    fflush(stdout);
  }
  return 0;
}

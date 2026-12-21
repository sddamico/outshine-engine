// Compressed head scales: a lossless F4E layout of the 202,048 x 6,656
// vocabulary head's E4M3 scales for n=1 decode, streaming 8 bytes per lane
// and row instead of 13. The raw scales stay for every other path.
//
// gemv4_warp<2, 26, 4> has lane L read scale byte p * 32 + L of a row for
// p = 0..12, so each lane owns 13 codes. words is u64 [rows][32], one per
// lane and row:
//
//   bits 0..51   13 four-bit deltas from the lane base
//   bits 52..58  lane base, below 0x7f
//   bits 59..62  position of the escaped code, 15 for none
//   bit 63       escape direction. The escaped code is base + delta + 16,
//                or base + delta - 16 when set
//
// Base 0x7f marks an exception lane: bits 0..31 index a 16-byte entry of the
// exception table holding its 13 raw codes. Codes with the sign bit, and
// lanes whose codes span more than 15 steps plus one escape, take that path,
// so every code 0..255 reproduces the raw scales. The checkpoint has 10,784
// exception lanes, about 172 KB.
//
// The packer runs in three steps so the table is allocated at its exact size
// and its entries follow row and lane order: pack_head_f4e encodes every
// lane and counts exception lanes per row, scan_head_exceptions turns the
// counts into offsets, and fill_head_exceptions writes the table.
namespace head_f4e {
constexpr int Width = 6656, Groups = Width / 16, Lanes = 32,
              Codes = Groups / Lanes;
static_assert(Codes == 13);
constexpr unsigned Sentinel = 0x7f, NoEscape = 15;

__device__ __forceinline__ unsigned spread_nibbles(unsigned x) {
  x = (x & 0xffu) | ((x << 8) & 0xff0000u);
  return (x & 0x000f000fu) | ((x << 4) & 0x0f000f00u);
}

// Leaves code k in byte k % 4 of c[k / 4] and returns -1, or returns the
// exception table index.
__device__ __forceinline__ int decode(unsigned lo, unsigned hi, unsigned c[4]) {
  unsigned base = (hi >> 20) & 0x7f;
  if (base == Sentinel)
    return int(lo);
  unsigned b4 = base * 0x01010101u;
  c[0] = spread_nibbles(lo & 0xffff) + b4;
  c[1] = spread_nibbles(lo >> 16) + b4;
  c[2] = spread_nibbles(hi & 0xffff) + b4;
  c[3] = spread_nibbles((hi >> 16) & 0xf) + base;
  unsigned pos = (hi >> 27) & 15;
  // A code is at least 16 when its escape subtracts, so no borrow crosses
  // into the next byte.
  unsigned adj = (hi >> 31 ? 0u - 16u : 16u) << (8 * (pos & 3));
#pragma unroll
  for (int j = 0; j < 4; j++)
    c[j] += pos != NoEscape && int(pos >> 2) == j ? adj : 0u;
  return -1;
}

// The lowest base that the escape search over bases 0..0x7e would find,
// after a base at the lane minimum when all 13 codes fit the nibble range.
// One code may sit 16 to 31 steps above the other 12 or 1 to 16 below, and
// only a unique maximum or minimum can be that code.
__device__ __forceinline__ uint2 encode(const unsigned v[Codes]) {
  int mn = 255, mx = 0;
#pragma unroll
  for (int k = 0; k < Codes; k++)
    mn = min(mn, int(v[k])), mx = max(mx, int(v[k]));
  int mn2 = 255, mx2 = 0, at_mn = 0, at_mx = 0;
  bool seen_mn = false, seen_mx = false;
#pragma unroll
  for (int k = 0; k < Codes; k++) {
    int c = int(v[k]);
    if (c == mn && !seen_mn)
      seen_mn = true, at_mn = k;
    else
      mn2 = min(mn2, c);
    if (c == mx && !seen_mx)
      seen_mx = true, at_mx = k;
    else
      mx2 = max(mx2, c);
  }
  int base = -1, pos = NoEscape;
  bool neg = false;
  if (mx < 0x80) {
    if (mx - mn <= 15) {
      base = mn < int(Sentinel) ? mn : mx - 15;
    } else {
      int up_lo = max(max(0, mx2 - 15), mx - 31), up_hi = min(mn, mx - 16);
      int down_lo = max(mx - 15, mn + 1),
          down_hi = min(min(mn2, mn + 16), int(Sentinel) - 1);
      bool up = up_lo <= up_hi, down = down_lo <= down_hi;
      if (up && (!down || up_lo <= down_lo))
        base = up_lo, pos = at_mx;
      else if (down)
        base = down_lo, pos = at_mn, neg = true;
    }
  }
  if (base < 0)
    return make_uint2(0u, Sentinel << 20);
  unsigned long long w = (unsigned long long)base << 52 |
                         (unsigned long long)pos << 59 |
                         (unsigned long long)neg << 63;
#pragma unroll
  for (int k = 0; k < Codes; k++) {
    int d = int(v[k]) - base;
    if (k == pos)
      d += neg ? 16 : -16;
    w |= (unsigned long long)d << (4 * k);
  }
  return make_uint2(unsigned(w), unsigned(w >> 32));
}

// One warp per row, lane l reads the same scale bytes as gemv4_warp.
__device__ __forceinline__ void lane_codes(const uint8_t *__restrict__ raw,
                                           int row, int lane,
                                           unsigned v[Codes]) {
  const uint8_t *s = raw + size_t(row) * Groups + lane;
#pragma unroll
  for (int k = 0; k < Codes; k++)
    v[k] = s[k * Lanes];
}
} // namespace head_f4e

__global__ void __launch_bounds__(256)
    pack_head_f4e(const uint8_t *__restrict__ raw, uint2 *__restrict__ words,
                  unsigned *__restrict__ counts, int rows) {
  using namespace head_f4e;
  int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (row >= rows)
    return;
  unsigned v[Codes];
  lane_codes(raw, row, lane, v);
  uint2 w = encode(v);
  words[size_t(row) * Lanes + lane] = w;
  unsigned m = __ballot_sync(0xffffffffu, ((w.y >> 20) & 0x7f) == Sentinel);
  if (lane == 0)
    counts[row] = __popc(m);
}

// Exclusive scan of rows counts in place in one block, with the total
// written after them.
__global__ void __launch_bounds__(1024)
    scan_head_exceptions(unsigned *__restrict__ counts, int rows) {
  __shared__ unsigned sums[1024];
  int t = threadIdx.x;
  int chunk = (rows + 1023) / 1024;
  int begin = min(rows, t * chunk), end = min(rows, begin + chunk);
  unsigned total = 0;
  for (int i = begin; i < end; i++)
    total += counts[i];
  sums[t] = total;
  __syncthreads();
  for (int step = 1; step < 1024; step *= 2) {
    unsigned add = t >= step ? sums[t - step] : 0u;
    __syncthreads();
    sums[t] += add;
    __syncthreads();
  }
  unsigned offset = sums[t] - total;
  for (int i = begin; i < end; i++) {
    unsigned c = counts[i];
    counts[i] = offset;
    offset += c;
  }
  if (t == 1023)
    counts[rows] = sums[t];
}

__global__ void __launch_bounds__(256)
    fill_head_exceptions(const uint8_t *__restrict__ raw,
                         uint2 *__restrict__ words,
                         const unsigned *__restrict__ offsets,
                         uint4 *__restrict__ table, int rows) {
  using namespace head_f4e;
  int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (row >= rows)
    return;
  size_t i = size_t(row) * Lanes + lane;
  bool mine = ((words[i].y >> 20) & 0x7f) == Sentinel;
  unsigned m = __ballot_sync(0xffffffffu, mine);
  if (!mine)
    return;
  unsigned index = offsets[row] + __popc(m & nibble::lanemask_lt());
  unsigned v[Codes], c[4] = {0u, 0u, 0u, 0u};
  lane_codes(raw, row, lane, v);
#pragma unroll
  for (int k = 0; k < Codes; k++)
    c[k / 4] |= v[k] << (8 * (k % 4));
  table[index] = make_uint4(c[0], c[1], c[2], c[3]);
  words[i].x = index;
}

// gemv4_rows_warp<2, 26, 4> with each lane's 13 scale codes decoded from one
// F4E word: the same columns, products, accumulation order and reduction,
// so logits are bit-identical.
__global__ void __launch_bounds__(128)
    head_f4e_warp(const uint8_t *w, const uint2 *words, const uint4 *table,
                  float g_scaled, const bf16 *x, bf16 *out, int rows) {
  using namespace head_f4e;
  constexpr int ROWS = 2, WPB = 4, PAIRS = Codes;
  int warp = blockIdx.x * WPB + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  int row0 = warp * ROWS;
  if (row0 >= rows)
    return;
  int rr[ROWS];
  const uint32_t *wr[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; r++) {
    rr[r] = min(row0 + r, rows - 1);
    wr[r] = reinterpret_cast<const uint32_t *>(w + size_t(rr[r]) * (Width / 2)) +
            lane;
  }
  const uint4 *xr = reinterpret_cast<const uint4 *>(x) + lane;
  float acc[ROWS][8];
#pragma unroll
  for (int r = 0; r < ROWS; r++)
#pragma unroll
    for (int k = 0; k < 8; k++)
      acc[r][k] = 0.0f;

  uint32_t cur_w0[ROWS], cur_w1[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; r++) {
    cur_w0[r] = __ldcs(wr[r]);
    cur_w1[r] = __ldcs(wr[r] + 32);
  }
  uint32_t c[ROWS][4];
#pragma unroll
  for (int r = 0; r < ROWS; r++) {
    uint2 word = __ldcs(words + size_t(rr[r]) * Lanes + lane);
    int e_index = decode(word.x, word.y, c[r]);
    if (e_index >= 0) {
      uint4 e = __ldg(table + e_index);
      c[r][0] = e.x, c[r][1] = e.y, c[r][2] = e.z, c[r][3] = e.w;
    }
  }

#pragma unroll 1
  for (int p = 0; p < PAIRS; p++) {
    uint32_t nxt_w0[ROWS], nxt_w1[ROWS];
    if (p + 1 < PAIRS)
#pragma unroll
      for (int r = 0; r < ROWS; r++) {
        nxt_w0[r] = __ldcs(wr[r] + (p + 1) * 64);
        nxt_w1[r] = __ldcs(wr[r] + (p + 1) * 64 + 32);
      }
    uint4 x0 = __ldg(xr + p * 64), x1 = __ldg(xr + p * 64 + 32);
#pragma unroll
    for (int r = 0; r < ROWS; r++) {
      uint32_t code = c[r][0] & 0xff;
      c[r][0] = __funnelshift_r(c[r][0], c[r][1], 8);
      c[r][1] = __funnelshift_r(c[r][1], c[r][2], 8);
      c[r][2] = __funnelshift_r(c[r][2], c[r][3], 8);
      c[r][3] >>= 8;
      float s_all = fp8(uint8_t(code)) * 0x1p90f;
      float s0 = __shfl_sync(0xffffffff, s_all, lane >> 1);
      float s1 = __shfl_sync(0xffffffff, s_all, 16 + (lane >> 1));
      fma_8_raw(acc[r], cur_w0[r], s0, g_scaled, x0);
      fma_8_raw(acc[r], cur_w1[r], s1, g_scaled, x1);
    }
    if (p + 1 < PAIRS)
#pragma unroll
      for (int r = 0; r < ROWS; r++)
        cur_w0[r] = nxt_w0[r], cur_w1[r] = nxt_w1[r];
  }
#pragma unroll
  for (int r = 0; r < ROWS; r++) {
    float sum = reduce_warp8_exact(acc[r]);
    if (lane == 0 && row0 + r < rows)
      out[row0 + r] = bf16(sum);
  }
}

// Encodes the words and returns the exception lane count. counts holds
// rows + 1 entries and keeps the table offsets for gl_fill_head_exceptions.
extern "C" int gl_pack_head_scales(const void *raw, void *words, void *counts,
                                   int rows, unsigned *exceptions) {
  if (rows <= 0) {
    snprintf(error_text, sizeof(error_text), "invalid head scale rows %d",
             rows);
    return -1;
  }
  auto offsets = static_cast<unsigned *>(counts);
  pack_head_f4e<<<(rows + 7) / 8, 256>>>(static_cast<const uint8_t *>(raw),
                                         static_cast<uint2 *>(words), offsets,
                                         rows);
  CU(cudaGetLastError());
  scan_head_exceptions<<<1, 1024>>>(offsets, rows);
  CU(cudaGetLastError());
  CU(cudaMemcpy(exceptions, offsets + rows, sizeof(unsigned),
                cudaMemcpyDeviceToHost));
  return 0;
}

extern "C" int gl_fill_head_exceptions(const void *raw, void *words,
                                       const void *offsets, void *table,
                                       int rows) {
  if (rows <= 0) {
    snprintf(error_text, sizeof(error_text), "invalid head scale rows %d",
             rows);
    return -1;
  }
  fill_head_exceptions<<<(rows + 7) / 8, 256>>>(
      static_cast<const uint8_t *>(raw), static_cast<uint2 *>(words),
      static_cast<const unsigned *>(offsets), static_cast<uint4 *>(table),
      rows);
  CU(cudaGetLastError());
  return 0;
}

// Bit-identical to gl_gemv4 for heads of at least 32,768 rows and width
// 6,656, which take gemv4_warp<2, 26, 4>.
extern "C" int gl_head_f4e(const void *w, const void *words, const void *table,
                           float global, const void *x, void *out, int rows) {
  if (rows < 32768) {
    snprintf(error_text, sizeof(error_text), "invalid F4E head rows %d", rows);
    return -1;
  }
  head_f4e_warp<<<(rows + 7) / 8, 128>>>(
      static_cast<const uint8_t *>(w), static_cast<const uint2 *>(words),
      static_cast<const uint4 *>(table), global * 0x1p36f,
      static_cast<const bf16 *>(x), static_cast<bf16 *>(out), rows);
  CU(cudaGetLastError());
  return 0;
}

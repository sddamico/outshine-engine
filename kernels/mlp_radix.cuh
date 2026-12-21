// FP4 has two zero codes. When -0 is absent, XOR with 7 maps the other
// fifteen codes to 0..14. Encode twelve of each lane's sixteen weights in
// 47 bits, leaving the last four nibbles intact. Reject the cache if any
// word fails the round trip, including on checkpoints that use both zeros.
namespace radix15 {
constexpr int Rows = 19968, K = nibble::K, Steps = K / 64;
constexpr int Tiles = Rows / 8 * Steps;
constexpr unsigned Mask = 0x77777777u;

__device__ unsigned encode4(unsigned packed) {
  unsigned q = 0;
#pragma unroll
  for (int j = 3; j >= 0; --j)
    q = q * 15 + ((packed >> (4 * j)) & 15);
  return q;
}

// All numerators are below 2^16. Rounding the reciprocal up introduces
// less than 1/D error, even for the largest divisor (3375).
template <int D> __device__ __forceinline__ unsigned quotient(unsigned v) {
  return __umulhi(v, unsigned(((1ull << 32) + D - 1) / D));
}

// Add the carry at each base-15 boundary to get four base-16 digits.
__device__ __forceinline__ unsigned decode4(unsigned v) {
  return (v + quotient<15>(v)) +
         ((quotient<225>(v) << 4) + (quotient<3375>(v) << 8));
}

__device__ uint2 pack(unsigned lo, unsigned hi) {
  unsigned x = encode4(lo ^ Mask), y = encode4((lo ^ Mask) >> 16);
  unsigned z = encode4(hi ^ Mask);
  // Each quartet is below 15^4, so its upper bits are in 0..24.
  // Three 11-bit remainders plus three base-25 digits cost 33+14 bits.
  unsigned m = (x >> 11) + 25 * (y >> 11) + 625 * (z >> 11);
  return make_uint2((x & 2047) | ((y & 2047) << 11) | (z << 22),
                    ((z >> 10) & 1) | (m << 1) | ((hi >> 16) << 15));
}

__device__ __forceinline__ uint2 unpack(unsigned a, unsigned b) {
  unsigned m = (b >> 1) & 16383;
  unsigned z = quotient<625>(m), h = quotient<25>(m);
  unsigned x = m - h * 25, y = h - z * 25;
  unsigned q0 = decode4((a & 2047) | (x << 11));
  unsigned q1 = decode4(((a >> 11) & 2047) | (y << 11));
  unsigned q2 = decode4((__funnelshift_r(a, b, 22) & 2047) | (z << 11));
  return make_uint2((q0 | (q1 << 16)) ^ Mask,
                    (q2 ^ 0x7777u) | ((b << 1) & 0xffff0000u));
}

// Adjacent CTAs consume the same 64 columns of eight neighboring tiles.
__device__ int tile_index(int block, int k) {
  return (block / 8 * Steps + k) * 8 + block % 8;
}

__global__ void encode(const unsigned *w, unsigned *out, unsigned *invalid) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  int lane = t % 32, block = t / 32 / Steps, k = t / 32 % Steps;
  int idx = (block * 8 + lane / 4) * (K / 8) + k * 8 + lane % 4;
  unsigned lo = w[idx], hi = w[idx + 4];
  uint2 p = pack(lo, hi);
  uint2 check = unpack(p.x, p.y);
  if (lo != check.x || hi != check.y)
    atomicExch(invalid, 1u);
  // Each lane has one spare bit. Scatter lane 31's upper word into
  // those bits so that the warp reads 63 words per MMA instead of 64.
  unsigned carry = __shfl_sync(nibble::full, p.y, 31);
  int base = tile_index(block, k) * 63 + lane;
  out[base] = p.x;
  if (lane < 31)
    out[base + 32] = p.y | (((carry >> lane) & 1u) << 31);
}

__global__ void __launch_bounds__(nibble::Warps * 32, 4)
    gate_up(NibbleMlp up, NibbleMlp gate, const unsigned *x,
            const unsigned *xs) {
  using namespace nibble;
  NibbleMlp m = blockIdx.y ? gate : up;
  int block = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  int row = lane / 4, col = lane % 4, abs_row = block * 8 + row;
  int n = (Steps - warp + Warps - 1) / Warps;
  Decoder scales;
  scales.side =
      lane < Words ? __ldg(m.side + size_t(block) * Words + lane) : 0u;
  auto load = [&](int i) {
    int offset = tile_index(block, i) * 63 + lane;
    unsigned lo = __ldcs(m.w + offset);
    unsigned hi = lane < 31 ? __ldcs(m.w + offset + 32) : 0;
    return make_uint2(lo, hi);
  };
  auto scale = [&](int i) {
    return __ldcs(m.body + (block * Steps + i) * 8 + row);
  };
  auto swz = m.swizzled + scale_idx(abs_row, 0, Blocks) / 4;
  auto w = load(warp);
  auto u = scale(warp);
  await_prerequisites();
  float a = 0, b = 0, c = 0, d = 0;
  scales.init(warp, row);
#pragma unroll 1
  for (int j = 0; j < n; j++) {
    int i = warp + j * Warps;
    uint2 next = w;
    unsigned next_scale = u;
    if (j + 1 < n) {
      next = load(i + Warps);
      next_scale = scale(i + Warps);
    }
    unsigned v0 = __ldg(x + i * 8 + col), v4 = __ldg(x + i * 8 + col + 4);
    unsigned sx = __ldg(xs + i * 128);
    unsigned bits = __ballot_sync(full, w.y >> 31);
    if (lane == 31)
      w.y = bits;
    auto q = unpack(w.x, w.y);
    Tile tile = scales.decode(u, swz, i, lane, col);
    mma_n1_step(a, b, c, d, v0, v4, q.x, q.y, sx, tile.word());
    w = next;
    u = next_scale;
  }
  mlp_mma_n1_reduce<Warps>(block, a, b, m.out, m.alpha);
}
} // namespace radix15

extern "C" int gl_pack_radix15(const unsigned *w, unsigned *out,
                               unsigned *invalid) {
  static_assert(radix15::Tiles % 8 == 0);
  radix15::encode<<<radix15::Tiles / 8, 256>>>(w, out, invalid);
  CU(cudaGetLastError());
  return 0;
}

extern "C" int gl_mlp_gate_up_radix15(const NibbleMlp *p, const unsigned *x,
                                      const unsigned *xs) {
  CU(launch_after(radix15::gate_up, dim3(radix15::Rows / 8, 2),
                  nibble::Warps * 32, p[0], p[1], x, xs));
  return 0;
}

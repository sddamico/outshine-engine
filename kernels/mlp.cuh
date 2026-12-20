// MMA A holds 16 tokens during verification. For single-token decode,
// broadcast the same row through registers and store only row zero.
// B reads eight 32-byte segments directly from the packed checkpoint.
template <int K, int Warps, bool Batch = false>
__global__ void
mlp_mma(const unsigned *__restrict__ w, const unsigned *__restrict__ ws,
        const unsigned *__restrict__ x, const unsigned *__restrict__ xs,
        bf16 *out, float alpha) {
  int t = threadIdx.x, warp = t / 32, row = (t % 32) / 4, col = t % 4;
  int first = blockIdx.x * 8;
  float a = 0, b = 0, c = 0, d = 0;
#pragma unroll 4
  for (int i = warp; i < K / 64; i += Warps) {
    const unsigned *p = w + (first + row) * (K / 8) + i * 8 + col;
    const unsigned *v = x + (Batch ? row * (K / 8) : 0) + i * 8 + col;
    unsigned sw = ws[scale_idx(first + row, i * 4, K / 16) / 4];
    unsigned sx =
        xs[scale_idx(Batch ? row + 8 * (col & 1) : 0, i * 4, K / 16) / 4];
    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale."
                 "scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, "
                 "{0,0}, %11, {0,0};"
                 : "+f"(a), "+f"(b), "+f"(c), "+f"(d)
                 : "r"(v[0]), "r"(v[Batch ? K : 0]), "r"(v[4]),
                   "r"(v[Batch ? K + 4 : 4]), "r"(p[0]), "r"(p[4]), "r"(sx),
                   "r"(sw));
  }
  constexpr int count = Batch ? 128 : 8;
  static_assert(Warps * 32 >= count);
  __shared__ float partial[Warps][count];
  if constexpr (Batch) {
    int idx = row * 8 + 2 * col;
    partial[warp][idx] = a;
    partial[warp][idx + 1] = b;
    partial[warp][idx + 64] = c;
    partial[warp][idx + 65] = d;
  } else if (row == 0) {
    partial[warp][2 * col] = a;
    partial[warp][2 * col + 1] = b;
  }
  __syncthreads();
  if (t < count) {
    float sum = 0;
#pragma unroll
    for (int j = 0; j < Warps; j++)
      sum += partial[j][t];
    out[(t / 8) * (gridDim.x * 8) + first + t % 8] = bf16(alpha * sum);
  }
}

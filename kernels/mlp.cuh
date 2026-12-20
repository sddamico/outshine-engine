// One activation row occupies the A operand. Replicating it across the
// fragment lets each warp stream eight 32-byte weight segments from
// the original checkpoint layout. No second copy of the weights is needed.
template <int K, int Warps>
__global__ void
mlp_decode(const unsigned *__restrict__ w, const unsigned *__restrict__ ws,
           const unsigned *__restrict__ x, const unsigned *__restrict__ xs,
           bf16 *out, float alpha) {
  int t = threadIdx.x, warp = t / 32, row = (t % 32) / 4, col = t % 4;
  int first = blockIdx.x * 8;
  float a = 0, b = 0, c = 0, d = 0;
#pragma unroll 4
  for (int i = warp; i < K / 64; i += Warps) {
    const unsigned *p = w + (first + row) * (K / 8) + i * 8 + col;
    const unsigned *v = x + i * 8 + col;
    unsigned sw = ws[scale_idx(first + row, i * 4, K / 16) / 4];
    unsigned sx = xs[scale_idx(0, i * 4, K / 16) / 4];
    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale."
                 "scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%4,%5,%5}, {%6,%7}, {%0,%1,%2,%3}, %8, "
                 "{0,0}, %9, {0,0};"
                 : "+f"(a), "+f"(b), "+f"(c), "+f"(d)
                 : "r"(v[0]), "r"(v[4]), "r"(p[0]), "r"(p[4]), "r"(sx),
                   "r"(sw));
  }
  __shared__ float partial[Warps][8];
  if (row == 0) {
    partial[warp][2 * col] = a;
    partial[warp][2 * col + 1] = b;
  }
  __syncthreads();
  if (t < 8) {
    float sum = 0;
#pragma unroll
    for (int j = 0; j < Warps; j++)
      sum += partial[j][t];
    out[first + t] = bf16(alpha * sum);
  }
}

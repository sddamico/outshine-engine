// Rings of shared-memory stages that bulk copies fill in the background. A
// stage has a transaction barrier, which turns over with every fill, and a
// count of the warps that are done with it. The last one to leave starts the
// next fill, so warps may drift apart by as much as the ring holds.
__device__ __forceinline__ unsigned shared_address(const void *p) {
  return unsigned(__cvta_generic_to_shared(p));
}
template <int Stages> struct BulkRing {
  uint64_t full[Stages];
  unsigned readers[Stages];

  // One thread calls this before the first `expect`.
  __device__ __forceinline__ void init() {
#pragma unroll
    for (int s = 0; s < Stages; s++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(
                       shared_address(&full[s]))
                   : "memory");
      readers[s] = 0;
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  // Announces the bytes of fill `step`, whose copies then name `barrier(step)`.
  __device__ __forceinline__ void expect(int step, int bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(
                     barrier(step)),
                 "r"(bytes)
                 : "memory");
  }
  __device__ __forceinline__ unsigned barrier(int step) const {
    return shared_address(&full[step % Stages]);
  }
  __device__ __forceinline__ void wait(int step) const {
    asm volatile(
        "{ .reg .pred done;\n"
        "again_%=: mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1;\n"
        "@!done bra again_%=; }" ::"r"(barrier(step)),
        "r"(step / Stages & 1)
        : "memory");
  }
  // Every thread of a warp calls this after its last read of a stage. True in
  // one thread once all `warps` have, which may then refill the stage.
  __device__ __forceinline__ bool leave(int step, int warps) {
    // Orders the reads before the copies of the next fill.
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
    if (threadIdx.x % 32)
      return false;
    unsigned &count = readers[step % Stages], before;
    asm volatile("atom.acq_rel.cta.shared.add.u32 %0, [%1], 1;"
                 : "=r"(before)
                 : "r"(shared_address(&count))
                 : "memory");
    if (int(before) + 1 < warps)
      return false;
    count = 0;
    return true;
  }
};
// `bytes` is a multiple of 16.
__device__ __forceinline__ void bulk_copy(void *dst, const void *src, int bytes,
                                          unsigned barrier) {
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
               "[%0], [%1], %2, [%3];" ::"r"(shared_address(dst)),
               "l"(src), "r"(bytes), "r"(barrier)
               : "memory");
}
__device__ __forceinline__ float fast_exp2(float x) {
  asm("ex2.approx.ftz.f32 %0, %0;" : "+f"(x));
  return x;
}

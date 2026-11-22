// pieces.cuh — the pieces cluster.sync() is made of, and the fences, each as
// one small function written in PTX (the assembly language nvcc compiles CUDA
// to). Shared by fence.cu and l2-dependency.cu.
//
// WHAT cluster.sync() IS
//   PTX:  barrier.cluster.arrive (release) + barrier.cluster.wait (acquire).
//   SASS: MEMBAR.ALL.GPU; ERRBAR; CGAERRBAR   the release: a GPU-scope fence
//         UCGABAR_ARV                         the arrive (dedicated instruction)
//         UCGABAR_WAIT                        the wait
//         CCTL.IVALL                          the acquire: invalidate L1
//
// WHAT A FENCE IS
//   A fence orders memory accesses: after a RELEASE fence, the writes this
//   thread made before it are visible to the other threads of the fence's
//   scope (cta = my block, cluster, gpu); after an ACQUIRE fence, this thread
//   sees the writes the others released. acq_rel does both.
//   fence.acq_rel.cluster compiles to the same SASS as fence.acq_rel.gpu:
//   there is no cluster-scope fence in the instruction set.

#pragma once

constexpr int ITERS = 1000;   // timed executions of a piece
constexpr int WARM = 100;     // untimed executions before them

// ---------------------------------------------------------------- barriers

__device__ __forceinline__ void full_sync() {   // = cluster.sync()
    asm volatile("barrier.cluster.arrive.release.aligned;\n\t"
                 "barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ void relaxed_sync() {   // the same without the release fence
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n\t"
                 "barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
// The release done by hand: a cluster fence, then the relaxed barrier.
__device__ __forceinline__ void fence_then_relaxed_sync() {
    asm volatile("fence.acq_rel.cluster;\n\t"
                 "barrier.cluster.arrive.relaxed.aligned;\n\t"
                 "barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

// ---------------------------------------------------------------- fences

__device__ __forceinline__ void fence_cta() {
    asm volatile("fence.acq_rel.cta;" ::: "memory");
}
__device__ __forceinline__ void fence_cluster() {
    asm volatile("fence.acq_rel.cluster;" ::: "memory");
}
__device__ __forceinline__ void fence_gpu() {
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
}
__device__ __forceinline__ void fence_release_cluster() {
    asm volatile("fence.release.cluster;" ::: "memory");
}
__device__ __forceinline__ void fence_acquire_cluster() {
    asm volatile("fence.acquire.cluster;" ::: "memory");
}
// Fences restricted to shared memory (PTX 8.6): they promise to order only
// shared-memory accesses, so the release needs no GPU-scope fence.
__device__ __forceinline__ void fence_release_restricted() {
    asm volatile("fence.release.sync_restrict::shared::cta.cluster;" ::: "memory");
}
__device__ __forceinline__ void fence_acquire_restricted() {
    asm volatile("fence.acquire.sync_restrict::shared::cluster.cluster;" ::: "memory");
}
// Orders ordinary accesses against the async proxy (the copy engine: TMA, bulk
// copies); not a cheaper cluster fence.
__device__ __forceinline__ void fence_proxy_async() {
    asm volatile("fence.proxy.async.shared::cluster;" ::: "memory");
}

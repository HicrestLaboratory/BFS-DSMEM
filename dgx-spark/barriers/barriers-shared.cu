// barriers-shared.cu — how long each thread waits in ONE barrier, with a
// shared-memory load after the barrier so that the clock read cannot run
// early. The kernels are those of paper-benchmark/paper-barriers-shared.cu
// (plus cluster-relaxed); only the host side changes: flags instead of a
// fixed sweep, and one CSV row per thread per launch.
//
// THE BARRIERS (--barrier)
//   syncthreads  __syncthreads(): the threads of one block.
//   cluster      cluster.sync(): the blocks of ONE cluster of --blocks blocks.
//   cluster-relaxed  the same barrier with a relaxed arrive: no write is made
//                visible, so the difference to `cluster` is the price of the
//                release.
//   grid         grid.sync() of cooperative groups: the --blocks blocks of a
//                cooperative launch.
//
// THE MEASUREMENT
//   Every thread of every block, once, at the start of the kernel:
//       start = clock64();  barrier;  v = load from shared memory;  end = clock64();
//   --warmup untimed launches come first: without them the first launches
//   are off (cluster.sync(): ~3850, then ~840, then from the 8th launch on
//   ~470 cycles).
//
//   Why the load? A barrier compiles to BAR.SYNC.DEFER_BLOCKING: the warp is
//   not stopped AT the barrier but a few instructions later. A clock read is
//   not a memory access, so in barriers-once.cu it can execute before the
//   barrier is over. A load can not: it has to see the writes made before
//   the barrier, so it waits for the release, and the warp issues in order,
//   so the clock read behind it waits too. The price is the load itself:
//   ~51 cycles (__syncthreads() with 1 thread, where the barrier is free),
//   more when many warps load at once.
//
// Build: make barriers-shared
// Run:   build/barriers-shared --barrier grid --blocks 12 --block-size 128 --reps 11

#include <cooperative_groups.h>

#include "barriers.cuh"   // arrive_time[][], and the host side: flags, launches, CSV

__global__ void barrier_kernel() {
    __shared__ unsigned word;
    unsigned v = 0;
    long long start = clock64();
    __syncthreads();
    asm volatile("ld.volatile.shared.u32 %0, [%1];"            // a load from shared memory...
                : "=r"(v)
                : "r"((unsigned)__cvta_generic_to_shared(&word))
                : "memory");
    long long end = clock64();
    long long duration = end - start + (v == 12345);   // ...whose value is used, so it isn't removed

    arrive_time[blockIdx.x][threadIdx.x] = duration;
}

__global__ void cluster_sync_kernel() {
    __shared__ unsigned word;
    cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();
    unsigned v = 0;
    long long start = clock64();
    cluster.sync();
    asm volatile("ld.volatile.shared.u32 %0, [%1];"            // a load from shared memory...
                : "=r"(v)
                : "r"((unsigned)__cvta_generic_to_shared(&word))
                : "memory");
    long long end = clock64();
    long long duration = end - start + (v == 12345);   // ...whose value is used, so it isn't removed

    arrive_time[blockIdx.x][threadIdx.x] = duration;
}

// cluster.sync() with a RELAXED arrive: the blocks wait for each other, but no
// write is made visible (no MEMBAR). The difference to cluster_sync_kernel is
// the price of the release.
__global__ void cluster_relaxed_kernel() {
    __shared__ unsigned word;
    unsigned v = 0;
    long long start = clock64();
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n\t"
                 "barrier.cluster.wait.aligned;" ::: "memory");
    asm volatile("ld.volatile.shared.u32 %0, [%1];"            // a load from shared memory...
                : "=r"(v)
                : "r"((unsigned)__cvta_generic_to_shared(&word))
                : "memory");
    long long end = clock64();
    long long duration = end - start + (v == 12345);   // ...whose value is used, so it isn't removed

    arrive_time[blockIdx.x][threadIdx.x] = duration;
}

__global__ void grid_sync_kernel() {
    __shared__ unsigned word;
    cooperative_groups::grid_group grid = cooperative_groups::this_grid();
    unsigned v = 0;

    long long start = clock64();
    grid.sync();
    asm volatile("ld.volatile.shared.u32 %0, [%1];"            // a load from shared memory...
                : "=r"(v)
                : "r"((unsigned)__cvta_generic_to_shared(&word))
                : "memory");
    long long end = clock64();
    arrive_time[blockIdx.x][threadIdx.x] = end - start + (v == 12345);   // ...whose value is used, so it isn't removed
}

int main(int argc, char** argv) {
    BarrierRun run = barrier_setup(argc, argv, "barriers-shared",
                                   {(const void*)barrier_kernel, (const void*)cluster_sync_kernel,
                                    (const void*)cluster_relaxed_kernel,
                                    (const void*)grid_sync_kernel});
    for (int w = 0; w < run.a.warmup; w++) barrier_launch(run, nullptr);
    for (int rep = 0; rep < run.a.reps; rep++) {
        barrier_launch(run, nullptr);
        barrier_print_rows(run, rep);
    }
    barrier_print_summary(run);
    return 0;
}

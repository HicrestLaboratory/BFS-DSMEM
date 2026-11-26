// barriers-once.cu — how long each thread waits in ONE barrier. The kernels
// are those of paper-benchmark/paper-barriers-naive.cu (plus cluster-relaxed);
// only the host side changes: flags instead of a fixed sweep, and one CSV row
// per thread per launch. The steady state, many barriers back to back, is
// barriers-warmed.cu.
//
// gb10/plots-naive.json shows every thread. gb10/plots-warp0.json shows only the threads of
// warp 0 (thread < 32): warp 0 does the work of the barrier (e.g. in
// grid.sync() it is warp 0 that does the atomic in global memory and spins on
// it), so its clock read comes after the barrier is really over. The other
// warps may read the clock early (see the WARNING below), and
// barriers-shared.cu's fix, a load after the barrier, adds the load's own time,
// which grows when many warps load at once. Warp 0 needs neither.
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
//       start = clock64();  barrier;  end = clock64();
//   --warmup untimed launches come first: without them the first launches
//   are off (cluster.sync(): ~3850, then ~840, then from the 8th launch on
//   ~470 cycles).
//
//   WARNING: this does not always measure the barrier. A barrier compiles to
//   BAR.SYNC.DEFER_BLOCKING: the warp is not stopped AT the barrier but a
//   few instructions later, and a clock read is not a memory access, so
//   nothing makes it wait. The second clock64() can execute before the barrier
//   is over: e.g. grid.sync() shows ~1250 cycles on warp 0 and ~130 on the
//   other warps, which in fact wait just as long. barriers-shared.cu adds a
//   shared-memory load after the barrier to fix this.
//
// Build: make barriers-once
// Run:   build/barriers-once --barrier grid --blocks 12 --block-size 128 --reps 11

#include <cooperative_groups.h>

#include "barriers.cuh"   // arrive_time[][], and the host side: flags, launches, CSV

__global__ void barrier_kernel() {
    long long start = clock64();
    __syncthreads();
    long long end = clock64();
    long long duration = end - start;

    arrive_time[blockIdx.x][threadIdx.x] = duration;
}

__global__ void cluster_sync_kernel() {
    cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();
    long long start = clock64();
    cluster.sync();
    long long end = clock64();
    long long duration = end - start;

    arrive_time[blockIdx.x][threadIdx.x] = duration;
}

// cluster.sync() with a RELAXED arrive: the blocks wait for each other, but no
// write is made visible (no MEMBAR). The difference to cluster_sync_kernel is
// the price of the release.
__global__ void cluster_relaxed_kernel() {
    long long start = clock64();
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n\t"
                 "barrier.cluster.wait.aligned;" ::: "memory");
    long long end = clock64();
    long long duration = end - start;

    arrive_time[blockIdx.x][threadIdx.x] = duration;
}

__global__ void grid_sync_kernel() {
    cooperative_groups::grid_group grid = cooperative_groups::this_grid();
    long long start = clock64();
    grid.sync();
    long long end = clock64();
    arrive_time[blockIdx.x][threadIdx.x] = end - start;
}

int main(int argc, char** argv) {
    BarrierRun run = barrier_setup(argc, argv, "barriers-once",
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

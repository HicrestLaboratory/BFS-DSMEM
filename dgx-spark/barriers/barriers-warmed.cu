// barriers-warmed.cu — what each barrier costs in the steady state: the same
// four barriers as barriers-once.cu, timed the way fence.cu times its pieces.
//
// THE MEASUREMENT
//   WARM untimed barriers, then ITERS back to back between ONE clock pair, and
//   every thread writes the mean:
//       WARM x barrier;  t0 = clock64();  ITERS x barrier;  t1 = clock64();
//   An early clock read (the WARNING of barriers-once.cu) can only cut short
//   the last of the ITERS barriers, so it moves the mean by at most one
//   barrier / ITERS: every warp, not only warp 0, reads the real cost.
//   cluster and cluster-relaxed repeat fence.cu's "cluster.sync()" and
//   "relaxed arrive + wait" pieces. One kernel per barrier, written out by
//   hand, so the timed loop has no branch. Plotted by gb10/plots-warmed.json.
//
// THE BARRIERS (--barrier): as in barriers-once.cu.
//
// Build: make barriers-warmed
// Run:   build/barriers-warmed --barrier grid --blocks 12 --block-size 128 --reps 11

#include <cooperative_groups.h>

#include "barriers.cuh"   // arrive_time[][], and the host side: flags, launches, CSV

constexpr int ITERS = 1000;   // timed barriers
constexpr int WARM = 100;     // untimed barriers before them

__global__ void barrier_kernel() {
    for (int it = 0; it < WARM; it++) __syncthreads();
    long long t0 = clock64();
    for (int it = 0; it < ITERS; it++) __syncthreads();
    long long t1 = clock64();
    arrive_time[blockIdx.x][threadIdx.x] = (t1 - t0) / ITERS;
}

__global__ void cluster_sync_kernel() {
    cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();
    for (int it = 0; it < WARM; it++) cluster.sync();
    long long t0 = clock64();
    for (int it = 0; it < ITERS; it++) cluster.sync();
    long long t1 = clock64();
    arrive_time[blockIdx.x][threadIdx.x] = (t1 - t0) / ITERS;
}

// The relaxed arrive: no write is made visible (no MEMBAR).
__global__ void cluster_relaxed_kernel() {
    for (int it = 0; it < WARM; it++)
        asm volatile("barrier.cluster.arrive.relaxed.aligned;\n\t"
                     "barrier.cluster.wait.aligned;" ::: "memory");
    long long t0 = clock64();
    for (int it = 0; it < ITERS; it++)
        asm volatile("barrier.cluster.arrive.relaxed.aligned;\n\t"
                     "barrier.cluster.wait.aligned;" ::: "memory");
    long long t1 = clock64();
    arrive_time[blockIdx.x][threadIdx.x] = (t1 - t0) / ITERS;
}

__global__ void grid_sync_kernel() {
    cooperative_groups::grid_group grid = cooperative_groups::this_grid();
    for (int it = 0; it < WARM; it++) grid.sync();
    long long t0 = clock64();
    for (int it = 0; it < ITERS; it++) grid.sync();
    long long t1 = clock64();
    arrive_time[blockIdx.x][threadIdx.x] = (t1 - t0) / ITERS;
}

int main(int argc, char** argv) {
    BarrierRun run = barrier_setup(argc, argv, "barriers-warmed",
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



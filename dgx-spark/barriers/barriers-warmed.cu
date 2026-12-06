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
//   "relaxed arrive + wait" pieces. Plotted by gb10/plots-warmed.json.
//
//   ITERS and WARM are compile-time constants, and the kernels are written out
//   by hand, one per barrier: the compiler unrolls the loops completely, so the
//   timed loop has no counter and no branch. With the counts passed at run
//   time (e.g. --reps and --warmup) every barrier came out 2-5 cycles slower
//   (syncthreads at 32 threads: 16 instead of 14). 101 / 10 give the same
//   numbers as 1000 / 100, within a cycle, for every barrier and block size.
//
// THE BARRIERS (--barrier): as in barriers-once.cu.
//
// Build: make barriers-warmed
// Run:   build/barriers-warmed --barrier grid --blocks 12 --block-size 128 --reps 11

#include <cooperative_groups.h>

#include "../common/args.cuh"      // Args, parse_args()
#include "../common/cluster.cuh"   // cluster_config(), allow_big_clusters()
#include "../common/gpu.cuh"       // CUDA_CHECK
#include "../common/output.cuh"    // print_header(), print_stats_line()
#include "barriers.cuh"            // arrive_time[][], MAX_BLOCKS, MAX_THREADS, BARRIER_USAGE

constexpr int ITERS = 101;   // timed barriers
constexpr int WARM = 10;     // untimed barriers before them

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
    Args a;
    a.blocks = 1;
    a.reps = 101;
    a.warmup = 10;
    parse_args(argc, argv, &a, "barriers-warmed", BARRIER_USAGE);
    const char* barrier = a.barrier ? a.barrier : "cluster";
    const void* kernel = nullptr;
    if (strcmp(barrier, "syncthreads") == 0)     kernel = (const void*)barrier_kernel;
    if (strcmp(barrier, "cluster") == 0)         kernel = (const void*)cluster_sync_kernel;
    if (strcmp(barrier, "cluster-relaxed") == 0) kernel = (const void*)cluster_relaxed_kernel;
    if (strcmp(barrier, "grid") == 0)            kernel = (const void*)grid_sync_kernel;
    if (!kernel) {
        fprintf(stderr, "barriers-warmed: --barrier must be syncthreads, cluster, cluster-relaxed or grid\n");
        return 1;
    }
    // `--blocks max`: the largest cluster of cluster.sync()'s kernel, for every
    // barrier (grid too), so the barriers are compared on the same count.
    a.blocks = resolve_cluster_size(a.blocks, (const void*)cluster_sync_kernel, a.block_size);
    if (a.block_size < 1 || a.block_size > MAX_THREADS || a.blocks < 1 || a.blocks > MAX_BLOCKS) {
        fprintf(stderr, "barriers-warmed: --block-size must be 1..%d and --blocks 1..%d\n", MAX_THREADS,
                MAX_BLOCKS);
        return 1;
    }

    // grid.sync() needs a cooperative launch of --blocks blocks; the other
    // barriers run in ONE cluster of --blocks blocks (as in the paper).
    const bool grid = (kernel == (const void*)grid_sync_kernel);
    cudaLaunchAttribute attr;
    cudaLaunchConfig_t cfg = cluster_config(a.blocks, a.block_size, a.blocks, &attr);
    if (!grid) allow_big_clusters(kernel);

    char extra[200];
    snprintf(extra, sizeof extra, "# barrier: %s\n# blocks: %d\n", barrier, a.blocks);
    print_header(argc, argv, a, 0, extra,
                 "benchmark,barrier,block_size,blocks,seed,rep,block,thread,cycles\n");

    for (int w = 0; w < a.warmup; w++) {
        if (grid) CUDA_CHECK(cudaLaunchCooperativeKernel(kernel, a.blocks, a.block_size, nullptr));
        else      CUDA_CHECK(cudaLaunchKernelExC(&cfg, kernel, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    std::vector<double> all;   // every measurement, for the summary
    for (int rep = 0; rep < a.reps; rep++) {
        if (grid) CUDA_CHECK(cudaLaunchCooperativeKernel(kernel, a.blocks, a.block_size, nullptr));
        else      CUDA_CHECK(cudaLaunchKernelExC(&cfg, kernel, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        for (int block = 0; block < a.blocks; block++)
            for (int thread = 0; thread < a.block_size; thread++) {
                printf("barriers-warmed,%s,%d,%d,%d,%d,%d,%d,%lld\n", barrier, a.block_size, a.blocks,
                       a.seed, rep, block, thread, arrive_time[block][thread]);
                all.push_back((double)arrive_time[block][thread]);
            }
    }

    fprintf(stderr, "barriers-warmed %s: %d blocks x %d threads\n", barrier, a.blocks, a.block_size);
    print_stats_line("cycles", all);
    return 0;
}



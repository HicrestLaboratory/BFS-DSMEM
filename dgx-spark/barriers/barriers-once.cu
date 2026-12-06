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

#include "../common/args.cuh"      // Args, parse_args()
#include "../common/cluster.cuh"   // cluster_config(), allow_big_clusters()
#include "../common/gpu.cuh"       // CUDA_CHECK
#include "../common/output.cuh"    // print_header(), print_stats_line()
#include "barriers.cuh"            // arrive_time[][], MAX_BLOCKS, MAX_THREADS, BARRIER_USAGE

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
    Args a;
    a.blocks = 1;
    a.reps = 11;
    a.warmup = 10;
    parse_args(argc, argv, &a, "barriers-once", BARRIER_USAGE);
    const char* barrier = a.barrier ? a.barrier : "cluster";
    const void* kernel = nullptr;
    if (strcmp(barrier, "syncthreads") == 0)     kernel = (const void*)barrier_kernel;
    if (strcmp(barrier, "cluster") == 0)         kernel = (const void*)cluster_sync_kernel;
    if (strcmp(barrier, "cluster-relaxed") == 0) kernel = (const void*)cluster_relaxed_kernel;
    if (strcmp(barrier, "grid") == 0)            kernel = (const void*)grid_sync_kernel;
    if (!kernel) {
        fprintf(stderr, "barriers-once: --barrier must be syncthreads, cluster, cluster-relaxed or grid\n");
        return 1;
    }
    // `--blocks max`: the largest cluster of cluster.sync()'s kernel, for every
    // barrier (grid too), so the barriers are compared on the same count.
    a.blocks = resolve_cluster_size(a.blocks, (const void*)cluster_sync_kernel, a.block_size);
    if (a.block_size < 1 || a.block_size > MAX_THREADS || a.blocks < 1 || a.blocks > MAX_BLOCKS) {
        fprintf(stderr, "barriers-once: --block-size must be 1..%d and --blocks 1..%d\n", MAX_THREADS,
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
                printf("barriers-once,%s,%d,%d,%d,%d,%d,%d,%lld\n", barrier, a.block_size, a.blocks,
                       a.seed, rep, block, thread, arrive_time[block][thread]);
                all.push_back((double)arrive_time[block][thread]);
            }
    }

    fprintf(stderr, "barriers-once %s: %d blocks x %d threads\n", barrier, a.blocks, a.block_size);
    print_stats_line("cycles", all);
    return 0;
}

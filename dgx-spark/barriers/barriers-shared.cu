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

#include "../common/args.cuh"      // Args, parse_args()
#include "../common/cluster.cuh"   // cluster_config(), allow_big_clusters()
#include "../common/gpu.cuh"       // CUDA_CHECK
#include "../common/output.cuh"    // print_header(), print_stats_line()
#include "barriers.cuh"            // arrive_time[][], MAX_BLOCKS, MAX_THREADS, BARRIER_USAGE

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
    Args a;
    a.blocks = 1;
    a.reps = 11;
    a.warmup = 10;
    parse_args(argc, argv, &a, "barriers-shared", BARRIER_USAGE);
    const char* barrier = a.barrier ? a.barrier : "cluster";
    const void* kernel = nullptr;
    if (strcmp(barrier, "syncthreads") == 0)     kernel = (const void*)barrier_kernel;
    if (strcmp(barrier, "cluster") == 0)         kernel = (const void*)cluster_sync_kernel;
    if (strcmp(barrier, "cluster-relaxed") == 0) kernel = (const void*)cluster_relaxed_kernel;
    if (strcmp(barrier, "grid") == 0)            kernel = (const void*)grid_sync_kernel;
    if (!kernel) {
        fprintf(stderr, "barriers-shared: --barrier must be syncthreads, cluster, cluster-relaxed or grid\n");
        return 1;
    }
    // `--blocks max`: the largest cluster of cluster.sync()'s kernel, for every
    // barrier (grid too), so the barriers are compared on the same count.
    a.blocks = resolve_cluster_size(a.blocks, (const void*)cluster_sync_kernel, a.block_size);
    if (a.block_size < 1 || a.block_size > MAX_THREADS || a.blocks < 1 || a.blocks > MAX_BLOCKS) {
        fprintf(stderr, "barriers-shared: --block-size must be 1..%d and --blocks 1..%d\n", MAX_THREADS,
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
                printf("barriers-shared,%s,%d,%d,%d,%d,%d,%d,%lld\n", barrier, a.block_size, a.blocks,
                       a.seed, rep, block, thread, arrive_time[block][thread]);
                all.push_back((double)arrive_time[block][thread]);
            }
    }

    fprintf(stderr, "barriers-shared %s: %d blocks x %d threads\n", barrier, a.blocks, a.block_size);
    print_stats_line("cycles", all);
    return 0;
}

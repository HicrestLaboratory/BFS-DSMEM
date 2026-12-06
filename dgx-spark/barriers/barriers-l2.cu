// barriers-l2.cu — how long each thread waits in ONE barrier, with a load from
// L2 after the barrier so that the clock read cannot run early. The same as
// barriers-shared.cu, but the load goes to one word of global memory, with .cg
// so that it skips L1 and is served by L2. Each kernel loads the word once before
// its first clock read, so that the timed load finds it in L2.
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
//       start = clock64();  barrier;  v = load from L2;  end = clock64();
//   --warmup untimed launches come first: without them the first launches
//   are off (cluster.sync(): ~3850, then ~840, then from the 8th launch on
//   ~470 cycles).
//
//   Why the load? See barriers-shared.cu: the clock read behind a load cannot
//   run before the barrier is over. The price is the load itself, here an L2
//   access, more when many warps load the same word at once.
//
//   The value must be used BEFORE the second clock read. A load from global
//   memory (LDG) only issues the request: the warp goes on, and a clock read
//   right behind it does not wait for the data. Using the value makes it wait.
//
// Build: make barriers-l2
// Run:   build/barriers-l2 --barrier grid --blocks 12 --block-size 128 --reps 11

#include <cooperative_groups.h>

#include "../common/args.cuh"      // Args, parse_args()
#include "../common/cluster.cuh"   // cluster_config(), allow_big_clusters()
#include "../common/gpu.cuh"       // CUDA_CHECK
#include "../common/output.cuh"    // print_header(), print_stats_line()
#include "barriers.cuh"            // arrive_time[][], MAX_BLOCKS, MAX_THREADS, BARRIER_USAGE

__device__ unsigned l2_word;   // the word every thread loads
// Loads the word once, before the first clock read: L2 does not keep it from one
// launch to the next (without this the timed load takes ~750 cycles, not ~340).
__device__ __forceinline__ void bring_word_into_l2() {
    unsigned x;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(x) : "l"(&l2_word) : "memory");
    if (x == 12345) arrive_time[0][0] = 0;   // never true: makes the warp wait for the load
}

__global__ void barrier_kernel() {
    unsigned v = 0;
    bring_word_into_l2();
    long long start = clock64();
    __syncthreads();
    asm volatile("ld.global.cg.u32 %0, [%1];"            // a load from L2, skipping L1...
                : "=r"(v)
                : "l"(&l2_word)
                : "memory");
    if (v == 12345) arrive_time[0][0] = 0;   // never true: makes the warp wait for the load
    long long end = clock64();
    long long duration = end - start + (v == 12345);   // ...whose value is used, so it isn't removed

    arrive_time[blockIdx.x][threadIdx.x] = duration;
}

__global__ void cluster_sync_kernel() {
    cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();
    unsigned v = 0;
    bring_word_into_l2();
    long long start = clock64();
    cluster.sync();
    asm volatile("ld.global.cg.u32 %0, [%1];"            // a load from L2, skipping L1...
                : "=r"(v)
                : "l"(&l2_word)
                : "memory");
    if (v == 12345) arrive_time[0][0] = 0;   // never true: makes the warp wait for the load
    long long end = clock64();
    long long duration = end - start + (v == 12345);   // ...whose value is used, so it isn't removed

    arrive_time[blockIdx.x][threadIdx.x] = duration;
}

// cluster.sync() with a RELAXED arrive: the blocks wait for each other, but no
// write is made visible (no MEMBAR). The difference to cluster_sync_kernel is
// the price of the release.
__global__ void cluster_relaxed_kernel() {
    unsigned v = 0;
    bring_word_into_l2();
    long long start = clock64();
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n\t"
                 "barrier.cluster.wait.aligned;" ::: "memory");
    asm volatile("ld.global.cg.u32 %0, [%1];"            // a load from L2, skipping L1...
                : "=r"(v)
                : "l"(&l2_word)
                : "memory");
    if (v == 12345) arrive_time[0][0] = 0;   // never true: makes the warp wait for the load
    long long end = clock64();
    long long duration = end - start + (v == 12345);   // ...whose value is used, so it isn't removed

    arrive_time[blockIdx.x][threadIdx.x] = duration;
}

__global__ void grid_sync_kernel() {
    cooperative_groups::grid_group grid = cooperative_groups::this_grid();
    unsigned v = 0;

    bring_word_into_l2();
    long long start = clock64();
    grid.sync();
    asm volatile("ld.global.cg.u32 %0, [%1];"            // a load from L2, skipping L1...
                : "=r"(v)
                : "l"(&l2_word)
                : "memory");
    if (v == 12345) arrive_time[0][0] = 0;   // never true: makes the warp wait for the load
    long long end = clock64();
    arrive_time[blockIdx.x][threadIdx.x] = end - start + (v == 12345);   // ...whose value is used, so it isn't removed
}

int main(int argc, char** argv) {
    Args a;
    a.blocks = 1;
    a.reps = 11;
    a.warmup = 10;
    parse_args(argc, argv, &a, "barriers-l2", BARRIER_USAGE);
    const char* barrier = a.barrier ? a.barrier : "cluster";
    const void* kernel = nullptr;
    if (strcmp(barrier, "syncthreads") == 0)     kernel = (const void*)barrier_kernel;
    if (strcmp(barrier, "cluster") == 0)         kernel = (const void*)cluster_sync_kernel;
    if (strcmp(barrier, "cluster-relaxed") == 0) kernel = (const void*)cluster_relaxed_kernel;
    if (strcmp(barrier, "grid") == 0)            kernel = (const void*)grid_sync_kernel;
    if (!kernel) {
        fprintf(stderr, "barriers-l2: --barrier must be syncthreads, cluster, cluster-relaxed or grid\n");
        return 1;
    }
    // `--blocks max`: the largest cluster of cluster.sync()'s kernel, for every
    // barrier (grid too), so the barriers are compared on the same count.
    a.blocks = resolve_cluster_size(a.blocks, (const void*)cluster_sync_kernel, a.block_size);
    if (a.block_size < 1 || a.block_size > MAX_THREADS || a.blocks < 1 || a.blocks > MAX_BLOCKS) {
        fprintf(stderr, "barriers-l2: --block-size must be 1..%d and --blocks 1..%d\n", MAX_THREADS,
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
                printf("barriers-l2,%s,%d,%d,%d,%d,%d,%d,%lld\n", barrier, a.block_size, a.blocks,
                       a.seed, rep, block, thread, arrive_time[block][thread]);
                all.push_back((double)arrive_time[block][thread]);
            }
    }

    fprintf(stderr, "barriers-l2 %s: %d blocks x %d threads\n", barrier, a.blocks, a.block_size);
    print_stats_line("cycles", all);
    return 0;
}

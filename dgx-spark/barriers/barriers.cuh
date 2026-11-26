// barriers.cuh — the host side of barriers-once.cu, barriers-warmed.cu,
// barriers-shared.cu, barriers-l2.cu and barriers-gmem.cu. The five programs
// differ only in their kernels (how the barrier is timed, and what comes after
// it before the second clock read); everything else is here: the flags, the
// launches and the CSV.
//
// FLAGS
//   --barrier B       syncthreads | cluster | cluster-relaxed | grid
//   --blocks N        blocks, 1..12. For every barrier but grid they are ONE
//                     cluster of N blocks; grid.sync() needs a cooperative
//                     launch instead.
//   --block-size N    threads per block, 1..1024
//   --reps N          timed launches
//   --warmup N        untimed launches before them
//
// OUTPUT (stdout, CSV): one row per thread per timed launch
//   benchmark,barrier,block_size,blocks,seed,rep,block,thread,cycles

#pragma once

#include "../common/args.cuh"      // Args, parse_args()
#include "../common/cluster.cuh"   // cluster_config(), allow_big_clusters()
#include "../common/gpu.cuh"       // CUDA_CHECK
#include "../common/output.cuh"    // print_header(), print_stats_line()

constexpr int MAX_BLOCKS = 16;
constexpr int MAX_THREADS = 1024;

// What every thread measured in the last launch: the kernels write it, the
// host reads it (managed memory is visible to both).
__managed__ long long arrive_time[MAX_BLOCKS][MAX_THREADS];

// One run of one program: what was asked for, and the kernel that does it.
struct BarrierRun {
    Args a;
    const char* program;       // "barriers-once", "barriers-warmed", "barriers-shared", ...
    const char* barrier;       // the value of --barrier
    const void* kernel;        // the kernel of that barrier
    bool grid;                 // grid.sync(): launched cooperatively
    std::vector<double> all;   // every measurement, for the summary
};

// The kernels of a program, one per value of --barrier.
struct BarrierKernels {
    const void* syncthreads;
    const void* cluster;
    const void* cluster_relaxed;
    const void* grid;
};

// Read the flags, check them, pick the kernel of --barrier among the
// program's four, and print the '#' lines and the CSV header.
inline BarrierRun barrier_setup(int argc, char** argv, const char* program,
                                const BarrierKernels& k) {
    BarrierRun run;
    run.program = program;
    run.a.blocks = 1;
    run.a.reps = 11;
    run.a.warmup = 10;
    parse_args(argc, argv, &run.a, program,
               "  --barrier B       syncthreads | cluster | cluster-relaxed | grid\n"
               "                                                          (default cluster)\n"
               "  --block-size N    threads per block, 1..1024            (default 128)\n"
               "  --blocks N        blocks, 1..16 (cluster: one cluster of N) (default 1)\n"
               "  --reps N          timed launches                        (default 11)\n"
               "  --warmup N        untimed launches before them          (default 10)\n");
    const Args& a = run.a;

    run.barrier = a.barrier ? a.barrier : "cluster";
    run.kernel = nullptr;
    if (strcmp(run.barrier, "syncthreads") == 0)     run.kernel = k.syncthreads;
    if (strcmp(run.barrier, "cluster") == 0)         run.kernel = k.cluster;
    if (strcmp(run.barrier, "cluster-relaxed") == 0) run.kernel = k.cluster_relaxed;
    if (strcmp(run.barrier, "grid") == 0)            run.kernel = k.grid;
    if (!run.kernel) {
        fprintf(stderr, "%s: --barrier must be syncthreads, cluster, cluster-relaxed or grid\n",
                program);
        exit(1);
    }
    if (a.block_size < 1 || a.block_size > MAX_THREADS || a.blocks < 1 || a.blocks > MAX_BLOCKS) {
        fprintf(stderr, "%s: --block-size must be 1..%d and --blocks 1..%d\n", program,
                MAX_THREADS, MAX_BLOCKS);
        exit(1);
    }
    run.grid = (run.kernel == k.grid);
    if (!run.grid) allow_big_clusters(run.kernel);

    char extra[200];
    snprintf(extra, sizeof extra, "# barrier: %s\n# blocks: %d\n", run.barrier, a.blocks);
    print_header(argc, argv, a, 0, extra,
                 "benchmark,barrier,block_size,blocks,seed,rep,block,thread,cycles\n");
    return run;
}

// One launch, waited for: cooperative for grid.sync(), one cluster of --blocks
// blocks otherwise (as in the paper). `kernel_args` holds one pointer per
// kernel argument, or is nullptr for a kernel without arguments.
inline void barrier_launch(const BarrierRun& run, void** kernel_args) {
    const Args& a = run.a;
    if (run.grid) {
        CUDA_CHECK(cudaLaunchCooperativeKernel(run.kernel, a.blocks, a.block_size, kernel_args));
    } else {
        cudaLaunchAttribute attr;
        cudaLaunchConfig_t cfg = cluster_config(a.blocks, a.block_size, a.blocks, &attr);
        CUDA_CHECK(cudaLaunchKernelExC(&cfg, run.kernel, kernel_args));
    }
    CUDA_CHECK(cudaDeviceSynchronize());
}

// The CSV rows of the launch that just finished: one per thread.
inline void barrier_print_rows(BarrierRun& run, int rep) {
    const Args& a = run.a;
    for (int block = 0; block < a.blocks; block++) {
        for (int thread = 0; thread < a.block_size; thread++) {
            printf("%s,%s,%d,%d,%d,%d,%d,%d,%lld\n", run.program, run.barrier, a.block_size,
                   a.blocks, a.seed, rep, block, thread, arrive_time[block][thread]);
            run.all.push_back((double)arrive_time[block][thread]);
        }
    }
}

// The human-readable summary, on stderr.
inline void barrier_print_summary(const BarrierRun& run) {
    fprintf(stderr, "%s %s: %d blocks x %d threads\n", run.program, run.barrier, run.a.blocks,
            run.a.block_size);
    print_stats_line("cycles", run.all);
}

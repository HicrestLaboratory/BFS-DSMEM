// barriers.cuh — what barriers-once.cu, barriers-warmed.cu, barriers-shared.cu,
// barriers-l2.cu and barriers-gmem.cu share: the array every thread writes its
// time into, and the --help of their flags. Each program has its own main(),
// written out in full: the launches are part of the measurement.
//
// FLAGS
//   --barrier B       syncthreads | cluster | cluster-relaxed | grid
//   --cluster-size N|max  blocks, 1..16, or max: the largest cluster the GPU
//                     schedules (12 on GB10, 16 on H100 / H200). For every
//                     barrier but grid they are ONE cluster of N blocks;
//                     grid.sync() needs a cooperative launch of N blocks instead.
//   --block-size N    threads per block, 1..1024
//   --reps N          timed launches
//   --warmup N        untimed launches before them
//
// OUTPUT (stdout, CSV): one row per thread per timed launch
//   benchmark,barrier,block_size,blocks,seed,rep,block,thread,cycles

#pragma once

constexpr int MAX_BLOCKS = 16;
constexpr int MAX_THREADS = 1024;

// What every thread measured in the last launch: the kernels write it, the
// host reads it (managed memory is visible to both).
__managed__ long long arrive_time[MAX_BLOCKS][MAX_THREADS];

// The program's own part of --help.
const char* BARRIER_USAGE =
    "  --barrier B       syncthreads | cluster | cluster-relaxed | grid\n"
    "                                                          (default cluster)\n"
    "  --block-size N    threads per block, 1..1024            (default 128)\n"
    "  --cluster-size N  blocks, 1..16, or max: the largest cluster (required)\n"
    "                    (grid: a cooperative launch of N blocks)\n"
    "  --reps N          timed launches                        (default 11)\n"
    "  --warmup N        untimed launches before them          (default 10)\n";

// args.cuh — the command-line flags (struct Args) and their parser.

#pragma once

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "cluster.cuh"   // max_cluster_size()

// Every flag of every program. Only the flags most programs share have a
// default here; the others start "not given" (-1, 0 or nullptr), and the
// program that uses one sets its default before calling parse_args() (or
// requires the flag). A program ignores the flags it does not use and checks
// the values of the ones it does.
struct Args {
    // Most programs:
    int reps = 101;         // repetitions; one CSV row (or one group of rows) each
    int steps = 16384;      // operations per repetition (loads, atomics, ...)
    int seed = 42;          // RNG seed
    int warmup = 10;         // untimed passes (or launches) before the timed ones
    int block_size = 128;   // threads per block
    int cluster_size = 2;   // blocks per cluster; barriers*.cu: also the blocks of grid.sync()
    // The latency programs (latency/, topology/l2_topology.cu):
    size_t buffer_kib = 0;  // chase buffer in KiB; each program sets its default
    int stride_bytes = 0;   // 0 = random cycle; > 0 = fixed stride in bytes.
                            // smem_bandwidth.cu: bytes between consecutive threads
    int gpc = -1;           // latency/dsmem.cu: which GPC is measured
    // throughput/cluster.cu and cluster_gpu.cu:
    int pattern = -1;       // who reads whom: 0 = broadcast, 1 = ring, 2 = random
    int access = -1;        // 0 = random, 2 = coalesced
    int chasers = -1;       // chasing threads per block; 0 = all of them
    int clusters = -1;      // cluster_gpu.cu: clusters to launch; 0 = fill the chip
    // throughput/throughput.cu and p2p.cu:
    int method = -1;        // index into TRANSFER_METHOD[]
    int bytes = -1;         // p2p.cu: bytes moved
    int src = -1;           // p2p.cu: sending rank
    int dst = -1;           // p2p.cu: receiving rank
    int rounds = -1;        // throughput.cu: exchanges per repetition
    const char* trace = nullptr;   // throughput.cu: axccl *_pairs.log to replay
    size_t avg_msgsize = 0;        // throughput.cu: which of its message sizes
    // throughput/smem_bandwidth.cu:
    int width = -1;                // bytes per access: 4 | 8 | 16
    // atomics/atomic-latency.cu and stencil.cu (--op also: smem_bandwidth.cu, read | write):
    const char* op = nullptr;      // or | add | cas
    const char* memory = nullptr;  // where the atomics go
    // barriers/barriers*.cu:
    const char* barrier = nullptr; // syncthreads | cluster | cluster-relaxed | grid
    // atomics/stencil.cu:
    int tile = -1;                 // cells per side of a block's tile: 8 | 16 | 32 | 64
    int sync_every_pass = -1;      // 1 = cluster.sync() after every pass
};

// A cluster count: "max" = the largest cluster the GPU schedules
// (max_cluster_size()), otherwise the number.
inline int parse_cluster_count(const char* v) {
    return strcmp(v, "max") == 0 ? max_cluster_size() : atoi(v);
}

// --method of throughput.cu and p2p.cu: the ways to move bytes from one
// block's shared memory to another's.
const char* TRANSFER_METHOD[] = {"dsmem-pull", "dsmem-push", "dsmem-bulk",
                                 "gmem-ldst", "gmem-tma", "cluster-sync"};
const int N_TRANSFER_METHODS = 6;

// The flags most programs share, for --help.
const char* COMMON_USAGE =
    "  --reps N          repetitions, one CSV row each        (default 101)\n"
    "  --steps N         dependent loads per repetition       (default 16384)\n"
    "  --seed N          RNG seed for the permutation         (default 42)\n"
    "  --warmup N        untimed passes before the timed one  (default 10)\n"
    "  --stride B        fixed stride of B bytes (multiple of 4);\n"
    "                    without it the chase is a random cycle\n";

// A plain loop over argv: `--flag value` pairs. Unknown flags are an error,
// so a typo cannot silently run the wrong experiment. `extra_usage` is the
// program's own part of --help.
inline void parse_args(int argc, char** argv, Args* a, const char* prog,
                       const char* extra_usage) {
    for (int i = 1; i < argc; i++) {
        const char* f = argv[i];
        if (strcmp(f, "--help") == 0 || strcmp(f, "-h") == 0) {
            printf("usage: %s [flags]\n%s%s", prog, COMMON_USAGE, extra_usage);
            exit(0);
        }
        if (i + 1 >= argc) {
            fprintf(stderr, "%s: flag %s needs a value\n", prog, f);
            exit(1);
        }
        const char* v = argv[++i];
        if (strcmp(f, "--reps") == 0)               a->reps = atoi(v);
        else if (strcmp(f, "--steps") == 0)         a->steps = atoi(v);
        else if (strcmp(f, "--seed") == 0)          a->seed = atoi(v);
        else if (strcmp(f, "--warmup") == 0)        a->warmup = atoi(v);
        else if (strcmp(f, "--block-size") == 0)    a->block_size = atoi(v);
        else if (strcmp(f, "--cluster-size") == 0)  a->cluster_size = parse_cluster_count(v);
        else if (strcmp(f, "--buffer-kib") == 0)    a->buffer_kib = strtoull(v, nullptr, 10);
        else if (strcmp(f, "--gpc") == 0)           a->gpc = atoi(v);
        else if (strcmp(f, "--chasers") == 0)       a->chasers = atoi(v);
        else if (strcmp(f, "--clusters") == 0)      a->clusters = atoi(v);
        else if (strcmp(f, "--bytes") == 0)         a->bytes = atoi(v);
        else if (strcmp(f, "--src") == 0)           a->src = atoi(v);
        else if (strcmp(f, "--dst") == 0)           a->dst = atoi(v);
        else if (strcmp(f, "--rounds") == 0)        a->rounds = atoi(v);
        else if (strcmp(f, "--trace") == 0)         a->trace = v;
        else if (strcmp(f, "--avg-msgsize") == 0)   a->avg_msgsize = strtoull(v, nullptr, 10);
        else if (strcmp(f, "--width") == 0)         a->width = atoi(v);
        else if (strcmp(f, "--op") == 0)            a->op = v;
        else if (strcmp(f, "--memory") == 0)        a->memory = v;
        else if (strcmp(f, "--barrier") == 0)       a->barrier = v;
        else if (strcmp(f, "--tile") == 0)          a->tile = atoi(v);
        else if (strcmp(f, "--sync-every-pass") == 0) a->sync_every_pass = atoi(v);
        else if (strcmp(f, "--method") == 0) {
            a->method = -1;
            for (int m = 0; m < N_TRANSFER_METHODS; m++)
                if (strcmp(v, TRANSFER_METHOD[m]) == 0) a->method = m;
            if (a->method < 0) {
                fprintf(stderr, "%s: --method must be one of dsmem-pull, dsmem-push, dsmem-bulk, "
                                "gmem-ldst, gmem-tma, cluster-sync\n", prog);
                exit(1);
            }
        }
        else if (strcmp(f, "--access") == 0) {
            if (strcmp(v, "random") == 0)         a->access = 0;
            else if (strcmp(v, "coalesced") == 0) a->access = 2;
            else { fprintf(stderr, "%s: --access must be random or coalesced\n", prog); exit(1); }
        }
        else if (strcmp(f, "--pattern") == 0) {
            if (strcmp(v, "broadcast") == 0)   a->pattern = 0;
            else if (strcmp(v, "ring") == 0)   a->pattern = 1;
            else if (strcmp(v, "random") == 0) a->pattern = 2;
            else { fprintf(stderr, "%s: --pattern must be broadcast, ring or random\n", prog); exit(1); }
        }
        else if (strcmp(f, "--stride") == 0) {
            a->stride_bytes = atoi(v);
            if (a->stride_bytes <= 0 || a->stride_bytes % 4 != 0) {
                fprintf(stderr, "%s: --stride must be a positive multiple of 4 bytes "
                                "(omit it for a random cycle)\n", prog);
                exit(1);
            }
        }
        else {
            fprintf(stderr, "%s: unknown flag %s (try --help)\n", prog, f);
            exit(1);
        }
    }
}

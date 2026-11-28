// args.cuh — the command-line flags (struct Args) and their parser.

#pragma once

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// Every flag of every program, with its default. A program changes the
// defaults it wants before calling parse_args(), ignores the flags it does not
// use, and checks the values of the ones it does.
struct Args {
    // Most programs:
    int reps = 101;         // repetitions; one CSV row (or one group of rows) each
    int steps = 16384;      // operations per repetition (loads, atomics, ...)
    int seed = 42;          // RNG seed
    int warmup = 1;         // untimed passes (or launches) before the timed ones
    int block_size = 128;   // threads per block
    int cluster_size = 2;   // blocks per cluster
    // The latency programs (latency/, extra/l2_topology.cu):
    size_t buffer_kib = 0;  // chase buffer in KiB; 0 = the program's default
    int stride_bytes = 0;   // 0 = random cycle; > 0 = fixed stride in bytes.
                            // smem_bandwidth.cu: bytes between consecutive threads
    int gpc = 0;            // latency/dsmem.cu: which GPC is measured
    // throughput/cluster.cu and cluster_gpu.cu:
    int pattern = 0;        // who reads whom: 0 = broadcast, 1 = ring, 2 = random
    int access = 0;         // 0 = random, 2 = coalesced
    int chasers = 0;        // chasing threads per block; 0 = all of them
    int clusters = 1;       // cluster_gpu.cu: clusters to launch; 0 = fill the chip
    // throughput/throughput.cu and p2p.cu:
    int method = 0;         // index into TRANSFER_METHOD[]
    int bytes = 128;        // p2p.cu: bytes moved
    int src = 10;           // p2p.cu: sending rank
    int dst = 11;           // p2p.cu: receiving rank
    int rounds = 1000;      // throughput.cu: exchanges per repetition
    const char* trace = nullptr;   // throughput.cu: axccl *_pairs.log to replay
    size_t avg_msgsize = 0;        // throughput.cu: which of its message sizes
    // throughput/smem_bandwidth.cu:
    int width = 16;                // bytes per access: 4 | 8 | 16
    // atomics/atomic.cu (--op also: smem_bandwidth.cu, read | write):
    const char* op = nullptr;      // or | add | cas
    const char* memory = nullptr;  // where the atomics go
    const char* scope = nullptr;   // intra | inter (-block contention)
    int mode = 0;                  // 0 = latency, 1 = throughput
    int contention = 1;            // threads that hit the same word
    int distance = 1;              // latency on DSMEM: the target rank
    // barriers/barriers*.cu:
    const char* barrier = nullptr; // syncthreads | cluster | cluster-relaxed | grid
    int blocks = 0;                // blocks, 1..12
    // atomics/stencil.cu:
    int tile = 64;                 // cells per side of a block's tile: 8 | 16 | 32 | 64
    int sync_every_pass = 0;       // 1 = cluster.sync() after every pass
};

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
    "  --warmup N        untimed passes before the timed one  (default 1)\n"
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
        else if (strcmp(f, "--cluster-size") == 0)  a->cluster_size = atoi(v);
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
        else if (strcmp(f, "--scope") == 0)         a->scope = v;
        else if (strcmp(f, "--contention") == 0)    a->contention = atoi(v);
        else if (strcmp(f, "--distance") == 0)      a->distance = atoi(v);
        else if (strcmp(f, "--barrier") == 0)       a->barrier = v;
        else if (strcmp(f, "--blocks") == 0)        a->blocks = atoi(v);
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
        else if (strcmp(f, "--mode") == 0) {
            if (strcmp(v, "latency") == 0)         a->mode = 0;
            else if (strcmp(v, "throughput") == 0) a->mode = 1;
            else { fprintf(stderr, "%s: --mode must be latency or throughput\n", prog); exit(1); }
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

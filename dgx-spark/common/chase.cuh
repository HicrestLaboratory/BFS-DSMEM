// chase.cuh — the pointer chase: how every latency in this repository is
// measured.
//
// THE IDEA
//   A buffer of indices is walked with
//       idx = buf[idx];   idx = buf[idx];   idx = buf[idx];   ...
//   The address of each load is the VALUE returned by the load before it, so
//   the loads cannot overlap: the next one cannot even start before the
//   previous one has finished. The time of `steps` loads divided by `steps` is
//   therefore the latency of one load. (Independent loads would overlap, and
//   the same division would give throughput, not latency.)
//
//   Which memory is measured depends only on where the buffer is and how large
//   it is: a block's shared memory (latency/smem.cu), another block's
//   (latency/dsmem.cu), or global memory that fits in L1, in L2, or in neither
//   (latency/l1.cu, l2.cu, dram.cu).

#pragma once

#include <algorithm>
#include <numeric>
#include <random>
#include <vector>

#include "gpu.cuh"      // globaltimer()
#include "output.cuh"   // print_stats_line()

// One measurement, written by the kernel into managed memory.
struct Result {
    long long cycles;       // SM clock cycles, from clock64()
    unsigned long long ns;  // wall-clock nanoseconds, from %globaltimer
    unsigned sink;          // final index; written out so the compiler
                            // cannot delete the chase as dead code
};

// ---------------------------------------------------------------- device side

// The timed chase itself. Executed by ONE thread. Timed in BOTH cycles and
// nanoseconds: cycles / ns is the clock frequency the SM actually ran at.
__device__ __forceinline__ void chase(const unsigned* buf, unsigned start,
                                      int steps, Result* out) {
    unsigned idx = start;
    long long c0 = clock64();
    unsigned long long g0 = globaltimer();
    for (int i = 0; i < steps; i++) idx = buf[idx];
    long long c1 = clock64();
    unsigned long long g1 = globaltimer();
    out->cycles = c1 - c0;
    out->ns = g1 - g0;
    out->sink = idx;
}

// `warmup` untimed passes, then the timed one, all by the same thread.
// Without the warm-up the first pass pays one-off costs (instruction cache,
// the DSMEM address mapping, TLB fills) that are not the latency we want.
// The timed pass CONTINUES along the cycle from where the warm-up stopped,
// so it walks different addresses: warming up does not turn a DRAM chase
// into an L2 chase.
__device__ __forceinline__ void warm_then_chase(const unsigned* buf,
                                                unsigned start, int warmup,
                                                int steps, Result* out) {
    unsigned idx = start;
    for (int w = 0; w < warmup; w++)
        for (int i = 0; i < steps; i++) idx = buf[idx];
    chase(buf, idx, steps, out);
}

// The chase over a buffer in global memory: thread 0 of block 0 chases, and
// the launch is one block of one warp, so nothing else competes.
// Used by l1.cu, l2.cu, dram.cu and extra/unified-dram/malloc-benchmark.cu.
__global__ void gmem_chase(const unsigned* __restrict__ buf, unsigned start,
                           int warmup, int steps, Result* out) {
    if (threadIdx.x == 0 && blockIdx.x == 0)
        warm_then_chase(buf, start, warmup, steps, out);
}

// Coalesced read of the whole buffer by many threads: the fastest way to
// bring it into L2 before a chase. The impossible comparison keeps the loads
// alive: the compiler would otherwise delete a loop whose result is never
// used.
__global__ void warm_l2(const unsigned* __restrict__ buf, size_t n,
                        unsigned long long* sink) {
    unsigned long long sum = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x)
        sum += buf[i];
    if (sum == 0xDEADBEEFull) *sink = sum;
}

// ------------------------------------------------------------------ host side

// Sattolo's algorithm: a random permutation that is ONE cycle visiting every
// element exactly once. Two properties matter:
//   * no short cycles: a plain shuffle could contain a 3-element loop, and a
//     chase that fell into it would measure a 3-element working set;
//   * random order: the next address is unpredictable, so no prefetcher can
//     fetch it ahead of time. That is exactly what makes this a latency test.
inline void make_cycle(std::vector<unsigned>& p, std::mt19937& rng) {
    size_t n = p.size();
    std::iota(p.begin(), p.end(), 0u);
    for (size_t i = n - 1; i > 0; i--) {
        std::uniform_int_distribution<size_t> d(0, i - 1);
        std::swap(p[i], p[d(rng)]);
    }
}

// Fixed stride: p[i] = (i + s) mod n. The chase then visits i, i+s, i+2s, ...
// a perfectly regular address stream. If any prefetcher watches the addresses
// going out, this is the pattern it can predict. Stride 4 B is the "linear"
// walk, one element to the next.
inline void make_stride(std::vector<unsigned>& p, size_t stride_elems) {
    size_t n = p.size();
    for (size_t i = 0; i < n; i++) p[i] = (unsigned)((i + stride_elems) % n);
}

// Fill the buffer with the pattern selected by --stride. Whatever the
// pattern, the kernel runs the same `idx = buf[idx]` loop: only the VALUES
// in the buffer change, so the address stream is the one thing that differs
// between a random run and a stride run.
inline void make_pattern(std::vector<unsigned>& p, std::mt19937& rng, int stride_bytes) {
    if (stride_bytes == 0) { make_cycle(p, rng); return; }
    size_t s = stride_bytes / sizeof(unsigned);
    if (s >= p.size()) {
        fprintf(stderr, "stride of %d B is not smaller than the buffer (%zu B)\n",
                stride_bytes, p.size() * sizeof(unsigned));
        exit(1);
    }
    make_stride(p, s);
}

// ------------------------------------------------------------------- output

// One CSV row of the shared latency schema (the default header of
// print_header() in output.cuh). A program passes 0 for the fields that do not
// apply to it, so every output file has the same columns and they can all be
// loaded into one table.
//   chasers, warp          cluster.cu / cluster_gpu.cu: chasing threads per
//                          block, and which warp this row is
//   reader, target         the cluster ranks involved
//   smid_reader, smid_target   the SMs they landed on
inline void print_row(const char* benchmark, int cluster_size, int distance,
                      int block_size, int steps, size_t buffer_kib,
                      int stride_bytes, int seed, int rep, const Result& r,
                      int chasers = 1, int warp = 0, int reader = 0, int target = 0,
                      int smid_reader = -1, int smid_target = -1) {
    double cpl = (double)r.cycles / steps;
    double npl = (double)r.ns / steps;
    printf("%s,%d,%d,%d,%d,%zu,%d,%d,%d,%lld,%llu,%.4f,%.4f,%.4f,%d,%d,%d,%d,%d,%d\n",
           benchmark, cluster_size, distance, block_size, steps,
           buffer_kib, stride_bytes, seed, rep, r.cycles, r.ns, cpl, npl,
           cpl / npl, chasers, warp, reader, target, smid_reader, smid_target);
}

// The human-readable summary of a latency program, on stderr.
inline void print_summary(const char* benchmark, const std::vector<double>& cpl,
                          const std::vector<double>& npl) {
    fprintf(stderr, "%s summary (per load):\n", benchmark);
    print_stats_line("cycles", cpl);
    print_stats_line("ns", npl);
}

// output.cuh — what a program prints: '#' metadata lines, then CSV rows on
// stdout; statistics for people on stderr.

#pragma once

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

#include "args.cuh"   // Args
#include "gpu.cuh"    // CUDA_CHECK

// Distinct elements a chase over `n` elements visits before it returns to its
// start. Random cycle: all n. Stride s: n / gcd(n, s): a stride that divides n
// visits only every s-th element, then repeats. A walk longer than this
// re-reads addresses it has just touched, which turns a DRAM test into an L2
// test.
inline size_t cycle_length(size_t n, int stride_bytes) {
    if (stride_bytes == 0) return n;
    return n / std::gcd(n, (size_t)(stride_bytes / sizeof(unsigned)));
}

// stdout is MACHINE-READABLE ONLY: a few '#' metadata lines, then a CSV
// header, then the rows. pandas.read_csv(path, comment='#') parses it
// directly, and so does parser.py. The metadata records everything needed to
// reproduce the run from the log alone.
//
//   n_elems   elements of the chase buffer (0 for a program that does not chase)
//   extra     the program's own '#' lines, printed after the shared ones
//   columns   the program's CSV header, ending in a newline. Without it the
//             header is the one of the latency programs (print_row() in
//             chase.cuh).
inline void print_header(int argc, char** argv, const Args& a, size_t n_elems,
                         const char* extra = nullptr, const char* columns = nullptr) {
    // Reject a stride that does not fit the buffer BEFORE anything is printed,
    // so a bad run leaves no half-written CSV behind.
    if (a.stride_bytes > 0 && (size_t)a.stride_bytes / sizeof(unsigned) >= n_elems) {
        fprintf(stderr, "stride of %d B is not smaller than the buffer (%zu B)\n",
                a.stride_bytes, n_elems * sizeof(unsigned));
        exit(1);
    }
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    int drv = 0, rt = 0, khz = 0;
    CUDA_CHECK(cudaDriverGetVersion(&drv));
    CUDA_CHECK(cudaRuntimeGetVersion(&rt));
    CUDA_CHECK(cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, 0));

    printf("# command:");
    for (int i = 0; i < argc; i++) printf(" %s", argv[i]);
    printf("\n");
    printf("# gpu: %s\n", prop.name);
    printf("# compute_capability: %d.%d\n", prop.major, prop.minor);
    printf("# sm_count: %d\n", prop.multiProcessorCount);
    printf("# l2_bytes: %d\n", prop.l2CacheSize);
    printf("# sm_clock_max_khz: %d\n", khz);
    printf("# driver_version: %d\n", drv);
    printf("# runtime_version: %d\n", rt);
    printf("# seed: %d\n", a.seed);
    printf("# reps: %d\n", a.reps);
    printf("# steps: %d\n", a.steps);
    printf("# warmup: %d\n", a.warmup);
    printf("# buffer_elems: %zu\n", n_elems);
    printf("# stride_bytes: %d\n", a.stride_bytes);
    printf("# cycle_length: %zu\n", cycle_length(n_elems, a.stride_bytes));
    if (extra) fputs(extra, stdout);
    if (columns) { fputs(columns, stdout); return; }
    printf("benchmark,cluster_size,distance,block_size,steps,"
           "buffer_kib,stride_bytes,seed,rep,cycles,ns,cycles_per_load,"
           "ns_per_load,ghz,chasers,warp,reader,target,smid_reader,smid_target\n");
}

// The middle value of the samples (the upper one of the two if there is an
// even number of them). The vector is taken by value: sorting the copy leaves
// the caller's untouched.
inline double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// Value below which a fraction `q` of the (sorted) samples lie.
inline double percentile(const std::vector<double>& sorted, double q) {
    size_t i = (size_t)(q * (sorted.size() - 1));
    return sorted[i];
}

// One line of statistics on STDERR, so it never mixes with the CSV. It is a
// convenience for the person at the terminal: the rows on stdout are the
// real record.
inline void print_stats_line(const char* label, std::vector<double> v) {
    std::sort(v.begin(), v.end());
    double mean = std::accumulate(v.begin(), v.end(), 0.0) / v.size();
    double var = 0;
    for (double x : v) var += (x - mean) * (x - mean);
    double sd = std::sqrt(var / v.size());
    fprintf(stderr,
            "  %-15s n=%zu  min=%.2f  p25=%.2f  median=%.2f  mean=%.2f  "
            "sd=%.2f  p95=%.2f  max=%.2f\n",
            label, v.size(), v.front(), percentile(v, 0.25),
            percentile(v, 0.5), mean, sd, percentile(v, 0.95), v.back());
}

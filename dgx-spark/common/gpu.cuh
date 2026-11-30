// gpu.cuh — the basics every program needs: error checking, the number of
// SMs, the SM a thread runs on, the nanosecond clock, an untimed wait.
//
// The other shared headers of common/, each including only what it uses:
//   cluster.cuh    launching thread block clusters
//   args.cuh       the command-line flags (struct Args)
//   output.cuh     '#' metadata and CSV on stdout, statistics on stderr
//   chase.cuh      the pointer chase: how every latency is measured
//   topology.cuh   the SM-to-GPC mapping, measured at run time

#pragma once

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

// Wrap every CUDA call: on an error, say which call failed and where, and stop.
#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        cudaError_t err_ = (call);                                           \
        if (err_ != cudaSuccess) {                                           \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__, \
                    __LINE__, cudaGetErrorString(err_));                     \
            exit(1);                                                         \
        }                                                                    \
    } while (0)

// The number of SMs of the GPU (48 on GB10, 132 on H200).
inline int num_sms() {
    int n = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, 0));
    return n;
}

// The SM this thread is executing on.
__device__ __forceinline__ unsigned smid() {
    unsigned s;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
    return s;
}

// %globaltimer is a 64-bit wall-clock nanosecond counter, the same for the
// whole GPU. clock64() counts the cycles of ONE SM's clock instead. Programs
// time in cycles (insensitive to clock-frequency changes), and use the
// nanoseconds when times of different SMs must be compared.
__device__ __forceinline__ unsigned long long globaltimer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// Wait for about `cycles` SM clock cycles, doing nothing.
__device__ __forceinline__ void spin(long long cycles) {
    long long start = clock64();
    while (clock64() - start < cycles) {}
}

// Size of the shared-memory buffer the latency programs, cluster*.cu and
// the atomics programs use, in 4-byte elements (16 KiB). Small enough that any block can
// allocate it statically; large enough that a chase over it is not a handful
// of addresses.
constexpr int SBUF = 4096;

// l2-dependency.cu — do DSMEM and the cluster barrier go through L2? One
// cluster of --cluster-size blocks measures while every other block of the GPU
// floods L2. If what is measured shared L2 with the flood, it would slow down.
//
// THE FLOODS (one row each)
//   idle        only the measuring cluster is launched
//   L2 loads    every other block reads 16 B at a time, straight from L2
//   L2 atomics  every other block does atomicAdd, executed in L2
//
// WHAT IS MEASURED (the pieces; one kernel each)
//   L2 load (control)      a dependent chain of L2 loads: it must get slower,
//                          otherwise the flood is not flooding anything
//   DSMEM load             a dependent chain of loads from the next block's
//                          shared memory
//   cluster.sync()         the full barrier
//   relaxed arrive + wait  the barrier without its release fence
//   fence.acq_rel.gpu      the fence alone
//
//   With --cluster-size 2 the flooding blocks include SMs of the same GPC; with
//   --cluster-size 12 the measuring cluster owns its whole GPC (on GB10).
//
// THE MEASUREMENT
//   As in fence.cu: the mean of ITERS back-to-back executions after WARM untimed
//   ones, with one clock pair around the whole loop, and one kernel per piece,
//   so the timed loop has no branch. Which flood runs is an ordinary `if`,
//   but only in the flooding blocks, which time nothing. How hard the flood
//   hits varies from run to run; look at each row's change from idle.
//
// OUTPUT (stdout, CSV)
//   benchmark,piece,flood,cluster_size,median_cycles,min_cycles,max_cycles
//   (median, min and max over the blocks of the measuring cluster)
//
// Build: make l2-dependency
// Run:   build/l2-dependency --cluster-size 2

#include <cooperative_groups.h>

#include "../common/args.cuh"      // Args, parse_args()
#include "../common/cluster.cuh"   // cluster_config(), allow_big_clusters()
#include "../common/gpu.cuh"       // CUDA_CHECK, smid(), spin()
#include "../common/output.cuh"    // median()

namespace cg = cooperative_groups;

constexpr int FLOOD_BLOCK_SIZE = 256;   // threads per block, measuring and flooding

// The pieces measured here, the same PTX as in fence.cu (which explains what
// cluster.sync() compiles to and what a fence is), with the same ITERS / WARM.
constexpr int ITERS = 1000;   // timed executions of a piece
constexpr int WARM = 100;     // untimed executions before them

__device__ __forceinline__ void full_sync() {   // = cluster.sync()
    asm volatile("barrier.cluster.arrive.release.aligned;\n\t"
                 "barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ void relaxed_sync() {   // the same without the release fence
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n\t"
                 "barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ void fence_gpu() {
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
}

// What one block measured.
struct Out {
    long long cycles;   // mean cycles of the piece
    unsigned sm;
};

// ---------------------------------------------------------------- the flood

enum { FLOOD_LOADS, FLOOD_ATOMICS };

// What the flooding blocks work on.
struct Flood {
    int kind;            // FLOOD_LOADS or FLOOD_ATOMICS
    const uint4* buf;    // FLOOD_LOADS reads this buffer (8 MiB: it stays in L2)
    unsigned* abuf;      // FLOOD_ATOMICS does its atomics on this one
    size_t n;            // elements of each buffer, a power of two
};

// Set by block 0 of the measuring cluster when it is done: the flood stops.
__device__ volatile int stop_flag;

// A flooding block: keep L2 busy until the measuring cluster is done.
__device__ void flood_l2(const Flood& flood) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (flood.kind == FLOOD_LOADS) {
        uint4 acc = {0, 0, 0, 0};
        while (!stop_flag)
            for (int k = 0; k < 64; k++) {
                uint4 x = __ldcg(&flood.buf[i]);   // 16 B, straight from L2
                acc.x ^= x.x;
                acc.y ^= x.w;
                i = (i + gridDim.x * blockDim.x) & (flood.n - 1);
            }
        if (acc.x == 0x12345678) flood.abuf[0] = acc.y;   // keeps the loads alive
    } else {
        while (!stop_flag)
            for (int k = 0; k < 64; k++) {
                atomicAdd(&flood.abuf[(i * 33) & (flood.n - 1)], 1u);   // executed in L2
                i = (i + gridDim.x * blockDim.x) & (flood.n - 1);
            }
    }
}

// The end of every kernel, for a measuring block: wait for the whole measuring
// cluster, record, then let the flood stop.
__device__ __forceinline__ void report_and_stop(long long t0, long long t1, Out* out) {
    cg::this_cluster().sync();   // every block of the cluster is done (and its
                                 // shared memory outlives the neighbour's loads)
    if (threadIdx.x == 0) out[blockIdx.x] = {(t1 - t0) / ITERS, smid()};
    __syncthreads();
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        spin(1000);
        stop_flag = 1;
    }
}

// ---------------------------------------------------------------- kernels
// In every kernel the first `cluster_size` blocks (one cluster) measure and
// every other block floods. The measuring blocks first wait 200000 cycles, to
// let the flood get going.

__global__ void time_full_sync(Flood flood, int cluster_size, Out* out) {
    if (blockIdx.x >= (unsigned)cluster_size) { flood_l2(flood); return; }
    spin(200000);
    for (int it = 0; it < WARM; it++) full_sync();
    long long t0 = clock64();
    for (int it = 0; it < ITERS; it++) full_sync();
    long long t1 = clock64();
    report_and_stop(t0, t1, out);
}

__global__ void time_relaxed_sync(Flood flood, int cluster_size, Out* out) {
    if (blockIdx.x >= (unsigned)cluster_size) { flood_l2(flood); return; }
    spin(200000);
    for (int it = 0; it < WARM; it++) relaxed_sync();
    long long t0 = clock64();
    for (int it = 0; it < ITERS; it++) relaxed_sync();
    long long t1 = clock64();
    report_and_stop(t0, t1, out);
}

__global__ void time_fence_gpu(Flood flood, int cluster_size, Out* out) {
    if (blockIdx.x >= (unsigned)cluster_size) { flood_l2(flood); return; }
    spin(200000);
    for (int it = 0; it < WARM; it++) fence_gpu();
    long long t0 = clock64();
    for (int it = 0; it < ITERS; it++) fence_gpu();
    long long t1 = clock64();
    report_and_stop(t0, t1, out);
}

// The two control loads are CHAINS: `zero` (or the remote word) holds 0, and
// each load uses the value of the previous one as its address offset, so it
// has to wait for it (latency, not throughput).

__global__ void time_l2_load(Flood flood, int cluster_size, Out* out, const unsigned* zero,
                             unsigned* sink) {
    if (blockIdx.x >= (unsigned)cluster_size) { flood_l2(flood); return; }
    spin(200000);
    unsigned v = 0;
    for (int it = 0; it < WARM; it++) v = __ldcg(zero + v);   // .cg: skip L1, read L2
    long long t0 = clock64();
    for (int it = 0; it < ITERS; it++) v = __ldcg(zero + v);
    long long t1 = clock64();
    if (v == 12345) *sink = v;   // never true: keeps the loads alive
    report_and_stop(t0, t1, out);
}

__global__ void time_dsmem_load(Flood flood, int cluster_size, Out* out, unsigned* sink) {
    if (blockIdx.x >= (unsigned)cluster_size) { flood_l2(flood); return; }
    // A word that holds 0 in every block of the cluster; each block reads the
    // next block's.
    __shared__ unsigned word;
    cg::cluster_group cluster = cg::this_cluster();
    if (threadIdx.x == 0) word = 0;
    cluster.sync();
    const int next = ((int)cluster.block_rank() + 1) % cluster_size;
    const volatile unsigned* remote = cluster.map_shared_rank(&word, next);
    spin(200000);
    unsigned v = 0;
    for (int it = 0; it < WARM; it++) v = *(remote + v);
    long long t0 = clock64();
    for (int it = 0; it < ITERS; it++) v = *(remote + v);
    long long t1 = clock64();
    if (v == 12345) *sink = v;   // never true: keeps the loads alive
    report_and_stop(t0, t1, out);
}

// ---------------------------------------------------------------- host

// The three rows of one piece: idle, flooded with loads, flooded with atomics.
// `args` are the kernel's arguments, the first of which is `flood`.
void flood_rows(const char* piece, const void* kernel, void** args, Flood* flood,
                int cluster_size, Out* out) {
    const char* flood_name[] = {"idle", "L2 loads", "L2 atomics"};
    allow_big_clusters(kernel);
    for (int f = 0; f < 3; f++) {
        int stop = 0;
        CUDA_CHECK(cudaMemcpyToSymbol(stop_flag, &stop, sizeof stop));
        // idle: only the measuring cluster, so nobody floods.
        const int blocks = (f == 0) ? cluster_size : num_sms();
        flood->kind = (f == 2) ? FLOOD_ATOMICS : FLOOD_LOADS;
        cudaLaunchAttribute attr;
        cudaLaunchConfig_t cfg = cluster_config(blocks, FLOOD_BLOCK_SIZE, cluster_size, &attr);
        if (cudaLaunchKernelExC(&cfg, kernel, args) != cudaSuccess) {
            fprintf(stderr, "l2-dependency: clusters of %d cannot be scheduled\n", cluster_size);
            exit(1);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<double> cycles;
        for (int b = 0; b < cluster_size; b++) cycles.push_back((double)out[b].cycles);
        printf("l2-dependency,%s,%s,%d,%.0f,%.0f,%.0f\n", piece, flood_name[f], cluster_size,
               median(cycles), *std::min_element(cycles.begin(), cycles.end()),
               *std::max_element(cycles.begin(), cycles.end()));
    }
}

int main(int argc, char** argv) {
    Args a;
    parse_args(argc, argv, &a, "l2-dependency",
               "  --cluster-size N  blocks of the measuring cluster, 2..12  (default 2)\n");
    int cluster_size = a.cluster_size;
    Out* out;
    CUDA_CHECK(cudaMallocManaged(&out, num_sms() * sizeof(Out)));

    Flood flood;
    flood.kind = FLOOD_LOADS;
    flood.n = (8u << 20) / sizeof(uint4);   // 8 MiB: stays in L2
    uint4* buf;
    CUDA_CHECK(cudaMalloc(&buf, flood.n * sizeof(uint4)));
    CUDA_CHECK(cudaMemset(buf, 0, flood.n * sizeof(uint4)));
    flood.buf = buf;
    CUDA_CHECK(cudaMalloc(&flood.abuf, flood.n * sizeof(unsigned)));
    unsigned *zero, *sink;
    CUDA_CHECK(cudaMalloc(&zero, sizeof(unsigned)));
    CUDA_CHECK(cudaMemset(zero, 0, sizeof(unsigned)));
    CUDA_CHECK(cudaMalloc(&sink, sizeof(unsigned)));

    void* l2_load_args[] = {&flood, &cluster_size, &out, &zero, &sink};
    void* dsmem_load_args[] = {&flood, &cluster_size, &out, &sink};
    void* sync_args[] = {&flood, &cluster_size, &out};
    printf("benchmark,piece,flood,cluster_size,median_cycles,min_cycles,max_cycles\n");
    flood_rows("L2 load (control)", (const void*)time_l2_load, l2_load_args, &flood, cluster_size, out);
    flood_rows("DSMEM load", (const void*)time_dsmem_load, dsmem_load_args, &flood, cluster_size, out);
    flood_rows("cluster.sync()", (const void*)time_full_sync, sync_args, &flood, cluster_size, out);
    flood_rows("relaxed arrive + wait", (const void*)time_relaxed_sync, sync_args, &flood, cluster_size, out);
    flood_rows("fence.acq_rel.gpu", (const void*)time_fence_gpu, sync_args, &flood, cluster_size, out);

    CUDA_CHECK(cudaFree(buf));
    CUDA_CHECK(cudaFree(flood.abuf));
    CUDA_CHECK(cudaFree(zero));
    CUDA_CHECK(cudaFree(sink));
    CUDA_CHECK(cudaFree(out));
    return 0;
}

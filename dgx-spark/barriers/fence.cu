// fence.cu — take cluster.sync() apart: what each piece costs and where the
// barrier signal goes. (Whether it travels through L2: l2-dependency.cu.)
//
// WHAT cluster.sync() IS
//   PTX:  barrier.cluster.arrive (release) + barrier.cluster.wait (acquire).
//   SASS: MEMBAR.ALL.GPU; ERRBAR; CGAERRBAR   the release: a GPU-scope fence
//         UCGABAR_ARV                         the arrive (dedicated instruction)
//         UCGABAR_WAIT                        the wait
//         CCTL.IVALL                          the acquire: invalidate L1
//
// WHAT A FENCE IS
//   A fence orders memory accesses: after a RELEASE fence, the writes this
//   thread made before it are visible to the other threads of the fence's
//   scope (cta = my block, cluster, gpu); after an ACQUIRE fence, this thread
//   sees the writes the others released. acq_rel does both.
//   fence.acq_rel.cluster compiles to the same SASS as fence.acq_rel.gpu:
//   there is no cluster-scope fence in the instruction set.
//
// THE EXPERIMENTS (first argument)
//   parts            every piece (barriers, and fences of every scope,
//                    including the shared-memory-only ones), on one cluster of
//                    --cluster-size blocks of --block-size threads. One row per
//                    piece: the median over the blocks.
//   placement        one block per SM, all at once, in clusters of
//                    --cluster-size: one row per block with its SM. With
//                    --cluster-size 1 every block measures alone, so the cost
//                    of each SM's own path is visible.
//   --cluster-size N or max (the largest cluster, 12 on GB10) is required.
//
// THE MEASUREMENT
//   Every number is the mean of ITERS back-to-back executions of one piece,
//   after WARM untimed ones, with one clock pair around the whole loop:
//       t0 = clock64();  ITERS x piece;  t1 = clock64();
//   Each piece has its own kernel, written out by hand, so the timed loop has
//   no branch: a choice made inside the loop would be timed with the piece. A
//   barrier in this steady state is cheaper than the first barrier of a kernel,
//   which is what barriers-once.cu measures (barriers-warmed.cu measures the
//   steady state of every barrier, as here).
//
//   One clock pair around the whole loop, not one per execution: a wait can
//   finish after the clock read that follows it (the early-read problem of
//   barriers-once.cu), and with a pair per execution that time could fall between
//   two windows and be lost.
//
//   Every kernel is also launched --warmup times (default 1) untimed before
//   the launch that is reported. The WARM executions inside the kernel do not
//   cover the first launch of a process: the relaxed barrier, launched first,
//   costs 171-194 cycles instead of 112 (12 blocks x 256 threads), and once in
//   a while ~130 even here, where an allocation precedes it. The cause is not
//   known; one untimed launch removes it.
//
//   WARNING: the SASS of a barrier depends on the code around it. With a
//   printf in the same kernel, ptxas adds a MEMBAR.ALL.CTA before every
//   MEMBAR.ALL.GPU, and cluster.sync() costs ~60 cycles more. Keep the
//   kernels free of anything but the measurement (check with
//   cuobjdump -sass build/fence).
//
// OUTPUT (stdout, CSV)
//   parts:      benchmark,piece,cluster_size,block_size,median_cycles,min_cycles,
//               max_cycles,median_wait
//   placement:  benchmark,piece,cluster_size,block_size,block,cluster,sm,cycles
//
// Build: make fence
// Run:   build/fence parts --cluster-size max --block-size 256
//        build/fence placement --cluster-size 1

#include "../common/args.cuh"      // Args, parse_args()
#include "../common/cluster.cuh"   // cluster_config(), allow_big_clusters()
#include "../common/gpu.cuh"       // CUDA_CHECK, smid(), spin()
#include "../common/output.cuh"    // median()

constexpr int ITERS = 1000;   // timed executions of a piece
constexpr int WARM = 100;     // untimed executions before them

// ---------------------------------------------------------------- the pieces
// Each piece is one small function written in PTX (the assembly language
// nvcc compiles CUDA to).

__device__ __forceinline__ void full_sync() {   // = cluster.sync()
    asm volatile("barrier.cluster.arrive.release.aligned;\n\t"
                 "barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ void relaxed_sync() {   // the same without the release fence
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n\t"
                 "barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
// The release done by hand: a cluster fence, then the relaxed barrier.
__device__ __forceinline__ void fence_then_relaxed_sync() {
    asm volatile("fence.acq_rel.cluster;\n\t"
                 "barrier.cluster.arrive.relaxed.aligned;\n\t"
                 "barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

__device__ __forceinline__ void fence_cta() {
    asm volatile("fence.acq_rel.cta;" ::: "memory");
}
__device__ __forceinline__ void fence_cluster() {
    asm volatile("fence.acq_rel.cluster;" ::: "memory");
}
__device__ __forceinline__ void fence_gpu() {
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
}
__device__ __forceinline__ void fence_release_cluster() {
    asm volatile("fence.release.cluster;" ::: "memory");
}
__device__ __forceinline__ void fence_acquire_cluster() {
    asm volatile("fence.acquire.cluster;" ::: "memory");
}
// Fences restricted to shared memory (PTX 8.6): they promise to order only
// shared-memory accesses, so the release needs no GPU-scope fence.
__device__ __forceinline__ void fence_release_restricted() {
    asm volatile("fence.release.sync_restrict::shared::cta.cluster;" ::: "memory");
}
__device__ __forceinline__ void fence_acquire_restricted() {
    asm volatile("fence.acquire.sync_restrict::shared::cluster.cluster;" ::: "memory");
}
// Orders ordinary accesses against the async proxy (the copy engine: TMA, bulk
// copies); not a cheaper cluster fence.
__device__ __forceinline__ void fence_proxy_async() {
    asm volatile("fence.proxy.async.shared::cluster;" ::: "memory");
}

// What one block measured.
struct Out {
    long long cycles;   // mean cycles of the piece (split: of the arrive)
    long long wait;     // split only: mean cycles of the wait
    unsigned sm;
};

// Thread 0 writes what its block measured: the mean of the ITERS executions
// between the two clock reads.
__device__ __forceinline__ void record(Out* out, long long t0, long long t1) {
    if (threadIdx.x == 0) out[blockIdx.x] = {(t1 - t0) / ITERS, 0, smid()};
}

// ---------------------------------------------------------------- kernels
// One per piece. They are the same four lines around a different piece:
// WARM untimed executions, clock, ITERS timed executions, clock.

__global__ void time_full_sync(Out* out) {
    for (int it = 0; it < WARM; it++) full_sync();
    long long t0 = clock64();
    for (int it = 0; it < ITERS; it++) full_sync();
    long long t1 = clock64();
    record(out, t0, t1);
}

__global__ void time_relaxed_sync(Out* out) {
    for (int it = 0; it < WARM; it++) relaxed_sync();
    long long t0 = clock64();
    for (int it = 0; it < ITERS; it++) relaxed_sync();
    long long t1 = clock64();
    record(out, t0, t1);
}

__global__ void time_fence_cta(Out* out) {
    for (int it = 0; it < WARM; it++) fence_cta();
    long long t0 = clock64();
    for (int it = 0; it < ITERS; it++) fence_cta();
    long long t1 = clock64();
    record(out, t0, t1);
}

__global__ void time_fence_cluster(Out* out) {
    for (int it = 0; it < WARM; it++) fence_cluster();
    long long t0 = clock64();
    for (int it = 0; it < ITERS; it++) fence_cluster();
    long long t1 = clock64();
    record(out, t0, t1);
}

__global__ void time_fence_gpu(Out* out) {
    for (int it = 0; it < WARM; it++) fence_gpu();
    long long t0 = clock64();
    for (int it = 0; it < ITERS; it++) fence_gpu();
    long long t1 = clock64();
    record(out, t0, t1);
}

__global__ void time_fence_release_cluster(Out* out) {
    for (int it = 0; it < WARM; it++) fence_release_cluster();
    long long t0 = clock64();
    for (int it = 0; it < ITERS; it++) fence_release_cluster();
    long long t1 = clock64();
    record(out, t0, t1);
}

__global__ void time_fence_acquire_cluster(Out* out) {
    for (int it = 0; it < WARM; it++) fence_acquire_cluster();
    long long t0 = clock64();
    for (int it = 0; it < ITERS; it++) fence_acquire_cluster();
    long long t1 = clock64();
    record(out, t0, t1);
}

__global__ void time_fence_then_relaxed_sync(Out* out) {
    for (int it = 0; it < WARM; it++) fence_then_relaxed_sync();
    long long t0 = clock64();
    for (int it = 0; it < ITERS; it++) fence_then_relaxed_sync();
    long long t1 = clock64();
    record(out, t0, t1);
}

__global__ void time_fence_release_restricted(Out* out) {
    for (int it = 0; it < WARM; it++) fence_release_restricted();
    long long t0 = clock64();
    for (int it = 0; it < ITERS; it++) fence_release_restricted();
    long long t1 = clock64();
    record(out, t0, t1);
}

__global__ void time_fence_acquire_restricted(Out* out) {
    for (int it = 0; it < WARM; it++) fence_acquire_restricted();
    long long t0 = clock64();
    for (int it = 0; it < ITERS; it++) fence_acquire_restricted();
    long long t1 = clock64();
    record(out, t0, t1);
}

__global__ void time_fence_proxy_async(Out* out) {
    for (int it = 0; it < WARM; it++) fence_proxy_async();
    long long t0 = clock64();
    for (int it = 0; it < ITERS; it++) fence_proxy_async();
    long long t1 = clock64();
    record(out, t0, t1);
}

// The relaxed barrier split in two: the arrive alone, then a spin long enough
// for every block to have arrived, then the wait on a barrier already complete.
__global__ void time_split(Out* out) {
    long long arrive = 0, wait = 0;
    for (int it = 0; it < WARM + ITERS; it++) {
        long long t0 = clock64();
        asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
        long long t1 = clock64();
        spin(5000);
        long long t2 = clock64();
        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
        long long t3 = clock64();
        arrive += (it >= WARM) * (t1 - t0);   // multiply instead of branching
        wait += (it >= WARM) * (t3 - t2);
    }
    if (threadIdx.x == 0) out[blockIdx.x] = {arrive / ITERS, wait / ITERS, smid()};
}

// ---------------------------------------------------------------- host

// A piece: the name written in the CSV, and the kernel that times it.
struct Piece {
    const char* name;
    void (*kernel)(Out*);
};

const Piece PIECES[] = {
    {"cluster.sync()", time_full_sync},
    {"relaxed arrive + wait", time_relaxed_sync},
    {"fence.acq_rel.cta", time_fence_cta},
    {"fence.acq_rel.cluster", time_fence_cluster},
    {"fence.acq_rel.gpu", time_fence_gpu},
    {"fence.release.cluster", time_fence_release_cluster},
    {"fence.acquire.cluster", time_fence_acquire_cluster},
    {"fence.acq_rel.cluster + relaxed arrive + wait", time_fence_then_relaxed_sync},
    {"fence.release.sync_restrict::shared::cta.cluster", time_fence_release_restricted},
    {"fence.acquire.sync_restrict::shared::cluster.cluster", time_fence_acquire_restricted},
    {"fence.proxy.async.shared::cluster", time_fence_proxy_async},
};

// `warmup` untimed launches, then one more that the caller reads: `blocks`
// blocks in clusters of `cluster_size`, waited for. Stops the program if the
// cluster cannot be scheduled.
void launch(void (*kernel)(Out*), int blocks, int threads, int cluster_size, int warmup,
            Out* out) {
    cudaLaunchAttribute attr;
    cudaLaunchConfig_t cfg = cluster_config(blocks, threads, cluster_size, &attr);
    allow_big_clusters((const void*)kernel);
    for (int w = 0; w <= warmup; w++) {
        if (cudaLaunchKernelEx(&cfg, kernel, out) != cudaSuccess) {
            fprintf(stderr, "fence: clusters of %d cannot be scheduled\n", cluster_size);
            exit(1);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
    }
}

// parts: every piece on one cluster; one row per piece.
void run_parts(const Args& a, Out* out) {
    printf("benchmark,piece,cluster_size,block_size,median_cycles,min_cycles,max_cycles,median_wait\n");
    for (const Piece& piece : PIECES) {
        launch(piece.kernel, a.cluster_size, a.block_size, a.cluster_size, a.warmup, out);
        std::vector<double> cycles;
        for (int b = 0; b < a.cluster_size; b++) cycles.push_back((double)out[b].cycles);
        printf("fence,%s,%d,%d,%.0f,%.0f,%.0f,\n", piece.name, a.cluster_size, a.block_size,
               median(cycles), *std::min_element(cycles.begin(), cycles.end()),
               *std::max_element(cycles.begin(), cycles.end()));
    }
    // The split piece has two numbers: the arrive alone, and the wait.
    launch(time_split, a.cluster_size, a.block_size, a.cluster_size, a.warmup, out);
    std::vector<double> arrive, wait;
    for (int b = 0; b < a.cluster_size; b++) {
        arrive.push_back((double)out[b].cycles);
        wait.push_back((double)out[b].wait);
    }
    printf("fence,split: arrive alone | wait on a completed barrier,%d,%d,%.0f,%.0f,%.0f,%.0f\n",
           a.cluster_size, a.block_size, median(arrive),
           *std::min_element(arrive.begin(), arrive.end()),
           *std::max_element(arrive.begin(), arrive.end()), median(wait));
}

// placement: one block per SM; one row per block, for cluster.sync(), the
// relaxed barrier and the GPU fence.
void run_placement(const Args& a, Out* out) {
    const int sms = num_sms();
    const int measured[] = {0, 1, 4};   // indices into PIECES
    printf("benchmark,piece,cluster_size,block_size,block,cluster,sm,cycles\n");
    for (int p : measured) {
        launch(PIECES[p].kernel, sms, a.block_size, a.cluster_size, a.warmup, out);
        for (int b = 0; b < sms; b++)
            printf("fence,%s,%d,%d,%d,%d,%u,%lld\n", PIECES[p].name, a.cluster_size, a.block_size,
                   b, b / a.cluster_size, out[b].sm, out[b].cycles);
    }
}

int main(int argc, char** argv) {
    const char* usage = "usage: fence parts | placement [--cluster-size N|max] [--block-size N] [--warmup N]\n";
    if (argc < 2) {
        fputs(usage, stderr);
        return 1;
    }
    const char* experiment = argv[1];
    Args a;
    a.cluster_size = -1;
    a.block_size = 32;
    parse_args(argc - 1, argv + 1, &a, "fence",
               "  --cluster-size N  blocks per cluster, N or max          (required)\n"
               "  --block-size N    threads per block, 32..1024            (default 32)\n");
    if (a.cluster_size < 1) {
        fprintf(stderr, "fence: --cluster-size must be given, N >= 1 or max\n");
        return 1;
    }
    Out* out;   // one entry per block; at most one block per SM is launched
    CUDA_CHECK(cudaMallocManaged(&out, num_sms() * sizeof(Out)));

    if (strcmp(experiment, "parts") == 0) run_parts(a, out);
    else if (strcmp(experiment, "placement") == 0) run_placement(a, out);
    else {
        fputs(usage, stderr);
        return 1;
    }
    CUDA_CHECK(cudaFree(out));
    return 0;
}

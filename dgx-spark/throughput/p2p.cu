// p2p.cu — moving `--bytes` bytes from one block to another of the same
// cluster: through DSMEM (push or pull) or through global memory. The kernels
// are those of the paper's copy.cu (Luo et al., "Dissecting the NVIDIA Hopper
// Architecture through Microbenchmarking"), with 4-byte (int) elements. What
// changes: flags instead of a fixed sweep, one CSV row per launch, the pairs
// 11 -> 10, and the global buffer, which comes from cudaMalloc (see GLOBAL).
//
// THE METHODS (--method, --src S --dst D: the data goes from rank S to rank D)
//   dsmem-push  the sender writes into the receiver's shared memory, the
//               receiver reads it locally
//   dsmem-pull  the sender writes its own shared memory, the receiver reads
//               it remotely
//   gmem-ldst   the sender writes a global buffer, the receiver reads it
//   each on ranks 1 -> 0 of a 2-block cluster (--src 1 --dst 0) or on ranks
//   11 -> 10 of a 12-block cluster (--src 11 --dst 10), the fastest DSMEM pair
//
// THE MEASUREMENT
//   Every block reads clock64() after a first cluster.sync() and again at
//   the end: the sender writes, cluster.sync(), the receiver reads. The CSV
//   gives the time of the receiver and of the sender, and their max: the
//   transfer. Every thread of a block takes part, so --block-size / 32 is the
//   number of warps that send (and that receive). --bytes is a multiple of 4,
//   up to 32768. --warmup untimed launches come first.
//
// Build: make p2p
// Run:   build/p2p --method dsmem-pull --src 11 --dst 10 --bytes 4096 --block-size 256

#include <cooperative_groups.h>

#include "../common/args.cuh"      // Args, parse_args(), TRANSFER_METHOD
#include "../common/cluster.cuh"   // allow_big_clusters()
#include "../common/gpu.cuh"       // CUDA_CHECK
#include "../common/output.cuh"    // print_header(), print_stats_line()

// The largest transfer, and the size of every buffer: 8192 ints, as in the
// paper.
constexpr int MAX_BYTES = 32768;
constexpr int MAX_INTS = MAX_BYTES / sizeof(int);

namespace cg = cooperative_groups;

// Small global buffer used to keep the computed results observable.
__device__ int d_data[100];

// Managed array storing the elapsed time measured by each block/rank, in SM
// clock cycles: [0] the receiver, [1] the sender.
__managed__ long long d_time[2];

// Every kernel: (bytes moved, the global buffer of gmem-ldst; unused by the others).
typedef void (*Kernel)(int, int*);


// -----------------------------------------------------------------------------
// PUSH: remote writes through Distributed Shared Memory (DSMEM)
// The sender writes directly into the receiver's shared memory; the
// receiver then reads it from its own shared memory. push (1 -> 0) and
// push_v2 (11 -> 10) share this body, as do the pull and global kernels.
// -----------------------------------------------------------------------------
__device__ __forceinline__ void push_body(int bytes, int src, int dst) {
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = cluster.block_rank();
    int counter = 0;

    // Each block owns its own shared-memory buffer.
    __shared__ int sdata[MAX_INTS];

    // The receiver's shared memory, as seen by the sender.
    int* remote = cluster.map_shared_rank(sdata, dst);
    const int n = bytes / sizeof(int);

    cluster.sync();
    const long long start = clock64();

    // The sender writes directly into the receiver's shared memory.
    if (rank == src)
        for (int i = threadIdx.x; i < n; i += blockDim.x) remote[i] = i;

    // Every remote write complete and visible before the receiver reads.
    cluster.sync();

    // The receiver reads its own shared memory.
    if (rank == dst)
        for (int i = threadIdx.x; i < n; i += blockDim.x) counter += sdata[i];

    __syncthreads();
    const long long end = clock64();
    if (threadIdx.x == 0) {
        if (rank == dst) d_time[0] = end - start;
        if (rank == src) d_time[1] = end - start;
    }

    // Keep the reads observable, then nobody leaves while its shared memory
    // may still be in use.
    atomicAdd(&d_data[0], counter);
    cluster.sync();
}

__global__ __cluster_dims__(2, 1, 1) void push(int bytes, int*) { push_body(bytes, 1, 0); }
__global__ __cluster_dims__(12, 1, 1) void push_v2(int bytes, int*) { push_body(bytes, 11, 10); }


// -----------------------------------------------------------------------------
// PULL: remote reads through Distributed Shared Memory (DSMEM)
//
// The sender writes its own shared memory; the receiver reads it remotely.
// (The paper's 12-block version mapped rank 10, i.e. the receiver's OWN
// memory: no DSMEM access at all. Here the receiver maps the sender.)
// -----------------------------------------------------------------------------
__device__ __forceinline__ void pull_body(int bytes, int src, int dst) {
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = cluster.block_rank();
    int counter = 0;

    __shared__ int sdata[MAX_INTS];

    // The sender's shared memory, as seen by the receiver.
    int* remote = cluster.map_shared_rank(sdata, src);
    const int n = bytes / sizeof(int);

    cluster.sync();
    const long long start = clock64();

    // The sender fills its own shared memory.
    if (rank == src)
        for (int i = threadIdx.x; i < n; i += blockDim.x) sdata[i] = i;

    // The sender's writes complete and visible before the receiver reads.
    cluster.sync();

    // The receiver reads the sender's shared memory.
    if (rank == dst)
        for (int i = threadIdx.x; i < n; i += blockDim.x) counter += remote[i];

    __syncthreads();
    const long long end = clock64();
    if (threadIdx.x == 0) {
        if (rank == dst) d_time[0] = end - start;
        if (rank == src) d_time[1] = end - start;
    }

    atomicAdd(&d_data[0], counter);
    cluster.sync();
}

__global__ __cluster_dims__(2, 1, 1) void pull(int bytes, int*) { pull_body(bytes, 1, 0); }
__global__ __cluster_dims__(12, 1, 1) void pull_v2(int bytes, int*) { pull_body(bytes, 11, 10); }


// -----------------------------------------------------------------------------
// GLOBAL: transfer through global memory
//
// The sender writes a global buffer; after synchronization the receiver
// reads it. The baseline for the DSMEM push and pull.
//
// The buffer comes from cudaMalloc and arrives as a kernel parameter. The
// paper's static __device__ array costs ~230 cycles more per launch on GB10:
// the first access to the module's data segment in every launch is slow
// there, and no warm-up launch removes it.
// -----------------------------------------------------------------------------
__device__ __forceinline__ void global_body(int bytes, int* buffer, int src, int dst) {
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = cluster.block_rank();
    int counter = 0;
    const int n = bytes / sizeof(int);

    cluster.sync();
    const long long start = clock64();

    // The sender writes the global buffer.
    if (rank == src)
        for (int i = threadIdx.x; i < n; i += blockDim.x) buffer[i] = i;

    // The global writes complete and visible before the receiver reads.
    cluster.sync();

    // The receiver reads the global buffer.
    if (rank == dst)
        for (int i = threadIdx.x; i < n; i += blockDim.x) counter += buffer[i];

    __syncthreads();
    const long long end = clock64();
    if (threadIdx.x == 0) {
        if (rank == dst) d_time[0] = end - start;
        if (rank == src) d_time[1] = end - start;
    }

    atomicAdd(&d_data[0], counter);
    cluster.sync();
}

__global__ __cluster_dims__(2, 1, 1) void global(int bytes, int* buffer) {
    global_body(bytes, buffer, 1, 0);
}
__global__ __cluster_dims__(12, 1, 1) void global_v2(int bytes, int* buffer) {
    global_body(bytes, buffer, 11, 10);
}


// -----------------------------------------------------------------------------
// HOST
// -----------------------------------------------------------------------------
// One launch of `blocks` blocks (one cluster), waited for.
void launch(Kernel kernel, int blocks, const Args& a, int* buffer) {
    kernel<<<blocks, a.block_size>>>(a.bytes, buffer);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}

int main(int argc, char** argv) {
    Args a;
    a.method = 0;   // dsmem-pull
    a.src = 1;
    a.dst = 0;
    a.bytes = 128;
    a.block_size = 256;
    a.reps = 21;
    a.warmup = 10;
    parse_args(argc, argv, &a, "p2p",
               "  --method M        dsmem-push | dsmem-pull | gmem-ldst   (default dsmem-pull)\n"
               "  --src S --dst D   1 0, or 11 10 (ranks of a 12-block cluster) (default 1 0)\n"
               "  --bytes N         bytes moved, a multiple of 4, 4..32768 (default 128)\n"
               "  --block-size N    threads per block, 1..1024           (default 256)\n"
               "  --reps N          timed launches, one CSV row each     (default 21)\n"
               "  --warmup N        untimed launches before them         (default 10)\n");

    // ---- check the arguments, pick the kernel
    const char* method = TRANSFER_METHOD[a.method];
    const bool pair_0_1 = a.src == 1 && a.dst == 0, pair_10_11 = a.src == 11 && a.dst == 10;
    Kernel kernel = nullptr;
    if (strcmp(method, "dsmem-push") == 0) kernel = pair_0_1 ? push : pair_10_11 ? push_v2 : nullptr;
    if (strcmp(method, "dsmem-pull") == 0) kernel = pair_0_1 ? pull : pair_10_11 ? pull_v2 : nullptr;
    if (strcmp(method, "gmem-ldst") == 0)  kernel = pair_0_1 ? global : pair_10_11 ? global_v2 : nullptr;
    if (!kernel) {
        fprintf(stderr, "p2p: --method must be dsmem-push, dsmem-pull or gmem-ldst, with --src 1 "
                        "--dst 0 or --src 11 --dst 10\n");
        return 1;
    }
    if (a.bytes < 4 || a.bytes > MAX_BYTES || a.bytes % 4) {
        fprintf(stderr, "p2p: --bytes must be a multiple of 4, 4..%d\n", MAX_BYTES);
        return 1;
    }
    if (a.block_size < 1 || a.block_size > 1024) {
        fprintf(stderr, "p2p: --block-size must be 1..1024\n");
        return 1;
    }
    const int blocks = pair_10_11 ? 12 : 2;
    // The clusters of 12 are larger than the portable 8.
    if (blocks == 12) allow_big_clusters((const void*)kernel);
    int* buffer = nullptr;
    CUDA_CHECK(cudaMalloc(&buffer, MAX_BYTES));

    char extra[200];
    snprintf(extra, sizeof extra, "# method: %s\n# src: %d\n# dst: %d\n# bytes: %d\n# cluster_size: %d\n",
             method, a.src, a.dst, a.bytes, blocks);
    print_header(argc, argv, a, 0, extra,
                 "benchmark,method,src,dst,bytes,block_size,seed,rep,cycles_receiver,cycles_sender,cycles\n");

    for (int w = 0; w < a.warmup; w++) launch(kernel, blocks, a, buffer);
    std::vector<double> cycles;
    for (int rep = 0; rep < a.reps; rep++) {
        launch(kernel, blocks, a, buffer);
        const long long transfer = std::max(d_time[0], d_time[1]);
        printf("p2p,%s,%d,%d,%d,%d,%d,%d,%lld,%lld,%lld\n", method, a.src, a.dst, a.bytes, a.block_size,
               a.seed, rep, d_time[0], d_time[1], transfer);
        cycles.push_back(transfer);
    }

    fprintf(stderr, "p2p %s %d -> %d: %d bytes, %d threads per block\n", method, a.src, a.dst, a.bytes,
            a.block_size);
    print_stats_line("cycles", cycles);
    CUDA_CHECK(cudaFree(buffer));
    return 0;
}

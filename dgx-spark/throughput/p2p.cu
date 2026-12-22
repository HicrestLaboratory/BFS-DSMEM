// p2p.cu — moving `--bytes` bytes from one block to another of the same
// cluster: through DSMEM (push or pull) or through global memory. The kernels
// are those of the paper's copy.cu (Luo et al., "Dissecting the NVIDIA Hopper
// Architecture through Microbenchmarking"), with 4-byte (int) elements. What
// changes: flags instead of a fixed sweep, one CSV row per launch, any
// cluster size and any pair of ranks, and the global buffer comes from
// cudaMalloc (see GLOBAL).
//
// THE METHODS (--method; --cluster-size N blocks, the data goes from rank
// --src to rank --dst)
//   dsmem-push  the sender writes into the receiver's shared memory, the
//               receiver reads it locally
//   dsmem-pull  the sender writes its own shared memory, the receiver reads
//               it remotely
//   gmem-ldst   the sender writes a global buffer, the receiver reads it
//   Reading = every thread adds its words to a counter in a register, as in
//   the paper.
//   The loops use an int index and an int step (blockDimX): with the unsigned
//   blockDim.x the index may wrap around, the compiler cannot compute how
//   many iterations a thread does, does not unroll (sm_90), and every thread
//   waits for each load before the next one.
//
// THE MEASUREMENT
//   Every block reads clock64() after a first cluster.sync() and again at
//   the end: the sender writes, cluster.sync(), the receiver reads,
//   __syncthreads(). The CSV gives the time of the receiver and of the
//   sender, and their max: the transfer. Every thread of a block takes part,
//   so --block-size / 32 is the number of warps that send (and that receive).
//   --bytes is a multiple of 4, up to 32768. --warmup untimed launches come
//   first.
//
// CORRECTNESS
//   Every word carries its index and the launch number. After the timed
//   part the receiver's threads add their counters up, and the host compares
//   the sum with the expected one; a mismatch stops the program.
//
// Build: make p2p
// Run:   build/p2p --method dsmem-pull --cluster-size 4 --src 3 --dst 2 --bytes 4096

#include <cooperative_groups.h>

#include "../common/args.cuh"      // Args, parse_args(), TRANSFER_METHOD
#include "../common/cluster.cuh"   // cluster_config(), allow_big_clusters(), max_cluster_size()
#include "../common/gpu.cuh"       // CUDA_CHECK
#include "../common/output.cuh"    // print_header(), print_stats_line()

// The largest transfer, and the size of every buffer: 8192 ints, as in the
// paper.
constexpr int MAX_BYTES = 32768;
constexpr int MAX_INTS = MAX_BYTES / sizeof(int);

namespace cg = cooperative_groups;

// Per launch, written by the kernel: the time of [0] the receiver and [1]
// the sender, in their SM's clock cycles, and the sum of the words the
// receiver read.
__managed__ long long d_time[2];
__managed__ unsigned d_sum;

// Every kernel: (bytes moved, sender, receiver, launch number, the global
// buffer of gmem-ldst; unused by the others).
typedef void (*Kernel)(int, int, int, int, int*);

// Word i of launch `launch`.
__host__ __device__ __forceinline__ int word(int i, int launch) { return launch * MAX_INTS + i; }

// The end of every kernel, after the timed part: the times, the sum, then a
// last barrier: a block's shared memory disappears when it exits, so nobody
// leaves while another block might still be using it.
__device__ __forceinline__ void finish(cg::cluster_group& cluster, int rank, int src, int dst,
                                       long long start, unsigned counter) {
    __syncthreads();
    const long long end = clock64();
    if (threadIdx.x == 0) {
        if (rank == dst) d_time[0] = end - start;
        if (rank == src) d_time[1] = end - start;
    }
    if (rank == dst) atomicAdd(&d_sum, counter);
    cluster.sync();
}


// -----------------------------------------------------------------------------
// PUSH: remote writes through Distributed Shared Memory (DSMEM)
// The sender writes directly into the receiver's shared memory; the receiver
// reads its own.
// -----------------------------------------------------------------------------
__global__ void push(int bytes, int src, int dst, int launch, int* /*buffer*/) {
    __shared__ int sdata[MAX_INTS];
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = cluster.block_rank();
    unsigned counter = 0;
    const int words = bytes / sizeof(int);
    const int blockDimX = blockDim.x;   // signed: see above

    // The receiver's shared memory, as seen by the sender.
    int* remote = cluster.map_shared_rank(sdata, dst);

    cluster.sync();
    const long long start = clock64();

    if (rank == src)
        for (int i = threadIdx.x; i < words; i += blockDimX) remote[i] = word(i, launch);

    cluster.sync();   // every remote write complete and visible

    if (rank == dst)
        for (int i = threadIdx.x; i < words; i += blockDimX) counter += sdata[i];

    finish(cluster, rank, src, dst, start, counter);
}


// -----------------------------------------------------------------------------
// PULL: remote reads through Distributed Shared Memory (DSMEM)
// The sender writes its own shared memory; the receiver reads it remotely.
// -----------------------------------------------------------------------------
__global__ void pull(int bytes, int src, int dst, int launch, int* /*buffer*/) {
    __shared__ int sdata[MAX_INTS];
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = cluster.block_rank();
    unsigned counter = 0;
    const int words = bytes / sizeof(int);
    const int blockDimX = blockDim.x;   // signed: see above

    // The sender's shared memory, as seen by the receiver.
    const int* remote = cluster.map_shared_rank(sdata, src);

    cluster.sync();
    const long long start = clock64();

    if (rank == src)
        for (int i = threadIdx.x; i < words; i += blockDimX) sdata[i] = word(i, launch);

    cluster.sync();   // the sender's writes complete and visible

    if (rank == dst)
        for (int i = threadIdx.x; i < words; i += blockDimX) counter += remote[i];

    finish(cluster, rank, src, dst, start, counter);
}


// -----------------------------------------------------------------------------
// GLOBAL: transfer through global memory
// The sender writes a global buffer; the receiver reads it. The baseline for
// the DSMEM push and pull.
//
// The buffer comes from cudaMalloc and arrives as a kernel parameter. The
// paper's static __device__ array costs ~230 cycles more per launch on GB10:
// the first access to the module's data segment in every launch is slow
// there, and no warm-up launch removes it.
// -----------------------------------------------------------------------------
__global__ void global(int bytes, int src, int dst, int launch, int* buffer) {
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = cluster.block_rank();
    unsigned counter = 0;
    const int words = bytes / sizeof(int);
    const int blockDimX = blockDim.x;   // signed: see above

    cluster.sync();
    const long long start = clock64();

    if (rank == src)
        for (int i = threadIdx.x; i < words; i += blockDimX) buffer[i] = word(i, launch);

    cluster.sync();   // the global writes complete and visible

    if (rank == dst)
        for (int i = threadIdx.x; i < words; i += blockDimX) counter += buffer[i];

    finish(cluster, rank, src, dst, start, counter);
}


// -----------------------------------------------------------------------------
// HOST
// -----------------------------------------------------------------------------
int main(int argc, char** argv) {
    Args a;
    a.method = 0;   // dsmem-pull
    a.cluster_size = 2;
    a.src = 1;
    a.dst = 0;
    a.bytes = 128;
    a.block_size = 256;
    a.reps = 21;
    a.warmup = 10;
    parse_args(argc, argv, &a, "p2p",
               "  --method M        dsmem-push | dsmem-pull | gmem-ldst   (default dsmem-pull)\n"
               "  --cluster-size N  blocks in the cluster, 2..max         (default 2)\n"
               "  --src S           the sender's rank, 0..N-1             (default 1)\n"
               "  --dst D           the receiver's rank, 0..N-1, not S    (default 0)\n"
               "  --bytes N         bytes moved, a multiple of 4, 4..32768 (default 128)\n"
               "  --block-size N    threads per block, 1..1024           (default 256)\n"
               "  --reps N          timed launches, one CSV row each     (default 21)\n"
               "  --warmup N        untimed launches before them         (default 10)\n");

    // ---- check the arguments, pick the kernel
    const char* method = TRANSFER_METHOD[a.method];
    Kernel kernel = nullptr;
    if (strcmp(method, "dsmem-push") == 0) kernel = push;
    if (strcmp(method, "dsmem-pull") == 0) kernel = pull;
    if (strcmp(method, "gmem-ldst") == 0)  kernel = global;
    if (!kernel) {
        fprintf(stderr, "p2p: --method must be dsmem-push, dsmem-pull or gmem-ldst\n");
        return 1;
    }
    const int n = a.cluster_size, max_n = max_cluster_size();
    if (n < 2 || n > max_n) {
        fprintf(stderr, "p2p: --cluster-size must be 2..%d\n", max_n);
        return 1;
    }
    if (a.src < 0 || a.src >= n || a.dst < 0 || a.dst >= n || a.src == a.dst) {
        fprintf(stderr, "p2p: --src and --dst must be two different ranks, 0..%d\n", n - 1);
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
    if (n > 8) allow_big_clusters((const void*)kernel);
    int* buffer = nullptr;
    CUDA_CHECK(cudaMalloc(&buffer, MAX_BYTES));
    cudaLaunchAttribute attr;
    const cudaLaunchConfig_t cfg = cluster_config(n, a.block_size, n, &attr);
    const int words = a.bytes / sizeof(int);

    char extra[200];
    snprintf(extra, sizeof extra, "# method: %s\n# src: %d\n# dst: %d\n# bytes: %d\n# cluster_size: %d\n",
             method, a.src, a.dst, a.bytes, n);
    print_header(argc, argv, a, 0, extra,
                 "benchmark,method,src,dst,bytes,block_size,seed,rep,cycles_receiver,cycles_sender,cycles\n");

    // One launch, waited for and checked; `launches` numbers the words.
    int launches = 0;
    auto run = [&]() {
        d_sum = 0;
        CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, a.bytes, a.src, a.dst, launches, buffer));
        CUDA_CHECK(cudaDeviceSynchronize());
        unsigned expected = 0;
        for (int i = 0; i < words; i++) expected += word(i, launches);
        if (d_sum != expected) {
            fprintf(stderr, "p2p: %s: WRONG sum, %u instead of %u\n", method, d_sum, expected);
            exit(1);
        }
        launches++;
    };

    for (int w = 0; w < a.warmup; w++) run();
    std::vector<double> cycles;
    for (int rep = 0; rep < a.reps; rep++) {
        run();
        const long long transfer = std::max(d_time[0], d_time[1]);
        printf("p2p,%s,%d,%d,%d,%d,%d,%d,%lld,%lld,%lld\n", method, a.src, a.dst, a.bytes, a.block_size,
               a.seed, rep, d_time[0], d_time[1], transfer);
        cycles.push_back(transfer);
    }

    fprintf(stderr, "p2p %s %d -> %d of %d: %d bytes, %d threads per block\n", method, a.src, a.dst, n,
            a.bytes, a.block_size);
    print_stats_line("cycles", cycles);
    CUDA_CHECK(cudaFree(buffer));
    return 0;
}

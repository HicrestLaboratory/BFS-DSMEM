// reduce.cu — a reduce (sum) inside one cluster: every block but the root sends
// --bytes bytes, and the root adds all of them up. p2p.cu's kernels, widened
// from one sender to cluster-size - 1, and nothing else.
//
// THE METHODS (--method; --cluster-size N blocks, --dst R the root)
//   dsmem-push  every sender writes its bytes into its slot of the root's
//               shared memory (N - 1 slots, the senders in rank order); after
//               the barrier the root reads them locally
//   dsmem-pull  every sender writes its bytes into its own shared memory;
//               after the barrier the root reads them remotely
//   gmem-ldst   every sender writes its bytes into its slot of a global
//               buffer; after the barrier the root reads them
//   Reading = every thread of the root adds its words to a counter in a
//   register, as in p2p.cu. The final sum of those counters, one per thread,
//   is outside the timed part. The loops step by a signed blockDimX so
//   that the compiler unrolls them (see p2p.cu).
//   Root 0 sits on physical SM 0 (the worst TPC for DSMEM), root 10 of a
//   12-block cluster on SM 40 on GB10 (the best): the CSV has the root's SM.
//
// THE MEASUREMENT (as in p2p.cu)
//   Every block reads clock64() after a first cluster.sync() and again at
//   the end: the senders write, cluster.sync(), the root reads,
//   __syncthreads(). The CSV gives the time of the root, of the slowest
//   sender, and their max: the reduce. 4-byte (int) accesses, as in p2p.cu;
//   --bytes is a multiple of 4. --warmup untimed launches come first.
//
// CORRECTNESS
//   Every word carries its sender, its index and the launch number. After
//   the timed part the host compares the sum with the expected one; a
//   mismatch stops the program.
//
// Build: make reduce
// Run:   build/reduce --method dsmem-pull --cluster-size 12 --dst 10 --bytes 4096

#include <cooperative_groups.h>

#include "../common/args.cuh"      // Args, parse_args(), TRANSFER_METHOD
#include "../common/cluster.cuh"   // cluster_config(), allow_big_clusters()
#include "../common/gpu.cuh"       // CUDA_CHECK, smid()
#include "../common/output.cuh"    // print_header(), print_stats_line()

namespace cg = cooperative_groups;

constexpr int MAX_RANKS = 16;   // the largest cluster: 12 on GB10, 16 on H100 / H200

// Per launch, written by the kernel: each block's time in its SM's clock
// cycles, the root's SM, and the sum of the words the root read.
__managed__ long long d_time[MAX_RANKS];
__managed__ unsigned d_root_sm;
__managed__ unsigned d_sum;

// Sender `rank`'s slot in the root's buffer: the senders in rank order,
// without the root.
__device__ __forceinline__ int slot_of(int rank, int root) { return rank < root ? rank : rank - 1; }
__host__ __device__ __forceinline__ int rank_of(int slot, int root) { return slot < root ? slot : slot + 1; }

// Word w of sender `rank` in launch `launch`: launch in the top 12 bits,
// rank in the next 4, w in the low 16 (w < 65536: a 99 KiB slot has 25344).
__host__ __device__ __forceinline__ int word(int rank, int w, int launch) {
    return (int)(((unsigned)launch << 20) | ((unsigned)rank << 16) | (unsigned)w);
}

// The end of every kernel, after the timed part: my time, the sum, then a
// last barrier: a block's shared memory disappears when it exits, so nobody
// leaves while the root might still be reading it.
__device__ __forceinline__ void finish(cg::cluster_group& cluster, int rank, int root,
                                       long long start, unsigned counter) {
    __syncthreads();
    const long long end = clock64();
    if (threadIdx.x == 0) {
        d_time[rank] = end - start;
        if (rank == root) d_root_sm = smid();
    }
    if (rank == root) atomicAdd(&d_sum, counter);
    cluster.sync();
}


// -----------------------------------------------------------------------------
// PUSH: the senders write into the root's slots, the root reads them locally.
// -----------------------------------------------------------------------------
__global__ void push(int bytes, int root, int launch, int* /*global_slots*/) {
    extern __shared__ int smem[];   // the root: its slots
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = (int)cluster.block_rank();
    unsigned counter = 0;
    const int words = bytes / sizeof(int);
    const int blockDimX = blockDim.x;   // signed: see above
    const int total = ((int)cluster.num_blocks() - 1) * bytes / sizeof(int);
    int* my_slot = cluster.map_shared_rank(smem, root) + slot_of(rank, root) * words;

    cluster.sync();
    const long long start = clock64();

    if (rank != root)
        for (int w = threadIdx.x; w < words; w += blockDimX) my_slot[w] = word(rank, w, launch);

    cluster.sync();   // every slot written and visible

    if (rank == root)
        for (int i = threadIdx.x; i < total; i += blockDimX) counter += smem[i];

    finish(cluster, rank, root, start, counter);
}


// -----------------------------------------------------------------------------
// PULL: the senders write their own shared memory, the root reads it remotely.
// -----------------------------------------------------------------------------
__global__ void pull(int bytes, int root, int launch, int* /*global_slots*/) {
    extern __shared__ int smem[];   // a sender: its bytes
    __shared__ const int* sender[MAX_RANKS];   // by slot: the senders' shared memory
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = (int)cluster.block_rank();
    unsigned counter = 0;
    const int words = bytes / sizeof(int);
    const int blockDimX = blockDim.x;   // signed: see above
    const int senders = (int)cluster.num_blocks() - 1;
    const int total = senders * bytes / sizeof(int);
    if (threadIdx.x < senders) sender[threadIdx.x] = cluster.map_shared_rank(smem, rank_of(threadIdx.x, root));

    cluster.sync();   // also: sender[] is written
    const long long start = clock64();

    if (rank != root)
        for (int w = threadIdx.x; w < words; w += blockDimX) smem[w] = word(rank, w, launch);

    cluster.sync();   // every sender's bytes written and visible

    if (rank == root)
        for (int i = threadIdx.x; i < total; i += blockDimX) counter += sender[i / words][i % words];

    finish(cluster, rank, root, start, counter);
}


// -----------------------------------------------------------------------------
// GLOBAL: the senders write their slots of a global buffer, the root reads it.
// -----------------------------------------------------------------------------
__global__ void global(int bytes, int root, int launch, int* global_slots) {
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = (int)cluster.block_rank();
    unsigned counter = 0;
    const int words = bytes / sizeof(int);
    const int blockDimX = blockDim.x;   // signed: see above
    const int total = ((int)cluster.num_blocks() - 1) * bytes / sizeof(int);
    int* my_slot = global_slots + slot_of(rank, root) * words;

    cluster.sync();
    const long long start = clock64();

    if (rank != root)
        for (int w = threadIdx.x; w < words; w += blockDimX) my_slot[w] = word(rank, w, launch);

    cluster.sync();   // every slot written and visible

    if (rank == root)
        for (int i = threadIdx.x; i < total; i += blockDimX) counter += global_slots[i];

    finish(cluster, rank, root, start, counter);
}


// -----------------------------------------------------------------------------
// HOST
// -----------------------------------------------------------------------------
int main(int argc, char** argv) {
    Args a;
    a.method = 0;   // dsmem-pull
    a.cluster_size = 2;
    a.dst = 0;
    a.bytes = 1024;
    a.block_size = 256;
    a.reps = 21;
    a.warmup = 10;
    parse_args(argc, argv, &a, "reduce",
               "  --method M        dsmem-push | dsmem-pull | gmem-ldst   (default dsmem-pull)\n"
               "  --cluster-size N  blocks in the cluster, 2..max         (default 2)\n"
               "  --dst R           the root, 0..N-1                      (default 0)\n"
               "  --bytes B         bytes each sender sends, a multiple of 4 (default 1024)\n"
               "  --block-size N    threads per block, 1..1024           (default 256)\n"
               "  --reps N          timed launches, one CSV row each     (default 21)\n"
               "  --warmup N        untimed launches before them         (default 10)\n");

    // ---- check the arguments, pick the kernel
    const char* method = TRANSFER_METHOD[a.method];
    void (*kernel)(int, int, int, int*) = nullptr;
    if (strcmp(method, "dsmem-push") == 0) kernel = push;
    if (strcmp(method, "dsmem-pull") == 0) kernel = pull;
    if (strcmp(method, "gmem-ldst") == 0)  kernel = global;
    if (!kernel) {
        fprintf(stderr, "reduce: --method must be dsmem-push, dsmem-pull or gmem-ldst\n");
        return 1;
    }
    const int n = a.cluster_size, root = a.dst;
    if (n < 2 || n > std::min(max_cluster_size(), MAX_RANKS)) {
        fprintf(stderr, "reduce: --cluster-size must be 2..%d\n", std::min(max_cluster_size(), MAX_RANKS));
        return 1;
    }
    if (root < 0 || root >= n) {
        fprintf(stderr, "reduce: --dst (the root) must be 0..%d\n", n - 1);
        return 1;
    }
    if (a.bytes < 4 || a.bytes % 4) {
        fprintf(stderr, "reduce: --bytes must be a positive multiple of 4\n");
        return 1;
    }
    if (a.block_size < 1 || a.block_size > 1024) {
        fprintf(stderr, "reduce: --block-size must be 1..1024\n");
        return 1;
    }
    const int words = a.bytes / 4;
    const long long total_bytes = (long long)(n - 1) * a.bytes;   // what the root receives

    // ---- shared memory per block: push the root's N - 1 slots, pull a sender's bytes
    const long long smem = kernel == push ? total_bytes : kernel == pull ? a.bytes : 0;
    int max_smem = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
    if (smem > max_smem) {
        fprintf(stderr, "reduce: %s needs %lld B of shared memory per block, only %d B fit\n",
                method, smem, max_smem);
        return 1;
    }
    CUDA_CHECK(cudaFuncSetAttribute((const void*)kernel,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    if (n > 8) allow_big_clusters((const void*)kernel);
    int* global_slots = nullptr;
    CUDA_CHECK(cudaMalloc(&global_slots, total_bytes));
    cudaLaunchAttribute attr;
    const cudaLaunchConfig_t cfg = cluster_config(n, a.block_size, n, &attr, (size_t)smem);

    char extra[200];
    snprintf(extra, sizeof extra,
             "# method: %s\n# cluster_size: %d\n# root: %d\n# bytes: %d\n# total_bytes: %lld\n",
             method, n, root, a.bytes, total_bytes);
    print_header(argc, argv, a, 0, extra,
                 "benchmark,method,cluster_size,root,root_sm,bytes,total_bytes,block_size,seed,rep,"
                 "cycles_root,cycles_senders,cycles\n");

    // One launch, waited for and checked; `launch` numbers the words.
    int launches = 0;
    auto run = [&]() {
        d_sum = 0;
        CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, a.bytes, root, launches, global_slots));
        CUDA_CHECK(cudaDeviceSynchronize());
        unsigned expected = 0;
        for (int s = 0; s < n - 1; s++)
            for (int w = 0; w < words; w++) expected += word(rank_of(s, root), w, launches);
        if (d_sum != expected) {
            fprintf(stderr, "reduce: %s: WRONG sum, %u instead of %u\n", method, d_sum, expected);
            exit(1);
        }
        launches++;
    };

    for (int w = 0; w < a.warmup; w++) run();
    std::vector<double> cycles;
    for (int rep = 0; rep < a.reps; rep++) {
        run();
        long long senders = 0;
        for (int r = 0; r < n; r++)
            if (r != root) senders = std::max(senders, d_time[r]);
        const long long reduce = std::max(d_time[root], senders);
        printf("reduce,%s,%d,%d,%u,%d,%lld,%d,%d,%d,%lld,%lld,%lld\n", method, n, root, d_root_sm,
               a.bytes, total_bytes, a.block_size, a.seed, rep, d_time[root], senders, reduce);
        cycles.push_back(reduce);
    }

    fprintf(stderr, "reduce %s: %d senders x %d bytes -> root %d (SM %u), %d threads per block\n",
            method, n - 1, a.bytes, root, d_root_sm, a.block_size);
    print_stats_line("cycles", cycles);
    CUDA_CHECK(cudaFree(global_slots));
    return 0;
}

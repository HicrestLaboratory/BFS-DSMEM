// gather.cu — a gather inside one cluster: every block but the root sends
// --bytes bytes, and the root ends up with all of them. p2p.cu's kernels,
// widened from one sender to cluster-size - 1, and nothing else: no trace, no
// send and receive areas in every block, one transfer per launch. The same
// gather replayed by throughput.cu (traces SYNTH_GATHER-*) shows what that
// generality costs.
//
// THE METHODS (--method; --cluster-size N blocks, --dst R the root)
//   dsmem-push  every sender writes its bytes into its slot of the root's
//               shared memory; after the barrier the root reads them locally
//   dsmem-pull  every sender writes its bytes into its own shared memory;
//               after the barrier the root reads them from each sender's
//   gmem-ldst   every sender writes its bytes into its slot of a global
//               buffer; after the barrier the root reads them from there
//   The root's shared memory is nothing but the N - 1 receive slots (push),
//   a sender's is nothing but its own bytes (pull).
//   Root 0 sits on physical SM 0 (the worst TPC for DSMEM), root 10 of a
//   12-block cluster on SM 40 (the best): the CSV has the root's SM.
//
// THE MEASUREMENT (as in p2p.cu)
//   Every block reads clock64() after a first cluster.sync() and again at
//   the end: the senders write, cluster.sync(), the root reads. The CSV gives
//   the time of the root, of the slowest sender, and their max: the gather.
//   16-byte (uint4) accesses, as in throughput.cu; --bytes is a multiple of
//   16. --warmup untimed launches come first.
//
// CORRECTNESS
//   Every word carries its sender, its index and the launch number, and the
//   root checks every word it reads (that is also what keeps the reads from
//   being optimized away). Any mismatch stops the program.
//
// Build: make gather
// Run:   build/gather --method dsmem-pull --cluster-size 12 --dst 10 --bytes 4096

#include <cooperative_groups.h>

#include "../common/args.cuh"      // Args, parse_args(), TRANSFER_METHOD
#include "../common/cluster.cuh"   // cluster_config(), allow_big_clusters()
#include "../common/gpu.cuh"       // CUDA_CHECK, smid()
#include "../common/output.cuh"    // print_header(), print_stats_line()

namespace cg = cooperative_groups;

constexpr int MAX_RANKS = 16;   // the largest cluster: 12 on GB10, 16 on H100 / H200

// Per launch, written by the kernel: each block's time in its SM's clock
// cycles, the root's SM, and the words the root found wrong.
__managed__ long long d_time[MAX_RANKS];
__managed__ unsigned d_root_sm;
__managed__ unsigned d_wrong;

// Sender `rank`'s slot in the root's buffer: the senders in rank order,
// without the root.
__device__ __forceinline__ int slot_of(int rank, int root) { return rank < root ? rank : rank - 1; }
__device__ __forceinline__ int rank_of(int slot, int root) { return slot < root ? slot : slot + 1; }

// Word w of sender `rank` in launch `launch`.
__device__ __forceinline__ uint4 word(int rank, int w, int launch) {
    return make_uint4(rank, w, launch, 0xC0FFEE);
}

// Word i of the root's buffer (slot i / words), as read: 1 if wrong.
__device__ __forceinline__ unsigned wrong(uint4 v, int i, int words, int root, int launch) {
    const uint4 e = word(rank_of(i / words, root), i % words, launch);
    return (v.x != e.x) | (v.y != e.y) | (v.z != e.z) | (v.w != e.w);
}

// The end of every kernel: my time, the root's SM and errors, and a last
// barrier: a block's shared memory disappears when it exits, so nobody
// leaves while the root might still be reading it.
__device__ __forceinline__ void finish(cg::cluster_group& cluster, int rank, int root,
                                       long long start, unsigned bad) {
    __syncthreads();
    const long long end = clock64();
    if (threadIdx.x == 0) {
        d_time[rank] = end - start;
        if (rank == root) d_root_sm = smid();
    }
    if (bad) atomicAdd(&d_wrong, bad);
    cluster.sync();
}


// -----------------------------------------------------------------------------
// PUSH: the senders write into the root's shared memory, the root reads it
// locally. Shared memory: (N - 1) x words, the root's receive slots.
// -----------------------------------------------------------------------------
__global__ void push(int words, int root, int launch, uint4* /*global_slots*/) {
    extern __shared__ uint4 smem[];
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = (int)cluster.block_rank();
    const int total = ((int)cluster.num_blocks() - 1) * words;
    uint4* my_slot = cluster.map_shared_rank(smem, root) + slot_of(rank, root) * words;
    unsigned bad = 0;

    cluster.sync();
    const long long start = clock64();

    if (rank != root)
        for (int w = threadIdx.x; w < words; w += blockDim.x) my_slot[w] = word(rank, w, launch);

    cluster.sync();   // every slot written and visible

    if (rank == root)
        for (int i = threadIdx.x; i < total; i += blockDim.x)
            bad += wrong(smem[i], i, words, root, launch);

    finish(cluster, rank, root, start, bad);
}


// -----------------------------------------------------------------------------
// PULL: the senders write their own shared memory, the root reads every
// sender's. Shared memory: words, a sender's bytes.
// -----------------------------------------------------------------------------
__global__ void pull(int words, int root, int launch, uint4* /*global_slots*/) {
    extern __shared__ uint4 smem[];
    __shared__ const uint4* sender[MAX_RANKS];   // by slot: the senders' shared memory
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = (int)cluster.block_rank();
    const int senders = (int)cluster.num_blocks() - 1;
    const int total = senders * words;
    unsigned bad = 0;
    if (threadIdx.x < senders) sender[threadIdx.x] = cluster.map_shared_rank(smem, rank_of(threadIdx.x, root));

    cluster.sync();   // also: sender[] is written
    const long long start = clock64();

    if (rank != root)
        for (int w = threadIdx.x; w < words; w += blockDim.x) smem[w] = word(rank, w, launch);

    cluster.sync();   // every sender's bytes written and visible

    if (rank == root)
        for (int i = threadIdx.x; i < total; i += blockDim.x)
            bad += wrong(sender[i / words][i % words], i, words, root, launch);

    finish(cluster, rank, root, start, bad);
}


// -----------------------------------------------------------------------------
// GLOBAL: the senders write their slots of a global buffer, the root reads
// it. No shared memory.
// -----------------------------------------------------------------------------
__global__ void global(int words, int root, int launch, uint4* global_slots) {
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = (int)cluster.block_rank();
    const int total = ((int)cluster.num_blocks() - 1) * words;
    uint4* my_slot = global_slots + slot_of(rank, root) * words;
    unsigned bad = 0;

    cluster.sync();
    const long long start = clock64();

    if (rank != root)
        for (int w = threadIdx.x; w < words; w += blockDim.x) my_slot[w] = word(rank, w, launch);

    cluster.sync();   // every slot written and visible

    if (rank == root)
        for (int i = threadIdx.x; i < total; i += blockDim.x)
            bad += wrong(global_slots[i], i, words, root, launch);

    finish(cluster, rank, root, start, bad);
}


// -----------------------------------------------------------------------------
// HOST
// -----------------------------------------------------------------------------
int main(int argc, char** argv) {
    Args a;
    a.method = 0;   // dsmem-pull
    a.cluster_size = 12;
    a.dst = 0;
    a.bytes = 1024;
    a.block_size = 256;
    a.reps = 21;
    parse_args(argc, argv, &a, "gather",
               "  --method M        dsmem-push | dsmem-pull | gmem-ldst   (default dsmem-pull)\n"
               "  --cluster-size N  blocks in the cluster, 2..max         (default 12)\n"
               "  --dst R           the root, 0..N-1                      (default 0)\n"
               "  --bytes B         bytes each sender sends, a multiple of 16 (default 1024)\n"
               "  --block-size N    threads per block, 1..1024           (default 256)\n"
               "  --reps N          timed launches, one CSV row each     (default 21)\n"
               "  --warmup N        untimed launches before them         (default 10)\n");

    // ---- check the arguments, pick the kernel
    const char* method = TRANSFER_METHOD[a.method];
    void (*kernel)(int, int, int, uint4*) = nullptr;
    if (strcmp(method, "dsmem-push") == 0) kernel = push;
    if (strcmp(method, "dsmem-pull") == 0) kernel = pull;
    if (strcmp(method, "gmem-ldst") == 0)  kernel = global;
    if (!kernel) {
        fprintf(stderr, "gather: --method must be dsmem-push, dsmem-pull or gmem-ldst\n");
        return 1;
    }
    const int n = a.cluster_size, root = a.dst;
    if (n < 2 || n > std::min(max_cluster_size(), MAX_RANKS)) {
        fprintf(stderr, "gather: --cluster-size must be 2..%d\n", std::min(max_cluster_size(), MAX_RANKS));
        return 1;
    }
    if (root < 0 || root >= n) {
        fprintf(stderr, "gather: --dst (the root) must be 0..%d\n", n - 1);
        return 1;
    }
    if (a.bytes < 16 || a.bytes % 16) {
        fprintf(stderr, "gather: --bytes must be a positive multiple of 16\n");
        return 1;
    }
    if (a.block_size < 1 || a.block_size > 1024) {
        fprintf(stderr, "gather: --block-size must be 1..1024\n");
        return 1;
    }
    const int words = a.bytes / 16;
    const long long total_bytes = (long long)(n - 1) * a.bytes;   // what the root receives

    // ---- shared memory: the root's slots (push) or a sender's bytes (pull)
    const long long smem = (kernel == push) ? total_bytes : (kernel == pull) ? a.bytes : 0;
    int max_smem = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
    if (smem > max_smem) {
        fprintf(stderr, "gather: %s needs %lld B of shared memory per block, only %d B fit\n",
                method, smem, max_smem);
        return 1;
    }
    CUDA_CHECK(cudaFuncSetAttribute((const void*)kernel,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    if (n > 8) allow_big_clusters((const void*)kernel);
    uint4* global_slots = nullptr;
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
        d_wrong = 0;
        CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, words, root, launches++, global_slots));
        CUDA_CHECK(cudaDeviceSynchronize());
        if (d_wrong) {
            fprintf(stderr, "gather: %s: the root read %u WRONG words\n", method, d_wrong);
            exit(1);
        }
    };

    for (int w = 0; w < a.warmup; w++) run();
    std::vector<double> cycles;
    for (int rep = 0; rep < a.reps; rep++) {
        run();
        long long senders = 0;
        for (int r = 0; r < n; r++)
            if (r != root) senders = std::max(senders, d_time[r]);
        const long long gather = std::max(d_time[root], senders);
        printf("gather,%s,%d,%d,%u,%d,%lld,%d,%d,%d,%lld,%lld,%lld\n", method, n, root, d_root_sm,
               a.bytes, total_bytes, a.block_size, a.seed, rep, d_time[root], senders, gather);
        cycles.push_back(gather);
    }

    fprintf(stderr, "gather %s: %d senders x %d bytes -> root %d (SM %u), %d threads per block\n",
            method, n - 1, a.bytes, root, d_root_sm, a.block_size);
    print_stats_line("cycles", cycles);
    CUDA_CHECK(cudaFree(global_slots));
    return 0;
}

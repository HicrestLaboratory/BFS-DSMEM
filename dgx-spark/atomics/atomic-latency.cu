// atomic-latency.cu — the latency of one atomicOr, atomicAdd and atomicCAS, on
// each kind of memory.
//
// THE QUESTION
//   A BFS uses atomics to mark vertices visited (Or, CAS) and to count or
//   claim slots (Add). Where the word lives decides the price: my own shared
//   memory, another block's (DSMEM), or global memory (executed in L2). This
//   program measures one atomic alone; how many atomics per second a
//   partitioned computation sustains is stencil.cu.
//
// THE MEASUREMENT
//   One cluster of --cluster-size blocks of one warp (default max: the
//   largest cluster, 12 on GB10, 16 on H200). Thread 0 of rank 0 runs a chain
//   of --steps atomics, each on the word the previous one returned (the word
//   holds 0 and stays 0: atomicOr(w, 0), atomicAdd(w, 0), atomicCAS(w, 0, 0)),
//   so time / steps is one atomic. --warmup x --steps untimed atomics first.
//   --memory smem | dsmem | global; dsmem measures every distance in one run:
//   rank d's shared memory for d = 1..cluster_size-1, --reps launches each.
//   (Adding 0 and or-ing 0 are the same operation, and the compiler emits
//   both as an atomic OR: the `add` latency is measured with the same
//   instruction as the `or` latency.)
//
// ONE KERNEL PER CASE
//   The instruction the compiler emits depends on what it knows about the
//   address: ATOMS for the block's own shared memory, ATOMG for global memory,
//   the generic ATOM for another block's shared memory (DSMEM). So there is
//   one kernel per (operation, memory), written out by hand. Their timed loops
//   contain the atomic and nothing else; every choice (which rank) is made
//   before the clock starts.
//
// OUTPUT (stdout, CSV): the columns of the `atomic` table of parser.py, with
//   mode = latency (the throughput half of this program was replaced by
//   stencil.cu; the columns stay so the old and new rows are one table).
//   distance is the target rank (0 for smem and global), cluster_size the
//   blocks launched.
//
// Build: make atomic-latency
// Run:   build/atomic-latency --op add --memory dsmem --cluster-size max

#include <cooperative_groups.h>

#include "../common/args.cuh"      // Args, parse_args()
#include "../common/cluster.cuh"   // cluster_config(), allow_big_clusters()
#include "../common/gpu.cuh"       // CUDA_CHECK, SBUF, globaltimer()
#include "../common/output.cuh"    // print_header(), print_stats_line()

namespace cg = cooperative_groups;

enum { OR, ADD, CAS };                              // --op
static const char* OP_NAME[] = {"or", "add", "cas"};
enum { SMEM, DSMEM, GLOBAL };                       // --memory
static const char* MEMORY_NAME[] = {"smem", "dsmem", "global"};

// What the chain measured.
struct BlockTime {
    long long cycles;
    unsigned long long start_ns, end_ns;   // %globaltimer
};

// ============================================================ latency
// Thread 0 of rank 0 runs a chain on a word that holds 0: every atomic returns
// the word's old value (0), which is the offset of the next one, so each
// atomic has to wait for the one before.

// Does this thread run the chain?
__device__ __forceinline__ bool is_chain_thread() {
    return cg::this_cluster().block_rank() == 0 && threadIdx.x == 0;
}

// After the timed loop of a chain.
__device__ __forceinline__ void record_chain(long long c0, unsigned long long t0, BlockTime* out) {
    out[0].cycles = clock64() - c0;
    out[0].start_ns = t0;
    out[0].end_ns = globaltimer();
}

// ---- own shared memory

__global__ void latency_or_smem(int steps, int warmup, BlockTime* out) {
    __shared__ unsigned buf[SBUF];
    if (is_chain_thread()) {
        buf[0] = 0;
        unsigned i = 0;
        for (int s = 0; s < warmup * steps; s++) i = atomicOr(buf + i, 0u);
        const long long c0 = clock64();
        const unsigned long long t0 = globaltimer();
        for (int s = 0; s < steps; s++) i = atomicOr(buf + i, 0u);
        record_chain(c0, t0, out);
    }
}

__global__ void latency_add_smem(int steps, int warmup, BlockTime* out) {
    __shared__ unsigned buf[SBUF];
    if (is_chain_thread()) {
        buf[0] = 0;
        unsigned i = 0;
        for (int s = 0; s < warmup * steps; s++) i = atomicAdd(buf + i, 0u);
        const long long c0 = clock64();
        const unsigned long long t0 = globaltimer();
        for (int s = 0; s < steps; s++) i = atomicAdd(buf + i, 0u);
        record_chain(c0, t0, out);
    }
}

__global__ void latency_cas_smem(int steps, int warmup, BlockTime* out) {
    __shared__ unsigned buf[SBUF];
    if (is_chain_thread()) {
        buf[0] = 0;
        unsigned i = 0;
        for (int s = 0; s < warmup * steps; s++) i = atomicCAS(buf + i, 0u, 0u);
        const long long c0 = clock64();
        const unsigned long long t0 = globaltimer();
        for (int s = 0; s < steps; s++) i = atomicCAS(buf + i, 0u, 0u);
        record_chain(c0, t0, out);
    }
}

// ---- DSMEM: the word is in rank `target_rank`'s shared memory. Every block
// zeroes its word first, and no block leaves before the chain is over: a
// block's shared memory disappears when it exits.

__global__ void latency_or_dsmem(int target_rank, int steps, int warmup, BlockTime* out) {
    __shared__ unsigned buf[SBUF];
    cg::cluster_group cluster = cg::this_cluster();
    if (threadIdx.x == 0) buf[0] = 0;
    cluster.sync();
    if (is_chain_thread()) {
        unsigned* word = cluster.map_shared_rank(buf, target_rank);
        unsigned i = 0;
        for (int s = 0; s < warmup * steps; s++) i = atomicOr(word + i, 0u);
        const long long c0 = clock64();
        const unsigned long long t0 = globaltimer();
        for (int s = 0; s < steps; s++) i = atomicOr(word + i, 0u);
        record_chain(c0, t0, out);
    }
    cluster.sync();
}

__global__ void latency_add_dsmem(int target_rank, int steps, int warmup, BlockTime* out) {
    __shared__ unsigned buf[SBUF];
    cg::cluster_group cluster = cg::this_cluster();
    if (threadIdx.x == 0) buf[0] = 0;
    cluster.sync();
    if (is_chain_thread()) {
        unsigned* word = cluster.map_shared_rank(buf, target_rank);
        unsigned i = 0;
        for (int s = 0; s < warmup * steps; s++) i = atomicAdd(word + i, 0u);
        const long long c0 = clock64();
        const unsigned long long t0 = globaltimer();
        for (int s = 0; s < steps; s++) i = atomicAdd(word + i, 0u);
        record_chain(c0, t0, out);
    }
    cluster.sync();
}

__global__ void latency_cas_dsmem(int target_rank, int steps, int warmup, BlockTime* out) {
    __shared__ unsigned buf[SBUF];
    cg::cluster_group cluster = cg::this_cluster();
    if (threadIdx.x == 0) buf[0] = 0;
    cluster.sync();
    if (is_chain_thread()) {
        unsigned* word = cluster.map_shared_rank(buf, target_rank);
        unsigned i = 0;
        for (int s = 0; s < warmup * steps; s++) i = atomicCAS(word + i, 0u, 0u);
        const long long c0 = clock64();
        const unsigned long long t0 = globaltimer();
        for (int s = 0; s < steps; s++) i = atomicCAS(word + i, 0u, 0u);
        record_chain(c0, t0, out);
    }
    cluster.sync();
}

// ---- global memory: word 0 of `global_buf`, which the host has zeroed.

__global__ void latency_or_global(unsigned* global_buf, int steps, int warmup, BlockTime* out) {
    if (is_chain_thread()) {
        unsigned i = 0;
        for (int s = 0; s < warmup * steps; s++) i = atomicOr(global_buf + i, 0u);
        const long long c0 = clock64();
        const unsigned long long t0 = globaltimer();
        for (int s = 0; s < steps; s++) i = atomicOr(global_buf + i, 0u);
        record_chain(c0, t0, out);
    }
}

__global__ void latency_add_global(unsigned* global_buf, int steps, int warmup, BlockTime* out) {
    if (is_chain_thread()) {
        unsigned i = 0;
        for (int s = 0; s < warmup * steps; s++) i = atomicAdd(global_buf + i, 0u);
        const long long c0 = clock64();
        const unsigned long long t0 = globaltimer();
        for (int s = 0; s < steps; s++) i = atomicAdd(global_buf + i, 0u);
        record_chain(c0, t0, out);
    }
}

__global__ void latency_cas_global(unsigned* global_buf, int steps, int warmup, BlockTime* out) {
    if (is_chain_thread()) {
        unsigned i = 0;
        for (int s = 0; s < warmup * steps; s++) i = atomicCAS(global_buf + i, 0u, 0u);
        const long long c0 = clock64();
        const unsigned long long t0 = globaltimer();
        for (int s = 0; s < steps; s++) i = atomicCAS(global_buf + i, 0u, 0u);
        record_chain(c0, t0, out);
    }
}

// The kernel of every case: [memory][op].
const void* LATENCY_KERNEL[3][3] = {
    {(const void*)latency_or_smem, (const void*)latency_add_smem, (const void*)latency_cas_smem},
    {(const void*)latency_or_dsmem, (const void*)latency_add_dsmem, (const void*)latency_cas_dsmem},
    {(const void*)latency_or_global, (const void*)latency_add_global, (const void*)latency_cas_global},
};

// ============================================================ host

int main(int argc, char** argv) {
    Args a;
    a.block_size = 32;
    a.steps = 1024;
    a.cluster_size = MAX_CLUSTER;
    parse_args(argc, argv, &a, "atomic-latency",
               "  --op OP           or | add | cas                        (default add)\n"
               "  --memory M        smem | dsmem | global                 (default smem)\n"
               "  --cluster-size N  blocks in the cluster, N or max; dsmem measures\n"
               "                    every distance 1..N-1                 (default max)\n"
               "  --steps N         atomics in the chain                  (default 1024)\n");

    // ---- check the arguments
    int op = -1;
    for (int o = 0; o < 3; o++)
        if (strcmp(a.op ? a.op : "add", OP_NAME[o]) == 0) op = o;
    if (op < 0) { fprintf(stderr, "atomic-latency: --op must be or, add or cas\n"); return 1; }
    int memory = -1;
    for (int m = 0; m < 3; m++)
        if (strcmp(a.memory ? a.memory : "smem", MEMORY_NAME[m]) == 0) memory = m;
    if (memory < 0) { fprintf(stderr, "atomic-latency: --memory must be smem, dsmem or global\n"); return 1; }
    const void* kernel = LATENCY_KERNEL[memory][op];
    const int cs = resolve_cluster_size(a.cluster_size, kernel, 32);   // one warp is enough
    a.cluster_size = cs;
    if (cs < (memory == DSMEM ? 2 : 1)) {
        fprintf(stderr, "atomic-latency: --cluster-size must be >= %d\n", memory == DSMEM ? 2 : 1);
        return 1;
    }

    // ---- memory, kernel and its arguments
    unsigned* global_buf;
    CUDA_CHECK(cudaMalloc(&global_buf, SBUF * sizeof(unsigned)));
    BlockTime* out;
    CUDA_CHECK(cudaMallocManaged(&out, sizeof(BlockTime)));
    int target_rank = 0;   // dsmem: set by the loop over the distances
    void* latency_args[3][4] = {
        {&a.steps, &a.warmup, &out},                 // smem
        {&target_rank, &a.steps, &a.warmup, &out},   // dsmem
        {&global_buf, &a.steps, &a.warmup, &out},    // global
    };
    allow_big_clusters(kernel);
    cudaLaunchAttribute attr;
    cudaLaunchConfig_t cfg = cluster_config(cs, 32, cs, &attr);

    char extra[200];
    snprintf(extra, sizeof extra, "# mode: latency\n# op: %s\n# memory: %s\n# cluster_size: %d\n",
             OP_NAME[op], MEMORY_NAME[memory], cs);
    print_header(argc, argv, a, 0, extra,
                 "benchmark,memory,mode,op,contention,scope,distance,cluster_size,block_size,workers,"
                 "steps,seed,rep,atomics,ns,cycles,ns_per_atomic,cycles_per_atomic,gatomics_per_s\n");

    // dsmem: every distance 1..cs-1; smem and global: distance 0 only.
    const int first = memory == DSMEM ? 1 : 0, last = memory == DSMEM ? cs - 1 : 0;
    for (int distance = first; distance <= last; distance++) {
        target_rank = distance;
        std::vector<double> per_atomic, rate;
        for (int rep = 0; rep < a.reps; rep++) {
            CUDA_CHECK(cudaMemset(global_buf, 0, SBUF * sizeof(unsigned)));
            CUDA_CHECK(cudaMemset(out, 0, sizeof(BlockTime)));
            CUDA_CHECK(cudaLaunchKernelExC(&cfg, kernel, latency_args[memory]));
            CUDA_CHECK(cudaDeviceSynchronize());
            const double atomics = a.steps;
            const double ns = (double)(out->end_ns - out->start_ns);
            const double cycles_per = (double)out->cycles / atomics;
            printf("atomic,%s,latency,%s,1,-,%d,%d,32,1,%d,%d,%d,%.0f,%.0f,%lld,%.4f,%.2f,%.4f\n",
                   MEMORY_NAME[memory], OP_NAME[op], distance, cs, a.steps, a.seed, rep,
                   atomics, ns, out->cycles, ns / atomics, cycles_per, atomics / ns);
            per_atomic.push_back(cycles_per);
            rate.push_back(atomics / ns);
        }
        fprintf(stderr, "atomic latency %s on %s, distance %d of a cluster of %d\n",
                OP_NAME[op], MEMORY_NAME[memory], distance, cs);
        print_stats_line("cycles/atomic", per_atomic);
        print_stats_line("G atomics/s", rate);
    }
    CUDA_CHECK(cudaFree(global_buf));
    CUDA_CHECK(cudaFree(out));
    return 0;
}

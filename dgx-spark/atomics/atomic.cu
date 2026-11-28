// atomic.cu — atomicOr, atomicAdd and atomicCAS: throughput under contention,
// and latency, on each kind of memory.
//
// THE QUESTION
//   A BFS uses atomics to mark vertices visited (Or, CAS) and to count or
//   claim slots (Add). Where the word lives decides the price: my own shared
//   memory, another block's (DSMEM), or global memory (executed in L2). And
//   it depends on how many threads hit the same word at the same time, and
//   on WHERE those threads are: in my block, or in other blocks.
//
// THROUGHPUT (--mode throughput)
//   One cluster of 12 blocks. Ranks 1..8 are the WORKERS: 8 blocks x 128
//   threads = 1024 threads, each doing --steps atomics on one word, with the
//   result never used. --contention x makes x threads share each word (x = 1:
//   nobody collides). There are always 1024 / x words in use, neighbouring
//   words of a 16 KiB buffer (SBUF = 4096 words), and a warp's lanes always
//   hit neighbouring words, ONE cache line. --scope says which threads share
//   a word:
//     intra   intra-block contention: the x threads of a word are neighbours
//             in ONE block (x <= 128), so up to 32 of them are lanes of the
//             same warp. In shared memory the hardware merges those
//             (ATOMS.POPC.INC: one update per word per warp); in DSMEM and
//             global memory it does not, they are applied one by one.
//     inter   inter-block contention: the x threads of a word are spread over
//             min(x, 8) different blocks, x / min(x, 8) neighbours from each
//             (x = 2: the same thread of blocks 0 and 1; x = 8: the same
//             thread of all 8 blocks; x = 1024: everybody). The collisions
//             come from different SMs; within a warp only x / min(x, 8)
//             lanes share a word.
//   Where the buffer is (--memory):
//     smem          each worker on its OWN shared memory (intra only: no other
//                   block can see it)
//     dsmem-rank0   every worker on rank 0's shared memory: rank 0 is the
//                   hotspot (it sits on SM 0, the worst TPC)
//     dsmem-rank10  the same, with rank 10 as the hotspot (SM 40)
//     global        every worker on one 16 KiB buffer in global memory
//   Result: atomics per second, all workers together, from the first
//   worker's start to the last one's end.
//
// THE OPERATIONS (--op)
//   or    atomicOr(word, 1 << (thread % 32))
//   add   atomicAdd(word, 1)
//   cas   atomicCAS(word, 0, my id + 1): one attempt to claim the word, as a
//         BFS claims an unvisited vertex; after the first success the others
//         fail, and every attempt is counted.
//
// LATENCY (--mode latency)
//   One thread of rank 0 runs a chain of --steps atomics, each on the word
//   the previous one returned (the word holds 0 and stays 0:
//   atomicOr(w, 0), atomicAdd(w, 0), atomicCAS(w, 0, 0)), so time / steps is
//   one atomic. --memory smem | dsmem | global; dsmem works on rank
//   --distance's shared memory. (Adding 0 and or-ing 0 are the same operation,
//   and the compiler emits both as an atomic OR: the `add` latency is measured
//   with the same instruction as the `or` latency.)
//
// ONE KERNEL PER CASE
//   The instruction the compiler emits depends on what it knows about the
//   address: ATOMS for the block's own shared memory, ATOMG for global memory,
//   the generic ATOM for another block's shared memory (DSMEM). So there is
//   one kernel per (operation, memory), written out by hand: 9 for throughput
//   and 9 for latency. Their timed loops contain the atomic and nothing else;
//   every choice (which word, which rank) is made before the clock starts.
//
// CORRECTNESS
//   After every throughput run the host replays which thread hit which word
//   and checks every word of every buffer: add = the number of +1s aimed at
//   it, or = the OR of the bits aimed at it, cas = claimed (non-zero, by one
//   of the threads aimed at it) exactly when somebody aimed at it.
//
// Build: make atomic
// Run:   build/atomic --mode throughput --memory dsmem-rank10 --op add --scope inter --contention 64

#include <cooperative_groups.h>

#include "../common/args.cuh"      // Args, parse_args()
#include "../common/cluster.cuh"   // cluster_config(), allow_big_clusters()
#include "../common/gpu.cuh"       // CUDA_CHECK, SBUF, globaltimer()
#include "../common/output.cuh"    // print_header(), print_stats_line()

namespace cg = cooperative_groups;

constexpr int CLUSTER_SIZE = 12;
constexpr int FIRST_WORKER = 1, WORKERS = 8;   // ranks 1..8 do the atomics

enum { OR, ADD, CAS };                              // --op
static const char* OP_NAME[] = {"or", "add", "cas"};
enum { SMEM, DSMEM, GLOBAL };                       // the three kinds of memory
enum { INTRA, INTER };                              // --scope
static const char* SCOPE_NAME[] = {"intra", "inter"};

// What one block measured.
struct BlockTime {
    long long cycles;
    unsigned long long start_ns, end_ns;   // %globaltimer: one clock for the whole GPU
};

// ============================================================ throughput

// The word of thread `tid` of worker block `r` (0..7), with x threads per word,
// in a buffer that all the workers share.
// intra: the x threads of a word are neighbours in one block.
__host__ __device__ __forceinline__ unsigned word_intra(int r, int tid, int block_size, int x) {
    return (unsigned)(r * block_size + tid) / x;
}
// inter: the x threads of a word are spread over B = min(x, 8) blocks, k = x / B
// neighbouring threads from each. Blocks 0..B-1 use the first words, blocks
// B..2B-1 the next ones, ...
__host__ __device__ __forceinline__ unsigned word_inter(int r, int tid, int block_size, int x) {
    const int B = x < WORKERS ? x : WORKERS;
    const int k = x / B;
    return (unsigned)((r / B) * (block_size / k) + tid / k);
}

// ---- what the nine throughput kernels share: everything but the timed loop

// Am I one of the worker blocks (ranks 1..8)?
__device__ __forceinline__ bool is_worker() {
    const int rank = (int)cg::this_cluster().block_rank();
    return rank >= FIRST_WORKER && rank < FIRST_WORKER + WORKERS;
}

// My number among all the workers' threads: what atomicOr and atomicCAS write.
__device__ __forceinline__ unsigned worker_thread_id() {
    const int rank = (int)cg::this_cluster().block_rank();
    return (rank - FIRST_WORKER) * blockDim.x + threadIdx.x;
}

// My word in a buffer that all the workers share (DSMEM or global memory).
__device__ __forceinline__ unsigned shared_word(int scope, int contention) {
    const int r = (int)cg::this_cluster().block_rank() - FIRST_WORKER;
    if (scope == INTER) return word_inter(r, threadIdx.x, blockDim.x, contention);
    return word_intra(r, threadIdx.x, blockDim.x, contention);
}

// Before the atomics: every block zeroes its shared buffer, and nobody goes on
// until all of them have.
__device__ __forceinline__ void zero_buffer(unsigned* buf) {
    for (int i = threadIdx.x; i < SBUF; i += blockDim.x) buf[i] = 0;
    cg::this_cluster().sync();
}

// After the timed loop: the block is done when its slowest thread is; thread 0
// records the time, and when every atomic of every block has landed, each
// block dumps its shared buffer for the host check.
__device__ __forceinline__ void finish(const unsigned* buf, long long c0, unsigned long long t0,
                                       BlockTime* out, unsigned* dump) {
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = (int)cluster.block_rank();
    __syncthreads();
    if (threadIdx.x == 0) {
        out[rank].cycles = clock64() - c0;
        out[rank].start_ns = t0;
        out[rank].end_ns = globaltimer();
    }
    cluster.sync();
    for (int i = threadIdx.x; i < SBUF; i += blockDim.x) dump[rank * SBUF + i] = buf[i];
}

// ---- own shared memory: each worker on ITS buffer, so the word depends only
// on my thread. `buf + ...` is visibly shared memory: the compiler emits ATOMS.

__global__ void throughput_or_smem(int contention, int steps, int warmup, BlockTime* out,
                                   unsigned* dump) {
    __shared__ unsigned buf[SBUF];
    zero_buffer(buf);
    const bool worker = is_worker();
    const unsigned bit = 1u << (worker_thread_id() & 31);
    unsigned* p = buf + threadIdx.x / contention;
    if (worker)
        for (int s = 0; s < warmup * steps; s++) atomicOr(p, bit);
    cg::this_cluster().sync();   // the workers start together
    const long long c0 = clock64();
    const unsigned long long t0 = globaltimer();
    if (worker)
        for (int s = 0; s < steps; s++) atomicOr(p, bit);
    finish(buf, c0, t0, out, dump);
}

__global__ void throughput_add_smem(int contention, int steps, int warmup, BlockTime* out,
                                    unsigned* dump) {
    __shared__ unsigned buf[SBUF];
    zero_buffer(buf);
    const bool worker = is_worker();
    unsigned* p = buf + threadIdx.x / contention;
    if (worker)
        for (int s = 0; s < warmup * steps; s++) atomicAdd(p, 1u);
    cg::this_cluster().sync();   // the workers start together
    const long long c0 = clock64();
    const unsigned long long t0 = globaltimer();
    if (worker)
        for (int s = 0; s < steps; s++) atomicAdd(p, 1u);
    finish(buf, c0, t0, out, dump);
}

__global__ void throughput_cas_smem(int contention, int steps, int warmup, BlockTime* out,
                                    unsigned* dump) {
    __shared__ unsigned buf[SBUF];
    zero_buffer(buf);
    const bool worker = is_worker();
    const unsigned claim = worker_thread_id() + 1;
    unsigned* p = buf + threadIdx.x / contention;
    if (worker)
        for (int s = 0; s < warmup * steps; s++) atomicCAS(p, 0u, claim);
    cg::this_cluster().sync();   // the workers start together
    const long long c0 = clock64();
    const unsigned long long t0 = globaltimer();
    if (worker)
        for (int s = 0; s < steps; s++) atomicCAS(p, 0u, claim);
    finish(buf, c0, t0, out, dump);
}

// ---- DSMEM: every worker on the shared buffer of rank `target_rank`.

__global__ void throughput_or_dsmem(int target_rank, int scope, int contention, int steps,
                                    int warmup, BlockTime* out, unsigned* dump) {
    __shared__ unsigned buf[SBUF];
    zero_buffer(buf);
    const bool worker = is_worker();
    const unsigned bit = 1u << (worker_thread_id() & 31);
    unsigned* p = cg::this_cluster().map_shared_rank(buf, target_rank) + shared_word(scope, contention);
    if (worker)
        for (int s = 0; s < warmup * steps; s++) atomicOr(p, bit);
    cg::this_cluster().sync();   // the workers start together
    const long long c0 = clock64();
    const unsigned long long t0 = globaltimer();
    if (worker)
        for (int s = 0; s < steps; s++) atomicOr(p, bit);
    finish(buf, c0, t0, out, dump);
}

__global__ void throughput_add_dsmem(int target_rank, int scope, int contention, int steps,
                                     int warmup, BlockTime* out, unsigned* dump) {
    __shared__ unsigned buf[SBUF];
    zero_buffer(buf);
    const bool worker = is_worker();
    unsigned* p = cg::this_cluster().map_shared_rank(buf, target_rank) + shared_word(scope, contention);
    if (worker)
        for (int s = 0; s < warmup * steps; s++) atomicAdd(p, 1u);
    cg::this_cluster().sync();   // the workers start together
    const long long c0 = clock64();
    const unsigned long long t0 = globaltimer();
    if (worker)
        for (int s = 0; s < steps; s++) atomicAdd(p, 1u);
    finish(buf, c0, t0, out, dump);
}

__global__ void throughput_cas_dsmem(int target_rank, int scope, int contention, int steps,
                                     int warmup, BlockTime* out, unsigned* dump) {
    __shared__ unsigned buf[SBUF];
    zero_buffer(buf);
    const bool worker = is_worker();
    const unsigned claim = worker_thread_id() + 1;
    unsigned* p = cg::this_cluster().map_shared_rank(buf, target_rank) + shared_word(scope, contention);
    if (worker)
        for (int s = 0; s < warmup * steps; s++) atomicCAS(p, 0u, claim);
    cg::this_cluster().sync();   // the workers start together
    const long long c0 = clock64();
    const unsigned long long t0 = globaltimer();
    if (worker)
        for (int s = 0; s < steps; s++) atomicCAS(p, 0u, claim);
    finish(buf, c0, t0, out, dump);
}

// ---- global memory: every worker on `global_buf`. The shared buffers stay
// zero; they are still dumped, so the host checks that nobody touched them.

__global__ void throughput_or_global(unsigned* global_buf, int scope, int contention, int steps,
                                     int warmup, BlockTime* out, unsigned* dump) {
    __shared__ unsigned buf[SBUF];
    zero_buffer(buf);
    const bool worker = is_worker();
    const unsigned bit = 1u << (worker_thread_id() & 31);
    unsigned* p = global_buf + shared_word(scope, contention);
    if (worker)
        for (int s = 0; s < warmup * steps; s++) atomicOr(p, bit);
    cg::this_cluster().sync();   // the workers start together
    const long long c0 = clock64();
    const unsigned long long t0 = globaltimer();
    if (worker)
        for (int s = 0; s < steps; s++) atomicOr(p, bit);
    finish(buf, c0, t0, out, dump);
}

__global__ void throughput_add_global(unsigned* global_buf, int scope, int contention, int steps,
                                      int warmup, BlockTime* out, unsigned* dump) {
    __shared__ unsigned buf[SBUF];
    zero_buffer(buf);
    const bool worker = is_worker();
    unsigned* p = global_buf + shared_word(scope, contention);
    if (worker)
        for (int s = 0; s < warmup * steps; s++) atomicAdd(p, 1u);
    cg::this_cluster().sync();   // the workers start together
    const long long c0 = clock64();
    const unsigned long long t0 = globaltimer();
    if (worker)
        for (int s = 0; s < steps; s++) atomicAdd(p, 1u);
    finish(buf, c0, t0, out, dump);
}

__global__ void throughput_cas_global(unsigned* global_buf, int scope, int contention, int steps,
                                      int warmup, BlockTime* out, unsigned* dump) {
    __shared__ unsigned buf[SBUF];
    zero_buffer(buf);
    const bool worker = is_worker();
    const unsigned claim = worker_thread_id() + 1;
    unsigned* p = global_buf + shared_word(scope, contention);
    if (worker)
        for (int s = 0; s < warmup * steps; s++) atomicCAS(p, 0u, claim);
    cg::this_cluster().sync();   // the workers start together
    const long long c0 = clock64();
    const unsigned long long t0 = globaltimer();
    if (worker)
        for (int s = 0; s < steps; s++) atomicCAS(p, 0u, claim);
    finish(buf, c0, t0, out, dump);
}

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
const void* THROUGHPUT_KERNEL[3][3] = {
    {(const void*)throughput_or_smem, (const void*)throughput_add_smem, (const void*)throughput_cas_smem},
    {(const void*)throughput_or_dsmem, (const void*)throughput_add_dsmem, (const void*)throughput_cas_dsmem},
    {(const void*)throughput_or_global, (const void*)throughput_add_global, (const void*)throughput_cas_global},
};
const void* LATENCY_KERNEL[3][3] = {
    {(const void*)latency_or_smem, (const void*)latency_add_smem, (const void*)latency_cas_smem},
    {(const void*)latency_or_dsmem, (const void*)latency_add_dsmem, (const void*)latency_cas_dsmem},
    {(const void*)latency_or_global, (const void*)latency_add_global, (const void*)latency_cas_global},
};

// ============================================================ host

// The host replay of one throughput run: what every word must hold.
// `buffer_rank` is the rank whose shared buffer the atomics go to, -1 = each
// worker its own (smem), CLUSTER_SIZE = the global buffer.
static bool check(int buffer_rank, int op, int scope, int contention, int block_size,
                  int atomics_per_thread,
                  const std::vector<unsigned>& dump, const std::vector<unsigned>& global) {
    // expected value per (buffer, word); buffer CLUSTER_SIZE = the global one
    std::vector<unsigned long long> add((CLUSTER_SIZE + 1) * SBUF, 0);
    std::vector<unsigned> orv((CLUSTER_SIZE + 1) * SBUF, 0);
    std::vector<std::vector<unsigned>> claimers((CLUSTER_SIZE + 1) * SBUF);
    for (int rank = FIRST_WORKER; rank < FIRST_WORKER + WORKERS; rank++)
        for (int tid = 0; tid < block_size; tid++) {
            const int r = rank - FIRST_WORKER;
            const unsigned id = r * block_size + tid;
            unsigned word;
            if (buffer_rank < 0)     word = tid / contention;
            else if (scope == INTER) word = word_inter(r, tid, block_size, contention);
            else                     word = word_intra(r, tid, block_size, contention);
            const int buffer = buffer_rank < 0 ? rank : buffer_rank;
            const int k = buffer * SBUF + word;
            add[k] += atomics_per_thread;
            orv[k] |= 1u << (id & 31);
            claimers[k].push_back(id + 1);
        }
    for (int k = 0; k < (CLUSTER_SIZE + 1) * SBUF; k++) {
        const unsigned got = k < CLUSTER_SIZE * SBUF ? dump[k] : global[k - CLUSTER_SIZE * SBUF];
        bool ok;
        if (op == ADD)     ok = got == (unsigned)add[k];
        else if (op == OR) ok = got == orv[k];
        else ok = claimers[k].empty() ? got == 0
                : std::find(claimers[k].begin(), claimers[k].end(), got) != claimers[k].end();
        if (!ok) {
            fprintf(stderr, "atomic: WRONG word %d of buffer %d: %u\n", k % SBUF, k / SBUF, got);
            return false;
        }
    }
    return true;
}

int main(int argc, char** argv) {
    Args a;
    a.block_size = 128;
    a.steps = 1024;
    parse_args(argc, argv, &a, "atomic",
               "  --mode M          throughput | latency                  (default latency)\n"
               "  --op OP           or | add | cas                        (default add)\n"
               "  --memory M        throughput: smem | dsmem-rank0 | dsmem-rank10 | global;\n"
               "                    latency: smem | dsmem | global\n"
               "  --scope S         throughput: intra | inter (-block contention) (default intra)\n"
               "  --contention x    throughput: threads per word, a power of two (default 1)\n"
               "  --distance D      dsmem latency: target rank            (default 1)\n"
               "  --steps N         atomics per thread                    (default 1024)\n"
               "  --block-size N    throughput: threads per worker block  (default 128)\n");

    // ---- check the arguments
    const bool throughput = (a.mode == 1);
    int op = -1;
    for (int o = 0; o < 3; o++)
        if (strcmp(a.op ? a.op : "add", OP_NAME[o]) == 0) op = o;
    if (op < 0) { fprintf(stderr, "atomic: --op must be or, add or cas\n"); return 1; }

    // --memory: which kind of memory, and for DSMEM whose shared memory.
    const char* memory_name = a.memory ? a.memory : "smem";
    int memory = -1;
    int target_rank = 0;
    if (strcmp(memory_name, "smem") == 0)   memory = SMEM;
    if (strcmp(memory_name, "global") == 0) memory = GLOBAL;
    if (throughput && strcmp(memory_name, "dsmem-rank0") == 0)  { memory = DSMEM; target_rank = 0; }
    if (throughput && strcmp(memory_name, "dsmem-rank10") == 0) { memory = DSMEM; target_rank = 10; }
    if (!throughput && strcmp(memory_name, "dsmem") == 0)       { memory = DSMEM; target_rank = a.distance; }
    if (memory < 0) {
        fprintf(stderr, "atomic: --memory must be smem, dsmem-rank0, dsmem-rank10 or global "
                        "(throughput); smem, dsmem or global (latency)\n");
        return 1;
    }
    int scope = -1;
    for (int s = 0; s < 2; s++)
        if (strcmp(a.scope ? a.scope : "intra", SCOPE_NAME[s]) == 0) scope = s;
    if (scope < 0) { fprintf(stderr, "atomic: --scope must be intra or inter\n"); return 1; }
    const int threads = WORKERS * a.block_size;   // all the workers' threads
    if (throughput) {
        if (a.block_size < 32 || a.block_size > 1024 || (a.block_size & (a.block_size - 1)) ||
            threads > SBUF) {
            fprintf(stderr, "atomic: --block-size must be a power of two >= 32 with %d x it <= %d "
                            "(every thread needs its own word at --contention 1)\n", WORKERS, SBUF);
            return 1;
        }
        if (scope == INTER && memory == SMEM) {
            fprintf(stderr, "atomic: --scope inter needs dsmem or global: no other block can "
                            "see a block's own shared memory\n");
            return 1;
        }
        const int most = scope == INTRA ? a.block_size : threads;   // who can share a word
        if (a.contention < 1 || a.contention > most || (a.contention & (a.contention - 1))) {
            fprintf(stderr, "atomic: --contention must be a power of two, 1..%d for --scope %s\n",
                    most, SCOPE_NAME[scope]);
            return 1;
        }
    } else if (memory == DSMEM && (a.distance < 1 || a.distance >= CLUSTER_SIZE)) {
        fprintf(stderr, "atomic: --distance must be 1..%d\n", CLUSTER_SIZE - 1);
        return 1;
    }

    // ---- memory the kernels need
    unsigned *global_buf, *dump;
    CUDA_CHECK(cudaMalloc(&global_buf, SBUF * sizeof(unsigned)));
    CUDA_CHECK(cudaMalloc(&dump, CLUSTER_SIZE * SBUF * sizeof(unsigned)));
    std::vector<unsigned> host_dump(CLUSTER_SIZE * SBUF), host_global(SBUF);
    BlockTime* out;
    CUDA_CHECK(cudaMallocManaged(&out, CLUSTER_SIZE * sizeof(BlockTime)));

    // ---- the kernel of this case and its arguments. Each memory's kernels
    // take only what they use; a launch gets one pointer per argument.
    int contention = throughput ? a.contention : 1;
    const void* kernel = throughput ? THROUGHPUT_KERNEL[memory][op] : LATENCY_KERNEL[memory][op];
    void* throughput_args[3][7] = {
        {&contention, &a.steps, &a.warmup, &out, &dump},                               // smem
        {&target_rank, &scope, &contention, &a.steps, &a.warmup, &out, &dump},         // dsmem
        {&global_buf, &scope, &contention, &a.steps, &a.warmup, &out, &dump},          // global
    };
    void* latency_args[3][4] = {
        {&a.steps, &a.warmup, &out},                 // smem
        {&target_rank, &a.steps, &a.warmup, &out},   // dsmem
        {&global_buf, &a.steps, &a.warmup, &out},    // global
    };
    void** kernel_args = throughput ? throughput_args[memory] : latency_args[memory];

    // ---- launch configuration: one cluster of 12 blocks
    allow_big_clusters(kernel);
    const int block_size = throughput ? a.block_size : 32;   // latency: one warp is enough
    cudaLaunchAttribute attr;
    cudaLaunchConfig_t cfg = cluster_config(CLUSTER_SIZE, block_size, CLUSTER_SIZE, &attr);

    const int workers = throughput ? WORKERS : 1;
    const double atomics = throughput ? (double)threads * a.steps : a.steps;
    char extra[300];
    snprintf(extra, sizeof extra,
             "# mode: %s\n# op: %s\n# memory: %s\n# contention: %d\n# scope: %s\n"
             "# workers: %d (ranks %d..%d)\n# buffer_words: %d\n",
             throughput ? "throughput" : "latency", OP_NAME[op], memory_name, contention,
             SCOPE_NAME[scope], workers, FIRST_WORKER, FIRST_WORKER + workers - 1, SBUF);
    print_header(argc, argv, a, 0, extra,
                 "benchmark,memory,mode,op,contention,scope,distance,block_size,workers,steps,seed,rep,"
                 "atomics,ns,cycles,ns_per_atomic,cycles_per_atomic,gatomics_per_s\n");

    // For the check: whose buffer the atomics go to (see check()).
    const int buffer_rank = memory == SMEM ? -1 : memory == GLOBAL ? CLUSTER_SIZE : target_rank;

    std::vector<double> per_atomic, rate;
    for (int rep = 0; rep < a.reps; rep++) {
        CUDA_CHECK(cudaMemset(global_buf, 0, SBUF * sizeof(unsigned)));
        CUDA_CHECK(cudaMemset(out, 0, CLUSTER_SIZE * sizeof(BlockTime)));
        CUDA_CHECK(cudaLaunchKernelExC(&cfg, kernel, kernel_args));
        CUDA_CHECK(cudaDeviceSynchronize());

        if (throughput) {   // ---- correctness, then the time over the workers
            CUDA_CHECK(cudaMemcpy(host_dump.data(), dump, host_dump.size() * sizeof(unsigned),
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(host_global.data(), global_buf, SBUF * sizeof(unsigned),
                                  cudaMemcpyDeviceToHost));
            if (!check(buffer_rank, op, scope, contention, a.block_size, a.steps * (a.warmup + 1),
                       host_dump, host_global))
                return 1;
        }
        // From the first block's start to the last one's end.
        unsigned long long first = ~0ull, last = 0;
        const int from = throughput ? FIRST_WORKER : 0, to = throughput ? FIRST_WORKER + WORKERS : 1;
        for (int b = from; b < to; b++) {
            first = std::min(first, out[b].start_ns);
            last = std::max(last, out[b].end_ns);
        }
        const double ns = (double)(last - first);
        const double cycles_per = throughput ? 0.0 : (double)out[0].cycles / atomics;
        printf("atomic,%s,%s,%s,%d,%s,%d,%d,%d,%d,%d,%d,%.0f,%.0f,%lld,%.4f,%.2f,%.4f\n",
               memory_name, throughput ? "throughput" : "latency", OP_NAME[op], contention,
               throughput ? SCOPE_NAME[scope] : "-",
               throughput ? 0 : a.distance, block_size, workers, a.steps, a.seed, rep,
               atomics, ns, out[from].cycles, ns / atomics, cycles_per, atomics / ns);
        per_atomic.push_back(throughput ? ns / atomics : cycles_per);
        rate.push_back(atomics / ns);
    }

    fprintf(stderr, "atomic %s %s on %s", throughput ? "throughput" : "latency", OP_NAME[op],
            memory_name);
    if (throughput)
        fprintf(stderr, ", %s-block contention, %d threads per word, %d workers x %d threads, "
                        "verified", SCOPE_NAME[scope], contention, WORKERS, a.block_size);
    fprintf(stderr, "\n");
    print_stats_line(throughput ? "ns per atomic" : "cycles/atomic", per_atomic);
    print_stats_line("G atomics/s", rate);
    CUDA_CHECK(cudaFree(global_buf));
    CUDA_CHECK(cudaFree(dump));
    CUDA_CHECK(cudaFree(out));
    return 0;
}

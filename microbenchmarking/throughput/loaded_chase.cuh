// loaded_chase.cuh — what cluster.cu and cluster_gpu.cu share: who reads whose
// shared memory (--pattern), where each thread starts (--access), and the
// checks of the flags both programs take.
//
// THE PATTERN. --pattern decides whose shared memory each block reads, and
// nothing else changes between the three:
//
//   broadcast every block reads rank 0; rank 0 itself only owns memory.
//             Maximum concentration: cluster_size-1 readers, ONE owner.
//   ring      rank k reads rank k+1 (mod cluster_size). Maximum spread:
//             every rank is a reader AND an owner, exactly one reader each.
//   random    each WARP draws its own target rank (never its own). Realistic
//             imbalance: about one reader per owner, but clumped by luck.
//
// WHY THE TARGET IS DRAWN PER WARP. A warp issues one load instruction for
// all 32 lanes. If every lane addresses the same peer, that is one coherent
// request to one remote SM, exactly like broadcast but aimed elsewhere. If
// lanes addressed different peers, one instruction would have to fan out to
// up to 32 SMs, and a bad result could not be attributed to spreading rather
// than to fan-out. Per-warp changes exactly one variable versus broadcast.
//
// THE ACCESS. Both are dependent chases (one load in flight per thread); they
// differ only in where the 32 lanes of a warp read at the same step:
//
//   random     one random cycle, every lane at its own random entry point: an
//              instruction touches ~32 different lines, ~32 separate requests.
//   coalesced  buf[i] = i + 32 and lane l starts at base + l, so at every step
//              the lanes read 32 consecutive words, ONE 128 B line: the
//              hardware merges them into a single request.

#pragma once

#include "../common/args.cuh"    // Args
#include "../common/chase.cuh"   // Result, chase(), make_pattern(), print_row()
#include "../common/gpu.cuh"     // CUDA_CHECK, SBUF

enum { PAT_BROADCAST = 0, PAT_RING = 1, PAT_RANDOM = 2 };   // --pattern
static const char* PATTERN_NAME[] = {"broadcast", "ring", "random"};
constexpr int ACCESS_COALESCED = 2;                         // --access (0 = random)

// A cheap, well-mixed hash: used both to pick random targets and to scatter
// starting offsets. Deterministic, so a run is reproducible from --seed.
__device__ __forceinline__ unsigned mix(unsigned x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

// Whose shared memory does this warp read? The rank inside its own cluster,
// or -1 if this block does not read. `block` is the block's index on the
// whole grid (it makes the random draws of different clusters differ).
__device__ __forceinline__ int target_rank(int pattern, int rank, int cluster_size, int block,
                                           int warp, int seed) {
    if (pattern == PAT_BROADCAST) return rank != 0 ? 0 : -1;   // rank 0 only owns memory
    if (pattern == PAT_RING) return (rank + 1) % cluster_size;
    // random, per warp: uniform over the cluster_size - 1 ranks that are not me
    int target = (int)(mix((unsigned)(block * 977 + warp * 31 + seed)) % (unsigned)(cluster_size - 1));
    if (target >= rank) target++;
    return target;
}

// Where this thread starts its chase.
//   random:    distinct random entry points, or the lanes would read one
//              address and the hardware would broadcast instead of making
//              independent requests.
//   coalesced: lane l at base + l, each warp on its own line.
__device__ __forceinline__ unsigned start_index(int coalesced, int rank, int block, int seed) {
    const int warps = blockDim.x / 32;
    const int lane = threadIdx.x & 31, warp = (int)threadIdx.x >> 5;
    if (coalesced) return (unsigned)((32 * (rank * warps + warp) + lane) % SBUF);
    return mix((unsigned)(threadIdx.x + 1024 * block + 7 * seed)) % SBUF;
}

// ------------------------------------------------------------------ host side

// Check the flags both programs take, and resolve --chasers 0 = "every thread".
inline void check_loaded_chase_flags(const char* prog, Args* a) {
    if (a->cluster_size < 2 || a->cluster_size > 12) {
        fprintf(stderr, "%s: --cluster-size must be 2..12\n", prog);
        exit(1);
    }
    if (a->block_size < 32 || a->block_size > 1024 || a->block_size % 32) {
        fprintf(stderr, "%s: --block-size must be a multiple of 32, 32..1024\n", prog);
        exit(1);
    }
    if (a->chasers < 0 || a->chasers > a->block_size) {
        fprintf(stderr, "%s: --chasers must be 0..--block-size\n", prog);
        exit(1);
    }
    if (a->access == ACCESS_COALESCED && a->stride_bytes) {
        fprintf(stderr, "%s: --stride only applies to --access random\n", prog);
        exit(1);
    }
    if (a->chasers == 0) a->chasers = a->block_size;
}

// The chase buffer of --access, copied to the GPU: every block loads it into
// its shared memory.
inline unsigned* make_chase_buffer(const Args& a) {
    std::mt19937 rng(a.seed);
    std::vector<unsigned> hperm(SBUF);
    if (a.access == ACCESS_COALESCED)
        for (int i = 0; i < SBUF; i++) hperm[i] = (i + 32) % SBUF;   // one line per step
    else
        make_pattern(hperm, rng, a.stride_bytes);
    unsigned* dperm;
    CUDA_CHECK(cudaMalloc(&dperm, SBUF * sizeof(unsigned)));
    CUDA_CHECK(cudaMemcpy(dperm, hperm.data(), SBUF * sizeof(unsigned), cudaMemcpyHostToDevice));
    return dperm;
}

// stencil.cu — atomic throughput on a 2D stencil with a halo exchange (push).
//
// THE QUESTION
//   atomic-latency.cu times one atomic alone. A partitioned graph or grid
//   computation looks different: every block owns a piece, updates mostly its
//   own piece and pushes a little to its neighbours. How fast is that, when
//   the neighbours' updates go straight into their shared memory (DSMEM),
//   against everything in global memory, or against the pre-Hopper way of
//   collecting the halo in global memory and folding it in after a barrier?
//
// THE PATTERN
//   One cluster of --cluster-size blocks (required; the largest is 12 on
//   GB10, 16 on H200), an R x C grid of ranks: rank r sits at
//   (row = r / C, col = r % C). The grids: 8 = 2 x 4, 9 = 3 x 3, 10 = 2 x 5,
//   12 = 3 x 4, 14 = 2 x 7, 15 = 3 x 5, 16 = 4 x 4; any other size is refused.
//   The boundaries are periodic (a torus):
//       north ((row + R - 1) % R) * C + col     south ((row + 1) % R) * C + col
//       west  row * C + (col + C - 1) % C       east  row * C + (col + 1) % C
//   (3 x 4, rank 0: N 8, S 4, W 3, E 1). With 2 rows N and S are the same
//   rank, with 2 columns W and E: it receives my top edge into its bottom row
//   and my bottom edge into its top row. Every rank works, every rank is a target.
//   Every block owns a T x T tile of unsigned cells (--tile 8 | 16 | 32 | 64;
//   64 x 64 = 4096 words = SBUF).
//
//   One PASS: every cell pushes one atomic to each of its 4 neighbour cells,
//   so every cell receives exactly 4. A neighbour inside the tile is in my own
//   memory; a neighbour across the tile edge is the mirrored cell of the
//   adjacent rank (my column T-1 -> the east rank's column 0, my row 0 -> the
//   north rank's row T-1, ...). Per block and pass: 4 T (T - 1) local atomics
//   and 4 T remote ones, a remote fraction of 1 / T.
//
//   The 4 directions are 4 separate sweeps (all N, then S, W, E): within a
//   sweep every target cell is hit once, so the lanes of a warp never
//   collide. A warp takes 32 consecutive cells of the sweep: consecutive words
//   of a row, no bank conflicts, except on the W and E edges, which are
//   columns: their cells are T words apart.
//
// THE OPERATIONS (--op), with d = 0, 1, 2, 3 for N, S, W, E
//   add   atomicAdd(cell, 1)
//   or    atomicOr(cell, 1 << d)
//   cas   atomicCAS(cell, 0, d + 1): the first push claims the cell
//
// WHERE THE CELLS ARE (--memory)
//   dsmem           interior: my own shared memory; edges: the neighbour's
//                   shared memory, through map_shared_rank() (DSMEM)
//   global          the whole RT x CT grid is one array in global memory:
//                   every atomic, interior and edge, goes to L2. The same
//                   cluster launch, so only the memory differs
//   smem-gmem-halo  interior: my own shared memory; edges: a "mailbox" in
//                   global memory per (receiver, side). After a
//                   cluster.sync() every block takes its mailboxes
//                   (atomicExch to 0) and applies them to its own tile: the
//                   pre-Hopper way
//   smem-dsmem-halo the same mailboxes, in the RECEIVER's shared memory
//                   (T words per side after its tile), written through DSMEM.
//                   Its edge atomics are as contiguous as smem-gmem-halo's:
//                   in dsmem the W and E edges are columns of the
//                   neighbour's tile, the 32 lanes of a warp on 32 different
//                   rows, and that, not DSMEM itself, is what makes dsmem
//                   slow. smem-dsmem-halo against smem-gmem-halo is the fair
//                   DSMEM-versus-global comparison
//   --sync-every-pass 1 puts a cluster.sync() after every pass (a real
//   stencil; the halo modes fold their mailboxes after each); 0 runs the
//   passes back to back (pure atomic throughput; the halo modes fold once,
//   after the last pass, inside the timed part).
//
// LOCAL AND REMOTE ATOMICS IN SEPARATE LOOPS
//   As in atomic-latency.cu ("ONE KERNEL PER CASE"), the instruction depends on what
//   the compiler knows about the address. The interior loops index `buf`, the
//   block's __shared__ array, and compile to ATOMS; the edge loops use the 4
//   neighbour pointers from map_shared_rank(), computed before the clock
//   starts, and compile to the generic atomic. Choosing a pointer at run time
//   inside one loop would turn every atomic into the generic one. There is one
//   kernel per case (memory, operation, sync, tile), written out by hand, so
//   every sweep is a loop with constant bounds and one atomic in its body.
//   SASS (cuobjdump -sass, sm_121 and sm_90), what was seen:
//     dsmem           interior ATOMS (add of 1: ATOMS.POPC.INC.32, ATOMS.OR,
//                     ATOMS.CAS); edges the generic ATOM.E.ADD / .OR / .CAS
//     global          REDG.E.ADD / REDG.E.OR (the result is unused: the
//                     reduction form) and ATOMG.E.CAS, interior and edges
//     smem-gmem-halo  interior ATOMS; mailboxes REDG / ATOMG.E.CAS; the fold
//                     ATOMG.E.EXCH and ATOMS
//     smem-dsmem-halo interior ATOMS; mailboxes the generic ATOM.E.ADD / .CAS;
//                     the fold ATOMS.EXCH and ATOMS (the mailbox is mine)
//
// THE MEASUREMENT
//   --warmup x --steps untimed passes, a cluster.sync(), then --steps timed
//   passes, as atomic-latency.cu times its chains: every block records its start and end
//   (%globaltimer) and its cycles; the run is from the first start to the last
//   end. --reps launches, one CSV row each.
//   With large tiles the result also depends on details of the generated code: on
//   GB10 the same atomics with a few different instructions around them moved
//   it by up to 17% at T = 32 and 27% at T = 64 (T = 8 and 16: a few percent).
//   On an H200 SXM the same change moved T = 32 and 64 by less than 2%.
//
// CORRECTNESS
//   After every rep the host reads every cell: add = 4 x all passes, or =
//   0xF, cas = claimed by one of its 4 neighbours (1..4). Otherwise WRONG,
//   exit 1.
//
// Build: make stencil
// Run:   build/stencil --memory dsmem --op add --tile 64 --sync-every-pass 0 --cluster-size 12

#include <cooperative_groups.h>

#include "../common/args.cuh"      // Args, parse_args()
#include "../common/cluster.cuh"   // cluster_config(), allow_big_clusters()
#include "../common/gpu.cuh"       // CUDA_CHECK, SBUF, globaltimer()
#include "../common/output.cuh"    // print_header(), print_stats_line()

namespace cg = cooperative_groups;

// The R x C torus of ranks of one cluster.
struct Torus {
    int rows, cols;
    // The rank next to `rank` in direction `d`.
    __host__ __device__ __forceinline__ int neighbour(int rank, int d) const {
        const int row = rank / cols, col = rank % cols;
        if (d == 0) return ((row + rows - 1) % rows) * cols + col;   // N
        if (d == 1) return ((row + 1) % rows) * cols + col;          // S
        if (d == 2) return row * cols + (col + cols - 1) % cols;     // W
        return row * cols + (col + 1) % cols;                        // E
    }
};

// The torus of a cluster of `n` blocks, as close to square as the sizes
// allow; false if there is none.
static bool torus_of(int n, Torus* t) {
    const int shapes[][2] = {{2, 4}, {3, 3}, {2, 5}, {3, 4}, {2, 7}, {3, 5}, {4, 4}};
    for (const auto& s : shapes)
        if (s[0] * s[1] == n) { *t = {s[0], s[1]}; return true; }
    return false;
}

enum { OR, ADD, CAS };                               // --op
static const char* OP_NAME[] = {"or", "add", "cas"};
enum { DSMEM, GLOBAL, HALO, DSMEM_HALO };            // --memory
static const char* MEMORY_NAME[] = {"dsmem", "global", "smem-gmem-halo", "smem-dsmem-halo"};
enum { N, S, W, E };                                 // the four directions

// What one block measured.
struct BlockTime {
    long long cycles;
    unsigned long long start_ns, end_ns;   // %globaltimer: one clock for the whole GPU
};

// What every kernel gets.
struct Launch {
    unsigned* global;    // the whole grid (global) or the mailboxes (smem-gmem-halo)
    unsigned* dump;      // a copy of every tile, for the host check
    BlockTime* out;      // one per block
    int steps, warmup;
    Torus torus;
};

// ============================================================ device
//
// Everything is written out, one function per case, so that no choice is left
// inside the timed loops. Three levels:
//   the sweeps    interior_*, edges_*, mailboxes_*, fold_*: one per operation;
//   the cases     <memory>_<op>_sync and _nosync: a whole run, from the first
//                 word zeroed to the copy for the host;
//   the kernels   stencil_<memory>_<op>_<sync>_<T>: one line each, they give T
//                 to the case as a constant.
// All but the kernels are inlined, so T is a constant everywhere: the divisions
// by T become shifts and the loops have known bounds. With T, the operation or
// the memory chosen at run time, the timings came out up to 70% different.

// ---- the interior: 4 sweeps on `base`, my tile, whose rows are `stride` words apart.
//   N: rows 1..T-1 push into rows 0..T-2          S: rows 0..T-2 into rows 1..T-1
//   W: columns 1..T-1 push into columns 0..T-2    E: columns 0..T-2 into 1..T-1

__device__ __forceinline__ void interior_or(int T, unsigned* base, int stride) {
    for (int k = threadIdx.x; k < (T - 1) * T; k += blockDim.x)
        atomicOr(base + (k / T) * stride + k % T, 1u << N);
    for (int k = threadIdx.x; k < (T - 1) * T; k += blockDim.x)
        atomicOr(base + (k / T + 1) * stride + k % T, 1u << S);
    for (int k = threadIdx.x; k < T * (T - 1); k += blockDim.x)
        atomicOr(base + (k / (T - 1)) * stride + k % (T - 1), 1u << W);
    for (int k = threadIdx.x; k < T * (T - 1); k += blockDim.x)
        atomicOr(base + (k / (T - 1)) * stride + k % (T - 1) + 1, 1u << E);
}

__device__ __forceinline__ void interior_add(int T, unsigned* base, int stride) {
    for (int k = threadIdx.x; k < (T - 1) * T; k += blockDim.x)
        atomicAdd(base + (k / T) * stride + k % T, 1u);
    for (int k = threadIdx.x; k < (T - 1) * T; k += blockDim.x)
        atomicAdd(base + (k / T + 1) * stride + k % T, 1u);
    for (int k = threadIdx.x; k < T * (T - 1); k += blockDim.x)
        atomicAdd(base + (k / (T - 1)) * stride + k % (T - 1), 1u);
    for (int k = threadIdx.x; k < T * (T - 1); k += blockDim.x)
        atomicAdd(base + (k / (T - 1)) * stride + k % (T - 1) + 1, 1u);
}

__device__ __forceinline__ void interior_cas(int T, unsigned* base, int stride) {
    for (int k = threadIdx.x; k < (T - 1) * T; k += blockDim.x)
        atomicCAS(base + (k / T) * stride + k % T, 0u, N + 1u);
    for (int k = threadIdx.x; k < (T - 1) * T; k += blockDim.x)
        atomicCAS(base + (k / T + 1) * stride + k % T, 0u, S + 1u);
    for (int k = threadIdx.x; k < T * (T - 1); k += blockDim.x)
        atomicCAS(base + (k / (T - 1)) * stride + k % (T - 1), 0u, W + 1u);
    for (int k = threadIdx.x; k < T * (T - 1); k += blockDim.x)
        atomicCAS(base + (k / (T - 1)) * stride + k % (T - 1) + 1, 0u, E + 1u);
}

// ---- the edges into the neighbours' tiles: nb[d] is the neighbour's tile in
// direction d. My row 0 -> north's row T-1, my row T-1 -> south's row 0, my
// column 0 -> west's column T-1, my column T-1 -> east's column 0.

__device__ __forceinline__ void edges_or(int T, unsigned* const* nb, int stride) {
    for (int k = threadIdx.x; k < T; k += blockDim.x) atomicOr(nb[N] + (T - 1) * stride + k, 1u << N);
    for (int k = threadIdx.x; k < T; k += blockDim.x) atomicOr(nb[S] + k, 1u << S);
    for (int k = threadIdx.x; k < T; k += blockDim.x) atomicOr(nb[W] + k * stride + T - 1, 1u << W);
    for (int k = threadIdx.x; k < T; k += blockDim.x) atomicOr(nb[E] + k * stride, 1u << E);
}

__device__ __forceinline__ void edges_add(int T, unsigned* const* nb, int stride) {
    for (int k = threadIdx.x; k < T; k += blockDim.x) atomicAdd(nb[N] + (T - 1) * stride + k, 1u);
    for (int k = threadIdx.x; k < T; k += blockDim.x) atomicAdd(nb[S] + k, 1u);
    for (int k = threadIdx.x; k < T; k += blockDim.x) atomicAdd(nb[W] + k * stride + T - 1, 1u);
    for (int k = threadIdx.x; k < T; k += blockDim.x) atomicAdd(nb[E] + k * stride, 1u);
}

__device__ __forceinline__ void edges_cas(int T, unsigned* const* nb, int stride) {
    for (int k = threadIdx.x; k < T; k += blockDim.x) atomicCAS(nb[N] + (T - 1) * stride + k, 0u, N + 1u);
    for (int k = threadIdx.x; k < T; k += blockDim.x) atomicCAS(nb[S] + k, 0u, S + 1u);
    for (int k = threadIdx.x; k < T; k += blockDim.x) atomicCAS(nb[W] + k * stride + T - 1, 0u, W + 1u);
    for (int k = threadIdx.x; k < T; k += blockDim.x) atomicCAS(nb[E] + k * stride, 0u, E + 1u);
}

// ---- the halo modes: the edges into the receivers' mailboxes, T words per
// (receiver, side). mb[d] is the mailbox where my neighbour in direction d
// collects what is pushed in direction d.

__device__ __forceinline__ void mailboxes_or(int T, unsigned* const* mb) {
    for (int k = threadIdx.x; k < T; k += blockDim.x) atomicOr(mb[N] + k, 1u << N);
    for (int k = threadIdx.x; k < T; k += blockDim.x) atomicOr(mb[S] + k, 1u << S);
    for (int k = threadIdx.x; k < T; k += blockDim.x) atomicOr(mb[W] + k, 1u << W);
    for (int k = threadIdx.x; k < T; k += blockDim.x) atomicOr(mb[E] + k, 1u << E);
}

__device__ __forceinline__ void mailboxes_add(int T, unsigned* const* mb) {
    for (int k = threadIdx.x; k < T; k += blockDim.x) atomicAdd(mb[N] + k, 1u);
    for (int k = threadIdx.x; k < T; k += blockDim.x) atomicAdd(mb[S] + k, 1u);
    for (int k = threadIdx.x; k < T; k += blockDim.x) atomicAdd(mb[W] + k, 1u);
    for (int k = threadIdx.x; k < T; k += blockDim.x) atomicAdd(mb[E] + k, 1u);
}

__device__ __forceinline__ void mailboxes_cas(int T, unsigned* const* mb) {
    for (int k = threadIdx.x; k < T; k += blockDim.x) atomicCAS(mb[N] + k, 0u, N + 1u);
    for (int k = threadIdx.x; k < T; k += blockDim.x) atomicCAS(mb[S] + k, 0u, S + 1u);
    for (int k = threadIdx.x; k < T; k += blockDim.x) atomicCAS(mb[W] + k, 0u, W + 1u);
    for (int k = threadIdx.x; k < T; k += blockDim.x) atomicCAS(mb[E] + k, 0u, E + 1u);
}

// ---- the halo modes: after a cluster.sync(), take my 4 mailboxes (atomicExch
// to 0) and apply them to my tile. Side N (pushed northwards by my south
// neighbour) lands in my row T-1, side S in row 0, side W in column T-1, side E
// in column 0. `mine` is in global memory (smem-gmem-halo) or in my shared
// memory (smem-dsmem-halo).

__device__ __forceinline__ void fold_or(int T, unsigned* buf, unsigned* mine) {
    cg::this_cluster().sync();
    for (int k = threadIdx.x; k < T; k += blockDim.x) {
        atomicOr(buf + (T - 1) * T + k, atomicExch(mine + N * T + k, 0u));
        atomicOr(buf + k, atomicExch(mine + S * T + k, 0u));
        atomicOr(buf + k * T + T - 1, atomicExch(mine + W * T + k, 0u));
        atomicOr(buf + k * T, atomicExch(mine + E * T + k, 0u));
    }
}

__device__ __forceinline__ void fold_add(int T, unsigned* buf, unsigned* mine) {
    cg::this_cluster().sync();
    for (int k = threadIdx.x; k < T; k += blockDim.x) {
        atomicAdd(buf + (T - 1) * T + k, atomicExch(mine + N * T + k, 0u));
        atomicAdd(buf + k, atomicExch(mine + S * T + k, 0u));
        atomicAdd(buf + k * T + T - 1, atomicExch(mine + W * T + k, 0u));
        atomicAdd(buf + k * T, atomicExch(mine + E * T + k, 0u));
    }
}

__device__ __forceinline__ void fold_cas(int T, unsigned* buf, unsigned* mine) {
    cg::this_cluster().sync();
    for (int k = threadIdx.x; k < T; k += blockDim.x) {
        const unsigned n = atomicExch(mine + N * T + k, 0u);
        if (n) atomicCAS(buf + (T - 1) * T + k, 0u, n);   // 0: nobody pushed here
        const unsigned s = atomicExch(mine + S * T + k, 0u);
        if (s) atomicCAS(buf + k, 0u, s);
        const unsigned w = atomicExch(mine + W * T + k, 0u);
        if (w) atomicCAS(buf + k * T + T - 1, 0u, w);
        const unsigned e = atomicExch(mine + E * T + k, 0u);
        if (e) atomicCAS(buf + k * T, 0u, e);
    }
}

// ---- before and after the passes, the same in every case

// Zero my tile, and nobody starts before everybody has.
__device__ __forceinline__ void zero_tile(int T, unsigned* buf) {
    for (int i = threadIdx.x; i < T * T; i += blockDim.x) buf[i] = 0;
    cg::this_cluster().sync();
}

// The block is done when its slowest thread is; thread 0 records the time. When
// every atomic of every block has landed, every block copies its tile for the
// host check.
__device__ __forceinline__ void finish(int T, const unsigned* buf, long long c0,
                                       unsigned long long t0, const Launch& a) {
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = (int)cluster.block_rank();
    __syncthreads();
    if (threadIdx.x == 0) {
        a.out[rank].cycles = clock64() - c0;
        a.out[rank].start_ns = t0;
        a.out[rank].end_ns = globaltimer();
    }
    cluster.sync();
    for (int i = threadIdx.x; i < T * T; i += blockDim.x) a.dump[rank * T * T + i] = buf[i];
}

// ======== dsmem: the interior on my shared tile (ATOMS), the edges on the
// neighbours' shared tiles through DSMEM.

__device__ __forceinline__ void dsmem_or_nosync(int T, const Launch& a) {
    __shared__ unsigned buf[SBUF];
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = (int)cluster.block_rank();
    unsigned* nb[4];
    for (int d = 0; d < 4; d++) nb[d] = cluster.map_shared_rank(buf, a.torus.neighbour(rank, d));
    zero_tile(T, buf);
    for (int s = 0; s < a.warmup * a.steps; s++) {
        interior_or(T, buf, T);
        edges_or(T, nb, T);
    }
    cluster.sync();   // everybody starts together
    const long long c0 = clock64();
    const unsigned long long t0 = globaltimer();
    for (int s = 0; s < a.steps; s++) {
        interior_or(T, buf, T);
        edges_or(T, nb, T);
    }
    finish(T, buf, c0, t0, a);
}

__device__ __forceinline__ void dsmem_or_sync(int T, const Launch& a) {
    __shared__ unsigned buf[SBUF];
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = (int)cluster.block_rank();
    unsigned* nb[4];
    for (int d = 0; d < 4; d++) nb[d] = cluster.map_shared_rank(buf, a.torus.neighbour(rank, d));
    zero_tile(T, buf);
    for (int s = 0; s < a.warmup * a.steps; s++) {
        interior_or(T, buf, T);
        edges_or(T, nb, T);
        cluster.sync();
    }
    cluster.sync();   // everybody starts together
    const long long c0 = clock64();
    const unsigned long long t0 = globaltimer();
    for (int s = 0; s < a.steps; s++) {
        interior_or(T, buf, T);
        edges_or(T, nb, T);
        cluster.sync();
    }
    finish(T, buf, c0, t0, a);
}

__device__ __forceinline__ void dsmem_add_nosync(int T, const Launch& a) {
    __shared__ unsigned buf[SBUF];
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = (int)cluster.block_rank();
    unsigned* nb[4];
    for (int d = 0; d < 4; d++) nb[d] = cluster.map_shared_rank(buf, a.torus.neighbour(rank, d));
    zero_tile(T, buf);
    for (int s = 0; s < a.warmup * a.steps; s++) {
        interior_add(T, buf, T);
        edges_add(T, nb, T);
    }
    cluster.sync();   // everybody starts together
    const long long c0 = clock64();
    const unsigned long long t0 = globaltimer();
    for (int s = 0; s < a.steps; s++) {
        interior_add(T, buf, T);
        edges_add(T, nb, T);
    }
    finish(T, buf, c0, t0, a);
}

__device__ __forceinline__ void dsmem_add_sync(int T, const Launch& a) {
    __shared__ unsigned buf[SBUF];
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = (int)cluster.block_rank();
    unsigned* nb[4];
    for (int d = 0; d < 4; d++) nb[d] = cluster.map_shared_rank(buf, a.torus.neighbour(rank, d));
    zero_tile(T, buf);
    for (int s = 0; s < a.warmup * a.steps; s++) {
        interior_add(T, buf, T);
        edges_add(T, nb, T);
        cluster.sync();
    }
    cluster.sync();   // everybody starts together
    const long long c0 = clock64();
    const unsigned long long t0 = globaltimer();
    for (int s = 0; s < a.steps; s++) {
        interior_add(T, buf, T);
        edges_add(T, nb, T);
        cluster.sync();
    }
    finish(T, buf, c0, t0, a);
}

__device__ __forceinline__ void dsmem_cas_nosync(int T, const Launch& a) {
    __shared__ unsigned buf[SBUF];
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = (int)cluster.block_rank();
    unsigned* nb[4];
    for (int d = 0; d < 4; d++) nb[d] = cluster.map_shared_rank(buf, a.torus.neighbour(rank, d));
    zero_tile(T, buf);
    for (int s = 0; s < a.warmup * a.steps; s++) {
        interior_cas(T, buf, T);
        edges_cas(T, nb, T);
    }
    cluster.sync();   // everybody starts together
    const long long c0 = clock64();
    const unsigned long long t0 = globaltimer();
    for (int s = 0; s < a.steps; s++) {
        interior_cas(T, buf, T);
        edges_cas(T, nb, T);
    }
    finish(T, buf, c0, t0, a);
}

__device__ __forceinline__ void dsmem_cas_sync(int T, const Launch& a) {
    __shared__ unsigned buf[SBUF];
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = (int)cluster.block_rank();
    unsigned* nb[4];
    for (int d = 0; d < 4; d++) nb[d] = cluster.map_shared_rank(buf, a.torus.neighbour(rank, d));
    zero_tile(T, buf);
    for (int s = 0; s < a.warmup * a.steps; s++) {
        interior_cas(T, buf, T);
        edges_cas(T, nb, T);
        cluster.sync();
    }
    cluster.sync();   // everybody starts together
    const long long c0 = clock64();
    const unsigned long long t0 = globaltimer();
    for (int s = 0; s < a.steps; s++) {
        interior_cas(T, buf, T);
        edges_cas(T, nb, T);
        cluster.sync();
    }
    finish(T, buf, c0, t0, a);
}

// ======== global: the RT x CT grid in global memory. The tile of rank r starts at
// (row * T, col * T), the rows are CT words apart. Every atomic goes to L2.

__device__ __forceinline__ void global_or_nosync(int T, const Launch& a) {
    __shared__ unsigned buf[SBUF];   // unused: it stays zero, and the host checks that
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = (int)cluster.block_rank();
    const int cols = a.torus.cols, stride = cols * T;
    unsigned* mine = a.global + (rank / cols) * T * stride + (rank % cols) * T;
    unsigned* nb[4];
    for (int d = 0; d < 4; d++) {
        const int n = a.torus.neighbour(rank, d);
        nb[d] = a.global + (n / cols) * T * stride + (n % cols) * T;
    }
    zero_tile(T, buf);
    for (int s = 0; s < a.warmup * a.steps; s++) {
        interior_or(T, mine, stride);
        edges_or(T, nb, stride);
    }
    cluster.sync();   // everybody starts together
    const long long c0 = clock64();
    const unsigned long long t0 = globaltimer();
    for (int s = 0; s < a.steps; s++) {
        interior_or(T, mine, stride);
        edges_or(T, nb, stride);
    }
    finish(T, buf, c0, t0, a);
}

__device__ __forceinline__ void global_or_sync(int T, const Launch& a) {
    __shared__ unsigned buf[SBUF];   // unused: it stays zero, and the host checks that
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = (int)cluster.block_rank();
    const int cols = a.torus.cols, stride = cols * T;
    unsigned* mine = a.global + (rank / cols) * T * stride + (rank % cols) * T;
    unsigned* nb[4];
    for (int d = 0; d < 4; d++) {
        const int n = a.torus.neighbour(rank, d);
        nb[d] = a.global + (n / cols) * T * stride + (n % cols) * T;
    }
    zero_tile(T, buf);
    for (int s = 0; s < a.warmup * a.steps; s++) {
        interior_or(T, mine, stride);
        edges_or(T, nb, stride);
        cluster.sync();
    }
    cluster.sync();   // everybody starts together
    const long long c0 = clock64();
    const unsigned long long t0 = globaltimer();
    for (int s = 0; s < a.steps; s++) {
        interior_or(T, mine, stride);
        edges_or(T, nb, stride);
        cluster.sync();
    }
    finish(T, buf, c0, t0, a);
}

__device__ __forceinline__ void global_add_nosync(int T, const Launch& a) {
    __shared__ unsigned buf[SBUF];   // unused: it stays zero, and the host checks that
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = (int)cluster.block_rank();
    const int cols = a.torus.cols, stride = cols * T;
    unsigned* mine = a.global + (rank / cols) * T * stride + (rank % cols) * T;
    unsigned* nb[4];
    for (int d = 0; d < 4; d++) {
        const int n = a.torus.neighbour(rank, d);
        nb[d] = a.global + (n / cols) * T * stride + (n % cols) * T;
    }
    zero_tile(T, buf);
    for (int s = 0; s < a.warmup * a.steps; s++) {
        interior_add(T, mine, stride);
        edges_add(T, nb, stride);
    }
    cluster.sync();   // everybody starts together
    const long long c0 = clock64();
    const unsigned long long t0 = globaltimer();
    for (int s = 0; s < a.steps; s++) {
        interior_add(T, mine, stride);
        edges_add(T, nb, stride);
    }
    finish(T, buf, c0, t0, a);
}

__device__ __forceinline__ void global_add_sync(int T, const Launch& a) {
    __shared__ unsigned buf[SBUF];   // unused: it stays zero, and the host checks that
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = (int)cluster.block_rank();
    const int cols = a.torus.cols, stride = cols * T;
    unsigned* mine = a.global + (rank / cols) * T * stride + (rank % cols) * T;
    unsigned* nb[4];
    for (int d = 0; d < 4; d++) {
        const int n = a.torus.neighbour(rank, d);
        nb[d] = a.global + (n / cols) * T * stride + (n % cols) * T;
    }
    zero_tile(T, buf);
    for (int s = 0; s < a.warmup * a.steps; s++) {
        interior_add(T, mine, stride);
        edges_add(T, nb, stride);
        cluster.sync();
    }
    cluster.sync();   // everybody starts together
    const long long c0 = clock64();
    const unsigned long long t0 = globaltimer();
    for (int s = 0; s < a.steps; s++) {
        interior_add(T, mine, stride);
        edges_add(T, nb, stride);
        cluster.sync();
    }
    finish(T, buf, c0, t0, a);
}

__device__ __forceinline__ void global_cas_nosync(int T, const Launch& a) {
    __shared__ unsigned buf[SBUF];   // unused: it stays zero, and the host checks that
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = (int)cluster.block_rank();
    const int cols = a.torus.cols, stride = cols * T;
    unsigned* mine = a.global + (rank / cols) * T * stride + (rank % cols) * T;
    unsigned* nb[4];
    for (int d = 0; d < 4; d++) {
        const int n = a.torus.neighbour(rank, d);
        nb[d] = a.global + (n / cols) * T * stride + (n % cols) * T;
    }
    zero_tile(T, buf);
    for (int s = 0; s < a.warmup * a.steps; s++) {
        interior_cas(T, mine, stride);
        edges_cas(T, nb, stride);
    }
    cluster.sync();   // everybody starts together
    const long long c0 = clock64();
    const unsigned long long t0 = globaltimer();
    for (int s = 0; s < a.steps; s++) {
        interior_cas(T, mine, stride);
        edges_cas(T, nb, stride);
    }
    finish(T, buf, c0, t0, a);
}

__device__ __forceinline__ void global_cas_sync(int T, const Launch& a) {
    __shared__ unsigned buf[SBUF];   // unused: it stays zero, and the host checks that
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = (int)cluster.block_rank();
    const int cols = a.torus.cols, stride = cols * T;
    unsigned* mine = a.global + (rank / cols) * T * stride + (rank % cols) * T;
    unsigned* nb[4];
    for (int d = 0; d < 4; d++) {
        const int n = a.torus.neighbour(rank, d);
        nb[d] = a.global + (n / cols) * T * stride + (n % cols) * T;
    }
    zero_tile(T, buf);
    for (int s = 0; s < a.warmup * a.steps; s++) {
        interior_cas(T, mine, stride);
        edges_cas(T, nb, stride);
        cluster.sync();
    }
    cluster.sync();   // everybody starts together
    const long long c0 = clock64();
    const unsigned long long t0 = globaltimer();
    for (int s = 0; s < a.steps; s++) {
        interior_cas(T, mine, stride);
        edges_cas(T, nb, stride);
        cluster.sync();
    }
    finish(T, buf, c0, t0, a);
}

// ======== smem-gmem-halo: the interior on my shared tile (ATOMS), the edges into
// the receivers' mailboxes in global memory: [(receiver * 4 + side) * T + k].

__device__ __forceinline__ void gmem_halo_or_nosync(int T, const Launch& a) {
    __shared__ unsigned buf[SBUF];
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = (int)cluster.block_rank();
    unsigned* mb[4];
    for (int d = 0; d < 4; d++) mb[d] = a.global + (a.torus.neighbour(rank, d) * 4 + d) * T;
    unsigned* mine = a.global + rank * 4 * T;
    zero_tile(T, buf);
    for (int s = 0; s < a.warmup * a.steps; s++) {
        interior_or(T, buf, T);
        mailboxes_or(T, mb);
    }
    fold_or(T, buf, mine);
    cluster.sync();   // everybody starts together
    const long long c0 = clock64();
    const unsigned long long t0 = globaltimer();
    for (int s = 0; s < a.steps; s++) {
        interior_or(T, buf, T);
        mailboxes_or(T, mb);
    }
    fold_or(T, buf, mine);
    finish(T, buf, c0, t0, a);
}

__device__ __forceinline__ void gmem_halo_or_sync(int T, const Launch& a) {
    __shared__ unsigned buf[SBUF];
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = (int)cluster.block_rank();
    unsigned* mb[4];
    for (int d = 0; d < 4; d++) mb[d] = a.global + (a.torus.neighbour(rank, d) * 4 + d) * T;
    unsigned* mine = a.global + rank * 4 * T;
    zero_tile(T, buf);
    for (int s = 0; s < a.warmup * a.steps; s++) {
        interior_or(T, buf, T);
        mailboxes_or(T, mb);
        fold_or(T, buf, mine);
    }
    cluster.sync();   // everybody starts together
    const long long c0 = clock64();
    const unsigned long long t0 = globaltimer();
    for (int s = 0; s < a.steps; s++) {
        interior_or(T, buf, T);
        mailboxes_or(T, mb);
        fold_or(T, buf, mine);
    }
    finish(T, buf, c0, t0, a);
}

__device__ __forceinline__ void gmem_halo_add_nosync(int T, const Launch& a) {
    __shared__ unsigned buf[SBUF];
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = (int)cluster.block_rank();
    unsigned* mb[4];
    for (int d = 0; d < 4; d++) mb[d] = a.global + (a.torus.neighbour(rank, d) * 4 + d) * T;
    unsigned* mine = a.global + rank * 4 * T;
    zero_tile(T, buf);
    for (int s = 0; s < a.warmup * a.steps; s++) {
        interior_add(T, buf, T);
        mailboxes_add(T, mb);
    }
    fold_add(T, buf, mine);
    cluster.sync();   // everybody starts together
    const long long c0 = clock64();
    const unsigned long long t0 = globaltimer();
    for (int s = 0; s < a.steps; s++) {
        interior_add(T, buf, T);
        mailboxes_add(T, mb);
    }
    fold_add(T, buf, mine);
    finish(T, buf, c0, t0, a);
}

__device__ __forceinline__ void gmem_halo_add_sync(int T, const Launch& a) {
    __shared__ unsigned buf[SBUF];
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = (int)cluster.block_rank();
    unsigned* mb[4];
    for (int d = 0; d < 4; d++) mb[d] = a.global + (a.torus.neighbour(rank, d) * 4 + d) * T;
    unsigned* mine = a.global + rank * 4 * T;
    zero_tile(T, buf);
    for (int s = 0; s < a.warmup * a.steps; s++) {
        interior_add(T, buf, T);
        mailboxes_add(T, mb);
        fold_add(T, buf, mine);
    }
    cluster.sync();   // everybody starts together
    const long long c0 = clock64();
    const unsigned long long t0 = globaltimer();
    for (int s = 0; s < a.steps; s++) {
        interior_add(T, buf, T);
        mailboxes_add(T, mb);
        fold_add(T, buf, mine);
    }
    finish(T, buf, c0, t0, a);
}

__device__ __forceinline__ void gmem_halo_cas_nosync(int T, const Launch& a) {
    __shared__ unsigned buf[SBUF];
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = (int)cluster.block_rank();
    unsigned* mb[4];
    for (int d = 0; d < 4; d++) mb[d] = a.global + (a.torus.neighbour(rank, d) * 4 + d) * T;
    unsigned* mine = a.global + rank * 4 * T;
    zero_tile(T, buf);
    for (int s = 0; s < a.warmup * a.steps; s++) {
        interior_cas(T, buf, T);
        mailboxes_cas(T, mb);
    }
    fold_cas(T, buf, mine);
    cluster.sync();   // everybody starts together
    const long long c0 = clock64();
    const unsigned long long t0 = globaltimer();
    for (int s = 0; s < a.steps; s++) {
        interior_cas(T, buf, T);
        mailboxes_cas(T, mb);
    }
    fold_cas(T, buf, mine);
    finish(T, buf, c0, t0, a);
}

__device__ __forceinline__ void gmem_halo_cas_sync(int T, const Launch& a) {
    __shared__ unsigned buf[SBUF];
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = (int)cluster.block_rank();
    unsigned* mb[4];
    for (int d = 0; d < 4; d++) mb[d] = a.global + (a.torus.neighbour(rank, d) * 4 + d) * T;
    unsigned* mine = a.global + rank * 4 * T;
    zero_tile(T, buf);
    for (int s = 0; s < a.warmup * a.steps; s++) {
        interior_cas(T, buf, T);
        mailboxes_cas(T, mb);
        fold_cas(T, buf, mine);
    }
    cluster.sync();   // everybody starts together
    const long long c0 = clock64();
    const unsigned long long t0 = globaltimer();
    for (int s = 0; s < a.steps; s++) {
        interior_cas(T, buf, T);
        mailboxes_cas(T, mb);
        fold_cas(T, buf, mine);
    }
    finish(T, buf, c0, t0, a);
}

// ======== smem-dsmem-halo: the interior on my shared tile (ATOMS), the edges into
// the receivers' mailboxes in THEIR shared memory (DSMEM): [side * T + k].

__device__ __forceinline__ void dsmem_halo_or_nosync(int T, const Launch& a) {
    __shared__ unsigned buf[SBUF];
    __shared__ unsigned box[4 * 64];   // my mailboxes: 4 sides x at most 64 cells
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = (int)cluster.block_rank();
    unsigned* mb[4];
    for (int d = 0; d < 4; d++) mb[d] = cluster.map_shared_rank(box, a.torus.neighbour(rank, d)) + d * T;
    for (int i = threadIdx.x; i < 4 * T; i += blockDim.x) box[i] = 0;
    zero_tile(T, buf);   // its cluster.sync() also covers the mailboxes
    for (int s = 0; s < a.warmup * a.steps; s++) {
        interior_or(T, buf, T);
        mailboxes_or(T, mb);
    }
    fold_or(T, buf, box);
    cluster.sync();   // everybody starts together
    const long long c0 = clock64();
    const unsigned long long t0 = globaltimer();
    for (int s = 0; s < a.steps; s++) {
        interior_or(T, buf, T);
        mailboxes_or(T, mb);
    }
    fold_or(T, buf, box);
    finish(T, buf, c0, t0, a);
}

__device__ __forceinline__ void dsmem_halo_or_sync(int T, const Launch& a) {
    __shared__ unsigned buf[SBUF];
    __shared__ unsigned box[4 * 64];   // my mailboxes: 4 sides x at most 64 cells
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = (int)cluster.block_rank();
    unsigned* mb[4];
    for (int d = 0; d < 4; d++) mb[d] = cluster.map_shared_rank(box, a.torus.neighbour(rank, d)) + d * T;
    for (int i = threadIdx.x; i < 4 * T; i += blockDim.x) box[i] = 0;
    zero_tile(T, buf);   // its cluster.sync() also covers the mailboxes
    for (int s = 0; s < a.warmup * a.steps; s++) {
        interior_or(T, buf, T);
        mailboxes_or(T, mb);
        fold_or(T, buf, box);
    }
    cluster.sync();   // everybody starts together
    const long long c0 = clock64();
    const unsigned long long t0 = globaltimer();
    for (int s = 0; s < a.steps; s++) {
        interior_or(T, buf, T);
        mailboxes_or(T, mb);
        fold_or(T, buf, box);
    }
    finish(T, buf, c0, t0, a);
}

__device__ __forceinline__ void dsmem_halo_add_nosync(int T, const Launch& a) {
    __shared__ unsigned buf[SBUF];
    __shared__ unsigned box[4 * 64];   // my mailboxes: 4 sides x at most 64 cells
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = (int)cluster.block_rank();
    unsigned* mb[4];
    for (int d = 0; d < 4; d++) mb[d] = cluster.map_shared_rank(box, a.torus.neighbour(rank, d)) + d * T;
    for (int i = threadIdx.x; i < 4 * T; i += blockDim.x) box[i] = 0;
    zero_tile(T, buf);   // its cluster.sync() also covers the mailboxes
    for (int s = 0; s < a.warmup * a.steps; s++) {
        interior_add(T, buf, T);
        mailboxes_add(T, mb);
    }
    fold_add(T, buf, box);
    cluster.sync();   // everybody starts together
    const long long c0 = clock64();
    const unsigned long long t0 = globaltimer();
    for (int s = 0; s < a.steps; s++) {
        interior_add(T, buf, T);
        mailboxes_add(T, mb);
    }
    fold_add(T, buf, box);
    finish(T, buf, c0, t0, a);
}

__device__ __forceinline__ void dsmem_halo_add_sync(int T, const Launch& a) {
    __shared__ unsigned buf[SBUF];
    __shared__ unsigned box[4 * 64];   // my mailboxes: 4 sides x at most 64 cells
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = (int)cluster.block_rank();
    unsigned* mb[4];
    for (int d = 0; d < 4; d++) mb[d] = cluster.map_shared_rank(box, a.torus.neighbour(rank, d)) + d * T;
    for (int i = threadIdx.x; i < 4 * T; i += blockDim.x) box[i] = 0;
    zero_tile(T, buf);   // its cluster.sync() also covers the mailboxes
    for (int s = 0; s < a.warmup * a.steps; s++) {
        interior_add(T, buf, T);
        mailboxes_add(T, mb);
        fold_add(T, buf, box);
    }
    cluster.sync();   // everybody starts together
    const long long c0 = clock64();
    const unsigned long long t0 = globaltimer();
    for (int s = 0; s < a.steps; s++) {
        interior_add(T, buf, T);
        mailboxes_add(T, mb);
        fold_add(T, buf, box);
    }
    finish(T, buf, c0, t0, a);
}

__device__ __forceinline__ void dsmem_halo_cas_nosync(int T, const Launch& a) {
    __shared__ unsigned buf[SBUF];
    __shared__ unsigned box[4 * 64];   // my mailboxes: 4 sides x at most 64 cells
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = (int)cluster.block_rank();
    unsigned* mb[4];
    for (int d = 0; d < 4; d++) mb[d] = cluster.map_shared_rank(box, a.torus.neighbour(rank, d)) + d * T;
    for (int i = threadIdx.x; i < 4 * T; i += blockDim.x) box[i] = 0;
    zero_tile(T, buf);   // its cluster.sync() also covers the mailboxes
    for (int s = 0; s < a.warmup * a.steps; s++) {
        interior_cas(T, buf, T);
        mailboxes_cas(T, mb);
    }
    fold_cas(T, buf, box);
    cluster.sync();   // everybody starts together
    const long long c0 = clock64();
    const unsigned long long t0 = globaltimer();
    for (int s = 0; s < a.steps; s++) {
        interior_cas(T, buf, T);
        mailboxes_cas(T, mb);
    }
    fold_cas(T, buf, box);
    finish(T, buf, c0, t0, a);
}

__device__ __forceinline__ void dsmem_halo_cas_sync(int T, const Launch& a) {
    __shared__ unsigned buf[SBUF];
    __shared__ unsigned box[4 * 64];   // my mailboxes: 4 sides x at most 64 cells
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = (int)cluster.block_rank();
    unsigned* mb[4];
    for (int d = 0; d < 4; d++) mb[d] = cluster.map_shared_rank(box, a.torus.neighbour(rank, d)) + d * T;
    for (int i = threadIdx.x; i < 4 * T; i += blockDim.x) box[i] = 0;
    zero_tile(T, buf);   // its cluster.sync() also covers the mailboxes
    for (int s = 0; s < a.warmup * a.steps; s++) {
        interior_cas(T, buf, T);
        mailboxes_cas(T, mb);
        fold_cas(T, buf, box);
    }
    cluster.sync();   // everybody starts together
    const long long c0 = clock64();
    const unsigned long long t0 = globaltimer();
    for (int s = 0; s < a.steps; s++) {
        interior_cas(T, buf, T);
        mailboxes_cas(T, mb);
        fold_cas(T, buf, box);
    }
    finish(T, buf, c0, t0, a);
}

// ======== the kernels: one per case, T written as a constant.

__global__ void stencil_dsmem_or_nosync_8(Launch a) { dsmem_or_nosync(8, a); }
__global__ void stencil_dsmem_or_nosync_16(Launch a) { dsmem_or_nosync(16, a); }
__global__ void stencil_dsmem_or_nosync_32(Launch a) { dsmem_or_nosync(32, a); }
__global__ void stencil_dsmem_or_nosync_64(Launch a) { dsmem_or_nosync(64, a); }
__global__ void stencil_dsmem_or_sync_8(Launch a) { dsmem_or_sync(8, a); }
__global__ void stencil_dsmem_or_sync_16(Launch a) { dsmem_or_sync(16, a); }
__global__ void stencil_dsmem_or_sync_32(Launch a) { dsmem_or_sync(32, a); }
__global__ void stencil_dsmem_or_sync_64(Launch a) { dsmem_or_sync(64, a); }

__global__ void stencil_dsmem_add_nosync_8(Launch a) { dsmem_add_nosync(8, a); }
__global__ void stencil_dsmem_add_nosync_16(Launch a) { dsmem_add_nosync(16, a); }
__global__ void stencil_dsmem_add_nosync_32(Launch a) { dsmem_add_nosync(32, a); }
__global__ void stencil_dsmem_add_nosync_64(Launch a) { dsmem_add_nosync(64, a); }
__global__ void stencil_dsmem_add_sync_8(Launch a) { dsmem_add_sync(8, a); }
__global__ void stencil_dsmem_add_sync_16(Launch a) { dsmem_add_sync(16, a); }
__global__ void stencil_dsmem_add_sync_32(Launch a) { dsmem_add_sync(32, a); }
__global__ void stencil_dsmem_add_sync_64(Launch a) { dsmem_add_sync(64, a); }

__global__ void stencil_dsmem_cas_nosync_8(Launch a) { dsmem_cas_nosync(8, a); }
__global__ void stencil_dsmem_cas_nosync_16(Launch a) { dsmem_cas_nosync(16, a); }
__global__ void stencil_dsmem_cas_nosync_32(Launch a) { dsmem_cas_nosync(32, a); }
__global__ void stencil_dsmem_cas_nosync_64(Launch a) { dsmem_cas_nosync(64, a); }
__global__ void stencil_dsmem_cas_sync_8(Launch a) { dsmem_cas_sync(8, a); }
__global__ void stencil_dsmem_cas_sync_16(Launch a) { dsmem_cas_sync(16, a); }
__global__ void stencil_dsmem_cas_sync_32(Launch a) { dsmem_cas_sync(32, a); }
__global__ void stencil_dsmem_cas_sync_64(Launch a) { dsmem_cas_sync(64, a); }

__global__ void stencil_global_or_nosync_8(Launch a) { global_or_nosync(8, a); }
__global__ void stencil_global_or_nosync_16(Launch a) { global_or_nosync(16, a); }
__global__ void stencil_global_or_nosync_32(Launch a) { global_or_nosync(32, a); }
__global__ void stencil_global_or_nosync_64(Launch a) { global_or_nosync(64, a); }
__global__ void stencil_global_or_sync_8(Launch a) { global_or_sync(8, a); }
__global__ void stencil_global_or_sync_16(Launch a) { global_or_sync(16, a); }
__global__ void stencil_global_or_sync_32(Launch a) { global_or_sync(32, a); }
__global__ void stencil_global_or_sync_64(Launch a) { global_or_sync(64, a); }

__global__ void stencil_global_add_nosync_8(Launch a) { global_add_nosync(8, a); }
__global__ void stencil_global_add_nosync_16(Launch a) { global_add_nosync(16, a); }
__global__ void stencil_global_add_nosync_32(Launch a) { global_add_nosync(32, a); }
__global__ void stencil_global_add_nosync_64(Launch a) { global_add_nosync(64, a); }
__global__ void stencil_global_add_sync_8(Launch a) { global_add_sync(8, a); }
__global__ void stencil_global_add_sync_16(Launch a) { global_add_sync(16, a); }
__global__ void stencil_global_add_sync_32(Launch a) { global_add_sync(32, a); }
__global__ void stencil_global_add_sync_64(Launch a) { global_add_sync(64, a); }

__global__ void stencil_global_cas_nosync_8(Launch a) { global_cas_nosync(8, a); }
__global__ void stencil_global_cas_nosync_16(Launch a) { global_cas_nosync(16, a); }
__global__ void stencil_global_cas_nosync_32(Launch a) { global_cas_nosync(32, a); }
__global__ void stencil_global_cas_nosync_64(Launch a) { global_cas_nosync(64, a); }
__global__ void stencil_global_cas_sync_8(Launch a) { global_cas_sync(8, a); }
__global__ void stencil_global_cas_sync_16(Launch a) { global_cas_sync(16, a); }
__global__ void stencil_global_cas_sync_32(Launch a) { global_cas_sync(32, a); }
__global__ void stencil_global_cas_sync_64(Launch a) { global_cas_sync(64, a); }

__global__ void stencil_gmem_halo_or_nosync_8(Launch a) { gmem_halo_or_nosync(8, a); }
__global__ void stencil_gmem_halo_or_nosync_16(Launch a) { gmem_halo_or_nosync(16, a); }
__global__ void stencil_gmem_halo_or_nosync_32(Launch a) { gmem_halo_or_nosync(32, a); }
__global__ void stencil_gmem_halo_or_nosync_64(Launch a) { gmem_halo_or_nosync(64, a); }
__global__ void stencil_gmem_halo_or_sync_8(Launch a) { gmem_halo_or_sync(8, a); }
__global__ void stencil_gmem_halo_or_sync_16(Launch a) { gmem_halo_or_sync(16, a); }
__global__ void stencil_gmem_halo_or_sync_32(Launch a) { gmem_halo_or_sync(32, a); }
__global__ void stencil_gmem_halo_or_sync_64(Launch a) { gmem_halo_or_sync(64, a); }

__global__ void stencil_gmem_halo_add_nosync_8(Launch a) { gmem_halo_add_nosync(8, a); }
__global__ void stencil_gmem_halo_add_nosync_16(Launch a) { gmem_halo_add_nosync(16, a); }
__global__ void stencil_gmem_halo_add_nosync_32(Launch a) { gmem_halo_add_nosync(32, a); }
__global__ void stencil_gmem_halo_add_nosync_64(Launch a) { gmem_halo_add_nosync(64, a); }
__global__ void stencil_gmem_halo_add_sync_8(Launch a) { gmem_halo_add_sync(8, a); }
__global__ void stencil_gmem_halo_add_sync_16(Launch a) { gmem_halo_add_sync(16, a); }
__global__ void stencil_gmem_halo_add_sync_32(Launch a) { gmem_halo_add_sync(32, a); }
__global__ void stencil_gmem_halo_add_sync_64(Launch a) { gmem_halo_add_sync(64, a); }

__global__ void stencil_gmem_halo_cas_nosync_8(Launch a) { gmem_halo_cas_nosync(8, a); }
__global__ void stencil_gmem_halo_cas_nosync_16(Launch a) { gmem_halo_cas_nosync(16, a); }
__global__ void stencil_gmem_halo_cas_nosync_32(Launch a) { gmem_halo_cas_nosync(32, a); }
__global__ void stencil_gmem_halo_cas_nosync_64(Launch a) { gmem_halo_cas_nosync(64, a); }
__global__ void stencil_gmem_halo_cas_sync_8(Launch a) { gmem_halo_cas_sync(8, a); }
__global__ void stencil_gmem_halo_cas_sync_16(Launch a) { gmem_halo_cas_sync(16, a); }
__global__ void stencil_gmem_halo_cas_sync_32(Launch a) { gmem_halo_cas_sync(32, a); }
__global__ void stencil_gmem_halo_cas_sync_64(Launch a) { gmem_halo_cas_sync(64, a); }

__global__ void stencil_dsmem_halo_or_nosync_8(Launch a) { dsmem_halo_or_nosync(8, a); }
__global__ void stencil_dsmem_halo_or_nosync_16(Launch a) { dsmem_halo_or_nosync(16, a); }
__global__ void stencil_dsmem_halo_or_nosync_32(Launch a) { dsmem_halo_or_nosync(32, a); }
__global__ void stencil_dsmem_halo_or_nosync_64(Launch a) { dsmem_halo_or_nosync(64, a); }
__global__ void stencil_dsmem_halo_or_sync_8(Launch a) { dsmem_halo_or_sync(8, a); }
__global__ void stencil_dsmem_halo_or_sync_16(Launch a) { dsmem_halo_or_sync(16, a); }
__global__ void stencil_dsmem_halo_or_sync_32(Launch a) { dsmem_halo_or_sync(32, a); }
__global__ void stencil_dsmem_halo_or_sync_64(Launch a) { dsmem_halo_or_sync(64, a); }

__global__ void stencil_dsmem_halo_add_nosync_8(Launch a) { dsmem_halo_add_nosync(8, a); }
__global__ void stencil_dsmem_halo_add_nosync_16(Launch a) { dsmem_halo_add_nosync(16, a); }
__global__ void stencil_dsmem_halo_add_nosync_32(Launch a) { dsmem_halo_add_nosync(32, a); }
__global__ void stencil_dsmem_halo_add_nosync_64(Launch a) { dsmem_halo_add_nosync(64, a); }
__global__ void stencil_dsmem_halo_add_sync_8(Launch a) { dsmem_halo_add_sync(8, a); }
__global__ void stencil_dsmem_halo_add_sync_16(Launch a) { dsmem_halo_add_sync(16, a); }
__global__ void stencil_dsmem_halo_add_sync_32(Launch a) { dsmem_halo_add_sync(32, a); }
__global__ void stencil_dsmem_halo_add_sync_64(Launch a) { dsmem_halo_add_sync(64, a); }

__global__ void stencil_dsmem_halo_cas_nosync_8(Launch a) { dsmem_halo_cas_nosync(8, a); }
__global__ void stencil_dsmem_halo_cas_nosync_16(Launch a) { dsmem_halo_cas_nosync(16, a); }
__global__ void stencil_dsmem_halo_cas_nosync_32(Launch a) { dsmem_halo_cas_nosync(32, a); }
__global__ void stencil_dsmem_halo_cas_nosync_64(Launch a) { dsmem_halo_cas_nosync(64, a); }
__global__ void stencil_dsmem_halo_cas_sync_8(Launch a) { dsmem_halo_cas_sync(8, a); }
__global__ void stencil_dsmem_halo_cas_sync_16(Launch a) { dsmem_halo_cas_sync(16, a); }
__global__ void stencil_dsmem_halo_cas_sync_32(Launch a) { dsmem_halo_cas_sync(32, a); }
__global__ void stencil_dsmem_halo_cas_sync_64(Launch a) { dsmem_halo_cas_sync(64, a); }

// The kernel of every case: [memory][op][sync][tile], in the order of the enums
// and of TILE.
static const int TILE[] = {8, 16, 32, 64};
static const void* STENCIL_KERNEL[4][3][2][4] = {
    {   // dsmem
        {{(const void*)stencil_dsmem_or_nosync_8, (const void*)stencil_dsmem_or_nosync_16,
          (const void*)stencil_dsmem_or_nosync_32, (const void*)stencil_dsmem_or_nosync_64},
         {(const void*)stencil_dsmem_or_sync_8, (const void*)stencil_dsmem_or_sync_16,
          (const void*)stencil_dsmem_or_sync_32, (const void*)stencil_dsmem_or_sync_64}},
        {{(const void*)stencil_dsmem_add_nosync_8, (const void*)stencil_dsmem_add_nosync_16,
          (const void*)stencil_dsmem_add_nosync_32, (const void*)stencil_dsmem_add_nosync_64},
         {(const void*)stencil_dsmem_add_sync_8, (const void*)stencil_dsmem_add_sync_16,
          (const void*)stencil_dsmem_add_sync_32, (const void*)stencil_dsmem_add_sync_64}},
        {{(const void*)stencil_dsmem_cas_nosync_8, (const void*)stencil_dsmem_cas_nosync_16,
          (const void*)stencil_dsmem_cas_nosync_32, (const void*)stencil_dsmem_cas_nosync_64},
         {(const void*)stencil_dsmem_cas_sync_8, (const void*)stencil_dsmem_cas_sync_16,
          (const void*)stencil_dsmem_cas_sync_32, (const void*)stencil_dsmem_cas_sync_64}},
    },
    {   // global
        {{(const void*)stencil_global_or_nosync_8, (const void*)stencil_global_or_nosync_16,
          (const void*)stencil_global_or_nosync_32, (const void*)stencil_global_or_nosync_64},
         {(const void*)stencil_global_or_sync_8, (const void*)stencil_global_or_sync_16,
          (const void*)stencil_global_or_sync_32, (const void*)stencil_global_or_sync_64}},
        {{(const void*)stencil_global_add_nosync_8, (const void*)stencil_global_add_nosync_16,
          (const void*)stencil_global_add_nosync_32, (const void*)stencil_global_add_nosync_64},
         {(const void*)stencil_global_add_sync_8, (const void*)stencil_global_add_sync_16,
          (const void*)stencil_global_add_sync_32, (const void*)stencil_global_add_sync_64}},
        {{(const void*)stencil_global_cas_nosync_8, (const void*)stencil_global_cas_nosync_16,
          (const void*)stencil_global_cas_nosync_32, (const void*)stencil_global_cas_nosync_64},
         {(const void*)stencil_global_cas_sync_8, (const void*)stencil_global_cas_sync_16,
          (const void*)stencil_global_cas_sync_32, (const void*)stencil_global_cas_sync_64}},
    },
    {   // smem-gmem-halo
        {{(const void*)stencil_gmem_halo_or_nosync_8, (const void*)stencil_gmem_halo_or_nosync_16,
          (const void*)stencil_gmem_halo_or_nosync_32, (const void*)stencil_gmem_halo_or_nosync_64},
         {(const void*)stencil_gmem_halo_or_sync_8, (const void*)stencil_gmem_halo_or_sync_16,
          (const void*)stencil_gmem_halo_or_sync_32, (const void*)stencil_gmem_halo_or_sync_64}},
        {{(const void*)stencil_gmem_halo_add_nosync_8, (const void*)stencil_gmem_halo_add_nosync_16,
          (const void*)stencil_gmem_halo_add_nosync_32, (const void*)stencil_gmem_halo_add_nosync_64},
         {(const void*)stencil_gmem_halo_add_sync_8, (const void*)stencil_gmem_halo_add_sync_16,
          (const void*)stencil_gmem_halo_add_sync_32, (const void*)stencil_gmem_halo_add_sync_64}},
        {{(const void*)stencil_gmem_halo_cas_nosync_8, (const void*)stencil_gmem_halo_cas_nosync_16,
          (const void*)stencil_gmem_halo_cas_nosync_32, (const void*)stencil_gmem_halo_cas_nosync_64},
         {(const void*)stencil_gmem_halo_cas_sync_8, (const void*)stencil_gmem_halo_cas_sync_16,
          (const void*)stencil_gmem_halo_cas_sync_32, (const void*)stencil_gmem_halo_cas_sync_64}},
    },
    {   // smem-dsmem-halo
        {{(const void*)stencil_dsmem_halo_or_nosync_8, (const void*)stencil_dsmem_halo_or_nosync_16,
          (const void*)stencil_dsmem_halo_or_nosync_32, (const void*)stencil_dsmem_halo_or_nosync_64},
         {(const void*)stencil_dsmem_halo_or_sync_8, (const void*)stencil_dsmem_halo_or_sync_16,
          (const void*)stencil_dsmem_halo_or_sync_32, (const void*)stencil_dsmem_halo_or_sync_64}},
        {{(const void*)stencil_dsmem_halo_add_nosync_8, (const void*)stencil_dsmem_halo_add_nosync_16,
          (const void*)stencil_dsmem_halo_add_nosync_32, (const void*)stencil_dsmem_halo_add_nosync_64},
         {(const void*)stencil_dsmem_halo_add_sync_8, (const void*)stencil_dsmem_halo_add_sync_16,
          (const void*)stencil_dsmem_halo_add_sync_32, (const void*)stencil_dsmem_halo_add_sync_64}},
        {{(const void*)stencil_dsmem_halo_cas_nosync_8, (const void*)stencil_dsmem_halo_cas_nosync_16,
          (const void*)stencil_dsmem_halo_cas_nosync_32, (const void*)stencil_dsmem_halo_cas_nosync_64},
         {(const void*)stencil_dsmem_halo_cas_sync_8, (const void*)stencil_dsmem_halo_cas_sync_16,
          (const void*)stencil_dsmem_halo_cas_sync_32, (const void*)stencil_dsmem_halo_cas_sync_64}},
    },
};

// ============================================================ host

// Every cell of every tile, in grid order: (rank, i, j) -> its value.
static bool check(int op, int tile, unsigned passes, int memory, const Torus& torus,
                  const std::vector<unsigned>& dump, const std::vector<unsigned>& grid) {
    const int stride = torus.cols * tile;
    const int ranks = torus.rows * torus.cols;
    for (int rank = 0; rank < ranks; rank++)
        for (int i = 0; i < tile; i++)
            for (int j = 0; j < tile; j++) {
                const unsigned got = memory == GLOBAL
                    ? grid[((rank / torus.cols) * tile + i) * stride + (rank % torus.cols) * tile + j]
                    : dump[(rank * tile + i) * tile + j];
                bool ok;
                if (op == ADD)     ok = got == 4 * passes;
                else if (op == OR) ok = got == 0xFu;
                else               ok = got >= 1 && got <= 4;
                if (!ok) {
                    fprintf(stderr, "stencil: WRONG cell (%d, %d) of rank %d: %u\n", i, j, rank, got);
                    return false;
                }
            }
    if (memory == GLOBAL)   // the shared tiles are not used: they must stay zero
        for (size_t k = 0; k < (size_t)ranks * tile * tile; k++)
            if (dump[k] != 0) {
                fprintf(stderr, "stencil: WRONG shared word %zu: %u\n", k, dump[k]);
                return false;
            }
    return true;
}

int main(int argc, char** argv) {
    Args a;
    a.block_size = 128;
    a.steps = 1024;
    a.reps = 21;
    a.cluster_size = -1;
    a.tile = 64;
    a.sync_every_pass = 0;
    parse_args(argc, argv, &a, "stencil",
               "  --memory M        dsmem | global | smem-gmem-halo | smem-dsmem-halo (default dsmem)\n"
               "  --op OP           or | add | cas                        (default add)\n"
               "  --tile T          cells per side of a block's tile: 8 | 16 | 32 | 64 (default 64)\n"
               "  --sync-every-pass 0 | 1: cluster.sync() after every pass (default 0)\n"
               "  --cluster-size N  8 | 9 | 10 | 12 | 14 | 15 | 16        (required)\n"
               "  --steps N         timed passes                          (default 1024)\n"
               "  --block-size N    threads per block, a multiple of 32   (default 128)\n");

    // ---- check the arguments
    int op = -1;
    for (int o = 0; o < 3; o++)
        if (strcmp(a.op ? a.op : "add", OP_NAME[o]) == 0) op = o;
    if (op < 0) { fprintf(stderr, "stencil: --op must be or, add or cas\n"); return 1; }
    int memory = -1;
    for (int m = 0; m < 4; m++)
        if (strcmp(a.memory ? a.memory : "dsmem", MEMORY_NAME[m]) == 0) memory = m;
    if (memory < 0) {
        fprintf(stderr, "stencil: --memory must be dsmem, global, smem-gmem-halo or smem-dsmem-halo\n");
        return 1;
    }
    const int tile = a.tile;
    int tile_index = -1;
    for (int t = 0; t < 4; t++)
        if (tile == TILE[t]) tile_index = t;
    if (tile_index < 0) {
        fprintf(stderr, "stencil: --tile must be 8, 16, 32 or 64\n");
        return 1;
    }
    if (a.sync_every_pass != 0 && a.sync_every_pass != 1) {
        fprintf(stderr, "stencil: --sync-every-pass must be 0 or 1\n");
        return 1;
    }
    if (a.block_size < 32 || a.block_size > 1024 || a.block_size % 32) {
        fprintf(stderr, "stencil: --block-size must be a multiple of 32, 32..1024\n");
        return 1;
    }
    const unsigned passes = (unsigned)(a.warmup + 1) * a.steps;   // untimed + timed
    if (op == ADD && (unsigned long long)4 * passes > 0xFFFFFFFFull) {
        fprintf(stderr, "stencil: too many passes for a 32-bit add\n");
        return 1;
    }

    // ---- the kernel of this case, and its torus: one cluster of R x C blocks
    const void* kernel = STENCIL_KERNEL[memory][op][a.sync_every_pass][tile_index];
    const int cs = a.cluster_size;
    Torus torus;
    if (!torus_of(cs, &torus)) {
        fprintf(stderr, "stencil: no torus for a cluster of %d (8, 9, 10, 12, 14, 15, 16)\n", cs);
        return 1;
    }

    // ---- memory: the global grid (or the mailboxes), the dump of the tiles
    const size_t cells = (size_t)cs * tile * tile;
    const size_t global_words = memory == HALO ? (size_t)cs * 4 * tile : cells;
    unsigned *global_buf, *dump;
    CUDA_CHECK(cudaMalloc(&global_buf, global_words * sizeof(unsigned)));
    CUDA_CHECK(cudaMalloc(&dump, cells * sizeof(unsigned)));
    std::vector<unsigned> host_dump(cells), host_grid(cells);
    BlockTime* out;
    CUDA_CHECK(cudaMallocManaged(&out, cs * sizeof(BlockTime)));

    allow_big_clusters(kernel);
    Launch launch = {global_buf, dump, out, a.steps, a.warmup, torus};
    void* kernel_args[] = {&launch};
    cudaLaunchAttribute attr;
    cudaLaunchConfig_t cfg = cluster_config(cs, a.block_size, cs, &attr);

    // Atomics of the timed passes, all blocks: 4 T (T - 1) inside each tile and
    // 4 T across its edges, per block and pass.
    const double local = (double)cs * a.steps * 4 * tile * (tile - 1);
    const double remote = (double)cs * a.steps * 4 * tile;

    char extra[300];
    snprintf(extra, sizeof extra,
             "# memory: %s\n# op: %s\n# tile: %d\n# cluster_size: %d\n# cluster: %d x %d (torus)\n"
             "# sync_every_pass: %d\n# remote_fraction: 1/%d\n",
             MEMORY_NAME[memory], OP_NAME[op], tile, cs, torus.rows, torus.cols,
             a.sync_every_pass, tile);
    print_header(argc, argv, a, 0, extra,
                 "benchmark,memory,op,tile,cluster_size,cluster_rows,cluster_cols,sync_every_pass,"
                 "block_size,steps,seed,rep,atomics_local,atomics_remote,ns,cycles,gatomics_per_s,"
                 "remote_gatomics_per_s\n");

    std::vector<double> rate, remote_rate;
    for (int rep = 0; rep < a.reps; rep++) {
        CUDA_CHECK(cudaMemset(global_buf, 0, global_words * sizeof(unsigned)));
        CUDA_CHECK(cudaMemset(out, 0, cs * sizeof(BlockTime)));
        CUDA_CHECK(cudaLaunchKernelExC(&cfg, kernel, kernel_args));
        CUDA_CHECK(cudaDeviceSynchronize());

        // ---- correctness
        CUDA_CHECK(cudaMemcpy(host_dump.data(), dump, cells * sizeof(unsigned), cudaMemcpyDeviceToHost));
        if (memory == GLOBAL)
            CUDA_CHECK(cudaMemcpy(host_grid.data(), global_buf, cells * sizeof(unsigned),
                                  cudaMemcpyDeviceToHost));
        if (!check(op, tile, passes, memory, torus, host_dump, host_grid)) return 1;

        // ---- from the first block's start to the last one's end
        unsigned long long first = ~0ull, last = 0;
        long long slowest = 0;
        for (int b = 0; b < cs; b++) {
            first = std::min(first, out[b].start_ns);
            last = std::max(last, out[b].end_ns);
            slowest = std::max(slowest, out[b].cycles);
        }
        const double ns = (double)(last - first);
        printf("stencil,%s,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.0f,%.0f,%.0f,%lld,%.4f,%.4f\n",
               MEMORY_NAME[memory], OP_NAME[op], tile, cs, torus.rows, torus.cols,
               a.sync_every_pass, a.block_size, a.steps, a.seed, rep, local, remote, ns, slowest,
               (local + remote) / ns, remote / ns);
        rate.push_back((local + remote) / ns);
        remote_rate.push_back(remote / ns);
    }

    fprintf(stderr, "stencil %s %s, tile %d x %d, %d x %d ranks, sync every pass: %s, verified\n",
            OP_NAME[op], MEMORY_NAME[memory], tile, tile, torus.rows, torus.cols,
            a.sync_every_pass ? "yes" : "no");
    print_stats_line("G atomics/s", rate);
    print_stats_line("remote G/s", remote_rate);
    CUDA_CHECK(cudaFree(global_buf));
    CUDA_CHECK(cudaFree(dump));
    CUDA_CHECK(cudaFree(out));
    return 0;
}

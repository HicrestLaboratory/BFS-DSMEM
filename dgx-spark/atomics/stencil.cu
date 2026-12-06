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
//   One cluster of --cluster-size blocks (default max: the largest cluster,
//   12 on GB10, 16 on H200), an R x C grid of ranks: rank r sits at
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
//   inside one loop would turn every atomic into the generic one. The kernels
//   are templates over the operation, the tile and the sync, so every sweep is
//   a loop with constant bounds and one atomic in its body.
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
//
// CORRECTNESS
//   After every rep the host reads every cell: add = 4 x all passes, or =
//   0xF, cas = claimed by one of its 4 neighbours (1..4). Otherwise WRONG,
//   exit 1.
//
// Build: make stencil
// Run:   build/stencil --memory dsmem --op add --tile 64 --sync-every-pass 0 --cluster-size max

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

// ============================================================ device

// One push of direction D into the cell `p`. Inlined, so the compiler still
// knows which memory `p` points to.
template <int OP, int D>
__device__ __forceinline__ void push(unsigned* p) {
    if (OP == ADD) atomicAdd(p, 1u);
    if (OP == OR) atomicOr(p, 1u << D);
    if (OP == CAS) atomicCAS(p, 0u, (unsigned)(D + 1));
}

// One pass: 4 interior sweeps on `base` (row stride `stride`), then 4 edge
// sweeps on the neighbours' cells (each with its own base and stride).
// `base` and the neighbour pointers are fixed before the clock starts; for
// dsmem and smem-gmem-halo `base` is the __shared__ array itself.
template <int OP, int T>
__device__ __forceinline__ void interior(unsigned* base, int stride) {
    // N: rows 1..T-1 push into rows 0..T-2; S: rows 0..T-2 into rows 1..T-1.
    for (int k = threadIdx.x; k < (T - 1) * T; k += blockDim.x)
        push<OP, N>(base + (k / T) * stride + k % T);
    for (int k = threadIdx.x; k < (T - 1) * T; k += blockDim.x)
        push<OP, S>(base + (k / T + 1) * stride + k % T);
    // W: columns 1..T-1 push into columns 0..T-2; E: the other way.
    for (int k = threadIdx.x; k < T * (T - 1); k += blockDim.x)
        push<OP, W>(base + (k / (T - 1)) * stride + k % (T - 1));
    for (int k = threadIdx.x; k < T * (T - 1); k += blockDim.x)
        push<OP, E>(base + (k / (T - 1)) * stride + k % (T - 1) + 1);
}

// The edges into the neighbours' tiles: `nb[d]` is the neighbour's tile in
// direction d, row stride `stride`. My row 0 -> north's row T-1, my row T-1
// -> south's row 0, my column 0 -> west's column T-1, my column T-1 -> east's
// column 0.
template <int OP, int T>
__device__ __forceinline__ void edges(unsigned* const* nb, int stride) {
    for (int k = threadIdx.x; k < T; k += blockDim.x) push<OP, N>(nb[N] + (T - 1) * stride + k);
    for (int k = threadIdx.x; k < T; k += blockDim.x) push<OP, S>(nb[S] + k);
    for (int k = threadIdx.x; k < T; k += blockDim.x) push<OP, W>(nb[W] + k * stride + T - 1);
    for (int k = threadIdx.x; k < T; k += blockDim.x) push<OP, E>(nb[E] + k * stride);
}

// smem-gmem-halo: the edges into the receivers' mailboxes, T words per
// (receiver, side). Side d of a receiver collects what its neighbour pushed
// in direction d.
template <int OP, int T>
__device__ __forceinline__ void edges_to_mailboxes(unsigned* const* mb) {
    for (int k = threadIdx.x; k < T; k += blockDim.x) push<OP, N>(mb[N] + k);
    for (int k = threadIdx.x; k < T; k += blockDim.x) push<OP, S>(mb[S] + k);
    for (int k = threadIdx.x; k < T; k += blockDim.x) push<OP, W>(mb[W] + k);
    for (int k = threadIdx.x; k < T; k += blockDim.x) push<OP, E>(mb[E] + k);
}

// Apply one mailbox word, taken with atomicExch, to my cell.
template <int OP>
__device__ __forceinline__ void apply(unsigned* cell, unsigned v) {
    if (OP == ADD) atomicAdd(cell, v);
    if (OP == OR) atomicOr(cell, v);
    if (OP == CAS && v) atomicCAS(cell, 0u, v);
}

// The halo modes: after a cluster.sync(), take my 4 mailboxes and apply them
// to my tile. Side N (pushed northwards by my south neighbour) lands in my
// row T-1, side S in row 0, side W in column T-1, side E in column 0.
// `mine` is in global memory (smem-gmem-halo) or my shared memory
// (smem-dsmem-halo).
template <int OP, int T>
__device__ __forceinline__ void fold(unsigned* buf, unsigned* mine) {
    cg::this_cluster().sync();
    for (int k = threadIdx.x; k < T; k += blockDim.x) {
        apply<OP>(buf + (T - 1) * T + k, atomicExch(mine + N * T + k, 0u));
        apply<OP>(buf + k, atomicExch(mine + S * T + k, 0u));
        apply<OP>(buf + k * T + T - 1, atomicExch(mine + W * T + k, 0u));
        apply<OP>(buf + k * T, atomicExch(mine + E * T + k, 0u));
    }
}

// Before the passes: zero my tile, and nobody starts before everybody has.
template <int T>
__device__ __forceinline__ void zero_tile(unsigned* buf) {
    for (int i = threadIdx.x; i < T * T; i += blockDim.x) buf[i] = 0;
    cg::this_cluster().sync();
}

// After the timed passes: the block is done when its slowest thread is;
// thread 0 records the time. When every atomic of every block has landed,
// every block dumps its tile (dsmem, smem-gmem-halo) for the host check.
template <int T>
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
    for (int i = threadIdx.x; i < T * T; i += blockDim.x) dump[rank * T * T + i] = buf[i];
}

// ---- dsmem: interior on my __shared__ tile (ATOMS), edges on the
// neighbours' tiles through DSMEM.
template <int OP, int T, int SYNC>
__global__ void stencil_dsmem(unsigned* /*global*/, int steps, int warmup, BlockTime* out,
                              unsigned* dump, Torus torus) {
    __shared__ unsigned buf[SBUF];
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = (int)cluster.block_rank();
    unsigned* nb[4];
    for (int d = 0; d < 4; d++) nb[d] = cluster.map_shared_rank(buf, torus.neighbour(rank, d));
    zero_tile<T>(buf);
    for (int s = 0; s < warmup * steps; s++) {
        interior<OP, T>(buf, T);
        edges<OP, T>(nb, T);
        if (SYNC) cluster.sync();
    }
    cluster.sync();   // everybody starts together
    const long long c0 = clock64();
    const unsigned long long t0 = globaltimer();
    for (int s = 0; s < steps; s++) {
        interior<OP, T>(buf, T);
        edges<OP, T>(nb, T);
        if (SYNC) cluster.sync();
    }
    finish<T>(buf, c0, t0, out, dump);
}

// ---- global: the RT x CT grid in global memory; my tile starts at
// (row * T, col * T), rows are CT words apart. Every atomic goes to L2.
template <int OP, int T, int SYNC>
__global__ void stencil_global(unsigned* grid, int steps, int warmup, BlockTime* out,
                               unsigned* dump, Torus torus) {
    __shared__ unsigned buf[SBUF];   // unused: dumped all zero, the host checks the grid
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = (int)cluster.block_rank();
    const int stride = torus.cols * T;
    unsigned* mine = grid + (rank / torus.cols) * T * stride + (rank % torus.cols) * T;
    unsigned* nb[4];
    for (int d = 0; d < 4; d++) {
        const int n = torus.neighbour(rank, d);
        nb[d] = grid + (n / torus.cols) * T * stride + (n % torus.cols) * T;
    }
    zero_tile<T>(buf);
    for (int s = 0; s < warmup * steps; s++) {
        interior<OP, T>(mine, stride);
        edges<OP, T>(nb, stride);
        if (SYNC) cluster.sync();
    }
    cluster.sync();   // everybody starts together
    const long long c0 = clock64();
    const unsigned long long t0 = globaltimer();
    for (int s = 0; s < steps; s++) {
        interior<OP, T>(mine, stride);
        edges<OP, T>(nb, stride);
        if (SYNC) cluster.sync();
    }
    finish<T>(buf, c0, t0, out, dump);
}

// ---- smem-gmem-halo: interior on my __shared__ tile (ATOMS), edges into the
// receivers' mailboxes in global memory, folded in after a cluster.sync().
// mailbox[(receiver * 4 + side) * T + k].
template <int OP, int T, int SYNC>
__global__ void stencil_halo(unsigned* mailbox, int steps, int warmup, BlockTime* out,
                             unsigned* dump, Torus torus) {
    __shared__ unsigned buf[SBUF];
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = (int)cluster.block_rank();
    unsigned* mb[4];
    for (int d = 0; d < 4; d++) mb[d] = mailbox + (torus.neighbour(rank, d) * 4 + d) * T;
    unsigned* mine = mailbox + rank * 4 * T;
    zero_tile<T>(buf);
    for (int s = 0; s < warmup * steps; s++) {
        interior<OP, T>(buf, T);
        edges_to_mailboxes<OP, T>(mb);
        if (SYNC) fold<OP, T>(buf, mine);
    }
    if (!SYNC) fold<OP, T>(buf, mine);
    cluster.sync();   // everybody starts together
    const long long c0 = clock64();
    const unsigned long long t0 = globaltimer();
    for (int s = 0; s < steps; s++) {
        interior<OP, T>(buf, T);
        edges_to_mailboxes<OP, T>(mb);
        if (SYNC) fold<OP, T>(buf, mine);
    }
    if (!SYNC) fold<OP, T>(buf, mine);
    finish<T>(buf, c0, t0, out, dump);
}

// ---- smem-dsmem-halo: interior on my __shared__ tile (ATOMS), edges into
// the receivers' mailboxes in THEIR shared memory (DSMEM), folded in after a
// cluster.sync(). box[side * T + k], after the tile.
template <int OP, int T, int SYNC>
__global__ void stencil_dsmem_halo(unsigned* /*global*/, int steps, int warmup, BlockTime* out,
                                   unsigned* dump, Torus torus) {
    __shared__ unsigned buf[SBUF];
    __shared__ unsigned box[4 * 64];   // 4 sides x at most 64 cells
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = (int)cluster.block_rank();
    unsigned* mb[4];
    for (int d = 0; d < 4; d++) mb[d] = cluster.map_shared_rank(box, torus.neighbour(rank, d)) + d * T;
    for (int i = threadIdx.x; i < 4 * T; i += blockDim.x) box[i] = 0;
    zero_tile<T>(buf);   // its cluster.sync() also covers the mailboxes
    for (int s = 0; s < warmup * steps; s++) {
        interior<OP, T>(buf, T);
        edges_to_mailboxes<OP, T>(mb);
        if (SYNC) fold<OP, T>(buf, box);
    }
    if (!SYNC) fold<OP, T>(buf, box);
    cluster.sync();   // everybody starts together
    const long long c0 = clock64();
    const unsigned long long t0 = globaltimer();
    for (int s = 0; s < steps; s++) {
        interior<OP, T>(buf, T);
        edges_to_mailboxes<OP, T>(mb);
        if (SYNC) fold<OP, T>(buf, box);
    }
    if (!SYNC) fold<OP, T>(buf, box);
    finish<T>(buf, c0, t0, out, dump);
}

// ============================================================ host

// The kernel of one case. One function per template level: no `auto`, and the
// table is complete at compile time.
template <int OP, int T, int SYNC>
const void* kernel_of_memory(int memory) {
    if (memory == DSMEM) return (const void*)stencil_dsmem<OP, T, SYNC>;
    if (memory == GLOBAL) return (const void*)stencil_global<OP, T, SYNC>;
    if (memory == DSMEM_HALO) return (const void*)stencil_dsmem_halo<OP, T, SYNC>;
    return (const void*)stencil_halo<OP, T, SYNC>;
}
template <int OP, int T>
const void* kernel_of_sync(int memory, int sync) {
    return sync ? kernel_of_memory<OP, T, 1>(memory) : kernel_of_memory<OP, T, 0>(memory);
}
template <int OP>
const void* kernel_of_tile(int memory, int sync, int tile) {
    if (tile == 8) return kernel_of_sync<OP, 8>(memory, sync);
    if (tile == 16) return kernel_of_sync<OP, 16>(memory, sync);
    if (tile == 32) return kernel_of_sync<OP, 32>(memory, sync);
    return kernel_of_sync<OP, 64>(memory, sync);
}
static const void* kernel_of(int memory, int sync, int tile, int op) {
    if (op == OR) return kernel_of_tile<OR>(memory, sync, tile);
    if (op == ADD) return kernel_of_tile<ADD>(memory, sync, tile);
    return kernel_of_tile<CAS>(memory, sync, tile);
}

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
    a.cluster_size = MAX_CLUSTER;
    parse_args(argc, argv, &a, "stencil",
               "  --memory M        dsmem | global | smem-gmem-halo | smem-dsmem-halo (default dsmem)\n"
               "  --op OP           or | add | cas                        (default add)\n"
               "  --tile T          cells per side of a block's tile: 8 | 16 | 32 | 64 (default 64)\n"
               "  --sync-every-pass 0 | 1: cluster.sync() after every pass (default 0)\n"
               "  --cluster-size N  8 | 9 | 10 | 12 | 14 | 15 | 16 | max  (default max)\n"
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
    if (tile != 8 && tile != 16 && tile != 32 && tile != 64) {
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
    const void* kernel = kernel_of(memory, a.sync_every_pass, tile, op);
    const int cs = resolve_cluster_size(a.cluster_size, kernel, a.block_size);
    a.cluster_size = cs;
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
    void* kernel_args[] = {&global_buf, &a.steps, &a.warmup, &out, &dump, &torus};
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

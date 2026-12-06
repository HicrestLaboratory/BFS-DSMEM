// dsmem.cu — the full rank-to-rank DSMEM latency matrix of one cluster.
//
// For every ordered pair (reader k, target d) this runs one launch in
// which ONLY thread 0 of rank k chases rank d's shared memory (the pointer
// chase of ../common/chase.cuh). One reader at a time, so nothing queues and every
// cell is an unloaded latency, directly comparable with smem.cu. A rank
// reading its own memory (k = d) goes through the same mapped pointer.
//
// It also records %smid for every rank on every launch. Ranks are an
// abstraction; SMs are the hardware. Converting the matrix from rank
// coordinates to SM coordinates is what turns "rank 1 is slow" into a
// statement about the physical layout (TPC = smid/2, and the GPC measured by
// discover_topology() in ../common/topology.cuh).
//
// WHICH GPC. As many clusters as GPCs are launched. A first launch, in which
// nobody chases, finds the cluster that landed on GPC --gpc; that cluster is
// the one measured, the others only fill their shared memory and wait. The
// scheduler does not always place the clusters the same way (on the H200 the
// probe launch and the following ones differ), so every launch checks where
// the measured cluster ran: if not on GPC --gpc, the launch is discarded and
// the cluster that did land there is measured from then on.
//
// OUTPUT. stdout: one CSV row per (reader, target) pair and repetition.
// stderr: the rank -> SM map, the matrix of medians, and three summaries of it
// (symmetry, same TPC vs other TPC, and an additive fit).
//
// Build: make dsmem
// Run:   build/dsmem [--cluster-size 2] [--gpc 0] [--reps 101] [--steps 16384]
//                    [--stride B]

#include <cooperative_groups.h>

#include "../common/args.cuh"       // Args, parse_args()
#include "../common/chase.cuh"      // warm_then_chase(), make_pattern(), print_row()
#include "../common/cluster.cuh"    // cluster_config(), allow_big_clusters()
#include "../common/gpu.cuh"        // CUDA_CHECK, SBUF, smid()
#include "../common/output.cuh"     // print_header(), median()
#include "../common/topology.cuh"   // discover_topology(): the measured SM -> GPC mapping

namespace cg = cooperative_groups;

__global__ void matrix_chase(const unsigned* __restrict__ perm, int reader,
                             int target, int warmup, int steps, Result* out,
                             unsigned* smids, int measured) {
    __shared__ unsigned sbuf[SBUF];
    cg::cluster_group cluster = cg::this_cluster();

    for (int i = threadIdx.x; i < SBUF; i += blockDim.x) sbuf[i] = perm[i];
    __syncthreads();

    unsigned rank = cluster.block_rank();
    unsigned cl = (unsigned)cg::this_grid().cluster_rank();
    if (threadIdx.x == 0) smids[cl * cluster.num_blocks() + rank] = smid();
    cluster.sync();                                // all buffers ready

    // Exactly ONE thread in the whole cluster chases: no contention, so this
    // is the unloaded latency of the single hop (reader -> target).
    if ((int)cl == measured && (int)rank == reader && threadIdx.x == 0) {
        const unsigned* buf = cluster.map_shared_rank((const unsigned*)sbuf, target);
        warm_then_chase(buf, 0, warmup, steps, out);
    }

    cluster.sync();   // keep the target alive while its memory is read
}

// The cluster of the last launch whose blocks all ran on GPC `gpc`, or -1.
static int cluster_on_gpc(const unsigned* smids, int clusters, int cs, const Topology& topo,
                          int gpc) {
    for (int c = 0; c < clusters; c++) {
        bool all = true;
        for (int k = 0; k < cs; k++)
            if (topo.gpc_of_sm[smids[(size_t)c * cs + k]] != gpc) all = false;
        if (all) return c;
    }
    return -1;
}

int main(int argc, char** argv) {
    Args a;
    parse_args(argc, argv, &a, "dsmem",
               "  --cluster-size N  blocks per cluster, N or max (the largest cluster)\n"
               "  --gpc N           which GPC is measured (see build/gpc)   (default 0)\n");
    const Topology topo = discover_topology();
    if (a.gpc < 0 || a.gpc >= topo.num_gpcs) {
        fprintf(stderr, "dsmem: --gpc must be 0..%d\n", topo.num_gpcs - 1);
        return 1;
    }
    const int cs = resolve_cluster_size(a.cluster_size, (const void*)matrix_chase, a.block_size);
    a.cluster_size = cs;
    if (cs < 2) {
        fprintf(stderr, "dsmem: --cluster-size must be >= 2\n");
        return 1;
    }

    // '#' metadata, then this program's own CSV columns: one row per
    // (reader, target) pair and repetition.
    print_header(argc, argv, a, SBUF, nullptr,
                 "benchmark,cluster_size,reader,target,smid_reader,smid_target,block_size,"
                 "steps,stride_bytes,seed,rep,cycles,ns,cycles_per_load,ns_per_load,ghz\n");

    std::mt19937 rng(a.seed);
    std::vector<unsigned> hperm(SBUF);
    make_pattern(hperm, rng, a.stride_bytes);
    unsigned* dperm;
    CUDA_CHECK(cudaMalloc(&dperm, SBUF * sizeof(unsigned)));
    CUDA_CHECK(cudaMemcpy(dperm, hperm.data(), SBUF * sizeof(unsigned),
                          cudaMemcpyHostToDevice));

    const int clusters = topo.num_gpcs;   // one per GPC, as long as the scheduler spreads them

    Result* out;   unsigned* smids;
    CUDA_CHECK(cudaMallocManaged(&out, sizeof(Result)));
    CUDA_CHECK(cudaMallocManaged(&smids, (size_t)cs * clusters * sizeof(unsigned)));

    if (cs > 8) allow_big_clusters((const void*)matrix_chase);

    cudaLaunchAttribute attr;
    cudaLaunchConfig_t cfg = cluster_config(cs * clusters, a.block_size, cs, &attr);

    // Which cluster is on GPC --gpc? A launch in which nobody chases (measured = -1).
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, matrix_chase, (const unsigned*)dperm, 0, 0, a.warmup,
                                  a.steps, out, smids, -1));
    CUDA_CHECK(cudaDeviceSynchronize());
    int measured = cluster_on_gpc(smids, clusters, cs, topo, a.gpc);
    if (measured < 0) {
        fprintf(stderr, "dsmem: no cluster of %d landed on GPC %d\n", cs, a.gpc);
        return 1;
    }
    int misplaced = 0;   // launches discarded because the measured cluster left GPC --gpc

    std::vector<double> med(cs * cs, 0.0);
    std::vector<int> smid_of(cs, -1);
    int smid_changes = 0;

    for (int reader = 0; reader < cs; reader++) {
        for (int target = 0; target < cs; target++) {
            std::vector<double> v;
            int sr = -1, st = -1;
            for (int rep = 0; rep < a.reps;) {
                CUDA_CHECK(cudaLaunchKernelEx(&cfg, matrix_chase,
                                              (const unsigned*)dperm, reader,
                                              target, a.warmup, a.steps, out, smids,
                                              measured));
                CUDA_CHECK(cudaDeviceSynchronize());
                const int here = cluster_on_gpc(smids, clusters, cs, topo, a.gpc);
                if (here != measured) {   // measured somewhere else: discard, follow GPC --gpc
                    if (here < 0 || ++misplaced > 1000) {
                        fprintf(stderr, "dsmem: the cluster on GPC %d keeps moving\n", a.gpc);
                        return 1;
                    }
                    measured = here;
                    continue;
                }
                const unsigned* mine = smids + (size_t)measured * cs;
                sr = (int)mine[reader];   st = (int)mine[target];
                // Is the rank -> SM assignment stable across launches?
                for (int k = 0; k < cs; k++) {
                    if (smid_of[k] < 0) smid_of[k] = (int)mine[k];
                    else if (smid_of[k] != (int)mine[k]) smid_changes++;
                }
                const double cpl = (double)out->cycles / a.steps;   // cycles per load
                const double npl = (double)out->ns / a.steps;       // ns per load
                printf("dsmem,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%lld,%llu,%.4f,%.4f,%.4f\n",
                       cs, reader, target, sr, st, a.block_size, a.steps, a.stride_bytes,
                       a.seed, rep, out->cycles, out->ns, cpl, npl, cpl / npl);
                v.push_back((double)out->cycles / a.steps);
                rep++;
            }
            med[reader * cs + target] = median(v);
        }
    }

    // ---- human-readable summary on stderr ----
    fprintf(stderr, "measured GPC %d of %d (cluster %d of %d; %d launches discarded because\n"
                    "the measured cluster ran on another GPC)\n",
            a.gpc, topo.num_gpcs, measured, clusters, misplaced);
    fprintf(stderr, "rank -> SM map (stable across launches: %s)\n",
            smid_changes ? "NO" : "yes");
    fprintf(stderr, "  rank:"); for (int k = 0; k < cs; k++) fprintf(stderr, "%5d", k);
    fprintf(stderr, "\n  smid:"); for (int k = 0; k < cs; k++) fprintf(stderr, "%5d", smid_of[k]);
    fprintf(stderr, "\n  TPC :"); for (int k = 0; k < cs; k++) fprintf(stderr, "%5d", smid_of[k] / 2);
    fprintf(stderr, "\n  GPC :"); for (int k = 0; k < cs; k++) fprintf(stderr, "%5d", topo.gpc_of_sm[smid_of[k]]);

    fprintf(stderr, "\n\nmedian cycles/load, rows = reader rank, cols = target rank\n     ");
    for (int t = 0; t < cs; t++) fprintf(stderr, "%7d", t);
    fprintf(stderr, "\n");
    for (int r = 0; r < cs; r++) {
        fprintf(stderr, "%4d |", r);
        for (int t = 0; t < cs; t++) fprintf(stderr, "%7.1f", med[r * cs + t]);
        fprintf(stderr, "\n");
    }

    // Symmetry: does k->d cost the same as d->k?
    double worst = 0; int wr = 0, wt = 0;
    for (int r = 0; r < cs; r++)
        for (int t = r + 1; t < cs; t++) {
            double diff = fabs(med[r * cs + t] - med[t * cs + r]);
            if (diff > worst) { worst = diff; wr = r; wt = t; }
        }
    fprintf(stderr, "\nlargest asymmetry |m[k][d] - m[d][k]| = %.1f cy (ranks %d and %d)\n",
            worst, wr, wt);

    // Same TPC vs different TPC, using the measured SM map.
    double same = 0, diff = 0; int nsame = 0, ndiff = 0;
    for (int r = 0; r < cs; r++)
        for (int t = 0; t < cs; t++) {
            if (r == t) continue;
            if (smid_of[r] / 2 == smid_of[t] / 2) { same += med[r * cs + t]; nsame++; }
            else { diff += med[r * cs + t]; ndiff++; }
        }
    if (nsame) fprintf(stderr, "same TPC  (n=%3d): mean %.1f cy\n", nsame, same / nsame);
    if (ndiff) fprintf(stderr, "other TPC (n=%3d): mean %.1f cy\n", ndiff, diff / ndiff);

    // ---- fit  latency(k -> d) = base + w[TPC(k)] + w[TPC(d)] ----
    // If this fits with no error, each endpoint pays a cost that depends only
    // on itself: there is no pairwise-distance term, which is what a shared
    // interconnect point inside the GPC looks like from the outside.
    {
        std::vector<int> tpc;                       // distinct TPCs, ascending
        for (int k = 0; k < cs; k++) {
            int t = smid_of[k] / 2;
            if (std::find(tpc.begin(), tpc.end(), t) == tpc.end()) tpc.push_back(t);
        }
        std::sort(tpc.begin(), tpc.end());
        int nt = (int)tpc.size();
        // a representative rank on each TPC, and a second one if it exists
        std::vector<int> r0(nt, -1), r1(nt, -1);
        for (int k = 0; k < cs; k++) {
            int p = (int)(std::find(tpc.begin(), tpc.end(), smid_of[k] / 2) - tpc.begin());
            if (r0[p] < 0) r0[p] = k; else if (r1[p] < 0) r1[p] = k;
        }
        bool pairs = true;
        for (int p = 0; p < nt; p++) if (r1[p] < 0) pairs = false;
        if (pairs && nt > 1) {
            std::vector<double> diag(nt), w(nt);
            for (int p = 0; p < nt; p++) diag[p] = med[r0[p] * cs + r1[p]];
            double base = *std::min_element(diag.begin(), diag.end());
            for (int p = 0; p < nt; p++) w[p] = (diag[p] - base) / 2.0;
            double maxerr = 0;
            for (int p = 0; p < nt; p++)
                for (int q = 0; q < nt; q++) {
                    int rp = r0[p], rq = (p == q) ? r1[q] : r0[q];
                    maxerr = fmax(maxerr, fabs(med[rp * cs + rq] - (base + w[p] + w[q])));
                }
            fprintf(stderr, "\nadditive fit:  latency(k -> d) = %.1f + w[TPC k] + w[TPC d]\n", base);
            fprintf(stderr, "  TPC :"); for (int p = 0; p < nt; p++) fprintf(stderr, "%8d", tpc[p]);
            fprintf(stderr, "\n  w   :"); for (int p = 0; p < nt; p++) fprintf(stderr, "%8.0f", w[p]);
            fprintf(stderr, "\n  max error over %d TPC pairs: %.2f cy\n", nt * nt, maxerr);
            fprintf(stderr, "  (compare w with part 2 of ../extra/l2_topology.cu: the same\n"
                            "   distances, recovered from L2 reads instead of SM-to-SM hops)\n");
        }
    }

    cudaFree(dperm); cudaFree(out); cudaFree(smids);
    return 0;
}

// malloc-benchmark.cu — does it matter HOW global memory is allocated?
//
// On the DGX Spark CPU and GPU share one physical LPDDR5x pool, and the GPU
// can dereference a plain malloc() pointer (pageableMemoryAccess = 1). So
// the question is not "does it work" but "is it as fast". This program runs
// the same dependent pointer chase (../../common/chase.cuh) over four buffers that
// hold the same permutation but were allocated differently:
//
//   cudaMalloc          GPU-side allocation, 2 MiB GPU pages
//   cudaMallocManaged   unified allocation, migrates/maps on demand
//   malloc              plain host allocation, 4 KiB pages
//   malloc + THP        plain host allocation, madvise(MADV_HUGEPAGE) -> 2 MiB
//
// The last two differ only in page size. That isolates the confound: a random
// chase over 1 GiB in 4 KiB pages misses the GPU TLB on nearly every load,
// and that would show up as "malloc is slow" even if the memory path were
// identical. DGX OS sets transparent huge pages to "madvise", so a plain
// malloc never gets 2 MiB pages unless asked.
//
// Each buffer is measured L2-resident (small buffer, warmed) and cold (1 GiB,
// never warmed), exactly as in ../../latency/l2.cu and dram.cu.
//
// Build: make malloc-benchmark
// Run:   build/malloc-benchmark [reps=101] [steps=16384]

#include <sys/mman.h>

#include "../../common/chase.cuh"    // Result, gmem_chase(), warm_l2(), make_cycle()
#include "../../common/gpu.cuh"      // CUDA_CHECK
#include "../../common/output.cuh"   // median()

struct Stats {
    double cyc, ns, ghz;
};

void print_benchmark(const char* placement, const char* alloc, Stats s) {
    printf("%-10s %-22s : %7.1f cy  %7.2f ns  (%.2f GHz)\n", placement, alloc,
           s.cyc, s.ns, s.ghz);
}

// `reps` chases of `steps` loads over the `n` elements of `buf`, each from a
// fresh random start; the median per-load time.
Stats run_reps(int reps, int steps, const unsigned* buf, size_t n, std::mt19937& rng,
               Result* out) {
    std::uniform_int_distribution<unsigned> start(0, (unsigned)n - 1);
    std::vector<double> cycles(reps), ns(reps);
    for (int r = 0; r < reps; r++) {
        gmem_chase<<<1, 32>>>(buf, start(rng), 0, steps, out);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        cycles[r] = (double)out->cycles / steps;
        ns[r] = (double)out->ns / steps;
    }
    Stats s;
    s.cyc = median(cycles);
    s.ns = median(ns);
    s.ghz = s.cyc / s.ns;
    return s;
}

// ------------------------------------------------------------ allocation

// Plain malloc, but 2 MiB-aligned and with a request for transparent huge
// pages. Without the madvise, THP in "madvise" mode gives 4 KiB pages.
unsigned* malloc_huge(size_t bytes) {
    void* p = aligned_alloc(2u << 20, bytes);
    if (!p) { perror("aligned_alloc"); exit(1); }
    if (madvise(p, bytes, MADV_HUGEPAGE) != 0) perror("madvise(MADV_HUGEPAGE)");
    return (unsigned*)p;
}

// How much of this process's anonymous memory is backed by huge pages right
// now — the check that the madvise above actually took effect.
void print_thp_usage(const char* when) {
    FILE* f = fopen("/proc/self/smaps_rollup", "r");
    if (!f) return;
    char line[256];
    while (fgets(line, sizeof line, f))
        if (strncmp(line, "AnonHugePages:", 14) == 0)
            printf("# %s: %s", when, line);  // line already ends in '\n'
    fclose(f);
}

// The same permutation in four differently-allocated buffers.
struct Buffers {
    const char* name[4] = {"cudaMalloc", "cudaMallocManaged",
                           "malloc (4 KiB pages)", "malloc + THP (2 MiB)"};
    unsigned* ptr[4];
};

Buffers make_buffers(const std::vector<unsigned>& h) {
    size_t bytes = h.size() * sizeof(unsigned);
    Buffers b;
    CUDA_CHECK(cudaMalloc(&b.ptr[0], bytes));
    CUDA_CHECK(cudaMemcpy(b.ptr[0], h.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMallocManaged(&b.ptr[1], bytes));
    memcpy(b.ptr[1], h.data(), bytes);
    b.ptr[2] = (unsigned*)malloc(bytes);
    memcpy(b.ptr[2], h.data(), bytes);  // also faults the pages in
    b.ptr[3] = malloc_huge(bytes);
    memcpy(b.ptr[3], h.data(), bytes);
    return b;
}

void free_buffers(Buffers& b) {
    cudaFree(b.ptr[0]);
    cudaFree(b.ptr[1]);
    free(b.ptr[2]);
    free(b.ptr[3]);
}

int main(int argc, char** argv) {
    int reps = argc > 1 ? atoi(argv[1]) : 101;
    int steps = argc > 2 ? atoi(argv[2]) : 16384;

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("# %s  CC %d.%d  SMs %d  L2 %d KiB  reps %d  steps %d\n", prop.name,
           prop.major, prop.minor, prop.multiProcessorCount,
           prop.l2CacheSize >> 10, reps, steps);
    printf("# pageableMemoryAccess=%d  concurrentManagedAccess=%d\n",
           prop.pageableMemoryAccess, prop.concurrentManagedAccess);
    if (!prop.pageableMemoryAccess) {
        fprintf(stderr, "this GPU cannot read malloc() memory directly\n");
        return 1;
    }

    std::mt19937 rng(42);
    Result* out;
    CUDA_CHECK(cudaMallocManaged(&out, sizeof(Result)));
    unsigned long long* dsink;
    CUDA_CHECK(cudaMalloc(&dsink, sizeof(unsigned long long)));

    // --- L2 buffers: L2/4 so the chase is fully cache-resident ---
    size_t l2n = (size_t)prop.l2CacheSize / 4 / sizeof(unsigned);
    std::vector<unsigned> hl2(l2n);
    make_cycle(hl2, rng);
    Buffers l2 = make_buffers(hl2);

    // --- DRAM buffers: 1 GiB, far larger than L2, never warmed ---
    size_t drn = (1ull << 30) / sizeof(unsigned);
    Buffers dr;
    {
        std::vector<unsigned> hdr(drn);
        make_cycle(hdr, rng);
        dr = make_buffers(hdr);
    }  // drop the 1 GiB host copy before measuring
    print_thp_usage("AnonHugePages after allocation");

    // CUDA loads a kernel lazily on its first launch, and that load flushes
    // L2. Launch the chase kernel once, untimed, so the first L2 warm-up
    // below is not undone by it (see ../../latency/l2.cu).
    gmem_chase<<<1, 32>>>(l2.ptr[0], 0, 0, 0, out);
    CUDA_CHECK(cudaDeviceSynchronize());

    // --- L2-resident: warm, then chase; the reps keep it resident ---
    for (int k = 0; k < 4; k++) {
        warm_l2<<<prop.multiProcessorCount * 4, 256>>>(l2.ptr[k], l2n, dsink);
        CUDA_CHECK(cudaDeviceSynchronize());
        print_benchmark("L2 CACHE", l2.name[k], run_reps(reps, steps, l2.ptr[k], l2n, rng, out));
    }

    // --- DRAM: fresh random start each rep, no warming ---
    for (int k = 0; k < 4; k++)
        print_benchmark("DRAM", dr.name[k], run_reps(reps, steps, dr.ptr[k], drn, rng, out));

    free_buffers(l2);
    free_buffers(dr);
    cudaFree(dsink);
    cudaFree(out);
    return 0;
}

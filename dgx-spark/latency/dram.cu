// dram.cu — latency of global memory that is NOT in any cache.
//
// The chase buffer is far larger than L2 (default 1 GiB; L2 is 24 MiB on
// GB10, 60 MiB on H200) and is never warmed. Each repetition starts at a fresh random point of the
// cycle, so it walks addresses no earlier repetition has touched: every load
// misses L2 and goes to DRAM.
//
// Build: make dram
// Run:   build/dram [--buffer-kib N (default 1048576 = 1 GiB)] [--stride B]
//                   [--reps 101] [--steps 16384] [--seed 42] [--warmup 1]
//
// Note on --warmup: the untimed pass and the timed pass walk DIFFERENT
// segments of the cycle (the timed pass continues where the warm-up stops),
// so warming up does not turn this into an L2 measurement.

#include "../common/args.cuh"     // Args, parse_args()
#include "../common/chase.cuh"    // gmem_chase(), make_pattern(), print_row(), print_summary()
#include "../common/gpu.cuh"      // CUDA_CHECK
#include "../common/output.cuh"   // print_header(), cycle_length()

int main(int argc, char** argv) {
    Args a;
    parse_args(argc, argv, &a, "dram",
               "  --buffer-kib N    chase buffer size in KiB             (default 1048576 = 1 GiB)\n");
    if (a.buffer_kib == 0) a.buffer_kib = 1ull << 20;  // 1 GiB
    size_t n = a.buffer_kib * 1024 / sizeof(unsigned);   // elements in the buffer

    // A stride walk repeats after cycle_length elements. If the warm-up plus
    // the timed walk do not fit inside ONE cycle, the timed pass re-reads
    // addresses the warm-up just pulled into L2, and this program would
    // silently report an L2 number under the name "dram". Refuse instead.
    size_t walk = (size_t)(a.warmup + 1) * a.steps;
    size_t cyc = cycle_length(n, a.stride_bytes);
    if (walk > cyc) {
        fprintf(stderr,
                "dram: a walk of %zu loads would wrap a cycle of only %zu elements "
                "(stride %d B over %zu KiB). Lower --steps/--warmup or raise "
                "--buffer-kib.\n",
                walk, cyc, a.stride_bytes, a.buffer_kib);
        return 1;
    }
    print_header(argc, argv, a, n);

    // Building a 256M-element Sattolo cycle on the host takes a few seconds;
    // that is the price of a buffer large enough to defeat L2.
    std::mt19937 rng(a.seed);
    unsigned* dbuf;
    CUDA_CHECK(cudaMalloc(&dbuf, n * sizeof(unsigned)));
    {
        std::vector<unsigned> hbuf(n);
        make_pattern(hbuf, rng, a.stride_bytes);
        CUDA_CHECK(cudaMemcpy(dbuf, hbuf.data(), n * sizeof(unsigned),
                              cudaMemcpyHostToDevice));
    }  // free the 1 GiB host copy before measuring

    Result* out;
    CUDA_CHECK(cudaMallocManaged(&out, sizeof(Result)));

    std::uniform_int_distribution<unsigned> start(0, (unsigned)n - 1);

    std::vector<double> cpl, npl;
    for (int rep = 0; rep < a.reps; rep++) {
        gmem_chase<<<1, 32>>>(dbuf, start(rng), a.warmup, a.steps, out);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        print_row("dram", 0, 0, 32, a.steps, a.buffer_kib, a.stride_bytes,
                  a.seed, rep, *out);
        cpl.push_back((double)out->cycles / a.steps);
        npl.push_back((double)out->ns / a.steps);
    }
    print_summary("dram", cpl, npl);

    cudaFree(dbuf);
    cudaFree(out);
    return 0;
}

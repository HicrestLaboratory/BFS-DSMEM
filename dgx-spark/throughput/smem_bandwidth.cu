// smem_bandwidth.cu — the bandwidth of an SM's OWN shared memory.
//
// THE QUESTION
//   DSMEM moves ~10-17 GB/s into or out of one SM (cluster.cu, throughput.cu).
//   What does the same SM get from its own shared memory? That is the number
//   DSMEM has to be compared with: the speed of the memory the data comes
//   from and goes to.
//
// THE MEASUREMENT
//   One block per SM, on every SM at once (the 64 KiB buffer leaves no room
//   for a second block). Every thread does --steps accesses of --width bytes
//   to the block's own buffer, back to back, and thread 0 times the whole
//   block between two __syncthreads(). Each SM is independent, so
//     per SM:   bytes / cycles   (the hardware number: 32 banks x 4 bytes =
//               128 bytes per cycle is the most one SM's shared memory can do)
//     chip:     all bytes / the slowest block's time
//
// THE ACCESS (--op, --width, --stride)
//   read    acc ^= buf[i]   (the XOR keeps the loads from being optimized away)
//   write   buf[i] = i
//   Thread t of the block touches element t, then t + blockDim, t + 2 blockDim,
//   ... (mod the buffer): consecutive threads, consecutive elements.
//   --stride B puts consecutive threads B bytes apart instead (B a multiple of
//   --width), to see bank conflicts: with --width 4, stride 8 makes two
//   threads of a warp share each bank (a 2-way conflict), stride 128 makes all
//   32 share one bank (32-way).
//
// ONE KERNEL PER CASE
//   read / write x 4, 8, 16 bytes: six kernels written out by hand, so that
//   the timed loop holds one kind of access and no branch.
//
// Build: make smem_bandwidth
// Run:   build/smem_bandwidth --op read --width 16 --reps 11

#include <cstdint>

#include "../common/args.cuh"     // Args, parse_args()
#include "../common/gpu.cuh"      // CUDA_CHECK, smid(), globaltimer()
#include "../common/output.cuh"   // print_header(), print_stats_line(), median()

constexpr int BUFFER_BYTES = 64 * 1024;   // > half of the 100 KiB per SM: one block per SM

// What one block measured.
struct BlockTime {
    long long cycles;
    unsigned long long ns;
    unsigned sm;
    unsigned sink;   // touched only if the XOR of everything read is a magic value
};

// ---------------------------------------------------------------- one access
// One shared-memory access of 4, 8 or 16 bytes at a 32-bit shared address,
// written in PTX: `asm volatile` and `.volatile` make every access a real
// one, which the compiler can neither skip, nor keep in a register across
// passes, nor merge with another. A load returns the XOR of the words it read.

__device__ __forceinline__ unsigned load_4(uint32_t addr) {
    unsigned x;
    asm volatile("ld.volatile.shared.u32 %0, [%1];" : "=r"(x) : "r"(addr));
    return x;
}
__device__ __forceinline__ unsigned load_8(uint32_t addr) {
    unsigned x, y;
    asm volatile("ld.volatile.shared.v2.u32 {%0, %1}, [%2];" : "=r"(x), "=r"(y) : "r"(addr));
    return x ^ y;
}
__device__ __forceinline__ unsigned load_16(uint32_t addr) {
    unsigned x, y, z, w;
    asm volatile("ld.volatile.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(x), "=r"(y), "=r"(z), "=r"(w) : "r"(addr));
    return x ^ y ^ z ^ w;
}
__device__ __forceinline__ void store_4(uint32_t addr, unsigned v) {
    asm volatile("st.volatile.shared.u32 [%0], %1;" ::"r"(addr), "r"(v));
}
__device__ __forceinline__ void store_8(uint32_t addr, unsigned v) {
    asm volatile("st.volatile.shared.v2.u32 [%0], {%1, %1};" ::"r"(addr), "r"(v));
}
__device__ __forceinline__ void store_16(uint32_t addr, unsigned v) {
    asm volatile("st.volatile.shared.v4.u32 [%0], {%1, %1, %1, %1};" ::"r"(addr), "r"(v));
}

// ---------------------------------------------------------------- shared by the kernels

// The element this thread touches in its access number s: consecutive threads
// are stride_elems elements apart, and `mask` wraps around the buffer.
__device__ __forceinline__ unsigned element(unsigned mask, int stride_elems, int s) {
    return ((unsigned)(s * blockDim.x + threadIdx.x) * stride_elems) & mask;
}

// Before the accesses: fill the buffer. Returns its 32-bit shared address.
__device__ __forceinline__ uint32_t fill_buffer(unsigned char* smem) {
    for (int i = threadIdx.x; i < BUFFER_BYTES / 4; i += blockDim.x) ((unsigned*)smem)[i] = i;
    __syncthreads();
    return (uint32_t)__cvta_generic_to_shared(smem);
}

// After the timed loop: the block is done when its slowest thread is; thread 0
// records the time. `acc` is the XOR of everything read: using it keeps the
// loads from being optimized away.
__device__ __forceinline__ void finish(long long c0, unsigned long long t0, unsigned acc,
                                       BlockTime* out) {
    __syncthreads();
    const long long c1 = clock64();
    const unsigned long long t1 = globaltimer();
    if (acc == 0x9e3779b9u) atomicAdd(&out[blockIdx.x].sink, 1u);   // never true in practice
    if (threadIdx.x == 0) {
        out[blockIdx.x].cycles = c1 - c0;
        out[blockIdx.x].ns = t1 - t0;
        out[blockIdx.x].sm = smid();
    }
}

// ---------------------------------------------------------------- kernels
// All six have the same shape: `warmup` untimed passes of `steps` accesses,
// then one timed pass, all threads starting each pass together.

__global__ void read_4(int stride_elems, int steps, int warmup, BlockTime* out) {
    extern __shared__ __align__(16) unsigned char smem[];
    const uint32_t base = fill_buffer(smem);
    const unsigned mask = BUFFER_BYTES / 4 - 1;   // elements in the buffer, minus 1
    unsigned acc = 0;
    for (int pass = 0; pass < warmup; pass++) {   // the untimed passes
        __syncthreads();
        for (int s = 0; s < steps; s++) acc ^= load_4(base + element(mask, stride_elems, s) * 4);
    }
    __syncthreads();
    const long long c0 = clock64();
    const unsigned long long t0 = globaltimer();
#pragma unroll 8
    for (int s = 0; s < steps; s++) acc ^= load_4(base + element(mask, stride_elems, s) * 4);
    finish(c0, t0, acc, out);
}

__global__ void read_8(int stride_elems, int steps, int warmup, BlockTime* out) {
    extern __shared__ __align__(16) unsigned char smem[];
    const uint32_t base = fill_buffer(smem);
    const unsigned mask = BUFFER_BYTES / 8 - 1;   // elements in the buffer, minus 1
    unsigned acc = 0;
    for (int pass = 0; pass < warmup; pass++) {   // the untimed passes
        __syncthreads();
        for (int s = 0; s < steps; s++) acc ^= load_8(base + element(mask, stride_elems, s) * 8);
    }
    __syncthreads();
    const long long c0 = clock64();
    const unsigned long long t0 = globaltimer();
#pragma unroll 8
    for (int s = 0; s < steps; s++) acc ^= load_8(base + element(mask, stride_elems, s) * 8);
    finish(c0, t0, acc, out);
}

__global__ void read_16(int stride_elems, int steps, int warmup, BlockTime* out) {
    extern __shared__ __align__(16) unsigned char smem[];
    const uint32_t base = fill_buffer(smem);
    const unsigned mask = BUFFER_BYTES / 16 - 1;   // elements in the buffer, minus 1
    unsigned acc = 0;
    for (int pass = 0; pass < warmup; pass++) {   // the untimed passes
        __syncthreads();
        for (int s = 0; s < steps; s++) acc ^= load_16(base + element(mask, stride_elems, s) * 16);
    }
    __syncthreads();
    const long long c0 = clock64();
    const unsigned long long t0 = globaltimer();
#pragma unroll 8
    for (int s = 0; s < steps; s++) acc ^= load_16(base + element(mask, stride_elems, s) * 16);
    finish(c0, t0, acc, out);
}

__global__ void write_4(int stride_elems, int steps, int warmup, BlockTime* out) {
    extern __shared__ __align__(16) unsigned char smem[];
    const uint32_t base = fill_buffer(smem);
    const unsigned mask = BUFFER_BYTES / 4 - 1;   // elements in the buffer, minus 1
    unsigned acc = 0;
    for (int pass = 0; pass < warmup; pass++) {   // the untimed passes
        __syncthreads();
        for (int s = 0; s < steps; s++) store_4(base + element(mask, stride_elems, s) * 4, (unsigned)s);
    }
    __syncthreads();
    const long long c0 = clock64();
    const unsigned long long t0 = globaltimer();
#pragma unroll 8
    for (int s = 0; s < steps; s++) store_4(base + element(mask, stride_elems, s) * 4, (unsigned)s);
    finish(c0, t0, acc, out);
}

__global__ void write_8(int stride_elems, int steps, int warmup, BlockTime* out) {
    extern __shared__ __align__(16) unsigned char smem[];
    const uint32_t base = fill_buffer(smem);
    const unsigned mask = BUFFER_BYTES / 8 - 1;   // elements in the buffer, minus 1
    unsigned acc = 0;
    for (int pass = 0; pass < warmup; pass++) {   // the untimed passes
        __syncthreads();
        for (int s = 0; s < steps; s++) store_8(base + element(mask, stride_elems, s) * 8, (unsigned)s);
    }
    __syncthreads();
    const long long c0 = clock64();
    const unsigned long long t0 = globaltimer();
#pragma unroll 8
    for (int s = 0; s < steps; s++) store_8(base + element(mask, stride_elems, s) * 8, (unsigned)s);
    finish(c0, t0, acc, out);
}

__global__ void write_16(int stride_elems, int steps, int warmup, BlockTime* out) {
    extern __shared__ __align__(16) unsigned char smem[];
    const uint32_t base = fill_buffer(smem);
    const unsigned mask = BUFFER_BYTES / 16 - 1;   // elements in the buffer, minus 1
    unsigned acc = 0;
    for (int pass = 0; pass < warmup; pass++) {   // the untimed passes
        __syncthreads();
        for (int s = 0; s < steps; s++) store_16(base + element(mask, stride_elems, s) * 16, (unsigned)s);
    }
    __syncthreads();
    const long long c0 = clock64();
    const unsigned long long t0 = globaltimer();
#pragma unroll 8
    for (int s = 0; s < steps; s++) store_16(base + element(mask, stride_elems, s) * 16, (unsigned)s);
    finish(c0, t0, acc, out);
}

int main(int argc, char** argv) {
    Args a;
    a.block_size = 1024;
    a.steps = 4096;
    a.width = 16;
    parse_args(argc, argv, &a, "smem_bandwidth",
               "  --op OP           read | write                          (default read)\n"
               "  --width B         bytes per access: 4 | 8 | 16          (default 16)\n"
               "  --stride B        bytes between consecutive threads, a multiple of\n"
               "                    --width (default --width: no bank conflicts)\n"
               "  --block-size N    threads per block                     (default 1024)\n"
               "  --steps N         accesses per thread                   (default 4096)\n");

    // ---- check the arguments
    const char* op = a.op ? a.op : "read";
    const bool write = strcmp(op, "write") == 0;
    if (!write && strcmp(op, "read") != 0) {
        fprintf(stderr, "smem_bandwidth: --op must be read or write\n");
        return 1;
    }
    if (a.width != 4 && a.width != 8 && a.width != 16) {
        fprintf(stderr, "smem_bandwidth: --width must be 4, 8 or 16\n");
        return 1;
    }
    const int stride_bytes = a.stride_bytes ? a.stride_bytes : a.width;
    if (stride_bytes % a.width || stride_bytes > BUFFER_BYTES / 32) {
        fprintf(stderr, "smem_bandwidth: --stride must be a multiple of --width, at most %d\n",
                BUFFER_BYTES / 32);
        return 1;
    }
    if (a.block_size < 32 || a.block_size > 1024 || a.block_size % 32) {
        fprintf(stderr, "smem_bandwidth: --block-size must be a multiple of 32, 32..1024\n");
        return 1;
    }
    a.stride_bytes = stride_bytes;   // so the header records what ran

    const int sms = num_sms();

    char extra[200];
    snprintf(extra, sizeof extra, "# op: %s\n# width: %d\n# buffer_bytes: %d\n# blocks: %d\n",
             op, a.width, BUFFER_BYTES, sms);
    print_header(argc, argv, a, BUFFER_BYTES / 4, extra,
                 "benchmark,op,width,stride_bytes,block_size,blocks,steps,seed,rep,"
                 "bytes_per_block,cycles,ns,bytes_per_cycle_per_sm,gbps_per_sm,gbps_chip\n");

    // ---- one block per SM
    BlockTime* out;
    CUDA_CHECK(cudaMallocManaged(&out, sms * sizeof(BlockTime)));
    void (*kernel)(int, int, int, BlockTime*) = nullptr;   // the kernel of --op and --width
    if (!write && a.width == 4)  kernel = read_4;
    if (!write && a.width == 8)  kernel = read_8;
    if (!write && a.width == 16) kernel = read_16;
    if (write && a.width == 4)   kernel = write_4;
    if (write && a.width == 8)   kernel = write_8;
    if (write && a.width == 16)  kernel = write_16;
    CUDA_CHECK(cudaFuncSetAttribute((const void*)kernel,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, BUFFER_BYTES));
    const int stride_elems = stride_bytes / a.width;
    const double bytes_per_block = (double)a.block_size * a.steps * a.width;

    std::vector<double> per_sm, chip;
    for (int rep = 0; rep < a.reps; rep++) {
        CUDA_CHECK(cudaMemset(out, 0, sms * sizeof(BlockTime)));
        kernel<<<sms, a.block_size, BUFFER_BYTES>>>(stride_elems, a.steps, a.warmup, out);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        // Every block on its own SM: otherwise "per SM" would be wrong.
        std::vector<unsigned> seen;
        for (int b = 0; b < sms; b++) seen.push_back(out[b].sm);
        std::sort(seen.begin(), seen.end());
        if (std::unique(seen.begin(), seen.end()) != seen.end()) {
            fprintf(stderr, "smem_bandwidth: two blocks shared an SM\n");
            return 1;
        }

        // Per SM: the median block. Chip: everything over the slowest block.
        std::vector<double> bpc;
        unsigned long long slowest = 0;
        long long median_cycles = 0;
        unsigned long long median_ns = 0;
        for (int b = 0; b < sms; b++) {
            bpc.push_back(bytes_per_block / out[b].cycles);
            slowest = std::max(slowest, out[b].ns);
        }
        const double median_bpc = median(bpc);
        for (int b = 0; b < sms; b++)
            if (bpc[b] == median_bpc) { median_cycles = out[b].cycles; median_ns = out[b].ns; }
        const double gbps_sm = bytes_per_block / median_ns;   // bytes per ns = GB/s
        const double gbps_chip = bytes_per_block * sms / slowest;
        printf("smem_bandwidth,%s,%d,%d,%d,%d,%d,%d,%d,%.0f,%lld,%llu,%.3f,%.2f,%.1f\n", op, a.width,
               stride_bytes, a.block_size, sms, a.steps, a.seed, rep, bytes_per_block,
               median_cycles, median_ns, median_bpc, gbps_sm, gbps_chip);
        per_sm.push_back(median_bpc);
        chip.push_back(gbps_chip);
    }

    fprintf(stderr, "smem_bandwidth %s, %d B per access, threads %d B apart, %d blocks x %d threads\n", op,
            a.width, stride_bytes, sms, a.block_size);
    print_stats_line("B/cycle per SM", per_sm);
    print_stats_line("GB/s chip", chip);
    CUDA_CHECK(cudaFree(out));
    return 0;
}

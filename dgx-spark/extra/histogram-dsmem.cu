// histogram-dsmem.cu — is a DSMEM histogram faster than the alternatives?
//
// NVIDIA's motivating example for distributed shared memory is a histogram
// with more bins than one block's shared memory can hold: a cluster keeps the
// histogram in shared memory, split across its blocks, instead of falling
// back to atomics on global memory. Three ways to build the same histogram:
//
//   global   every element is an atomicAdd on the histogram in global memory
//            (served by L2). Works for any number of bins.
//   private  every block keeps a full copy of the histogram in its own shared
//            memory (fast local atomics), then adds it to global memory.
//            Only possible while all the bins fit in one block.
//   DSMEM    the bins are split across the blocks of a cluster; an element
//            whose bin lives on another block is counted with an atomicAdd on
//            that block's shared memory (map_shared_rank).
//
// Result on GB10: when the bins fit, the private copy is fastest; when they
// do not, global atomics beat DSMEM by 3.7-6.8x. Every DSMEM atomic is a separate
// 4-byte request through the SM-to-SM network, which handles only a few
// billion such requests per second for the whole chip, while L2 atomics run
// at ~27 billion per second.
//
// One run times one method (and, for DSMEM, one cluster size) over every bin
// count. Flags:
//   --memory M        global | private | dsmem (required)
//   --cluster-size N  dsmem: blocks per cluster, N >= 2 or max (required for dsmem)
//   --reps N          timed runs; the median is reported (default 11)
//
// OUTPUT: stdout = one CSV row per timed run (for SbatchMan: extra/experiments.yaml,
// plots in extra/plots.json); stderr = one median per bin count, for reading here.
//   benchmark,method,cluster_size,bins,hist_kib,elements,grid,block_size,rep,ms
//
// Build: make histogram-dsmem
// Run:   build/histogram-dsmem --memory dsmem --cluster-size max

#include <cooperative_groups.h>

#include "../common/args.cuh"      // Args, parse_args()
#include "../common/cluster.cuh"   // cluster_config(), allow_big_clusters()
#include "../common/gpu.cuh"       // CUDA_CHECK
#include "../common/output.cuh"    // median()

namespace cg = cooperative_groups;

constexpr int ARRAY_SIZE = 32 * 1024 * 1024;   // elements to count
constexpr int GRID = 1152;                     // blocks, rounded down to whole clusters for dsmem
constexpr int BLOCK = 256;                     // threads per block

// The "time" of a histogram that came out incorrect.
constexpr double WRONG = -1;

// ---------------------------------------------------------------- kernels
// All three use a grid-stride loop: thread t handles elements t, t + stride,
// t + 2*stride, ... so any grid size covers the whole input.

__global__ void hist_global(int* bins, const int* input, int n) {
    int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        atomicAdd(&bins[input[i]], 1);
}

__global__ void hist_private(int* bins, const int* input, int n, int nbins) {
    extern __shared__ int local[];             // this block's copy of all the bins
    for (int b = threadIdx.x; b < nbins; b += blockDim.x) local[b] = 0;
    __syncthreads();

    int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        atomicAdd(&local[input[i]], 1);        // shared-memory atomic, on this SM
    __syncthreads();

    for (int b = threadIdx.x; b < nbins; b += blockDim.x)
        if (local[b]) atomicAdd(&bins[b], local[b]);
}

__global__ void hist_dsmem(int* bins, const int* input, int n, int bins_per_block) {
    extern __shared__ int local[];             // this block's share of the bins
    cg::cluster_group cluster = cg::this_cluster();
    for (int b = threadIdx.x; b < bins_per_block; b += blockDim.x) local[b] = 0;
    cluster.sync();                            // every block's share is zeroed

    int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        int bin = input[i];
        int owner = bin / bins_per_block;      // which block of the cluster holds this bin
        int* owner_bins = cluster.map_shared_rank(local, owner);
        atomicAdd(&owner_bins[bin % bins_per_block], 1);   // usually on ANOTHER SM
    }
    cluster.sync();                            // all remote atomics have landed

    // Bins of rank r are bins r*bins_per_block ... (r+1)*bins_per_block - 1.
    int* my_bins = bins + cluster.block_rank() * bins_per_block;
    for (int b = threadIdx.x; b < bins_per_block; b += blockDim.x)
        if (local[b]) atomicAdd(&my_bins[b], local[b]);
}

// ---------------------------------------------------------------- host

// Random input spread uniformly over `nbins` bins, copied to the GPU.
void fill_input(int* d_input, int nbins) {
    std::vector<int> h(ARRAY_SIZE);
    unsigned seed = 12345;
    for (int i = 0; i < ARRAY_SIZE; i++) {
        seed = seed * 1664525u + 1013904223u;  // simple random generator
        h[i] = (int)((seed >> 8) % nbins);
    }
    CUDA_CHECK(cudaMemcpy(d_input, h.data(), ARRAY_SIZE * sizeof(int), cudaMemcpyHostToDevice));
}

// One way of building one histogram: what to launch.
struct Case {
    const char* method;   // "global", "private" or "dsmem"
    int cluster_size;     // dsmem: blocks per cluster; 1 for the other two
    int grid;             // blocks launched: a multiple of cluster_size
    int nbins;
    int* d_bins;          // the histogram, in global memory
    const int* d_input;   // the elements to count
};

// Clear the bins and build the histogram once (the launch is not waited for).
void build_histogram(const Case& c) {
    CUDA_CHECK(cudaMemset(c.d_bins, 0, c.nbins * sizeof(int)));
    if (strcmp(c.method, "global") == 0) {
        hist_global<<<c.grid, BLOCK>>>(c.d_bins, c.d_input, ARRAY_SIZE);
    } else if (strcmp(c.method, "private") == 0) {
        hist_private<<<c.grid, BLOCK, c.nbins * sizeof(int)>>>(c.d_bins, c.d_input, ARRAY_SIZE, c.nbins);
    } else {   // dsmem: each block holds nbins / cluster_size bins
        const int bins_per_block = c.nbins / c.cluster_size;
        cudaLaunchAttribute attr;
        cudaLaunchConfig_t cfg = cluster_config(c.grid, BLOCK, c.cluster_size, &attr,
                                                bins_per_block * sizeof(int));
        CUDA_CHECK(cudaLaunchKernelEx(&cfg, hist_dsmem, c.d_bins, c.d_input, ARRAY_SIZE,
                                      bins_per_block));
    }
    CUDA_CHECK(cudaGetLastError());
}

// Builds the histogram `reps` times, prints one CSV row per run and returns the
// median time in ms, or WRONG if the histogram is wrong: every element must be
// counted exactly once, so the bins must add up to ARRAY_SIZE.
double time_ms(const Case& c, int reps) {
    build_histogram(c);                        // warm-up, and the correctness check
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<int> h(c.nbins);
    CUDA_CHECK(cudaMemcpy(h.data(), c.d_bins, c.nbins * sizeof(int), cudaMemcpyDeviceToHost));
    long long total = 0;
    for (int v : h) total += v;
    if (total != ARRAY_SIZE) return WRONG;

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    std::vector<double> times;
    for (int r = 0; r < reps; r++) {
        CUDA_CHECK(cudaEventRecord(start));
        build_histogram(c);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        times.push_back(ms);
        printf("histogram-dsmem,%s,%d,%d,%d,%d,%d,%d,%d,%.4f\n", c.method, c.cluster_size, c.nbins,
               (int)(c.nbins * sizeof(int) / 1024), ARRAY_SIZE, c.grid, BLOCK, r, ms);
    }
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return median(times);
}

int main(int argc, char** argv) {
    Args a;
    a.reps = 11;
    a.cluster_size = -1;
    parse_args(argc, argv, &a, "histogram-dsmem",
               "  --memory M        global | private | dsmem                (required)\n"
               "  --cluster-size N  dsmem: blocks per cluster, N >= 2 or max (required for dsmem)\n");
    const char* method = a.memory ? a.memory : "";
    const bool dsmem = strcmp(method, "dsmem") == 0;
    if (!dsmem && strcmp(method, "global") != 0 && strcmp(method, "private") != 0) {
        fprintf(stderr, "histogram-dsmem: --memory must be global, private or dsmem\n");
        return 1;
    }
    if (dsmem && a.cluster_size < 2) {
        fprintf(stderr, "histogram-dsmem: --cluster-size must be given for dsmem, N >= 2 or max\n");
        return 1;
    }
    const int cs = dsmem ? a.cluster_size : 1;
    const int grid = GRID / cs * cs;   // whole clusters, whatever the cluster size

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    const int max_smem = (int)prop.sharedMemPerBlockOptin;   // most shared memory per block

    // Every bin count is divisible by 2, 4, 8, 12 and 16.
    const int bin_counts[] = {1536, 6144, 24576, 49152, 98304, 196608, 393216};
    const int max_bins = 393216;

    int *d_input, *d_bins;
    CUDA_CHECK(cudaMalloc(&d_input, ARRAY_SIZE * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_bins, max_bins * sizeof(int)));

    // Opt-ins: clusters bigger than 8, and shared memory above 48 KiB.
    allow_big_clusters((const void*)hist_dsmem);
    CUDA_CHECK(cudaFuncSetAttribute(hist_dsmem, cudaFuncAttributeMaxDynamicSharedMemorySize, max_smem));
    CUDA_CHECK(cudaFuncSetAttribute(hist_private, cudaFuncAttributeMaxDynamicSharedMemorySize, max_smem));

    printf("benchmark,method,cluster_size,bins,hist_kib,elements,grid,block_size,rep,ms\n");
    fprintf(stderr, "%s: %s, cluster of %d, %d elements, %d blocks of %d threads\n", prop.name,
            method, cs, ARRAY_SIZE, grid, BLOCK);

    for (int nbins : bin_counts) {
        const int hist_bytes = nbins * (int)sizeof(int);
        if (dsmem && nbins % cs != 0) {
            fprintf(stderr, "%8d bins: skipped, they do not split over %d blocks\n", nbins, cs);
            continue;
        }
        // private: the whole histogram in one block; dsmem: one block's share
        const bool fits = strcmp(method, "global") == 0 || hist_bytes / cs <= max_smem;
        if (!fits) {
            fprintf(stderr, "%8d bins %6d KiB  %8s\n", nbins, hist_bytes / 1024, "-");
            continue;
        }
        fill_input(d_input, nbins);
        const double ms = time_ms({method, cs, grid, nbins, d_bins, d_input}, a.reps);
        if (ms == WRONG) fprintf(stderr, "%8d bins %6d KiB  %8s\n", nbins, hist_bytes / 1024, "WRONG");
        else             fprintf(stderr, "%8d bins %6d KiB  %8.3f ms\n", nbins, hist_bytes / 1024, ms);
    }

    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_bins));
    return 0;
}

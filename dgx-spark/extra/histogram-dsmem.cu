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
// do not, global atomics beat DSMEM by 4-7x. Every DSMEM atomic is a separate
// 4-byte request through the SM-to-SM network, which handles only a few
// billion such requests per second for the whole chip, while L2 atomics run
// at ~27 billion per second.
//
// OUTPUT: stdout = one CSV row per timed run (for SbatchMan: extra/experiments.yaml,
// plots in extra/plots.json); stderr = the table of medians, for reading here.
//   benchmark,method,cluster_size,bins,hist_kib,elements,grid,block_size,rep,ms
//
// Build: make histogram-dsmem
// Run:   build/histogram-dsmem

#include <cooperative_groups.h>

#include "../common/cluster.cuh"   // cluster_config(), allow_big_clusters()
#include "../common/gpu.cuh"       // CUDA_CHECK
#include "../common/output.cuh"    // median()

namespace cg = cooperative_groups;

constexpr int ARRAY_SIZE = 32 * 1024 * 1024;   // elements to count
constexpr int GRID = 1152;                     // blocks: divisible by every cluster size used
constexpr int BLOCK = 256;                     // threads per block
constexpr int REPS = 11;                       // timed runs; the median is reported

// Special "times" for a table cell that holds no measurement.
constexpr double WRONG = -1;          // the histogram came out incorrect
constexpr double DOES_NOT_FIT = -2;   // the version cannot run with this many bins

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
    int nbins;
    int* d_bins;          // the histogram, in global memory
    const int* d_input;   // the elements to count
};

// Clear the bins and build the histogram once (the launch is not waited for).
void build_histogram(const Case& c) {
    CUDA_CHECK(cudaMemset(c.d_bins, 0, c.nbins * sizeof(int)));
    if (strcmp(c.method, "global") == 0) {
        hist_global<<<GRID, BLOCK>>>(c.d_bins, c.d_input, ARRAY_SIZE);
    } else if (strcmp(c.method, "private") == 0) {
        hist_private<<<GRID, BLOCK, c.nbins * sizeof(int)>>>(c.d_bins, c.d_input, ARRAY_SIZE, c.nbins);
    } else {   // dsmem: each block holds nbins / cluster_size bins
        const int bins_per_block = c.nbins / c.cluster_size;
        cudaLaunchAttribute attr;
        cudaLaunchConfig_t cfg = cluster_config(GRID, BLOCK, c.cluster_size, &attr,
                                                bins_per_block * sizeof(int));
        CUDA_CHECK(cudaLaunchKernelEx(&cfg, hist_dsmem, c.d_bins, c.d_input, ARRAY_SIZE,
                                      bins_per_block));
    }
    CUDA_CHECK(cudaGetLastError());
}

// Builds the histogram REPS times, prints one CSV row per run and returns the
// median time in ms, or WRONG if the histogram is wrong: every element must be
// counted exactly once, so the bins must add up to ARRAY_SIZE.
double time_ms(const Case& c) {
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
    for (int r = 0; r < REPS; r++) {
        CUDA_CHECK(cudaEventRecord(start));
        build_histogram(c);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        times.push_back(ms);
        printf("histogram-dsmem,%s,%d,%d,%d,%d,%d,%d,%d,%.4f\n", c.method, c.cluster_size, c.nbins,
               (int)(c.nbins * sizeof(int) / 1024), ARRAY_SIZE, GRID, BLOCK, r, ms);
    }
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return median(times);
}

// One table cell: the time, '-' if the version cannot run, 'WRONG' if the
// histogram was incorrect.
void cell(double ms) {
    if (ms == DOES_NOT_FIT) fprintf(stderr, " %8s", "-");
    else if (ms == WRONG)   fprintf(stderr, " %8s", "WRONG");
    else                    fprintf(stderr, " %8.3f", ms);
}

int main() {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    const int max_smem = (int)prop.sharedMemPerBlockOptin;   // most shared memory per block

    // Every bin count is divisible by 2, 4, 8 and 12, so the bins split
    // evenly across the blocks of any cluster tested.
    const int bin_counts[] = {1536, 6144, 24576, 49152, 98304, 196608, 393216};
    const int max_bins = 393216;
    const int cluster_sizes[] = {2, 4, 8, 12};

    int *d_input, *d_bins;
    CUDA_CHECK(cudaMalloc(&d_input, ARRAY_SIZE * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_bins, max_bins * sizeof(int)));

    // Opt-ins: clusters bigger than 8, and shared memory above 48 KiB.
    allow_big_clusters((const void*)hist_dsmem);
    CUDA_CHECK(cudaFuncSetAttribute(hist_dsmem, cudaFuncAttributeMaxDynamicSharedMemorySize, max_smem));
    CUDA_CHECK(cudaFuncSetAttribute(hist_private, cudaFuncAttributeMaxDynamicSharedMemorySize, max_smem));

    printf("benchmark,method,cluster_size,bins,hist_kib,elements,grid,block_size,rep,ms\n");
    fprintf(stderr, "%s: %d elements, %d blocks of %d threads. Time in ms, '-' = does not fit.\n\n",
            prop.name, ARRAY_SIZE, GRID, BLOCK);
    fprintf(stderr, "%8s %6s | %8s %8s | %8s %8s %8s %8s\n", "bins", "KiB", "global", "private",
            "DSMEM 2", "DSMEM 4", "DSMEM 8", "DSMEM 12");

    for (int nbins : bin_counts) {
        fill_input(d_input, nbins);
        const int hist_bytes = nbins * (int)sizeof(int);
        fprintf(stderr, "%8d %6d |", nbins, hist_bytes / 1024);

        // global atomics: no shared memory, always possible
        cell(time_ms({"global", 1, nbins, d_bins, d_input}));

        // private copy: only if the whole histogram fits in one block
        if (hist_bytes > max_smem) cell(DOES_NOT_FIT);
        else                       cell(time_ms({"private", 1, nbins, d_bins, d_input}));
        fprintf(stderr, " |");

        // DSMEM: only if one block's share of the bins fits in its shared memory
        for (int cluster_size : cluster_sizes) {
            if (hist_bytes / cluster_size > max_smem) cell(DOES_NOT_FIT);
            else cell(time_ms({"dsmem", cluster_size, nbins, d_bins, d_input}));
        }
        fprintf(stderr, "\n");
    }

    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_bins));
    return 0;
}

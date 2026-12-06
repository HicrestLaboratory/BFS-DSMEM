// cluster.cuh — launching thread block clusters.

#pragma once

#include "args.cuh"  // MAX_CLUSTER
#include "gpu.cuh"   // CUDA_CHECK

// A launch of `blocks` blocks of `threads` threads each, grouped in clusters
// of `cluster_size` blocks, with `dynamic_smem_bytes` of dynamic shared memory
// per block.
//
// The cluster size is a launch ATTRIBUTE. The configuration only holds a
// pointer to it, so the caller owns the attribute and must keep it alive
// until the launch:
//     cudaLaunchAttribute attr;
//     cudaLaunchConfig_t cfg = cluster_config(24, 128, 12, &attr);
//     cudaLaunchKernelEx(&cfg, kernel, arguments...);
inline cudaLaunchConfig_t cluster_config(int blocks, int threads, int cluster_size,
                                         cudaLaunchAttribute* attr,
                                         size_t dynamic_smem_bytes = 0) {
    attr->id = cudaLaunchAttributeClusterDimension;
    attr->val.clusterDim.x = cluster_size;
    attr->val.clusterDim.y = 1;
    attr->val.clusterDim.z = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(blocks, 1, 1);
    cfg.blockDim = dim3(threads, 1, 1);
    cfg.dynamicSmemBytes = dynamic_smem_bytes;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    return cfg;
}

// Clusters larger than 8 are "non-portable": CUDA only guarantees 8 on every
// cluster-capable GPU. GB10 accepts up to 12 and H100 / H200 up to 16, but
// only if the kernel opts in.
inline void allow_big_clusters(const void* kernel) {
    CUDA_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
}

// The largest cluster `kernel` can be launched with, in blocks of `threads`
// threads and `dyn_smem` bytes of dynamic shared memory: 12 on GB10, 16 on
// H100 / H200. Opts the kernel in to non-portable sizes first.
inline int max_cluster_size(const void* kernel, int threads, size_t dyn_smem = 0) {
    allow_big_clusters(kernel);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(1, 1, 1);
    cfg.blockDim = dim3(threads, 1, 1);
    cfg.dynamicSmemBytes = dyn_smem;
    int n = 0;
    CUDA_CHECK(cudaOccupancyMaxPotentialClusterSize(&n, kernel, &cfg));
    return n;
}

// --cluster-size / --blocks as given, or the largest cluster of `kernel` for
// `max`. Resolve before print_header(), so the metadata and the CSV carry the
// real number.
inline int resolve_cluster_size(int requested, const void* kernel, int threads,
                                size_t dyn_smem = 0) {
    return requested == MAX_CLUSTER ? max_cluster_size(kernel, threads, dyn_smem) : requested;
}

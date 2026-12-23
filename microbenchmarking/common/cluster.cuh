// cluster.cuh — launching thread block clusters.

#pragma once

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

// An empty kernel, only for asking the occupancy API about clusters.
__global__ void max_cluster_probe() {}

// The largest cluster the GPU schedules, for blocks of one warp and no
// dynamic shared memory: 12 on GB10, 16 on H100 / H200. The programs of
// throughput/ use it to check --cluster-size.
inline int max_cluster_size() {
    allow_big_clusters((const void*)max_cluster_probe);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(1, 1, 1);
    cfg.blockDim = dim3(32, 1, 1);
    int n = 0;
    CUDA_CHECK(cudaOccupancyMaxPotentialClusterSize(&n, (const void*)max_cluster_probe, &cfg));
    return n;
}

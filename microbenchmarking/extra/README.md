# Extra

Experiments that do not fit the other folders: a complete example (a
histogram), the size of the L1 cache, and the unified memory of GB10.

| program | measures |
|---|---|
| `histogram-dsmem` | one histogram built three ways: global atomics, a private copy per block, DSMEM |
| `l1_carveout` | how much L1 cache is left when a kernel uses shared memory |
| `unified-dram/unified-proof` | that CPU and GPU share one memory |
| `unified-dram/malloc-benchmark` | whether the allocator changes the latency |

```sh
make extra
sbatchman launch -f microbenchmarking/extra/experiments.yaml    # the histogram
build/l1_carveout
build/malloc-benchmark
```

Plots: `plots.json` (the histogram). How to build, run and plot is in the
[README](../../README.md) of the repository.

## Findings

- On GB10 a DSMEM histogram is **never the fastest**. On the H200 it wins at
  192 KiB.
- Using any shared memory shrinks the L1 cache to **20 KiB** unless the carveout
  is set by hand.
- GB10 really has one memory for CPU and GPU, but plain `malloc` makes random
  accesses more than twice as slow.

### The histogram

32 million elements, 1152 blocks of 256 threads. Median milliseconds; for DSMEM
the best cluster size:

| histogram | GB10 global | GB10 private | GB10 DSMEM | H200 NVL global | H200 NVL private | H200 NVL DSMEM |
|---|---|---|---|---|---|---|
| 6 KiB | 7.35 | **0.58** | 6.05 | 2.58 | **0.11** | 0.44 |
| 24 KiB | 1.60 | **0.59** | 5.13 | 0.74 | **0.12** | 0.44 |
| 96 KiB | 1.20 | **0.72** | 4.55 | 0.71 | **0.28** | 0.34 |
| 192 KiB | **1.22** | does not fit | 4.47 | 0.47 | 0.57 | **0.36** |
| 768 KiB | **1.23** | does not fit | 8.48 | **0.42** | does not fit | 0.54 |

![Histogram, GB10](../../slides/dgx-spark/images/extra/plots_histogram-global-vs-private-vs-dsmem.png)

- **On GB10, from 24 KiB up, DSMEM is 3.2 to 6.9 times slower than global
  atomics.** Every remote update is a separate 4-byte request, the worst case
  for the SM-to-SM network ([`../atomics`](../atomics/README.md)).
- When the bins fit in one block, the private copy wins on both GPUs. It loses
  on the H200 at 192 KiB because every block has to clear and merge its copy.
- Global atomics are slow with few bins: thousands of threads hit the same words.
- The `cluster.sync()` after the remote atomics cannot be made cheaper: see
  [`../barriers`](../barriers/README.md).

### L1 and shared memory are the same silicon

GB10 has 128 KiB per SM for both. The *carveout* is the split. Effective L1,
measured with a pointer chase:

| | effective L1 |
|---|---|
| no shared memory, carveout 0-25% | 88 KiB |
| no shared memory, carveout 50% | 56 KiB |
| no shared memory, carveout 75-100% | 20 KiB |
| 8 KiB of shared memory, **default carveout** | **20 KiB** |
| 8 KiB of shared memory, carveout set to 10% | **104 KiB** |

- The default gives almost everything to shared memory, however little is
  requested. One call to `cudaFuncSetAttribute` with
  `cudaFuncAttributePreferredSharedMemoryCarveout` gets the cache back.
- Do not go to 0%: every block reserves 1 KiB of shared memory for the system,
  so with 64 threads per block only 8 blocks fit on an SM instead of 24. From
  25% up there is no loss.

### One memory for CPU and GPU

- CUDA reports the GPU as integrated, and GPU and system see the same 121.7 GiB.
- Allocating 8 GiB with `cudaMalloc` takes 8.4 GiB of system memory.
- A kernel can write to a pointer from plain `malloc`, and the CPU reads the
  result without a copy.

The allocator still matters. Cycles per load:

| allocator | data in L2 | data in DRAM |
|---|---|---|
| `cudaMalloc` | 340 | **964** |
| `cudaMallocManaged` | 340 | 977 |
| `malloc` with 2 MiB pages | 340 | 977 |
| `malloc` (4 KiB pages) | 359 | **2288** |

With 4 KiB pages a random walk over 1 GiB misses address translation almost
every time.

## For a cluster-based BFS

- Allocate the graph with `cudaMalloc`, or with huge pages.
- Set the carveout explicitly in every kernel that uses shared memory.
- Do not scatter single remote atomics over a cluster on GB10.

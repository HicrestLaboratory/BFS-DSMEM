# Topology

Which SMs can work together, how many blocks run at once, and how far each SM
is from the rest of the chip. CUDA documents none of this, so it is measured.

| program | measures |
|---|---|
| `properties` | what the GPU says about itself, and the largest cluster it really accepts |
| `gpc` | which SMs belong to which GPC |
| `cluster_residency` | how many blocks are alive at the same time, with and without clusters |
| `l2_topology` | the L2 latency seen from every single SM |

```sh
make topology
build/gpc
build/properties
sbatchman launch -f microbenchmarking/topology/experiments.yaml   # cluster_residency, l2_topology
```

Plots: `gb10/plots.json` and `h200/plots.json`. How to build, run and plot is in
the [README](../../README.md) of the repository.

## Findings

- A cluster on GB10 has at most **12** blocks: one GPC, 12 SMs.
- With clusters, an SM holds at most **2** blocks, whatever their size (8 on the H200).
- **Clusters of 8 waste a third of GB10** as soon as only one block fits on an SM.
- An SM's distance from the interconnect depends only on its TPC's position in
  the GPC. Position 5 is the best, position 0 (SMs 0 and 1) the worst.

### The GPCs

All blocks of a cluster run on one GPC, so two SMs ever seen in the same
cluster share a GPC. `gpc` launches many clusters and merges these facts.

GB10 has 4 GPCs of 12 SMs, and `GPC = (smid / 2) % 4`:

```
GPC 0 (12 SMs): 0 1  8  9 16 17 24 25 32 33 40 41
GPC 1 (12 SMs): 2 3 10 11 18 19 26 27 34 35 42 43
GPC 2 (12 SMs): 4 5 12 13 20 21 28 29 36 37 44 45
GPC 3 (12 SMs): 6 7 14 15 22 23 30 31 38 39 46 47
```

A TPC is the pair of SMs `smid / 2`. So SM 0 and SM 1 are neighbours, but SM 0
and SM 2 are in different GPCs.

The H200 NVL (132 SMs) gives 12 groups of unequal size: one of 8 SMs, five of
16, two of 18, four of 2. They are the groups the scheduler puts in one
cluster; whether each is a physical GPC is not known.

### The largest cluster

| GB10 | without the opt-in | with `NonPortableClusterSizeAllowed` |
|---|---|---|
| `cudaOccupancyMaxPotentialClusterSize` | 8 | 12 |
| largest size that really runs | 8 | **12** |

The query answers for one kernel, not for the device: it changes when that
kernel opts in. The H200 runs clusters of 16.

### Blocks alive at the same time

GB10, no shared memory. The occupancy API and the measurement agree in every case.

| threads per block | no cluster | clusters of 2 | of 4 | of 8 | of 12 |
|---|---|---|---|---|---|
| 64 | 1152 (24 per SM) | **96** | **96** | **96** | **96** |
| 256 | 288 (6 per SM) | 96 | 96 | 96 | 96 |
| 1024 | 48 (1 per SM) | 48 | 48 | **32** | 48 |

![Blocks alive at once without shared memory, GB10](../../slides/dgx-spark/images/topology/plots_cluster-residency-blocks-alive-at-once-with-no-smem.png)

The cap of 2 blocks per SM appears only when the launch has a cluster
dimension. Registers, warps, shared memory, the carveout, the number of
clusters and the opt-in were each tested and ruled out. *Inference:* a hardware
resource that tracks the clusters on an SM.

With shared memory (128 threads per block, GB10):

| shared memory per block | no cluster | clusters of 4 | of 8 | of 12 |
|---|---|---|---|---|
| 32 KiB | 144 | 96 | 96 | 96 |
| 51 KiB (one block per SM) | 48 | 48 | **32** | 48 |

A cluster cannot leave its GPC. Once a cluster of 8 sits on a GPC of 12 SMs,
the other 4 SMs are too few for a second one.

![Blocks alive at once with shared memory, GB10](../../slides/dgx-spark/images/topology/plots_cluster-residency-blocks-alive-at-once-with-smem.png)

On the H200 NVL (64 threads, no shared memory): 4224 blocks without clusters,
1056 with clusters of 2, 992 of 4, 888 of 12.

### The distance of every SM

Median L2 latency on GB10, in cycles, by the TPC's position in its GPC:

| TPC position | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| GPC 0 | 343 | 331 | 320 | 336 | 324 | 312 |
| GPC 1, GPC 2 | 318 | 306 | 295 | 311 | 299 | 287 |
| GPC 3 | 341 | 329 | 318 | 334 | 322 | 310 |
| **minus the GPC's minimum** | **31** | **19** | **8** | **24** | **12** | **0** |

![L2 latency from every SM, GB10](../../slides/dgx-spark/images/topology/plots_l2-topology-latency-per-gpc-and-tpc.png)

The last row is the same in all four GPCs. The same six numbers come out of
the DSMEM latency matrix ([`../latency`](../latency/README.md)), a completely
different experiment. The simplest explanation is one meeting point per GPC
that all traffic crosses; timing cannot tell it from a bus or a crossbar.

On the H200 the median goes from 282 to 310 cycles, without such a clean pattern.

## For a cluster-based BFS

- Use clusters of 12, 6, 4 or 2 on GB10. Avoid 8.
- With 2 blocks per SM, only large blocks fill the 48 warp slots: two blocks of
  512 threads fill 67% of them, two of 128 only 17%.
- Put a block that serves the others on rank 10 or 11, not on rank 0.

## Open questions

- Which resource sets the cap on blocks per SM.
- What the H200's four groups of 2 SMs are.

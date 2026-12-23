# Throughput

How fast can data move between the blocks of a cluster: through DSMEM or
through global memory?

| program | measures |
|---|---|
| `smem_bandwidth` | a block's own shared memory: the ceiling |
| `p2p` | one block sends `--bytes` bytes to another |
| `reduce` | every block sends `--bytes` bytes to one root, which adds them up |
| `throughput` | an all-to-all replayed from a trace in `traces/`, with 5 ways to move the bytes |
| `cluster`, `cluster_gpu` | DSMEM under load, in one cluster and on the whole chip |

```sh
make throughput                              # the whole folder
build/p2p --method dsmem-push --cluster-size 2 --src 1 --dst 0 --bytes 4096 --block-size 256
sbatchman launch -f microbenchmarking/throughput/experiments.yaml
build/cluster --pattern ring --access coalesced   # not in experiments.yaml
```

Plots: `plot-p2p.json`, `plot-reduce.json`, `plots.json` and `plots-blocks.json`
(one curve per block). How to build, run and plot is in the
[README](../../README.md) of the repository.

The ways to move the bytes:

| method | how |
|---|---|
| `dsmem-push` | the sender writes into the receiver's shared memory |
| `dsmem-pull` | the receiver reads the sender's shared memory |
| `dsmem-bulk` | the copy engine (TMA) writes into the receiver's shared memory |
| `gmem-ldst` | through a buffer in global memory, with loads and stores |
| `gmem-tma` | the same, with the copy engine |

## Findings

- **On GB10, DSMEM is a low-latency path with little bandwidth.** It wins for
  small messages; global memory wins for large ones.
- **On the H200, DSMEM wins every point-to-point test**, and push is the best
  method.
- The difference is the SM-to-SM network. For large messages a GB10 SM takes
  about 2 B/cycle by push, an H200 SXM one 16.5. Global memory gives about 12
  on both.
- On GB10 the position matters: ranks 10 and 11 move data up to twice as fast
  as ranks 0 and 1.
- An unbalanced exchange hurts DSMEM much more than global memory.

### Own shared memory

Bytes per cycle per SM, 1024 threads. The 32 banks allow 128:

| access width | GB10 read | GB10 write | H200 NVL read | H200 NVL write |
|---|---|---|---|---|
| 4 B | 63.8 | 63.8 | 78.9 | 66.9 |
| 8 B | 124.9 | 127.6 | 125.4 | 110.1 |
| 16 B | 127.1 | 127.5 | 125.9 | 127.9 |

Bank conflicts follow the model exactly: with 4-byte reads, a stride of 16, 32,
64 and 128 B gives 32, 16, 8 and 4 B/cycle on both GPUs.

![Shared-memory bandwidth, GB10](../../slides/dgx-spark/images/throughput/plots_smem-bandwidth-by-access-width.png)

### Point to point

Cycles of the slower of the two blocks, barrier included, 256 threads per block:

| bytes | GB10 1 to 0: push | pull | global | GB10 11 to 10: push | pull | global | H200 SXM 1 to 0: push | pull | global |
|---|---|---|---|---|---|---|---|---|---|
| 128 | **1056** | 1240 | 1712 | **993** | 1131 | 1597 | **1060** | 1241 | 1768 |
| 1 KiB | 1491 | **1260** | 1753 | 1176 | **1146** | 1626 | **1111** | 1297 | 1800 |
| 4 KiB | 3178 | **1979** | 2047 | 2095 | **1573** | 1875 | **1407** | 1567 | 1975 |
| 8 KiB | 5191 | 3195 | **2400** | 3081 | **2178** | 2227 | **1638** | 1818 | 2147 |
| 32 KiB | 17322 | 7050 | **4218** | 9068 | 4337 | **3998** | **3101** | 3438 | 3967 |

GB10:

![Point to point, GB10](../../slides/dgx-spark/images/throughput/plot-p2p_p2p-256-threads.png)

H200 SXM:

![Point to point, H200 SXM](../../slides/h200/images/throughput-sxm/plot-p2p_p2p-256-threads.png)

- Small messages cost the same on both GPUs. What differs is the bandwidth.
- Push does not speed up with more threads on GB10: 17-18 thousand cycles for
  32 KiB from 32 to 1024 threads.
- The 32 KiB pull on GB10 varies between 6.5 and 9.9 thousand cycles with the
  code the compiler generates. Do not read much into the exact value.
- Over all sizes and thread counts (72 cases per pair), on the H200 SXM push and
  pull beat global memory every time. On GB10, ranks 1 to 0, push wins 43 and
  pull 50.

### Reduce

Every block but the root sends the same number of bytes. Cycles, root 0, 256
threads, the largest cluster (12 on GB10, 16 on the H200 SXM):

| bytes per sender | GB10 push | GB10 pull | GB10 global | H200 SXM push | H200 SXM pull | H200 SXM global |
|---|---|---|---|---|---|---|
| 128 | **1707** | 1851 | 2076 | **1611** | 1648 | 1926 |
| 512 | 3951 | 3162 | **2560** | **1884** | 2237 | 1975 |
| 2 KiB | 12293 | 6776 | **3379** | **2904** | 5485 | 3586 |
| 8 KiB | 45503 | 21898 | **5859** | 6397 | 15968 | **6218** |

![Reduce by cluster size, GB10](../../slides/dgx-spark/images/throughput/plot-reduce_reduce-by-cluster-size.png)

- Everything enters through one SM, so more senders do not add bandwidth.
- On GB10, root 10 instead of root 0 halves the push (23246 cycles at 8 KiB) and
  cuts the pull to 14839. Global memory does not change.
- On the H200 SXM push beats global memory in 31 cases out of 35, pull in 19.

### Unbalanced all-to-all

12 blocks, each sending a different amount to each other. The four
distributions go from balanced (`UNIMODALFLAT`) to very skewed
(`MONOTONEDECAY`, where one block sends 9 times the mean). Cycles per exchange:

| distribution, average message | GB10 push | pull | bulk | gmem-ldst | gmem-tma | H200 NVL best DSMEM | H200 NVL best global |
|---|---|---|---|---|---|---|---|
| UNIMODALFLAT, 16 B | 3074 | 3137 | **2725** | 4144 | 4039 | **2277** | 3495 |
| UNIMODALFLAT, 256 B | 5360 | **3786** | 6009 | 4267 | 4471 | **2147** | 3940 |
| UNIMODALFLAT, 2 KiB | 28161 | 14982 | 27767 | 8518 | **7508** | **3407** | 4743 |
| HEAVYTAIL, 16 B | 2818 | 3138 | **2726** | 4085 | 4050 | **2272** | 3865 |
| HEAVYTAIL, 256 B | 7553 | 5333 | 8717 | **4560** | 4751 | **2459** | 4149 |
| HEAVYTAIL, 1 KiB | 25728 | 16871 | 29724 | 6988 | **6449** | **4663** | 5857 |

![Time per exchange, GB10](../../slides/dgx-spark/images/throughput/plots_a2av-time-per-exchange.png)

- On GB10 global memory takes over at 512 B when the pattern is balanced, at
  256 B with HEAVYTAIL and UNIMODALPEAK, at 128 B with MONOTONEDECAY.
- From UNIMODALFLAT to MONOTONEDECAY at 512 B, the GB10 pull gets 2.5 times
  slower, the copy engine through global memory 1.3 times.
- The reason is the heavy sender: all its bytes cross its own SM's narrow
  connection. Through global memory it writes them once and L2 serves the reads.

![Busy time of every block, HEAVYTAIL, GB10](../../slides/dgx-spark/images/throughput/plots-blocks_a2av-per-block-heavytail.png)

### DSMEM under load

GB10, cluster of 12, 128 threads per block, every thread with one load in flight:

| who reads whom | coalesced | random |
|---|---|---|
| broadcast: everybody reads rank 0 | 9.8 GB/s | 0.71 GB/s |
| ring: each block reads the next, one GPC | 52 GB/s | 4.5 GB/s |
| ring on the whole chip, 4 clusters | 212 GB/s | 17 GB/s |

- One owner is a bottleneck: adding readers adds nothing.
- The limit is the number of requests, so 32 threads reading one 128-byte line
  are worth about 14 times 32 scattered reads.
- The four GPCs work independently.

## Which H200

- **H200 NVL**: the SbatchMan cluster `h200`. Shared-memory bandwidth and all-to-all.
- **H200 SXM**: a rented GPU (Modal). Point to point and reduce. The older
  point-to-point runs on the NVL used loops the compiler did not unroll; they
  give the same order (push, pull, global memory) but not the same cycles.

A lesson from those runs: write `i += (int)blockDim.x`. With the unsigned
`blockDim.x` the compiler may not unroll the loop, and every thread then waits
for one load at a time.

## For a cluster-based BFS

- On GB10, send small frontiers through DSMEM and large ones through global
  memory with the copy engine. The switch is at a few hundred bytes per pair in
  an all-to-all.
- Group remote accesses by owner and make them wide.
- Balance matters more than cheap work stealing: the busiest sender sets the pace.

## Open questions

- Why push is so much slower than pull for large messages on GB10.

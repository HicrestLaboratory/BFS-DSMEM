# Atomics

What does an `atomicOr`, `atomicAdd` or `atomicCAS` cost in each kind of
memory, and how fast do they run when blocks update each other's data?

| program | measures |
|---|---|
| `atomic-latency` | one atomic at a time, in own shared memory, DSMEM or global memory |
| `stencil` | atomics per second when every block updates its own tile and pushes a halo to its 4 neighbours |

```sh
make atomics
sbatchman launch -f microbenchmarking/atomics/experiments.yaml
build/stencil --memory dsmem --op add --tile 64 --sync-every-pass 0 --cluster-size 12
```

Plots: `plots.json`. How to build, run and plot is in the
[README](../../README.md) of the repository.

## Findings

- Alone, a DSMEM atomic costs **187-223 cycles** on GB10, about half of one in
  global memory (364-369).
- Under load it is the other way round on GB10: **one owner SM takes 18-39
  times fewer remote atomics than L2**.
- In the stencil, DSMEM pays off when the remote updates go to a **contiguous
  mailbox**, not straight into the neighbour's cells.
- With a `cluster.sync()` after every pass, the DSMEM mailbox beats the global one
  at every tile size on the H200 SXM. On GB10 it wins with small tiles, ties at
  32 x 32 and **loses at 64 x 64** (153 against 207).
- **Push the edges first**, then work on the interior: at 64 x 64 on GB10 the DSMEM
  mailbox goes from 153 to 232 and catches up with the global one.
- On GB10 equivalent versions of the kernels still differ by up to 16%. Do not draw
  conclusions from smaller gaps there.

### Latency

One thread, a chain of dependent atomics. Cycles per atomic:

| memory | GB10 `add`, `or` | GB10 `cas` | H200 NVL `add`, `or` | H200 NVL `cas` |
|---|---|---|---|---|
| own shared memory | 33 | 40 | 35 | 40 |
| DSMEM, rank 0 to the other ranks | 187-218 | 192-223 | 205-216 | 214-225 |
| global memory (L2) | 364 | 369 | 479 | 484 |

![atomicAdd latency, GB10](../../slides/dgx-spark/images/atomics/plots_atomicadd-latency.png)

- On GB10 a DSMEM atomic follows the TPC pattern of the loads
  ([`../latency`](../latency/README.md)): ranks 10 and 11 are the cheapest.
- `add` and `or` cost the same because the chain adds or sets 0, and the
  compiler emits the same instruction.
- The H200 numbers come from an earlier version of the program.

### Throughput against one owner

4096 threads on 8 blocks, 16 KiB of targets, no two threads on the same word.
Billions of atomics per second:

| target | GB10 `add` | `or` | `cas` | H200 NVL `add` | `or` | `cas` |
|---|---|---|---|---|---|---|
| each block's own shared memory | 305 | 1170 | 303 | 450 | 857 | 226 |
| global memory (L2) | 49 | 197 | 24 | 89 | 366 | 43 |
| shared memory of rank 0 (DSMEM) | **1.2** | 5.0 | 0.6 | 9.5 | 38 | 5.7 |
| shared memory of rank 10 (DSMEM) | **2.6** | 10.4 | 1.3 | 9.5 | 38 | 5.7 |

- The owner's position doubles the rate on GB10 and does not matter on the H200.
- When all 4096 threads hit one word, `atomicAdd` on GB10 drops to 2.2 in
  global memory and 0.16 on rank 0.
- The program that measured this (`atomic.cu`) was replaced by `stencil.cu` and
  is no longer in the repository.

### The stencil

One cluster arranged as a torus: 3 x 4 on GB10, 4 x 4 on the H200 SXM. Every
block owns a T x T tile, and 1/T of its atomics cross into a neighbour. The
interior is always updated in the block's own shared memory, except in `global`.
The edges go:

| `--memory` | where the edge atomics go |
|---|---|
| `dsmem` | straight into the neighbour's cells |
| `smem-dsmem-halo` | into a contiguous mailbox in the neighbour's shared memory |
| `smem-gmem-halo` | into the same mailbox, in global memory |
| `global` | no shared memory at all: the whole grid is in L2 |

`--push-first 1` (the two mailbox versions, with a sync every pass) pushes the
edges before the interior, so they travel while the block works on its own tile.

`atomicAdd`, billions per second over all blocks:

| T, sync | GB10 dsmem halo | dsmem | global halo | global | H200 SXM dsmem halo | dsmem | global halo | global |
|---|---|---|---|---|---|---|---|---|
| 16, no sync | 75.9 | 17.0 | **90.3** | 26.4 | 101.6 | 81.6 | **109.5** | 57.3 |
| 32, no sync | 204.4 | 54.5 | **276.1** | 42.8 | 304.9 | 255.3 | **319.2** | 88.1 |
| 64, no sync | 393.3 | 107.8 | **431.5** | 44.4 | 499.6 | 433.6 | **504.9** | 112.0 |
| 16, every pass | **22.5** | 11.9 | 19.6 | 17.0 | 28.3 | **28.4** | 16.9 | 24.0 |
| 32, every pass | 75.2 | 39.2 | **75.8** | 31.2 | **99.3** | 95.1 | 67.3 | 57.4 |
| 64, every pass | 153.1 | 78.0 | **207.3** | 38.4 | **253.9** | 235.6 | 207.7 | 88.7 |
| 16, every pass, push first | **24.2** | | 19.6 | | **29.3** | | 17.0 | |
| 32, every pass, push first | **82.5** | | 75.5 | | **106.4** | | 79.0 | |
| 64, every pass, push first | **231.6** | | 230.9 | | **275.0** | | 236.7 | |

GB10:

![atomicAdd stencil, GB10](../../slides/dgx-spark/images/atomics/plots_atomicadd-stencil-throughput.png)

H200 SXM:

![atomicAdd stencil, H200 SXM](../../slides/h200/images/atomics-sxm/plots_atomicadd-stencil-throughput.png)

The order of a pass, GB10 and H200 SXM:

![Order of a pass, GB10](../../slides/dgx-spark/images/atomics/plots_atomicadd-stencil-order-of-a-pass.png)

![Order of a pass, H200 SXM](../../slides/h200/images/atomics-sxm/plots_atomicadd-stencil-order-of-a-pass.png)

- **The layout matters on GB10.** The west and east edges are columns of the
  neighbour's tile, so a warp hits 32 different rows. At T = 16 without sync the
  contiguous mailbox is 4.5 times faster (76 against 17). On the H200 SXM it is
  1.2 times faster.
- **The sync exposes the transfer.** Without it nobody waits for the edges. With
  it, every pass waits for the atomics in flight and then empties the mailbox. On
  the H200 SXM that adds 0.40-0.51 us per pass with the DSMEM mailbox and
  0.74-0.82 with the global one. *Inference:* one more round trip to L2.
- **On GB10 a large halo is limited by DSMEM bandwidth.** There the sync adds
  0.34-0.41 us with the DSMEM mailbox up to T = 32, but 0.78 at T = 64, where
  every block pushes 1 KiB per pass; the global mailbox stays at 0.47-0.49.
- **Pushing first hides the transfer** behind the work on the interior. It helps
  from T = 32, when there is enough of it, and helps the slower transfer most.
- **`atomicCAS` on the global grid is slow**: it stops at 23 on GB10 and at 55 on
  the H200 SXM, about half of `atomicAdd`.
- **Use at least 512 threads per block.** With 128 there are only 4 warps per SM:
  two equivalent versions of the kernels differ by up to 44% on GB10. With 512
  they differ by 11% at T = 32, 5% at T = 64 and 16% at T = 8 and 16.

The H200 SXM is a rented GPU (Modal), not the H200 NVL of the other tables.

## For a cluster-based BFS

- Keep the visited bitmap in the owner's own shared memory, or in global memory.
- Do not send single remote atomics to a busy owner on GB10. Collect them in a
  contiguous mailbox and let the owner apply them.
- DSMEM is most useful for small frontiers, where every level ends in a sync.
- Send the remote part of the frontier first and process the local part while it
  travels.

## Open questions

- Why `atomicOr` runs about 4 times faster than `atomicAdd` in global memory
  and DSMEM, with the same kind of instruction.

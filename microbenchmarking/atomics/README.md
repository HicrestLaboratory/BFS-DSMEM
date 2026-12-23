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
- With a `cluster.sync()` after every pass, DSMEM wins at every tile size on
  the H200 SXM, but clearly only at 16 x 16 on GB10.
- On GB10 the results with 32 x 32 and 64 x 64 tiles depend on the generated code
  by up to 27%. Do not draw conclusions from small gaps there.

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

`atomicAdd`, billions per second over all blocks:

| T, sync | GB10 dsmem halo | dsmem | global halo | global | H200 SXM dsmem halo | dsmem | global halo | global |
|---|---|---|---|---|---|---|---|---|
| 16, no sync | **34.4** | 17.0 | **34.4** | 23.1 | 39.6 | 39.0 | **40.9** | 36.0 |
| 32, no sync | **70.7** | 55.2 | 55.5 | 39.8 | 68.1 | 66.4 | **69.0** | 55.9 |
| 64, no sync | **107.3** | 72.0 | 76.7 | 43.3 | 81.0 | 78.8 | **81.4** | 63.6 |
| 16, every pass | **18.3** | 10.7 | 14.3 | 16.2 | 23.3 | **23.7** | 15.3 | 18.3 |
| 32, every pass | **42.6** | 30.0 | 42.2 | 32.8 | 51.4 | **52.5** | 40.4 | 41.8 |
| 64, every pass | 75.0 | 43.2 | **84.1** | 40.8 | **73.4** | 72.7 | 67.1 | 57.3 |

GB10:

![atomicAdd stencil, GB10](../../slides/dgx-spark/images/atomics/plots_atomicadd-stencil-throughput.png)

H200 SXM:

![atomicAdd stencil, H200 SXM](../../slides/h200/images/atomics-sxm/plots_atomicadd-stencil-throughput.png)

- **The layout matters on GB10.** The west and east edges are columns of the
  neighbour's tile, so a warp hits 32 different rows. At T = 16 without sync
  that halves the throughput (17 against 34). On the H200 SXM it costs nothing
  with `add`.
- **The sync exposes latency.** Without it, `add` and `or` are sent and nobody
  waits. With it, every pass waits for the atomics in flight and then empties
  the mailbox. On the H200 SXM that adds about 0.29-0.34 us per pass with the
  DSMEM mailbox and 0.67-0.69 with the global one, whatever the tile, so it
  weighs most on small tiles. *Inference:* one more round trip to L2.
- **`atomicCAS` in global memory is slow**: it stops at 22 on GB10 and at 9 on
  the H200 SXM, where the DSMEM mailbox reaches 92.
- **On GB10 large tiles depend on the generated code.** Three versions of the
  kernels do the same atomics, with a few different instructions around them.
  T = 8 and 16 agree within a few percent, but at T = 64 with a sync the global
  halo gave 63 or 84, against 75 for the DSMEM halo: there is no winner there. On
  the H200 SXM two versions agree within 2% at T = 32 and 64.

The H200 SXM is a rented GPU (Modal), not the H200 NVL of the other tables.

## For a cluster-based BFS

- Keep the visited bitmap in the owner's own shared memory, or in global memory.
- Do not send single remote atomics to a busy owner on GB10. Collect them in a
  contiguous mailbox and let the owner apply them.
- DSMEM is most useful for small frontiers, where every level ends in a sync.

## Open questions

- Why `atomicOr` runs about 4 times faster than `atomicAdd` in global memory
  and DSMEM, with the same kind of instruction.
- Which detail of the generated code moves the large tiles on GB10 by up to 27%.

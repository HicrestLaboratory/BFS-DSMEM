# Barriers

What do `__syncthreads()`, `cluster.sync()` and `grid.sync()` cost, and where
does the time go?

| program | measures |
|---|---|
| `barriers-once` | one barrier per launch, clock before and after: the paper's method |
| `barriers-shared`, `barriers-l2`, `barriers-gmem` | the same, with a load after the barrier so that the clock cannot be read early |
| `barriers-warmed` | the steady state: many barriers back to back |
| `fence` | the pieces of `cluster.sync()`, and their cost on every SM |
| `l2-dependency` | whether DSMEM and the cluster barrier go through L2 |

```sh
make barriers
sbatchman launch -f dgx-spark/barriers/experiments.yaml
build/fence parts --cluster-size 2 --block-size 32
build/l2-dependency --cluster-size 2        # not in experiments.yaml
```

Plots: `gb10/` and `h200/`, one workspace per program (`plots-warp0.json` is
`barriers-once` with only warp 0). How to build, run and plot is in the
[README](../../README.md) of the repository.

## Findings

- `cluster.sync()` costs **381 cycles** on GB10 in a loop, with 2 blocks as
  with 12, and about 90 more the first time in a kernel.
- **Three quarters of it is a memory fence**, not synchronization. A barrier
  without the fence costs 98.
- The instruction set has no cluster-scope fence: the cluster fence is the
  GPU-wide one.
- **Neither DSMEM nor `cluster.sync()` goes through L2.**
- The fence is needed after remote writes and remote atomics.

### What a barrier costs

The first barrier of a kernel, median of warp 0, cycles:

| barrier | blocks | GB10, 32 threads | GB10, 256 | GB10, 1024 | H200 NVL, 32 | H200 NVL, 1024 |
|---|---|---|---|---|---|---|
| `__syncthreads()` | 1 | 6 | 6 | 59 | 7 | 30 |
| `cluster.sync()` | 2 | 473 | 474 | 648 | 448 | 666 |
| `cluster.sync()` | 12 | 472 | 474 | 641 | 484 | 750 |
| cluster barrier, relaxed arrive | 2 | 190 | 203 | 250 | 186 | 292 |
| cluster barrier, relaxed arrive | 12 | 190 | 204 | 250 | 222 | 386 |
| `grid.sync()` | 2 | 1321 | 1322 | 1474 | 1568 | 1675 |
| `grid.sync()` | 12 | 1258 | 1281 | 1444 | 1534 | 1614 |

![cluster.sync(), warp 0, GB10](../../slides/dgx-spark/images/barriers/plots-warp0_cluster-sync-one-cluster.png)

In a loop (`barriers-warmed`, 2 blocks of 32 threads, GB10): `cluster.sync()`
382, relaxed barrier 98, `grid.sync()` 1458.

### A trap: the clock can be read too early

The warp is stopped a few instructions after the barrier, not at it. The second
clock read can run before the wait is over. With `grid.sync()` and 128 threads
or more the median thread reports 130-250 cycles, while warp 0, which does the
work, reports about 1300.

![grid.sync(), every thread, GB10](../../slides/dgx-spark/images/barriers/plots-naive_grid-sync.png)

Three fixes: look only at warp 0, put a load after the barrier, or time many
barriers between one pair of clock reads.

### The pieces of `cluster.sync()`

It is a release fence, an arrive, a wait and an acquire. Cycles, in a loop:

| piece | GB10, 2 blocks, 32 threads | GB10, 2 blocks, 1024 | H200 NVL, 1 block, 32 | H200 NVL, 1 block, 1024 |
|---|---|---|---|---|
| `cluster.sync()` | 381 | 623 | 337 | 615 |
| the release and acquire fence alone (`fence.acq_rel.cluster`) | 282 | 326 | 266 | 345 |
| arrive + wait, no release fence | 98 | 167 | 73 | 131 |
| arrive alone | 44 | 59 | 55 | 62 |
| wait, when everybody has arrived | 24 | 28 | 19 | 26 |

![cluster.sync() in a loop, GB10](../../slides/dgx-spark/images/barriers/plots-fence_cluster-sync-mean-of-1000-iterations-after-warmup.png)

- With small blocks the pieces add up: 282 + 98 = 380.
- With 1024 threads 130 cycles are missing. Every warp runs its own fence, and
  after a barrier they all start together: above 8 warps they queue.

### Fences

| fence | compiles to (SASS) | GB10, 32 threads | GB10, 1024 threads |
|---|---|---|---|
| `fence.acq_rel.cta` | `MEMBAR.ALL.CTA` | 7 | 38 |
| `fence.acq_rel.cluster` | `MEMBAR.ALL.GPU` + `CCTL.IVALL` | 282 | 326 |
| `fence.acq_rel.gpu` | the same as `.cluster` | 282 | 326 |
| `fence.release.cluster` | `MEMBAR.ALL.GPU` | 281 | 312 |
| `fence.release.sync_restrict::shared::cta.cluster` | `MEMBAR.ALL.CTA` + `FENCE.VIEW.ASYNC.S` | **7** | **160** |
| `fence.acquire.cluster` | `CCTL.IVALL` | 4 | 98 |
| `fence.proxy.async.shared::cluster` | `MEMBAR.ALL.GPU` + `FENCE.VIEW.ASYNC.S` | 161 | 176 |

The restricted release orders only the calling block's **own** shared memory.
It fits *pull* (I fill my buffer, the others read it), not *push*. CUDA never
picks it for you. Check the PTX memory model before pairing it with a relaxed
barrier.

### The cost depends on the SM

One block per SM, GB10, cycles:

| TPC position | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| `cluster.sync()` | 377 | 353 | 333 | 364 | 340 | 326 |
| relaxed barrier | 96 | 84 | 71 | 89 | 77 | 64 |
| GPU fence | 282 | 270 | 262 | 276 | 264 | 262 |

The order of the positions is that of the DSMEM and L2 latencies
([`../topology`](../topology/README.md)), and the GPC does not matter.
*Inference:* the signal goes to a unit inside the GPC and back.

### Not through L2

One cluster of 2 measures while every other block of GB10 floods L2 (two runs,
cycles):

| measured | idle | flood of loads | flood of atomics |
|---|---|---|---|
| L2 load (control) | 326-340 | **1070-2846** | **884-990** |
| DSMEM load | 210 | 210 | 210 |
| `cluster.sync()` | 399 | 398-399 | 398 |
| GPU fence | 289 | 288 | 288 |
| relaxed barrier | 113 | **172-181** | 113 |

The flood is real, and DSMEM and the barrier do not notice it.

### The fence is not optional

A remote atomic is sent and forgotten. The fence is what makes the SM wait
until it has arrived. In a one-off test on the DSMEM histogram
([`../extra`](../extra/README.md)), replacing the `cluster.sync()` after the
remote atomics with a relaxed barrier crashed the program. Keeping the blocks
alive avoided the crash, but the counts were wrong in 200 runs out of 200.

## For a cluster-based BFS

- Budget about 380 cycles per `cluster.sync()` with small blocks, 620 with
  1024 threads.
- Keep the full barrier after any remote write or atomic.
- When nothing has to be published, a relaxed arrive costs about 100 cycles.
- Split the barrier: arrive early, do other work, wait late.

## Open questions

- Why the relaxed barrier slows down under a flood of L2 loads while the full
  one does not.
- Where the ~70 unexplained cycles of a kernel's first barrier go.
- Which unit makes the fences of more than 8 warps queue.
- The cost of the fence with real writes in flight.

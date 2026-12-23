# Latency

How long does ONE load take, from each memory a thread can reach? One program
per memory, all measured the same way: the pointer chase of
[`../common/chase.cuh`](../common/chase.cuh).

| program | measures |
|---|---|
| `smem` | the block's own shared memory: the baseline |
| `dsmem` | another block's shared memory (DSMEM), for every pair of ranks of a cluster |
| `l1` | global memory that is in the SM's L1 cache |
| `l2` | global memory that is in the L2 cache |
| `dram` | global memory that is in no cache |

Build, run and plot as described in the [README](../../README.md) of the
repository, from its root: `make latency`,
`sbatchman launch -f microbenchmarking/latency/experiments.yaml`, and the workspace
`microbenchmarking/latency/gb10/plots.json` (`microbenchmarking/latency/h200/plots.json` for the H200).

```sh
build/dsmem --cluster-size 4 --reps 11
build/l2 --buffer-kib 6144 --stride 64
build/l2 --help
```

## Findings

- On GB10 a load from another block's shared memory costs **149-211 cycles**,
  0.44-0.62 of an L2 hit. On the H200 NVL it is 184-211, 0.65-0.74 of an L2 hit.
- **The nearest rank is not the cheapest.** The cost depends on where each of
  the two SMs sits in the GPC, not on the distance between them.
- **There is no prefetcher.** A regular stride helps only inside a 32-byte sector.

### One load from each memory

Median, random chase:

| memory | GB10 cycles | GB10 ns | H200 NVL cycles | H200 NVL ns |
|---|---|---|---|---|
| own shared memory | **32.9** | 13.7 | **28.6** | 16.1 |
| own shared memory, through a mapped pointer | 36.9 | 15.3 | 35.3 | 19.8 |
| L1 | 43.2 | 18.0 | 39.6 | 22.2 |
| **DSMEM**, largest cluster | **149-211** | 62-88 | **184-211** | 103-118 |
| L2 (6 MiB buffer) | **340.1** | 141.4 | **283.4** | 159.0 |
| DRAM (1 GiB buffer) | **963.9** | 400.8 | **662.4** | 371.5 |

![Latency against the size of the buffer, GB10](../../slides/dgx-spark/images/latency/plots_chain-latency.png)

- Shared memory is faster than an L1 hit.
- `map_shared_rank()` returns a generic pointer, and the load compiles to `LD`
  instead of `LDS`. That costs 4 cycles on GB10 and 7 on the H200. Reach your
  own shared memory through the `__shared__` array.
- GB10's memory is slow in bandwidth, not in latency: 401 ns against 371.

### Every rank against every rank

GB10, cluster of 12. Rank 0 reading rank *d*, in cycles:

| target | 0 (own) | 1 | 2, 3 | 4, 5 | 6, 7 | 8, 9 | 10, 11 |
|---|---|---|---|---|---|---|---|
| cycles | 36.9 | **210.9** | 198.9 | 187.9 | 203.9 | 191.9 | **179.9** |

![Every rank reading every rank, GB10](../../slides/dgx-spark/images/latency/plots_dsmem-matrix.png)

One formula gives the whole matrix, with no error:

    latency(k -> d) = 148.9 + w[TPC of k] + w[TPC of d]

| ranks | 0, 1 | 2, 3 | 4, 5 | 6, 7 | 8, 9 | 10, 11 |
|---|---|---|---|---|---|---|
| *w* (cycles) | 31 | 19 | 8 | 24 | 12 | 0 |

- The cost is the same in both directions, and does not depend on the cluster size.
- On the H200 NVL (cluster of 16) the same kind of formula fits with no error too:
  183.5 cycles plus 0 to 15 per end. There the term belongs to the SM, not to the TPC.
- Two SMs of the same TPC gain nothing: rank 0 to 1 is the **worst** pair (210.9),
  rank 10 to 11 the best (148.9).
- [`../topology`](../topology/README.md) finds the same six numbers from L2
  latencies. This looks like a star: every request crosses one meeting point
  in the GPC.
- [`../barriers`](../barriers/README.md) shows that DSMEM does not go through L2.

### Random against regular

Cycles per load:

| stride | GB10 L2 | GB10 DRAM | H200 NVL L2 | H200 NVL DRAM |
|---|---|---|---|---|
| random | 340.1 | 963.9 | 283.4 | 662.4 |
| 4 B | 80.5 | 155.1 | 72.2 | 96.0 |
| 8 B | 117.7 | 267.0 | 103.3 | 150.3 |
| 16 B | 192.1 | 490.8 | 163.1 | 258.4 |
| 32 B | 341.2 | 938.2 | 286.0 | **484.9** |
| 128 B | 341.2 | 943.4 | 285.8 | 660.7 |

![Stride against random, L2, GB10](../../slides/dgx-spark/images/latency/plots_stride-l2.png)

- Data arrives in 32-byte sectors. With a 4-byte stride 8 loads share a sector:
  one pays the trip, seven are L1 hits. `(340.1 + 7 x 43.2) / 8 = 80.3`,
  measured 80.5.
- From 32 B on, a regular stream costs what a random one does.
- Shared memory, DSMEM and buffers that fit in L1 do not change with the stride.
- On the H200 a 32 B stride in DRAM costs less than random. *Inference:* it
  moves 64 bytes at a time from DRAM to L2.

### For a cluster-based BFS

- Put a structure that every block reads on rank 10 or 11: 31 cycles less per
  access than on rank 0.
- Reading a neighbour list in order gets the rest of each sector for free, and
  nothing more. Any lookahead must come from the algorithm.
- These are latencies of one thread alone. Under load DSMEM saturates early:
  see [`../throughput`](../throughput/README.md).

## The flags

Every program accepts `--reps`, `--steps`, `--seed`, `--warmup` and
`--stride`; `l1`, `l2` and `dram` also `--buffer-kib`; `dsmem` also
`--cluster-size` and `--gpc`.

`--stride` selects the access pattern. Without it the chase is a random cycle;
with a number of bytes it is a fixed stride, so `--stride 4` is the linear
walk and `--stride 128` touches a new cache line with every load. The pattern
lives in the *contents* of the buffer: the kernel always runs the same
`idx = buf[idx]` loop, so the only thing that differs between a random and a
stride run is the sequence of addresses. That is what makes the comparison a
fair test of whether anything prefetches.

## The output

`smem`, `l1`, `l2` and `dram` write the same columns, one row per repetition:

```
benchmark,cluster_size,distance,block_size,steps,buffer_kib,stride_bytes,seed,rep,
cycles,ns,cycles_per_load,ns_per_load,ghz,chasers,warp,reader,target,smid_reader,smid_target
```

Fields that do not apply to a program are `0`; `stride_bytes` is `0` for the
random cycle. `ghz` is cycles / ns of that repetition: the clock frequency the
SM really ran at. `dsmem` has its own columns (one row per reader, target and
repetition, with the SMs the two ranks were on).

Among the `#` lines, `cycle_length` is the number of distinct elements the
chase visits before it repeats. A stride that divides the buffer size visits
only every *n*-th element. `dram` refuses to run if the walk would repeat,
because the second pass would then find the data in L2 and be reported as
DRAM.

## Why it is done this way

- **A dependent chase** (`idx = buf[idx]`): the next address is unknown until
  the current load returns, so nothing overlaps and the time per step is the
  latency.
- **One random cycle** (Sattolo's algorithm) through every element: no short
  loops that would shrink the working set, no order a prefetcher can guess.
- **An untimed warm-up pass** absorbs one-off costs (instruction cache, the
  DSMEM address mapping). The timed pass continues along the cycle, so it
  walks different addresses and the warm-up cannot turn a DRAM chase into an
  L2 one.
- **L1 is warmed inside the kernel.** L1 belongs to one SM and does not
  survive a kernel launch, so only the same thread, on the same SM, right
  before the timed pass can fill it.
- **A dummy launch before L2 is warmed.** CUDA loads a kernel the first time
  it is launched, and that load empties L2. Without the dummy launch the first
  launch of the chase kernel undoes the warm-up, and the first ~50 repetitions
  read DRAM while the cache refills.
- **`cluster.sync()` after a DSMEM chase.** A block's shared memory is freed
  when the block exits; the barrier keeps the target block alive while its
  memory is read.
- **The final index is written out** (`sink`), or the compiler deletes the loop.
- **Cycles and nanoseconds both.** `clock64()` does not depend on the clock
  frequency; `%globaltimer` gives wall time; their ratio is the frequency.
- **Every repetition is a row.** The spread is where scheduling and contention
  show up; a median alone would hide them.
- **The stride is in the data, not in the loop.** `idx += n` would make every
  address known in advance, the loads would overlap, and the program would
  measure throughput. Keeping `idx = buf[idx]` and putting the stride into the
  buffer keeps the dependency while making the addresses predictable: if the
  latency drops, only a prefetcher can be the cause.

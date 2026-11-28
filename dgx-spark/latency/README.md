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
`sbatchman launch -f dgx-spark/latency/experiments.yaml`, and the workspace
`dgx-spark/latency/gb10/plots.json` (`dgx-spark/latency/h200/plots.json` for the H200).

```sh
build/dsmem --cluster-size 4 --reps 11
build/l2 --buffer-kib 6144 --stride 64
build/l2 --help
```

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

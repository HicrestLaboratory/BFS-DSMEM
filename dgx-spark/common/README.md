# Common

The headers shared by all the programs. There is nothing to run here, but the
way every number is measured is decided here.

| header | what it holds |
|---|---|
| `gpu.cuh` | `CUDA_CHECK`, `num_sms()`, `smid()`, `globaltimer()`, `spin()`, the default buffer size `SBUF` |
| `args.cuh` | `Args` and `parse_args()`: the command-line flags. Each program sets its own defaults before parsing |
| `cluster.cuh` | `cluster_config()`, `allow_big_clusters()`, `max_cluster_size()`: launching clusters |
| `chase.cuh` | the pointer chase: how every latency is measured |
| `output.cuh` | the `#` lines, the CSV header, medians and the summary on stderr |
| `topology.cuh` | `discover_topology()`: which SM is in which GPC, measured at run time |

The conventions (CSV on stdout, summary on stderr, every repetition a row) are
in the [README](../../README.md) of the repository.

## What we learnt about measuring

Each row gave a wrong number before it was caught.

| mistake | what it looked like | what the code does now |
|---|---|---|
| timing a loop of independent loads | latencies far too low: the loads overlap | the next address is the value just loaded (`chase()`) |
| a random order with short loops | a tiny working set, always in cache | one single cycle through every element (`make_cycle()`) |
| not using what was loaded | 26 TB/s, 85 times the hardware: the compiler deleted the loop | the result is always written out |
| warming L2 before the kernel's first launch | L2 at 349 or 420 cycles instead of 340: loading the kernel empties L2 | one untimed launch first, then the warm-up |
| looking only at the median | that same drift stayed hidden | every repetition is printed |
| a stride that divides the buffer | a "DRAM" test that reads L2 | `cycle_length()` is checked before running |
| reading the clock right after a barrier | `grid.sync()` at 130 cycles instead of 1300 | see [`../barriers`](../barriers/README.md) |
| choosing the variant inside the timed loop | about 100 cycles more per barrier | one kernel per variant |
| a `printf` in a timed kernel | about 60 cycles more: an extra fence | nothing but the measurement |
| `this_grid()` between the two clock reads | about 300 cycles more | handles are built before the first clock read |
| `i += blockDim.x`, which is unsigned | the loop is not unrolled on `sm_90`, and every load waits for the one before | `i += (int)blockDim.x` |
| a `__device__` array as the global buffer | about 230 cycles more per launch on GB10 | `cudaMalloc` |
| `cudaOccupancyMaxPotentialClusterSize` read as a device constant | the same GPU answers 8 or 12 | `max_cluster_size()` opts in first |
| assuming the layout of the GPCs | the H200's groups have 2 to 18 SMs | `discover_topology()` measures it |

# Optimizing Breadth-First Search on the NVIDIA DGX Spark

Breadth-First Search (BFS) is a foundational graph primitive whose performance on GPUs is limited not by arithmetic throughput but by irregular memory access, fine-grained synchronization, and load imbalance. The NVIDIA Hopper and Blackwell architectures introduce *thread block clusters* and *Distributed Shared Memory* (DSMEM), which allow thread blocks co-scheduled on the same GPU Processing Cluster (GPC) to read, write, and perform atomics on each other's shared memory through a dedicated SM-to-SM interconnect, bypassing the L2 cache and global memory. This thesis investigates whether DSMEM can be exploited to accelerate BFS on the NVIDIA DGX Spark, a desktop-class system built around the GB10 Grace Blackwell superchip.

The work proceeds in three stages. First, DSMEM on the GB10 is characterized through microbenchmarks measuring latency, throughput, and atomic performance as a function of cluster size and access pattern, establishing the limitations of the programming model and analytical upper bounds on achievable speedup. Second, the state of the art in GPU-accelerated BFS is surveyed, covering graph partitioning, work stealing, Tensor-Core-based traversal, and compact data representations. Third, informed by both, a DSMEM-based BFS is designed and implemented: a 2D-partitioned traversal in which frontier exchange between blocks of a cluster occurs through remote shared-memory atomics — a hybrid of the shared-memory and message-passing paradigms — complemented by an intra-cluster work-stealing mechanism and an assessment of the Microscaling Integer (MXINT) data type. The implementation is evaluated on synthetic (Graph500 RMAT) and real-world graphs against state-of-the-art baselines.

## The repository

Everything here measures one thing at a time on the GPU and writes it down as CSV. A program is one `.cu` file with a `main()`; an experiment is a list of commands in an `experiments.yaml`; a plot is a tab of a `plots*.json` workspace.

| where | what |
|---|---|
| `microbenchmarking/common/` | headers shared by the programs, each including only what it uses: `gpu.cuh` (error checking, the SM a thread runs on, clocks), `cluster.cuh` (cluster launches), `args.cuh` (the command-line flags), `output.cuh` (the CSV header, statistics), `chase.cuh` (the pointer chase: how every latency is measured), `topology.cuh` (which SMs belong to which GPC, measured at run time) |
| `microbenchmarking/topology/` | which SMs form a GPC, how many blocks run at once, L2 latency from every SM, what the GPU says about itself |
| `microbenchmarking/latency/` | latency of one load from each memory: own shared memory, another block's (DSMEM), L1, L2, DRAM |
| `microbenchmarking/throughput/` | moving data: shared-memory bandwidth, point to point, an unbalanced all-to-all in a cluster, DSMEM under load |
| `microbenchmarking/atomics/` | `atomicOr` / `atomicAdd` / `atomicCAS`: latency, and throughput under contention |
| `microbenchmarking/barriers/` | what `__syncthreads()`, `cluster.sync()` and `grid.sync()` cost, and the pieces `cluster.sync()` is made of |
| `microbenchmarking/extra/` | a histogram three ways, L1 size, unified memory |
| `parser.py` | turns the output of the jobs into the tables the plots read |
| `tools/` | export the plots as images; the helpers the plots share |
| `slides/` | the slides, with the images of both machines |

## Build and run a program

```sh
make                 # every program -> build/   (nvcc -O3 -arch=sm_121, for GB10)
make ARCH=sm_90      # on an H100 / H200
make fence           # one program -> build/fence
make barriers        # every program of one folder
make list            # every program and its source

build/fence parts --cluster-size 12 --block-size 256
build/l2 --help
```

A program prints `#` lines (the command, the GPU, the seed: enough to repeat
the run), then a CSV header, then the rows, on stdout; a summary for the
person at the terminal goes to stderr. The comment at the top of each `.cu`
says what it measures, how, and what its columns are.

## Run the experiments

The experiments are run with [SbatchMan](https://sbatchman.readthedocs.io/),
always from the root of the repository, like `make`: a job runs in the
directory `sbatchman launch` was started in, and the commands of every
`experiments.yaml` (`build/<program>`, `microbenchmarking/throughput/traces/...`) are
relative to the root.

The first time, tell SbatchMan which machine this is. The name decides which
values the experiments use where the two GPUs differ (`per_cluster` in the
`experiments.yaml`, e.g. the largest cluster: 12 or 16 blocks):

```sh
sbatchman init                            # creates SbatchMan/
sbatchman set-cluster-name gb10           # DGX Spark; h200 for an H200
sbatchman configure local --name local    # how the jobs run: on this machine
```

For another GPU choose a new name and add it to every `per_cluster`.

```sh
sbatchman launch -f microbenchmarking/barriers/experiments.yaml                  # every job of a folder
sbatchman launch -f microbenchmarking/barriers/experiments.yaml -t 'fence*'      # a subset, by tag
sbatchman status
```

The output of every job is kept under
`SbatchMan/experiments/<machine>/local/<tag>/<timestamp>/`. SbatchMan does not
launch a job that already exists: pass `--force` to run it again, or
`sbatchman archive` the old ones.

## Look at the results

From the root of the repository:

```sh
sbatchman visualize                    # GB10 (the SbatchMan cluster "gb10")
MACHINE=h200 sbatchman visualize       # the H200 jobs (cluster "h200")
MACHINE=h200-sxm sbatchman visualize   # the H200 SXM jobs (Modal): p2p, reduce, stencil
```

This runs `parser.py` over the jobs of that machine, writes
`SbatchMan/data.sqlite`, and opens the plot builder; open a workspace there
with "Import workspace" (e.g. `microbenchmarking/barriers/gb10/plots-naive.json`). The
tabs use the app's own controls (x, y, group, facets, error bars, reference
lines); the little Python they share is in `tools/plot_helpers.py`, which the app
finds through the `script_paths` of the workspace.

Two machines. The reference lines and the y-axis maximum ("Y max") of a tab are
numbers of one machine, so the eight workspaces that need them come in one copy
per machine: a `gb10/` folder and an `h200/` folder next to it. Each copy is an
ordinary workspace, edited in the app on its own; a change common to both (a
query, a title) is made in each. For another GPU, copy a folder and change its
numbers. The workspaces without such lines sit at the top of their folder and
serve both machines (their Y max fits both).

To write every tab of a workspace as a PNG without opening the browser:

```sh
PY=$(head -1 $(which sbatchman) | sed 's/^#!//')
$PY tools/export_images.py SbatchMan/data.sqlite microbenchmarking/barriers/gb10/plots-naive.json \
    slides/dgx-spark/images/barriers
```

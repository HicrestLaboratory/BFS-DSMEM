#!/usr/bin/env python3
"""Synthetic traces for throughput.cu: simple, balanced patterns, in the same
file format as the axccl traces next to this script.

    python3 microbenchmarking/throughput/traces/make_synthetic_traces.py    (from the repository root)

writes seven files. The first four are for a cluster of 12 blocks (ranks):

  P2P_SM0-SM1_pairs.log      rank 0 -> rank 1 only: the slowest DSMEM pair
                             (physical SM 0 -> SM 1; rank 0 sits on the worst TPC)
  P2P_SM10-SM11_pairs.log    rank 10 -> rank 11 only: the fastest pair
                             (physical SM 40 -> SM 41), the default of transfer.cu
  SYNTH_RING_pairs.log       rank (k+1) % 12 -> rank k, for every k: the
                             `--pattern ring` of cluster.cu, where rank k
                             reads rank k+1
  SYNTH_BROADCAST_pairs.log  rank 0 -> every other rank: the
                             `--pattern broadcast` of cluster.cu, where every
                             rank reads rank 0

The direction follows cluster.cu: a block READS its target, so the data flows
from the target to the reader. With `throughput --method dsmem-pull` the
reader copies it, as in cluster.cu.

The other three are a gather: every other rank -> the root, the same S bytes
each (the root's own part stays where it is).

  SYNTH_GATHER-SM0-SM1_pairs.log    root = rank 0 (physical SM 0, the worst
                                    TPC), clusters of 2, 4, 8, 12 and 16
                                    ranks (16: H200 only)
  SYNTH_GATHER-SM10-SM11_pairs.log  root = rank 10 (physical SM 40, the best
                                    TPC on GB10), cluster of 12 ranks only
  SYNTH_GATHER-SM14-SM15_pairs.log  root = rank 14, cluster of 16 ranks only:
                                    the same on the H200

They hold several cluster sizes for the same S, so throughput.cu takes
--cluster-size to pick one. (Not GATHER_SM0-SM1_pairs.log: throughput.cu
labels a trace with the text between the first `_` and `_pairs`, which would
be SM0-SM1, the label of the P2P trace.)

Every non-zero message is S bytes: S = 16, 32, ..., 16384 (16 KiB, the
shared-memory size the benchmarks use) for the first four files, S = 128,
256, ..., 8192 for the gathers (at 8 KiB the root of 12 ranks receives 88 KiB,
close to the 99 KiB a block can have). One `iteration` per (cluster size, S).
All the pairs are written, the zero ones included.

Unlike the axccl traces, `avg_msgsize` here is S, the size of EACH non-zero
message, not the average over all pairs: that is what `throughput
--avg-msgsize` selects, and what the plots put on the x axis.

Columns (the axccl `_pairs.log` format):
    nranks,iteration,avg_msgsize,avgoverallbuffersize,src_rank,dst_rank,sendsize,recvsize
"""

from pathlib import Path

SIZES = [16 << i for i in range(11)]          # 16 B ... 16 KiB
GATHER_SIZES = [128 << i for i in range(7)]   # 128 B ... 8 KiB


def p2p_0_to_1(src, dst, n):
    return src == 0 and dst == 1


def p2p_10_to_11(src, dst, n):
    return src == 10 and dst == 11


def ring(src, dst, n):
    return src == (dst + 1) % n


def broadcast(src, dst, n):
    return src == 0 and dst != 0


def gather_to(root):
    return lambda src, dst, n: dst == root and src != root


# File name -> (pattern, cluster sizes, message sizes). throughput.cu labels a
# trace with the text between the first `_` and `_pairs`: SM0-SM1, SM10-SM11,
# RING, BROADCAST, GATHER-SM0-SM1, GATHER-SM10-SM11, GATHER-SM14-SM15.
PATTERNS = {"P2P_SM0-SM1_pairs.log": (p2p_0_to_1, [12], SIZES),
            "P2P_SM10-SM11_pairs.log": (p2p_10_to_11, [12], SIZES),
            "SYNTH_RING_pairs.log": (ring, [12], SIZES),
            "SYNTH_BROADCAST_pairs.log": (broadcast, [12], SIZES),
            "SYNTH_GATHER-SM0-SM1_pairs.log": (gather_to(0), [2, 4, 8, 12, 16], GATHER_SIZES),
            "SYNTH_GATHER-SM10-SM11_pairs.log": (gather_to(10), [12], GATHER_SIZES),
            "SYNTH_GATHER-SM14-SM15_pairs.log": (gather_to(14), [16], GATHER_SIZES)}


def write_trace(filename, sends, cluster_sizes, sizes):
    """One file: for every cluster size n and size S, the full n x n matrix."""
    with open(filename, "w") as f:
        f.write("nranks,iteration,avg_msgsize,avgoverallbuffersize,"
                "src_rank,dst_rank,sendsize,recvsize\n")
        iteration = 0
        for n in cluster_sizes:
            for size in sizes:
                for src in range(n):
                    for dst in range(n):
                        b = size if sends(src, dst, n) else 0
                        f.write(f"{n},{iteration},{size},{size},{src},{dst},{b},{b}\n")
                iteration += 1


if __name__ == "__main__":
    here = Path(__file__).resolve().parent   # the traces are written next to this script
    for filename, (sends, cluster_sizes, sizes) in PATTERNS.items():
        write_trace(here / filename, sends, cluster_sizes, sizes)
        print(f"wrote {here / filename}")

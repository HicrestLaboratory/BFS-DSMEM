"""make_h200_workspaces.py — the H200 copies of the plot workspaces that draw
reference lines.

The reference lines of a tab (the app's "Horizontal lines" / "Vertical lines")
are numbers measured on one machine: the latency of a load from each memory
level, and the sizes of the caches. The workspaces in dgx-spark/ hold the GB10
numbers; this script writes a copy of each one with the H200 numbers into an
h200/ folder next to it. Everything else in the copies is identical, so edit
the GB10 workspace and run this script again:

    python3 tools/make_h200_workspaces.py

Workspaces without reference lines work for both machines as they are.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "dgx-spark"

WORKSPACES = ["barriers/plots-naive.json", "barriers/plots-warp0.json", "barriers/plots-shared.json",
              "barriers/plots-l2.json", "barriers/plots-gmem.json", "barriers/plots-fence.json",
              "latency/plots.json"]

# GB10 value -> (H200 value, H200 label).
HORIZONTAL = {   # latency of one load, in cycles (latency/experiments.yaml on each machine)
    33: (29, "SMEM 29"),
    200: (210, "DSMEM 210"),
    340: (283, "L2 283"),
    966: (662, "GMEM 662"),
}
VERTICAL = {     # cache sizes, in KiB (the "Chain latency" tab)
    128: (256, "256 KiB: L1 + SMEM"),
    24576: (51200, "50 MiB: L2"),
}


def translate(lines, table):
    """Replace the value and the label of every reference line found in `table`."""
    for line in lines:
        if line["value"] in table:
            line["value"], line["label"] = table[line["value"]]


for name in WORKSPACES:
    workspace = json.load(open(ROOT / name))
    for tab in workspace["tabs"]:
        for panel in [tab["single"]] + tab["grid"]["panels"]:
            translate(panel.get("yLines", []), HORIZONTAL)
            translate(panel.get("xLines", []), VERTICAL)
    target = ROOT / Path(name).parent / "h200" / Path(name).name
    target.parent.mkdir(exist_ok=True)
    json.dump(workspace, open(target, "w"), indent=2)
    print(target.relative_to(ROOT.parent))

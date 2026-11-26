"""export_images.py — every tab of a plot workspace as a PNG, drawn by
SbatchMan's own renderer (the one behind `sbatchman visualize`), without
opening the browser. One file per tab: <out_dir>/<workspace>_<tab>.png

Run from the root of the repository, with the Python of sbatchman:

    PY=$(head -1 $(which sbatchman) | sed 's/^#!//')
    $PY tools/export_images.py SbatchMan/data.sqlite dgx-spark/barriers/gb10/plots-naive.json \
        slides/dgx-spark/images/barriers

The database is the one `sbatchman visualize` builds with parser.py; for the
H200 build it with MACHINE=isarco and use the workspaces in the h200/ folders
(tools/make_h200_workspaces.py).
"""
import json
import re
import sys
import tempfile
from pathlib import Path

from sbatchman.visualize.utils import db
from sbatchman.visualize.utils.export import export_workspace

db_path, workspace_path, out_dir = sys.argv[1:4]
workspace = json.load(open(workspace_path))

# The workspaces call their database "data" (the app names a database after its file).
db.DB_REGISTRY["data"] = str(Path(db_path).resolve())
# Where the tabs' one-line scripts import from (tools/plot_helpers.py).
sys.path += workspace.get("script_paths", [])
# The app passes a grid's figure size to the renderer; the exporter reads it
# from the tab's style instead.
for tab in workspace["tabs"]:
    grid = tab.get("grid", {})
    if grid.get("figureWidth") and grid.get("figureHeight"):
        tab["style"] = {"width_in": grid["figureWidth"], "height_in": grid["figureHeight"]}

# The exporter names the files after the tab labels; rename them to
# <workspace>_<tab>.png, in lower case, as the slides expect.
prefix = Path(workspace_path).stem
Path(out_dir).mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory() as tmp:
    for tab in workspace["tabs"]:
        result = export_workspace({**workspace, "tabs": [tab]}, tmp, formats=("png",))
        for error in result["errors"]:   # e.g. an experiment that has no data on this machine
            print(f"skipped {error['tab']}: {error['error']}", file=sys.stderr)
        for written in result["written"]:
            slug = re.sub(r"[^a-z0-9]+", "-", tab["label"].lower()).strip("-")
            target = Path(out_dir) / f"{prefix}_{slug}.png"
            Path(written).replace(target)
            print(target)

# save_images.py — render every tab of an sbatchman-visualize workspace to PNG,
# as the app would: the tab's SQL (at most 10000 rows, the app's limit), its
# transform and its layout script. One file per tab: <out_dir>/<workspace>_<tab>.png
#
# Run with the Python of sbatchman (it has pandas and matplotlib):
#     PY=$(head -1 $(which sbatchman) | sed 's/^#!//')
#     $PY tools/save_images.py SbatchMan/data.sqlite dgx-spark/barriers/plots-warp0.json slides/images/barriers
import json, os, re, sqlite3, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

db_path, workspace, out_dir = sys.argv[1:4]
os.makedirs(out_dir, exist_ok=True)
ws = json.load(open(workspace))
dpi = ws.get("style", {}).get("dpi", 160)
prefix = os.path.splitext(os.path.basename(workspace))[0]
db = sqlite3.connect(db_path)
for t in ws["tabs"]:
    p = t["single"]
    slug = re.sub(r"[^a-z0-9]+", "-", t["label"].lower()).strip("-")
    g = {"df": pd.read_sql(p["sql"], db).head(10000), "pd": pd}
    if g["df"].empty:   # e.g. an experiment that failed on this machine
        print(f"skipped {prefix}_{slug}: no data", file=sys.stderr)
        continue
    exec(p["transformScript"], g)
    exec(p["layoutScript"], g)
    fig = plt.figure()
    try:
        g["customize_matplotlib"](fig, fig.gca(), {})
        fig.savefig(os.path.join(out_dir, f"{prefix}_{slug}.png"), dpi=dpi)
    except Exception as e:   # one broken tab should not stop the others
        print(f"skipped {prefix}_{slug}: {e}", file=sys.stderr)
        plt.close(fig)
        continue
    plt.close(fig)
    print(os.path.join(out_dir, f"{prefix}_{slug}.png"))

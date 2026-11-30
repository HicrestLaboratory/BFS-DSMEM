"""plot_helpers.py — the little Python the plot workspaces share.

The tabs of the workspaces (dgx-spark/*/plot*.json) are configured with
SbatchMan's own controls: x, y, group, scales, facets, error bars, reference
lines. Two things have no control in the app, and are written here once
instead of in every tab:

  * how the numbers on a logarithmic axis are written (32, 1 Ki, 64 KiB
    instead of 2^5, 2^10, 2^16);
  * writing each point's value next to it.

A tab uses them with one line:

    Tick formatter:   from plot_helpers import plain as format_tick
    Layout script:    from plot_helpers import label_values as customize_matplotlib

SbatchMan finds this file through the "script_paths" of the workspace, which
are relative to the directory `sbatchman visualize` is started in: "tools",
so it has to be started from the root of the repository.
"""
import numpy as np
from matplotlib.collections import QuadMesh


def plain(value, axis):
    """A number as it is: 32, 1024, 0.5."""
    return f"{value:g}"


def _with_unit(value, units):
    """value, divided by 1024 while it is at least 1024, with the unit it reached."""
    for unit in units[:-1]:
        if value < 1024:
            return f"{value:g}{unit}"
        value /= 1024
    return f"{value:g}{units[-1]}"


def bytes_on_x(value, axis):
    """x axis in bytes: 16, 512, 1 Ki, 32 Ki. The y axis stays plain."""
    if axis != "x":
        return plain(value, axis)
    return _with_unit(value, ["", " Ki", " Mi", " Gi"])


def kib_on_x(value, axis):
    """x axis in KiB: 64 KiB, 1 MiB, 2 GiB. The y axis stays plain."""
    if axis != "x":
        return plain(value, axis)
    return _with_unit(value, [" KiB", " MiB", " GiB"])


def _short(value):
    """199.4 -> 199, 14.62 -> 14.6: whole numbers from 100 up, 3 digits below."""
    return f"{value:.0f}" if abs(value) >= 100 else f"{value:.3g}"


def label_values(fig, ax, config):
    """Write every value in the plot: above each point of a line, above each
    bar, inside each cell of a heatmap."""
    if config.get("tick_formatter"):
        # A tab with both a tick formatter and a layout script gets one y tick
        # per data value from the app: give the y axis its ordinary ticks back.
        ax.set_yscale(ax.get_yscale())
        ax.yaxis.set_major_formatter(lambda value, position: f"{value:g}")
    for line in ax.get_lines():
        if line.get_linestyle() == "None" or len(line.get_xdata()) != len(set(line.get_xdata())):
            continue   # the caps of the error bars, or a reference line: not data
        for x, y in zip(line.get_xdata(), line.get_ydata()):
            ax.annotate(_short(y), (x, y), textcoords="offset points", xytext=(0, 9),
                        ha="center", fontsize=11, color="0.25")
    crowded = len(ax.patches) > 12   # e.g. a cluster of 16: upright labels would overlap
    for bar in ax.patches:
        height = bar.get_height()
        ax.annotate(_short(height), (bar.get_x() + bar.get_width() / 2, height),
                    textcoords="offset points", xytext=(0, 3), ha="center",
                    va="bottom" if crowded else "baseline", rotation=90 if crowded else 0,
                    fontsize=11, color="0.25")
    # A heatmap is a QuadMesh (pcolormesh) since SbatchMan 2.0.4, an image before.
    for mesh in [m for m in ax.collections if isinstance(m, QuadMesh)] + ax.images:
        ax.grid(False)   # no grid lines across the cells
        cells = np.ma.asarray(mesh.get_array())
        if isinstance(mesh, QuadMesh):
            corners = mesh.get_coordinates()   # (rows + 1, columns + 1, 2)
            centers = (corners[:-1, :-1] + corners[1:, 1:]) / 2
            cells = cells.reshape(centers.shape[:2])
        else:
            centers = np.stack(np.meshgrid(np.arange(cells.shape[1]),
                                           np.arange(cells.shape[0])), axis=-1)
        middle = (cells.min() + cells.max()) / 2
        size = 11 if cells.shape[1] <= 12 else 8   # 16 columns: 11 pt would touch
        for row in range(cells.shape[0]):
            for column in range(cells.shape[1]):
                value = cells[row, column]
                if np.ma.is_masked(value):
                    continue   # an empty cell
                x, y = centers[row, column]
                # white on the dark cells, black on the light ones (viridis)
                ax.text(x, y, _short(value), ha="center", va="center", fontsize=size,
                        color="white" if value < middle else "black")

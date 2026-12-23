"""plot_helpers.py — the little Python the plot workspaces share.

The tabs of the workspaces (microbenchmarking/*/plot*.json) are configured with
SbatchMan's own controls: x, y, group, scales, facets, error bars, reference
lines, value labels, tick formats. One thing has no control in the app: an
axis in bytes, whose numbers carry a binary unit (1 Ki, 64 KiB, 2 GiB instead
of 1024, 65536, 2^31). A tab uses it with one line:

    Tick formatter:   from plot_helpers import bytes_on_x as format_tick

SbatchMan finds this file through the "script_paths" of the workspace, which
are relative to the directory `sbatchman visualize` is started in: "tools",
so it has to be started from the root of the repository.
"""


def _with_unit(value, units):
    """value, divided by 1024 while it is at least 1024, with the unit it reached."""
    for unit in units[:-1]:
        if value < 1024:
            return f"{value:g}{unit}"
        value /= 1024
    return f"{value:g}{units[-1]}"


def bytes_on_x(value, axis):
    """x axis in bytes: 16, 512, 1 Ki, 32 Ki. The y axis as it is."""
    if axis != "x":
        return f"{value:g}"
    return _with_unit(value, ["", " Ki", " Mi", " Gi"])


def kib_on_x(value, axis):
    """x axis in KiB: 64 KiB, 1 MiB, 2 GiB. The y axis as it is."""
    if axis != "x":
        return f"{value:g}"
    return _with_unit(value, [" KiB", " MiB", " GiB"])

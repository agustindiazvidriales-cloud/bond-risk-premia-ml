"""Shared figure style (static print figures for the manuscript).

Colours follow a validated categorical order (blue, orange, aqua, yellow);
benchmarks are drawn in neutral grey. Lines are direct-labelled so identity
never relies on colour alone, grids and axes are kept recessive.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
GREY = "#8a8a8a"
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"
SHADE = "#efefef"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9,
    "axes.labelsize": 8.5,
    "axes.edgecolor": "#bdbdbd",
    "axes.labelcolor": TEXT2,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": TEXT2,
    "ytick.color": TEXT2,
    "xtick.major.size": 2.5,
    "ytick.major.size": 0,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "lines.linewidth": 1.5,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def shade_recessions(ax, rec, start=None, end=None):
    """Shade NBER recession months (rec: monthly 0/1 Series with PeriodIndex)."""
    r = rec.copy()
    if start is not None:
        r = r[r.index >= start]
    if end is not None:
        r = r[r.index <= end]
    on = None
    for t, v in r.items():
        if v == 1 and on is None:
            on = t
        if v == 0 and on is not None:
            ax.axvspan(on.to_timestamp(), t.to_timestamp(), color=SHADE, lw=0, zorder=0)
            on = None
    if on is not None:
        ax.axvspan(on.to_timestamp(), r.index[-1].to_timestamp(), color=SHADE, lw=0, zorder=0)


def end_label(ax, x, y, text, color, dy=0.0):
    ax.annotate(text, (x, y), xytext=(4, dy), textcoords="offset points", va="center", fontsize=7.5,
                color=TEXT, annotation_clip=False)
    ax.plot([x], [y], marker="o", ms=3.5, color=color, mec="white", mew=0.8, zorder=5)

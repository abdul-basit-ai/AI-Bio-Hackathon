"""Shared plotting style (validated categorical palette, recessive grid, thin marks)."""
import matplotlib as mpl
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, MAGENTA, VIOLET, GREEN, RED, YELLOW = "#257de0", "#f47230", "#00b894", "#ee7fac", "#6a4ce2", "#008a17", "#ec4647", "#f2a600"
GRAY, LGRAY = "#8a8a8a", "#c2c2c2"


def setup():
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "figure.facecolor": "white", "axes.facecolor": "white", "font.size": 10,
        "text.color": INK, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 11,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "xtick.color": INK2, "ytick.color": INK2,
        "legend.frameon": False, "font.family": "DejaVu Sans"})

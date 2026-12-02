import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 200, "font.size": 12, "axes.titlesize": 14, "axes.labelsize": 12,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
    "grid.linewidth": 0.6, "legend.frameon": False, "figure.facecolor": "white", "axes.titleweight": "bold",
})
MODEL_COL = {"GNN": "#0072B2", "CNN": "#E69F00", "ExtraTrees": "#009E73", "Omni": "#CC79A7", "CORAL": "#999999"}

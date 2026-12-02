import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr, pearsonr

FINAL = Path(__file__).resolve().parents[1]
MODEL = FINAL.parents[1]
ROOT = MODEL.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MODEL / "GNN"))
from MODEL.COMMON import data

RES = FINAL / "results"
FIG = FINAL / "figures"
PROTS = ["PP7", "MS2", "Qb"]
PCOL = {"PP7": "#0072B2", "MS2": "#D55E00", "Qb": "#009E73"}
SEEDS = [42, 123, 2026]
GNN = MODEL / "GNN"


def table():
    d = data.load_table()
    return d


def split(key="B"):
    m = pd.read_csv(data.MANIFESTS / data.PROTOCOLS[key])
    m = m[m["partition"].isin(["train", "val"])]
    return m


def load_pred(rel, split_name="B", seed=42):
    p = GNN / rel / f"{split_name}_seed{seed}" / "predictions_val.csv"
    return pd.read_csv(p).set_index("row_id").sort_index()


def setup_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 200, "font.size": 11, "axes.titlesize": 13, "axes.labelsize": 11,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
        "grid.linewidth": 0.6, "legend.frameon": False, "figure.facecolor": "white", "axes.titleweight": "bold",
        "svg.fonttype": "none",
    })
    return plt


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=200, bbox_inches="tight")


def macro_sp(y, p, prot):
    v = []
    for k in PROTS:
        m = prot == k
        v.append(spearmanr(y[m], p[m])[0])
    return float(np.mean(v))


def boot_clusters(cl, n, seed=0):
    rng = np.random.default_rng(seed)
    u, inv = np.unique(cl, return_inverse=True)
    members = [np.where(inv == i)[0] for i in range(len(u))]
    for _ in range(n):
        pick = rng.integers(0, len(u), len(u))
        yield np.concatenate([members[i] for i in pick])

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

HERE = Path(__file__).resolve().parents[1]
MODEL = HERE.parent
sys.path.insert(0, str(MODEL.parent))
sys.path.insert(0, str(MODEL / "GNN"))
from MODEL.COMMON import data, metrics
from MODEL.COMMON.features import build_features, KMERS

PROTS = ["PP7", "MS2", "Qb"]
COL = {"PP7": "#0072B2", "MS2": "#D55E00", "Qb": "#009E73"}
FIG = HERE / "figures"
RES = HERE / "results"
SEQ_LEN = 27


def feature_names():
    names = []
    for p in range(SEQ_LEN):
        for n in "ACGU":
            names.append(f"pos{p + 1:02d}_{n}")
    for k in (1, 2, 3):
        names += [f"k{k}_{m}" for m in KMERS[k]]
    names += ["st_len", "st_paired_frac", "st_n_open", "st_n_stems", "st_max_stem", "st_unpaired_total",
              "st_max_unpaired_run", "st_n_unpaired_runs", "st_hairpin_loop", "st_n_dots", "st_starts_dot", "st_ends_dot"]
    names += ["gc", "mfe", "wt_dist_PP7", "wt_dist_MS2", "wt_dist_Qb", "wt_dist_own", "prot_PP7", "prot_MS2", "prot_Qb"]
    return names


def group_of(name):
    if name.startswith("pos"):
        return "position-wise nucleotides"
    if name[0] == "k" and name[1].isdigit():
        return "k-mer composition"
    if name.startswith("st_"):
        return "structure descriptors"
    if name == "mfe":
        return "mfe"
    if name == "gc":
        return "GC content"
    if name.startswith("wt_dist"):
        return "WT distances"
    return "protein identity"


GROUPS = ["position-wise nucleotides", "k-mer composition", "structure descriptors", "mfe", "GC content", "WT distances", "protein identity"]


def rankgauss(y, prot, tr):
    t = np.zeros(len(y))
    for p in np.unique(prot[tr]):
        i = tr[prot[tr] == p]
        srt = np.sort(y[i])
        for j in np.where(prot == p)[0]:
            q = (np.searchsorted(srt, y[j]) + 0.5) / (len(srt) + 1)
            t[j] = norm.ppf(np.clip(q, 1e-4, 1 - 1e-4))
    return t


def load_preds(path, ycol=None):
    d = pd.read_csv(path)
    pc = "pred" if "pred" in d.columns else "y_pred"
    return d.set_index("row_id")[pc]


def macro(y, p, prot):
    return float(np.nanmean([spearmanr(y[prot == q], p[prot == q])[0] for q in np.unique(prot)]))

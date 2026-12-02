import numpy as np
import pandas as pd
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
from scipy.stats import spearmanr, rankdata

from fcommon import *

df = pd.read_csv(RES / "qb_val_nn_distance_rows.csv")
d = table()
m = split()
tr = m[m.partition == "train"].row_id.to_numpy()
seq = d.seq.to_numpy()
trs = np.unique(seq[tr])
vs = df.row_id.map(lambda r: seq[r])
u = np.unique(vs)
D = process.cdist(u, trs, scorer=Levenshtein.distance, workers=2, dtype=np.int16)
k5 = dict(zip(u, np.sort(D, 1)[:, :5].mean(1)))
df["mean_dist_5nn"] = vs.map(k5).to_numpy()
df["bin"] = pd.cut(df.nn_dist_any_protein_train, [0, 3, 4, 5, 99], labels=["3", "4", "5", ">=6"])
df["bin5"] = pd.qcut(df.mean_dist_5nn, 3, labels=["near", "mid", "far"])
df.to_csv(RES / "qb_val_nn_distance_rows.csv", index=False)

pcols = ["pred_ens"] + [f"pred_s{s}" for s in SEEDS]


def macro(sub, col):
    v = []
    for k in PROTS:
        s = sub[sub.protein == k]
        if len(s) < 8:
            return np.nan
        v.append(spearmanr(s.y, s[col])[0])
    return float(np.mean(v))


def per_protein(sub, col):
    return {k: (float(spearmanr(sub[sub.protein == k].y, sub[sub.protein == k][col])[0]) if (sub.protein == k).sum() >= 8 else np.nan) for k in PROTS}


rng = np.random.default_rng(3)
cls = df.cluster.unique()
idx_by_cl = {c: np.where(df.cluster.to_numpy() == c)[0] for c in cls}
rows = []
for bcol in ["bin", "bin5"]:
    levels = list(df[bcol].cat.categories)
    boots = {l: [] for l in levels}
    for _ in range(1000):
        pick = rng.choice(cls, len(cls))
        ix = np.concatenate([idx_by_cl[c] for c in pick])
        bs = df.iloc[ix]
        for l in levels:
            boots[l].append(macro(bs[bs[bcol] == l], "pred_ens"))
    for l in levels:
        sub = df[df[bcol] == l]
        r = {"binning": bcol, "bin": str(l), "n_rows": len(sub), "n_clusters": sub.cluster.nunique(),
             "n_PP7": int((sub.protein == "PP7").sum()), "n_MS2": int((sub.protein == "MS2").sum()), "n_Qb": int((sub.protein == "Qb").sum()),
             "macro_spearman_ens": macro(sub, "pred_ens")}
        b = np.array(boots[l], float)
        r["ci_lo"], r["ci_hi"] = float(np.nanquantile(b, .025)), float(np.nanquantile(b, .975))
        sv = [macro(sub, f"pred_s{s}") for s in SEEDS]
        r["seed_mean"], r["seed_sd"] = float(np.mean(sv)), float(np.std(sv, ddof=1))
        for k, v in per_protein(sub, "pred_ens").items():
            r["spearman_" + k] = v
        r["mean_len"] = sub.len.mean()
        r["mean_wt_dist_own"] = sub.wt_dist_own.mean()
        r["mean_mfe"] = sub.mfe.mean()
        r["mean_dist_5nn"] = sub.mean_dist_5nn.mean()
        rows.append(r)
out = pd.DataFrame(rows)
out.to_csv(RES / "qb_performance_by_nn_distance.csv", index=False)
print(out.round(3).to_string())
rho = {}
df["abs_rank_err"] = np.abs(df.groupby("protein").y.rank(pct=True) - df.groupby("protein").pred_ens.rank(pct=True))
for c in ["nn_dist_any_protein_train", "mean_dist_5nn", "len", "wt_dist_own", "mfe"]:
    rho[c] = float(spearmanr(df[c], df.abs_rank_err)[0])
print(rho)
pd.Series(rho).to_csv(RES / "qb_abs_rank_error_vs_covariates_spearman.csv")

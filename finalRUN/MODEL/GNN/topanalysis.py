import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

MODEL = Path(__file__).resolve().parents[1]
ROOT = MODEL.parent
reg = pd.read_csv(MODEL / "RESULTS" / "experiment_registry.csv")
reg = reg[reg.status == "Completed"]
man = pd.read_csv(ROOT / "Splitdata" / "v1" / "manifests" / "B_rna_neighbourhood.csv").set_index("row_id")


def preds(exp, split="B", seeds=(42, 123, 2026)):
    out = []
    for s in seeds:
        r = reg[(reg.exp_id == exp) & (reg.split == split) & (reg.seed == s)]
        if not len(r):
            return None
        out.append(pd.read_csv(Path(r.local_path.iloc[0]) / "predictions_val.csv").set_index("row_id"))
    return out


def prank(df):
    r = df.y_pred.copy()
    for p in df.protein.unique():
        m = df.protein == p
        r[m] = rankdata(df.y_pred[m]) / m.sum()
    return r


def combine(exps, how="raw"):
    dfs = []
    for e in exps:
        d = preds(e)
        if d is None:
            return None
        dfs += d
    base = dfs[0][["protein", "y_true"]].copy()
    if how == "rank":
        base["y_pred"] = np.mean([prank(d.assign(y_pred=d.y_pred)).values for d in dfs], 0)
    else:
        base["y_pred"] = np.mean([d.y_pred.values for d in dfs], 0)
    return base


def macro(df):
    v = []
    for p in df.protein.unique():
        m = (df.protein == p).values
        v.append(spearmanr(df.y_true.values[m], df.y_pred.values[m])[0])
    return float(np.mean(v))


def top_metrics(df, q=0.9):
    rec, wit = [], []
    for p in df.protein.unique():
        d = df[df.protein == p]
        t = d.y_true.values >= np.quantile(d.y_true.values, q)
        pt = d.y_pred.values >= np.quantile(d.y_pred.values, q)
        rec.append((t & pt).sum() / t.sum())
        wit.append(spearmanr(d.y_true.values[t], d.y_pred.values[t])[0])
    return float(np.mean(rec)), float(np.mean(wit))


def cluster_bootstrap(dfs, n=1000, seed=0):
    cl = man.loc[dfs[0].index, "cluster_id"].values
    ug, inv = np.unique(cl, return_inverse=True)
    idx = [np.where(inv == i)[0] for i in range(len(ug))]
    rng = np.random.default_rng(seed)
    res = []
    for _ in range(n):
        pick = rng.integers(0, len(ug), len(ug))
        ii = np.concatenate([idx[j] for j in pick])
        res.append([macro(d.iloc[ii]) for d in dfs])
    res = np.array(res)
    return res


def two_stage(d1, d2, gate=0.3, mix=0.0):
    out = d1.copy()
    fin = np.zeros(len(d1))
    for p in d1.protein.unique():
        m = (d1.protein == p).values
        s1 = d1.y_pred.values[m]
        s2 = d2.loc[d1.index[m], "y_pred"].values
        thr = np.quantile(s1, 1 - gate)
        g = s1 >= thr
        r1 = rankdata(s1) / m.sum()
        sc = r1.copy()
        r2 = rankdata(s2[g]) / g.sum()
        r1g = rankdata(s1[g]) / g.sum()
        sc[g] = 1 + (1 - mix) * r2 + mix * r1g
        fin[m] = sc
    out["y_pred"] = fin
    return out

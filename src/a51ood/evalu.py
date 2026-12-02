"""Evaluation of out-of-fold predictions: metrics per protein, paired group bootstrap, performance vs distance to training."""
from __future__ import annotations

import os
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .assay import PROTEINS, BINDER


def _spearman(a, b):
    ra, rb = rankdata(a), rankdata(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    d = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / d) if d > 0 else 0.0


def _auroc(binder, pred):
    n1 = binder.sum(); n0 = len(binder) - n1
    if n1 == 0 or n0 == 0:
        return 0.5
    r = rankdata(pred)
    return float((r[binder == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _enrich(binder, pred, frac=0.1):
    if binder.sum() == 0:
        return np.nan
    k = max(1, int(round(frac * len(pred))))
    return float(binder[np.argsort(-pred)[:k]].mean() / binder.mean())


METRICS = {"spearman": lambda y, b, p: _spearman(p, y), "auroc": lambda y, b, p: _auroc(b, p), "enrich10": lambda y, b, p: _enrich(b, p)}


def load_oof(pred_dir, df, models, regime):
    """merge predictions of several models on identical rows -> one frame with a pred_<model> column per model."""
    base = None
    dirs = pred_dir.split(",") if isinstance(pred_dir, str) else list(pred_dir)
    for m in models:
        cand = [f"{d}/{m}__{regime}.csv.gz" for d in dirs if os.path.exists(f"{d}/{m}__{regime}.csv.gz")]
        if not cand:
            continue
        f = cand[0]
        p = pd.read_csv(f)
        if base is None:
            base = p[["row", "shuffle", "fold", "group", "mind"]].copy()
            base["key"] = base.shuffle.astype(str) + "_" + base.group.astype(str)
            base["protein"] = df.protein.values[base.row]; base["y"] = df.rscore.values[base.row]
            base["binder"] = df.binder.values[base.row]
            base = base.reset_index(drop=True)
        q = p.set_index(["row", "shuffle", "fold"]).pred
        base[f"pred_{m}"] = q.reindex(pd.MultiIndex.from_frame(base[["row", "shuffle", "fold"]])).values
    return base


def _metric_over_shuffles(fr, col, metric):
    vals = []
    for s, g in fr.groupby("shuffle"):
        vals.append(METRICS[metric](g.y.values, g.binder.values, g[col].values))
    return float(np.mean(vals))


def bootstrap(fr, models, metric, n_boot=300, seed=0):
    """paired group bootstrap (clusters resampled within every shuffle); returns {model: array of replicate metrics}."""
    rng = np.random.RandomState(seed)
    parts = []
    for s, g in fr.groupby("shuffle"):
        keys = g.key.values; uk = np.unique(keys)
        parts.append((g, {k: np.where(keys == k)[0] for k in uk}, uk))
    out = {m: np.zeros(n_boot) for m in models}
    for b in range(n_boot):
        acc = {m: [] for m in models}
        for g, idx, uk in parts:
            pick = rng.choice(uk, len(uk), replace=True)
            rows = np.concatenate([idx[k] for k in pick])
            y, bi = g.y.values[rows], g.binder.values[rows]
            for m in models:
                acc[m].append(METRICS[metric](y, bi, g[f"pred_{m}"].values[rows]))
        for m in models:
            out[m][b] = np.nanmean(acc[m])
    return out


def summarise(fr, models, regime, metrics=("spearman", "auroc", "enrich10"), n_boot=300, pairs=()):
    """tidy table: per protein (and macro mean) point estimate, 95% CI, plus paired deltas for `pairs` = [(model_a, model_b)]."""
    rows, drows = [], []
    for prot in PROTEINS + ["macro"]:
        sub = fr if prot == "macro" else fr[fr.protein == prot]
        for metric in metrics:
            if prot == "macro":
                est = {m: np.mean([_metric_over_shuffles(fr[fr.protein == p], f"pred_{m}", metric) for p in PROTEINS]) for m in models}
                bs = {m: np.mean([bootstrap(fr[fr.protein == p], [m], metric, n_boot, seed=i)[m] for i, p in enumerate(PROTEINS)], 0) for m in models}
                # (macro bootstrap resamples clusters independently per protein)
            else:
                est = {m: _metric_over_shuffles(sub, f"pred_{m}", metric) for m in models}
                bs = bootstrap(sub, models, metric, n_boot)
            for m in models:
                lo, hi = np.nanpercentile(bs[m], [2.5, 97.5])
                rows.append(dict(regime=regime, protein=prot, metric=metric, model=m, est=est[m], lo=lo, hi=hi))
            for a, b in pairs:
                if a in models and b in models:
                    d = bs[a] - bs[b]; lo, hi = np.nanpercentile(d, [2.5, 97.5])
                    drows.append(dict(regime=regime, protein=prot, metric=metric, a=a, b=b, delta=est[a] - est[b], lo=lo, hi=hi,
                                      p_boot=float(2 * min((d <= 0).mean(), (d >= 0).mean()))))
    return pd.DataFrame(rows), pd.DataFrame(drows)


def by_distance(fr, models, bins=((0, 3), (4, 4), (5, 5), (6, 7), (8, 99)), metric="spearman"):
    out = []
    for lo, hi in bins:
        g = fr[(fr.mind >= lo) & (fr.mind <= hi)]
        if len(g) < 60:
            continue
        for m in models:
            vals = []
            for p in PROTEINS:
                gp = g[g.protein == p]
                if len(gp) >= 30:
                    vals.append(METRICS[metric](gp.y.values, gp.binder.values, gp[f"pred_{m}"].values))
            out.append(dict(bin=f"{lo}-{hi}" if hi < 99 else f"{lo}+", lo=lo, n=len(g), model=m, value=float(np.mean(vals)) if vals else np.nan))
    return pd.DataFrame(out)

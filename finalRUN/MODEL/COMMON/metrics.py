import numpy as np
from scipy.stats import pearsonr, spearmanr


def _safe(f, a, b):
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(f(a, b)[0])


def basic(y, p):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    res = y - p
    ss = float(np.sum((y - y.mean()) ** 2))
    return {
        "pearson": _safe(pearsonr, y, p),
        "spearman": _safe(spearmanr, y, p),
        "r2": float(1 - np.sum(res**2) / ss) if ss > 0 else float("nan"),
        "rmse": float(np.sqrt(np.mean(res**2))),
        "mae": float(np.mean(np.abs(res))),
        "n": int(len(y)),
    }


def full(y, p, proteins):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    proteins = np.asarray(proteins)
    out = {"overall": basic(y, p), "per_protein": {}}
    for pr in sorted(set(proteins)):
        m = proteins == pr
        out["per_protein"][pr] = basic(y[m], p[m])
    for k in ["pearson", "spearman", "r2", "rmse", "mae"]:
        v = [out["per_protein"][pr][k] for pr in out["per_protein"]]
        out["macro_" + k] = float(np.nanmean(v))
    return out


def grouped_bootstrap(y, p, groups, stat="spearman", n=500, seed=0):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    groups = np.asarray(groups)
    ug, inv = np.unique(groups, return_inverse=True)
    idx = [np.where(inv == i)[0] for i in range(len(ug))]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(ug), len(ug))
        ii = np.concatenate([idx[j] for j in pick])
        vals.append(basic(y[ii], p[ii])[stat])
    vals = np.array(vals)
    return {"mean": float(np.nanmean(vals)), "lo": float(np.nanpercentile(vals, 2.5)), "hi": float(np.nanpercentile(vals, 97.5))}

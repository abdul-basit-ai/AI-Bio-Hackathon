import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm, rankdata

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from COMMON import data, metrics, registry
from COMMON.features import build_features
import lightgbm as lgb
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler

split = sys.argv[1] if len(sys.argv) > 1 else "B"
df = data.load_table()
tr, va = data.train_val(split)
held = split.split("_")[1] if split[0] in "CD" and "_" in split else None
X = build_features(df, held_out=held)
y = df["rscore"].to_numpy()
prot = df["rbp"].to_numpy()
Xs = StandardScaler().fit(X[tr]).transform(X)


def tf(name):
    t = np.zeros(len(y))
    for p in np.unique(prot[tr]):
        i = tr[prot[tr] == p]
        if name == "z":
            mu, sd = y[i].mean(), y[i].std()
        elif name == "rankgauss":
            continue
        elif name == "clip":
            lo, hi = np.percentile(y[i], [2, 100])
            mu, sd = np.clip(y[i], lo, hi).mean(), np.clip(y[i], lo, hi).std()
        for j in np.where(prot == p)[0]:
            v = y[j] if name == "z" else np.clip(y[j], lo, hi)
            t[j] = (v - mu) / sd
    if name == "rankgauss":
        for p in np.unique(prot[tr]):
            i = tr[prot[tr] == p]
            srt = np.sort(y[i])
            for j in np.where(prot == p)[0]:
                q = (np.searchsorted(srt, y[j]) + 0.5) / (len(srt) + 1)
                t[j] = norm.ppf(np.clip(q, 1e-4, 1 - 1e-4))
    return t


res = {}
for name in ["z", "clip", "rankgauss"]:
    t = tf(name)
    for mname in ["lightgbm", "extra_trees"]:
        if mname == "lightgbm":
            m = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, n_jobs=2, random_state=42, verbose=-1)
        else:
            m = ExtraTreesRegressor(n_estimators=400, min_samples_leaf=2, max_features=0.5, n_jobs=2, random_state=42)
        m.fit(Xs[tr], t[tr])
        p = m.predict(Xs[va])
        mm = metrics.full(y[va], p, prot[va])
        res[f"{mname}_{name}"] = mm
        print(f"{mname:12s} {name:10s} macro={mm['macro_spearman']:.4f} pooled={mm['overall']['spearman']:.4f} pearson={mm['overall']['pearson']:.3f}", flush=True)
json.dump(res, open(Path(__file__).parent / f"results_{split}.json", "w"), indent=1)

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from COMMON import data, metrics, registry
from COMMON.features import build_features
import lightgbm as lgb
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler

split = sys.argv[1] if len(sys.argv) > 1 else "B"
df = data.load_table()
tr, va = data.train_val(split)
held = split.split("_")[1] if split[0] in "CD" and "_" in split else None
X = build_features(df, held_out=held)
y = df["rscore"].to_numpy()
prot = df["rbp"].to_numpy()
E = np.load(ROOT / "OMNI" / "cache" / "block10.npy", mmap_mode="r")
E = np.asarray(E.reshape(len(df), -1), dtype=np.float32)
t = np.zeros(len(y))
for p in np.unique(prot[tr]):
    i = tr[prot[tr] == p]
    srt = np.sort(y[i])
    for j in np.where(prot == p)[0]:
        t[j] = norm.ppf(np.clip((np.searchsorted(srt, y[j]) + 0.5) / (len(srt) + 1), 1e-4, 1 - 1e-4))
Xs = StandardScaler().fit(X[tr]).transform(X)
Es = StandardScaler().fit(E[tr]).transform(E[:, :])
out = {}
for k in [0, 16, 64]:
    if k:
        P = PCA(k, random_state=0).fit(Es[tr]).transform(Es)
        F = np.hstack([Xs, P])
    else:
        F = Xs
    for mname in ["lightgbm", "extra_trees"]:
        if mname == "lightgbm":
            m = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, n_jobs=3, random_state=42, verbose=-1)
        else:
            m = ExtraTreesRegressor(n_estimators=400, min_samples_leaf=2, max_features=0.5, n_jobs=3, random_state=42)
        m.fit(F[tr], t[tr])
        mm = metrics.full(y[va], m.predict(F[va]), prot[va])
        out[f"{mname}_pca{k}"] = mm
        print(f"{mname:12s} omni_pca={k:3d} macro={mm['macro_spearman']:.4f} pooled={mm['overall']['spearman']:.4f}", flush=True)
json.dump(out, open(Path(__file__).parent / f"results_{split}.json", "w"), indent=1)

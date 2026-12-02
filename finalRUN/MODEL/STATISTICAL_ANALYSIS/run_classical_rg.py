import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
from COMMON import data, metrics
from COMMON.features import build_features
import lightgbm as lgb
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler

split = sys.argv[1] if len(sys.argv) > 1 else "B"
seeds = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else [42, 123, 2026]
df = data.load_table()
tr, va = data.train_val(split)
X = build_features(df, held_out=None)
y = df["rscore"].to_numpy()
prot = df["rbp"].to_numpy()
Xs = StandardScaler().fit(X[tr]).transform(X)
t = np.zeros(len(y))
train_sorted = {}
for p in np.unique(prot[tr]):
    i = tr[prot[tr] == p]
    srt = np.sort(y[i])
    train_sorted[p] = srt
    for j in np.where(prot == p)[0]:
        q = (np.searchsorted(srt, y[j]) + 0.5) / (len(srt) + 1)
        t[j] = norm.ppf(np.clip(q, 1e-4, 1 - 1e-4))


def back(pred_rg, proteins):
    out = np.zeros(len(pred_rg))
    for p, srt in train_sorted.items():
        m = proteins == p
        out[m] = np.quantile(srt, norm.cdf(pred_rg[m]))
    return out


summary = {}
for mname in ["extra_trees", "lightgbm"]:
    for seed in seeds:
        if mname == "lightgbm":
            m = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, n_jobs=2, random_state=seed, verbose=-1)
        else:
            m = ExtraTreesRegressor(n_estimators=400, min_samples_leaf=2, max_features=0.5, n_jobs=2, random_state=seed)
        m.fit(Xs[tr], t[tr])
        prg = m.predict(Xs[va])
        yp = back(prg, prot[va])
        out = HERE / "classical_rg" / mname / f"{split}_seed{seed}"
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"row_id": df["row_id"].to_numpy()[va], "protein": prot[va], "y_true": y[va], "y_pred": yp, "pred_rg": prg}).to_csv(out / "predictions_val.csv", index=False)
        mm = metrics.full(y[va], yp, prot[va])
        mr = metrics.full(t[va], prg, prot[va])
        summary[f"{mname}_seed{seed}"] = {"macro_spearman": mm["macro_spearman"], "pooled_spearman": mm["overall"]["spearman"], "rmse": mm["overall"]["rmse"], "mae": mm["overall"]["mae"], "r2": mm["overall"]["r2"], "manifest": data.split_fingerprint(split)}
        json.dump(summary[f"{mname}_seed{seed}"], open(out / "metrics.json", "w"), indent=1)
        print(mname, seed, round(mm["macro_spearman"], 4), round(mm["overall"]["spearman"], 4), flush=True)
json.dump(summary, open(HERE / "classical_rg" / f"summary_{split}.json", "w"), indent=1)

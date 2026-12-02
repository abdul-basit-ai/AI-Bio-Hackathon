import sys
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
import shap
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *

df = data.load_table()
tr, va = data.train_val("B")
X = build_features(df)
names = feature_names()
assert len(names) == X.shape[1]
y = df["rscore"].to_numpy()
prot = df["rbp"].to_numpy()
sc = StandardScaler().fit(X[tr])
Xs = sc.transform(X)
t = rankgauss(y, prot, tr)
models = {
    "lightgbm": lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, n_jobs=2, random_state=42, verbose=-1),
    "extra_trees": ExtraTreesRegressor(n_estimators=400, min_samples_leaf=2, max_features=0.5, n_jobs=2, random_state=42),
}
gidx = {g: np.array([i for i, n in enumerate(names) if group_of(n) == g]) for g in GROUPS}
rng = np.random.default_rng(0)
out = {}
shap_store = {}
Xv, yv, pv = Xs[va], y[va], prot[va]
for mn, m in models.items():
    m.fit(Xs[tr], t[tr])
    base = m.predict(Xv)
    out[mn] = {"macro": macro(yv, base, pv), "perm_group": {}, "perm_feature": {}}
    print(mn, out[mn]["macro"], flush=True)
    for q in PROTS:
        out[mn]["perm_group"][q] = {}
    base_p = {q: spearmanr(yv[pv == q], base[pv == q])[0] for q in PROTS}
    for g, idx in gidx.items():
        drops = {q: [] for q in PROTS}
        for rep in range(5):
            Xp = Xv.copy()
            perm = rng.permutation(len(Xv))
            Xp[:, idx] = Xv[perm][:, idx]
            if g == "protein identity":
                pass
            pr = m.predict(Xp)
            for q in PROTS:
                drops[q].append(base_p[q] - spearmanr(yv[pv == q], pr[pv == q])[0])
        for q in PROTS:
            out[mn]["perm_group"][q][g] = [float(np.mean(drops[q])), float(np.std(drops[q]))]
    out[mn]["perm_position"] = {q: {} for q in PROTS}
    for p in range(SEQ_LEN):
        idx = np.array([names.index(f"pos{p + 1:02d}_{n}") for n in "ACGU"])
        drops = {q: [] for q in PROTS}
        for rep in range(3):
            Xp = Xv.copy()
            Xp[:, idx] = Xv[rng.permutation(len(Xv))][:, idx]
            pr = m.predict(Xp)
            for q in PROTS:
                drops[q].append(base_p[q] - spearmanr(yv[pv == q], pr[pv == q])[0])
        for q in PROTS:
            out[mn]["perm_position"][q][str(p + 1)] = float(np.mean(drops[q]))
    print(mn, "perm done", flush=True)
    if mn == "lightgbm":
        shap_store[mn] = shap.TreeExplainer(m).shap_values(Xv)
    json.dump(out, open(RES / "tree_importance.json", "w"))
    print(mn, "saved", flush=True)
np.savez_compressed(RES / "shap_values.npz", row_ids=va, prot=pv, names=np.array(names), **shap_store)

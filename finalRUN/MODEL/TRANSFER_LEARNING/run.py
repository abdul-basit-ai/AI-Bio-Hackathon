import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import norm
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from COMMON import data, metrics, registry, s3util
from COMMON.features import build_features
from ext_feature import affinity_feature

ap = argparse.ArgumentParser()
ap.add_argument("--exp", required=True)
ap.add_argument("--split", default="B")
ap.add_argument("--feats", default="")
ap.add_argument("--mode", default="strict")
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()
feats = [f for f in a.feats.split(",") if f]

df = data.load_table()
tr, va = data.train_val(a.split)
parts = data.load_split(a.split)
held = a.split.split("_")[1] if a.split[0] in "CD" and "_" in a.split else None
X = build_features(df, held_out=held)
y = df["rscore"].to_numpy()
prot = df["rbp"].to_numpy()
extra_names = []
info = {}

if "vienna" in feats:
    v = pd.read_csv(HERE / "data/vienna_ours.csv").set_index("seq")
    V = v.loc[df["aptamer_rna"].values].to_numpy(np.float32)
    X = np.hstack([X, V])
    extra_names += list(v.columns)

if "ext" in feats:
    heldseqs = df["seq"].iloc[np.concatenate([parts["val"], parts["test"]])].tolist()
    F, info = affinity_feature(df["seq"].tolist(), heldseqs, mode=a.mode, seed=a.seed)
    nanm = np.isnan(F[:, 0])
    med = np.nanmedian(F[tr][:, 0])
    F[nanm, 0] = med
    F = np.hstack([F, nanm[:, None].astype(np.float32)])
    X = np.hstack([X, F])
    extra_names += ["aff_pred", "aff_win_ham", "aff_win_pos", "aff_exact_oof", "aff_nowin"]
    print(info, flush=True)

Xs = StandardScaler().fit(X[tr]).transform(X)
Xs = np.nan_to_num(Xs)

t = np.zeros(len(y))
for p in np.unique(prot[tr]):
    i = tr[prot[tr] == p]
    srt = np.sort(y[i])
    for j in np.where(prot == p)[0]:
        q = (np.searchsorted(srt, y[j]) + 0.5) / (len(srt) + 1)
        t[j] = norm.ppf(np.clip(q, 1e-4, 1 - 1e-4))

out = HERE / a.exp / "results"
out.mkdir(parents=True, exist_ok=True)
res = {}
preds = pd.DataFrame({"row_id": va, "rbp": prot[va], "y_true": y[va]})
t0 = time.time()
for mname in ["lightgbm", "extra_trees"]:
    if mname == "lightgbm":
        m = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, n_jobs=2, random_state=a.seed, verbose=-1)
    else:
        m = ExtraTreesRegressor(n_estimators=400, min_samples_leaf=2, max_features=0.5, n_jobs=2, random_state=a.seed)
    m.fit(Xs[tr], t[tr])
    p = m.predict(Xs[va])
    preds[f"pred_{mname}"] = p
    mm = metrics.full(y[va], p, prot[va])
    res[mname] = mm
    print(a.exp, a.split, mname, f"macro={mm['macro_spearman']:.4f} pooled={mm['overall']['spearman']:.4f}", flush=True)
    if mname == "lightgbm" and extra_names:
        imp = m.feature_importances_[-len(extra_names):]
        res["extra_feature_importance"] = dict(zip(extra_names, map(int, imp)))
preds["pred_avg"] = (preds.pred_lightgbm.rank() + preds.pred_extra_trees.rank()) / 2
for k, g in preds.groupby("rbp"):
    pass
res["avg_rank"] = metrics.full(y[va], preds["pred_avg"].to_numpy(), prot[va])
print(a.exp, a.split, "avg", f"macro={res['avg_rank']['macro_spearman']:.4f}", flush=True)
res["ext_info"] = info
res["train_seconds"] = time.time() - t0
json.dump(res, open(out / "metrics.json", "w"), indent=1, default=float)
preds.to_csv(HERE / a.exp / "predictions_val.csv", index=False)

cfg = {"exp": a.exp, "split": a.split, "feats": feats, "ext_exclusion": a.mode, "seed": a.seed, "target": "per-protein rank-gauss", "models": ["lightgbm", "extra_trees"], "manifest": data.split_fingerprint(a.split)}
(HERE / a.exp / "config.yaml").write_text("\n".join(f"{k}: {json.dumps(v)}" for k, v in cfg.items()) + "\n")
(HERE / a.exp / "artifacts_manifest.json").write_text(json.dumps({"files": ["config.yaml", "results/metrics.json", "predictions_val.csv", "README.md"], "repro": f"python TRANSFER_LEARNING/run.py --exp {a.exp} --split {a.split} --feats {a.feats} --mode {a.mode} --seed {a.seed}"}, indent=1))
(HERE / a.exp / "README.md").write_text(f"# {a.exp}\n\nSplit {a.split}, seed {a.seed}. Feature additions: {feats or 'none (baseline)'}. External-sequence exclusion mode: {a.mode}.\n\nReproduce: `python MODEL/TRANSFER_LEARNING/run.py --exp {a.exp} --split {a.split} --feats {a.feats} --mode {a.mode} --seed {a.seed}`\n\nSee ../FINDINGS.md.\n")
mm = res["lightgbm"] if res["lightgbm"]["macro_spearman"] >= res["extra_trees"]["macro_spearman"] else res["extra_trees"]
registry.from_metrics(f"TL_{a.exp}", "TRANSFER_LEARNING", "lgbm+et", f"feats={feats} mode={a.mode}", a.split, a.seed, mm, extra={"local_path": str(HERE / a.exp), "notes": f"best of lgbm/et; avg-rank macro={res['avg_rank']['macro_spearman']:.4f}"})
r = s3util.archive(str(HERE / a.exp), f"TRANSFER_LEARNING/{a.exp}/{a.split}_seed{a.seed}")
print(r, flush=True)

import argparse
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from final_lib import *
from final_lib import _C
from run_classical import get_X, rg_forward

sys.path.insert(0, str(MODEL / "TRANSFER_LEARNING"))
from ext_feature import affinity_feature

TL_DIR = {("TL_B0_baseline", 42): "B0_baseline", ("TL_B0_baseline", 123): "B0_baseline_s123", ("TL_B0_baseline", 7): "B0_baseline_s7",
          ("TL_X1_ext_affinity", 42): "X1_ext_affinity", ("TL_X1_ext_affinity", 123): "X1_ext_affinity_s123", ("TL_X1_ext_affinity", 7): "X1_ext_affinity_s7"}


def one(spec, split, seed):
    import json
    d = table()
    pt = parts(split)
    tr, va, te = pt["train"], pt["val"], pt["test"]
    X = get_X(split)
    y = d["rscore"].to_numpy(np.float64)
    prot = d["rbp"].to_numpy()
    if spec["feats"] == "ext":
        held = d["seq"].iloc[np.concatenate([va, te])].tolist()
        F, info = affinity_feature(d["seq"].tolist(), held, mode="strict", seed=seed)
        nanm = np.isnan(F[:, 0])
        F[nanm, 0] = np.nanmedian(F[tr][:, 0])
        F = np.hstack([F, nanm[:, None].astype(np.float32)])
        X = np.hstack([X, F])
    Xs = np.nan_to_num(StandardScaler().fit(X[tr]).transform(X))
    t, inv = rg_forward(y, prot, tr)
    res = {}
    for ln in ["lightgbm", "extra_trees"]:
        if ln == "lightgbm":
            m = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, n_jobs=2, random_state=seed, verbose=-1)
        else:
            m = ExtraTreesRegressor(n_estimators=400, min_samples_leaf=2, max_features=0.5, n_jobs=2, random_state=seed)
        m.fit(Xs[tr], t[tr])
        res[ln] = {"val": inv(m.predict(Xs[va]), prot[va]), "test": inv(m.predict(Xs[te]), prot[te])}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", nargs="+", default=["tl_data_only", "tl_ext_affinity"])
    ap.add_argument("--seed", nargs="*", type=int)
    ap.add_argument("--partitions", default="val,test")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    pts = a.partitions.split(",")
    require_lock(pts)
    models, _ = resolved_models()
    byname = {m["name"]: m for m in models}
    import json
    for n in a.model:
        spec = byname[n]
        for sd in spec["splits"]["B"]:
            if a.seed and sd not in a.seed:
                continue
            if not a.force and all(pred_path(n, "B", sd, p).exists() for p in pts):
                continue
            res = one(spec, "B", sd)
            pt = parts("B")
            ids = {"val": pt["val"], "test": pt["test"]}
            mac = {}
            for ln in res:
                out = emit(f"{n}_{ln}", "B", sd, pts, ids, {p: res[ln][p] for p in pts}, "retrain", None, {"mode": "retrain"})
                mac[ln] = val_macro(out["val"])["macro_spearman"]
            sel = max(mac, key=mac.get)
            ref = json.load(open(MODEL / "TRANSFER_LEARNING" / TL_DIR[(spec["exp_id"], sd)] / "results" / "metrics.json"))
            rm = {k: ref[k]["macro_spearman"] for k in ["lightgbm", "extra_trees"]}
            emit(n, "B", sd, pts, ids, {p: res[sel][p] for p in pts}, "retrain", None, {"mode": "retrain", "selected_learner_by_val": sel, "registry_val_macro": max(rm.values()), "registry_val_by_learner": rm, "rerun_val_by_learner": mac})
            print(n, sd, "selected", sel, {k: round(v, 4) for k, v in mac.items()}, "registry", {k: round(v, 4) for k, v in rm.items()}, flush=True)


if __name__ == "__main__":
    main()

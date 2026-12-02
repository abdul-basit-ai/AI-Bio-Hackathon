import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from COMMON import data, metrics, registry
from COMMON.features import build_features

HERE = Path(__file__).resolve().parent


def make_model(name, seed, threads):
    if name == "ridge":
        from sklearn.linear_model import Ridge
        return Ridge(alpha=10.0)
    if name == "elastic_net":
        from sklearn.linear_model import ElasticNet
        return ElasticNet(alpha=0.01, l1_ratio=0.3, max_iter=5000, random_state=seed)
    if name == "random_forest":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(n_estimators=300, min_samples_leaf=3, max_features=0.3, n_jobs=threads, random_state=seed)
    if name == "extra_trees":
        from sklearn.ensemble import ExtraTreesRegressor
        return ExtraTreesRegressor(n_estimators=400, min_samples_leaf=2, max_features=0.5, n_jobs=threads, random_state=seed)
    if name == "lightgbm":
        import lightgbm as lgb
        return lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, n_jobs=threads, random_state=seed, verbose=-1)
    if name == "xgboost":
        import xgboost as xgb
        return xgb.XGBRegressor(n_estimators=600, learning_rate=0.03, max_depth=6, subsample=0.8, colsample_bytree=0.5, n_jobs=threads, random_state=seed, tree_method="hist")
    if name == "catboost":
        from catboost import CatBoostRegressor
        return CatBoostRegressor(iterations=800, learning_rate=0.05, depth=6, random_seed=seed, thread_count=threads, verbose=0)
    if name == "svr":
        from sklearn.svm import SVR
        return SVR(C=3.0, epsilon=0.1, gamma="scale")
    if name == "kernel_ridge":
        from sklearn.kernel_ridge import KernelRidge
        return KernelRidge(alpha=1.0, kernel="rbf", gamma=None)
    raise ValueError(name)


def run(model, split, seed, threads, df):
    tr, va = data.train_val(split)
    held = split.split("_")[1] if split[0] in "CD" and "_" in split else None
    X = build_features(df, held_out=held)
    y = df["rscore"].to_numpy(np.float64)
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(X[tr])
    Xtr, Xva = sc.transform(X[tr]), sc.transform(X[va])
    ym, ys = y[tr].mean(), y[tr].std()
    t0 = time.time()
    mdl = make_model(model, seed, threads)
    mdl.fit(Xtr, (y[tr] - ym) / ys)
    secs = time.time() - t0
    ptr = mdl.predict(Xtr) * ys + ym
    pva = mdl.predict(Xva) * ys + ym
    prot = df["rbp"].to_numpy()
    m = metrics.full(y[va], pva, prot[va])
    mt = metrics.full(y[tr], ptr, prot[tr])
    out = HERE / model / "results" / f"{split}_seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"val": m, "train": mt, "split": data.split_fingerprint(split), "seed": seed, "train_seconds": secs, "n_features": int(X.shape[1])}, open(out / "metrics.json", "w"), indent=1)
    import pandas as pd
    pd.DataFrame({"row_id": va, "y": y[va], "pred": pva, "protein": prot[va]}).to_csv(out / "predictions_val.csv", index=False)
    registry.from_metrics(f"CLS_{model}", "CLASSICAL_ML", model, "assay-only biological descriptors baseline", split, seed, m, mt, {"train_seconds": round(secs, 1), "trainable_params": X.shape[1], "local_path": str(out), "config": "features=onehot+kmer1-3+struct+mfe+wtdist+protein_id"})
    return m["overall"]["spearman"], m["macro_spearman"], secs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="ridge,lightgbm")
    ap.add_argument("--splits", default="B")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    df = data.load_table()
    for mdl in a.models.split(","):
        for sp in a.splits.split(","):
            try:
                s, ms, secs = run(mdl, sp, a.seed, a.threads, df)
                print(f"{mdl:14s} {sp:6s} spearman={s:.4f} macro={ms:.4f} {secs:.0f}s", flush=True)
            except Exception as e:
                print(f"{mdl} {sp} FAILED {e}", flush=True)
                registry.log({"exp_id": f"CLS_{mdl}", "family": "CLASSICAL_ML", "arch": mdl, "split": sp, "seed": a.seed, "status": "Failed", "notes": str(e)[:200]})

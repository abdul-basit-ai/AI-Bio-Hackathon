import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from final_lib import *
from final_lib import _C
from MODEL.COMMON.features import build_features

THREADS = 2


def get_X(split):
    if ("X", split) not in _C:
        held = split.split("_")[1] if split[0] in "CD" and "_" in split else None
        _C[("X", split)] = build_features(table(), held_out=held)
    return _C[("X", split)]


def rg_forward(y, prot, tr):
    stats = {k: np.sort(y[tr][prot[tr] == k]) for k in np.unique(prot[tr])}
    t = np.zeros(len(y))
    for k, srt in stats.items():
        m = prot == k
        q = (np.searchsorted(srt, y[m]) + 0.5) / (len(srt) + 1)
        t[m] = norm.ppf(np.clip(q, 1e-4, 1 - 1e-4))

    def inv(p, q):
        r = np.array(p, dtype=np.float64)
        for k, srt in stats.items():
            m = q == k
            r[m] = np.quantile(srt, norm.cdf(np.clip(p[m], -4, 4)))
        return r

    return t, inv


def fit_predict(learner, split, seed):
    d = table()
    pt = parts(split)
    tr, va, te = pt["train"], pt["val"], pt["test"]
    X = get_X(split)
    y = d["rscore"].to_numpy(np.float64)
    prot = d["rbp"].to_numpy()
    sc = StandardScaler().fit(X[tr])
    Xtr = sc.transform(X[tr])
    if learner == "extra_trees_rg":
        t, inv = rg_forward(y, prot, tr)
        yt = t[tr]
    else:
        mu, sdv = y[tr].mean(), y[tr].std()
        yt = (y[tr] - mu) / sdv
        inv = lambda p, q: p * sdv + mu
    if learner == "ridge":
        mdl = Ridge(alpha=10.0)
    else:
        mdl = ExtraTreesRegressor(n_estimators=400, min_samples_leaf=2, max_features=0.5, n_jobs=THREADS, random_state=seed)
    mdl.fit(Xtr, yt)
    out = {}
    for name, ids in [("val", va), ("test", te)]:
        out[name] = inv(mdl.predict(sc.transform(X[ids])), prot[ids])
    return out, X.shape[1] + 1 if learner == "ridge" else None


def ref(model, split, seed, exp_id):
    if model == "extra_trees_rankgauss" and split == "B" and seed == 42:
        j = json.load(open(MODEL / "CLASSICAL_ML/target_transform/results_B.json"))
        return j["extra_trees_rankgauss"]["macro_spearman"]
    if model == "extra_trees_rankgauss":
        return None
    return registry_val(exp_id, split, seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", nargs="+", required=True)
    ap.add_argument("--split", nargs="*")
    ap.add_argument("--seed", nargs="*", type=int)
    ap.add_argument("--partitions", default="val,test")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    pts = a.partitions.split(",")
    require_lock(pts)
    models, _ = resolved_models()
    byname = {m["name"]: m for m in models}
    names = [m["name"] for m in models if m["kind"] == "cls"] if a.model == ["all"] else a.model
    for n in names:
        spec = byname[n]
        for s, seeds in spec["splits"].items():
            if a.split and s not in a.split:
                continue
            for sd in seeds:
                if a.seed and sd not in a.seed:
                    continue
                if not a.force and all(pred_path(n, s, sd, p).exists() for p in pts):
                    continue
                preds, npar = fit_predict(spec["learner"], s, sd)
                pt = parts(s)
                rv = ref(n, s, sd, spec["exp_id"])
                out = emit(n, s, sd, pts, {"val": pt["val"], "test": pt["test"]}, {p: preds[p] for p in pts}, "retrain", npar, {"mode": "retrain", "registry_val_macro": rv})
                mv = val_macro(out["val"])["macro_spearman"]
                print(n, s, sd, "val_macro", round(mv, 4), "registry", rv, flush=True)


if __name__ == "__main__":
    main()

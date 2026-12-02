import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

HERE = Path(__file__).resolve().parent
MODEL = HERE.parent
FE = MODEL / "FINAL_EVALUATION"
RES = MODEL / "RESULTS"
CORE = ["macro_spearman", "pooled_spearman", "pearson", "r2", "mae", "rmse"]


def recompute(path):
    d = pd.read_csv(path)
    y = d["y_true"].to_numpy(float)
    p = d["y_pred"].to_numpy(float)
    per = [spearmanr(y[g], p[g])[0] for g in (np.where(d["protein"].to_numpy() == k)[0] for k in sorted(d["protein"].unique()))]
    res = y - p
    return {"macro_spearman": float(np.mean(per)), "pooled_spearman": float(spearmanr(y, p)[0]), "pearson": float(pearsonr(y, p)[0]),
            "r2": float(1 - (res ** 2).sum() / ((y - y.mean()) ** 2).sum()), "mae": float(np.abs(res).mean()), "rmse": float(np.sqrt((res ** 2).mean()))}


def main():
    m = pd.read_csv(RES / "final_test_metrics.csv")
    single = m[m.kind.isin(["single_seed", "ensemble"]) & ~m.split.str.contains("mean3folds")].copy()
    rows = []
    cache = {}
    for _, r in single.iterrows():
        tok = "ens" if r.kind == "ensemble" else str(r.seed)
        path = FE / "predictions" / r.model / f"{r.split}_seed{tok}_{r.partition}.csv"
        v = recompute(path)
        cache[(r.model, r.split, r.partition, tok)] = v
        for k in CORE:
            rows.append({"model": r.model, "split": r.split, "partition": r.partition, "seed": tok, "kind": r.kind, "metric": k, "reported": r[k], "recomputed": v[k]})
    for _, r in m[m.kind == "mean_sd_over_seeds"].iterrows():
        if "mean3folds" in r.split:
            continue
        seeds = str(r.seeds_used).split(",")
        vals = [cache[(r.model, r.split, r.partition, s)] for s in seeds]
        for k in CORE:
            rows.append({"model": r.model, "split": r.split, "partition": r.partition, "seed": "mean_sd", "kind": r.kind, "metric": k, "reported": r[k], "recomputed": float(np.mean([x[k] for x in vals]))})
            rows.append({"model": r.model, "split": r.split, "partition": r.partition, "seed": "mean_sd", "kind": "sd", "metric": k + "_sd", "reported": r[k + "_sd"], "recomputed": float(np.std([x[k] for x in vals], ddof=1))})
    out = pd.DataFrame(rows)
    out["abs_diff"] = (out["reported"] - out["recomputed"]).abs()
    out["rel_diff"] = out["abs_diff"] / out["recomputed"].abs().clip(lower=1e-9)
    out["match_1e6"] = (out["abs_diff"] <= 1e-6) | (out["reported"].isna() & out["recomputed"].isna())
    dest = Path(sys.argv[1])
    dest.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest / "metric_recomputation_check.csv", index=False)
    bad = out[~out.match_1e6]
    bad.to_csv(dest / "metric_recomputation_mismatches.csv", index=False)
    print("checked", len(out), "mismatches", len(bad), "max abs diff", out["abs_diff"].max())
    print(bad.groupby(["model", "metric"]).agg(n=("abs_diff", "size"), max_abs=("abs_diff", "max")).head(40))


main()

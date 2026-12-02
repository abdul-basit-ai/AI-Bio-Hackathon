import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from MODEL.COMMON import metrics as M

PRED = HERE / "predictions"
RES = HERE / "results"
METS = ["macro_spearman", "pooled_spearman", "pearson", "r2", "mae", "rmse"]
LIM_M3 = "absolute-error metrics and R2 for an unseen protein are calibration-dependent; rank metrics within the held-out protein are primary"
LIM_POST = "post-hoc addition after the v1 test evaluation was observed; pre-registered unselected features; not an independent confirmation"
RUNS = {"gnn_prior_sage_big_rg_scal": "sage_big_rg_scal_prior", "gnn_prior_agnostic_rg_unseen_pooled": "agnostic_rg_unseen_pooled_prior"}
LABEL = {"gnn_prior_sage_big_rg_scal": "GNN_prior (v2-prior) sage_big_rg_scal_prior", "gnn_prior_agnostic_rg_unseen_pooled": "GNN_prior (v2-prior) agnostic_rg_unseen_pooled_prior"}


def one(f):
    m = M.full(f.y_true.to_numpy(), f.y_pred.to_numpy(), f.protein.to_numpy())
    o = m["overall"]
    return {"macro_spearman": m["macro_spearman"], "pooled_spearman": o["spearman"], "pearson": o["pearson"], "r2": o["r2"], "mae": o["mae"], "rmse": o["rmse"],
            "n_measurements": int(len(f)), "n_unique_rna_sites": int(f.sequence_id.nunique())}, m["per_protein"]


def fold_of(s):
    return s.split("_")[1] if s[0] in "CD" and "_" in s else "all"


def main():
    pat = re.compile(r"^(?P<split>.+)_seed(?P<seed>[^_]+)_test\.csv$")
    rows, prow = [], []
    for mname, rname in RUNS.items():
        for p in sorted((PRED / mname).glob("*_test.csv")):
            mt = pat.match(p.name)
            sp, sd = mt["split"], mt["seed"]
            f = pd.read_csv(p)
            mm, pp = one(f)
            npar = None
            if sd != "ens":
                npar = json.load(open(HERE / "runs" / rname / f"{sp}_seed{sd}" / "results" / "metrics.json"))["trainable_params"]
            kind = "ensemble" if sd == "ens" else "single_seed"
            lim = LIM_POST + (" | " + LIM_M3 if sp[0] in "CD" else "")
            rows.append({"model": mname, "label": LABEL[mname], "split": sp, "fold_heldout_protein": fold_of(sp), "partition": "test", "seed": sd, "kind": kind,
                         "trainable_params": npar, "limitations": lim, **mm})
            for pr, v in pp.items():
                prow.append({"model": mname, "split": sp, "partition": "test", "seed": sd, "kind": kind, "protein": pr, "spearman": v["spearman"], "pearson": v["pearson"],
                             "r2": v["r2"], "mae": v["mae"], "rmse": v["rmse"], "n_measurements": v["n"]})
    R = pd.DataFrame(rows)
    PR = pd.DataFrame(prow)
    agg = []
    for (mname, sp), g in R[R.kind == "single_seed"].groupby(["model", "split"]):
        r = {"model": mname, "label": g.label.iloc[0], "split": sp, "fold_heldout_protein": fold_of(sp), "partition": "test", "seed": "mean_sd", "kind": "mean_sd_over_seeds",
             "trainable_params": g.trainable_params.iloc[0], "limitations": g.limitations.iloc[0], "n_seeds": len(g)}
        for k in METS:
            r[k] = g[k].mean()
            r[k + "_sd"] = g[k].std(ddof=1)
        r["n_measurements"] = int(g.n_measurements.iloc[0])
        r["n_unique_rna_sites"] = int(g.n_unique_rna_sites.iloc[0])
        agg.append(r)
    R2 = pd.concat([R, pd.DataFrame(agg)], ignore_index=True)
    grp = []
    for mname in RUNS:
        for proto in ["C", "D"]:
            sub = R[(R.model == mname) & (R.split.str.startswith(proto + "_")) & (R.kind == "single_seed")]
            if sub.empty:
                continue
            per_seed = pd.DataFrame([{k: sub[sub.seed == sd][k].mean() for k in METS} for sd in sorted(sub.seed.unique())])
            r = {"model": mname, "label": LABEL[mname], "split": f"{proto}_mean3folds", "fold_heldout_protein": "mean over PP7,MS2,Qb", "partition": "test", "seed": "mean_sd",
                 "kind": "mean_sd_over_seeds", "n_seeds": len(per_seed), "trainable_params": sub.trainable_params.iloc[0], "limitations": LIM_POST + " | " + LIM_M3}
            for k in METS:
                r[k] = per_seed[k].mean()
                r[k + "_sd"] = per_seed[k].std(ddof=1)
            r["n_measurements"] = int(sub[sub.seed == sub.seed.iloc[0]].n_measurements.sum())
            r["n_unique_rna_sites"] = int(sub[sub.seed == sub.seed.iloc[0]].n_unique_rna_sites.sum())
            grp.append(r)
    R3 = pd.concat([R2, pd.DataFrame(grp)], ignore_index=True)
    cols = ["model", "label", "split", "fold_heldout_protein", "partition", "seed", "kind", "n_seeds"] + METS + [m + "_sd" for m in METS] + ["n_measurements", "n_unique_rna_sites", "trainable_params", "limitations"]
    R3[cols].to_csv(RES / "test_metrics.csv", index=False)
    PRa = []
    for (mname, sp, protein), g in PR[PR.kind == "single_seed"].groupby(["model", "split", "protein"]):
        r = {"model": mname, "split": sp, "partition": "test", "seed": "mean_sd", "kind": "mean_sd_over_seeds", "protein": protein, "n_seeds": len(g)}
        for k in ["spearman", "pearson", "r2", "mae", "rmse"]:
            r[k] = g[k].mean()
            r[k + "_sd"] = g[k].std(ddof=1)
        r["n_measurements"] = int(g.n_measurements.iloc[0])
        PRa.append(r)
    pd.concat([PR, pd.DataFrame(PRa)], ignore_index=True).to_csv(RES / "test_per_protein.csv", index=False)
    print(len(R3))


if __name__ == "__main__":
    main()

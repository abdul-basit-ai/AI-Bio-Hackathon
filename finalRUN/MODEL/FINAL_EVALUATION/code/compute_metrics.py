import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from final_lib import *

RES = MODEL / "RESULTS"
METS = ["macro_spearman", "pooled_spearman", "pearson", "r2", "mae", "rmse"]
LIM_M1 = "M1: every test set shares rows with train/val rows of other protocols and recipe selection used B validation; B test equals the union of the three D test folds"
LIM_M4 = "M4: 80-81% of C test RNAs are exact RNAs present in the training set (measured against another protein); D is the stricter test"
LIM_M3 = "M3: absolute-error metrics for an unseen protein are calibration-dependent (scale not identifiable from training proteins)"
LIM_ENS = "m4: ensemble members and architectures were selected on B validation; weights are equal (no fitting)"


def labels():
    models, _ = resolved_models()
    d = {m["name"]: (m["label"], m["role"]) for m in models}
    for en in ENSEMBLES:
        d[en["name"]] = (en["label"], en["role"])
    for b in ["tl_data_only", "tl_ext_affinity"]:
        for ln in ["lightgbm", "extra_trees"]:
            d[f"{b}_{ln}"] = (d[b][0] + f" [{ln} only]", "external_affinity_sub")
    return d


def params():
    out = {}
    if RUNLOG.exists():
        for line in open(RUNLOG):
            r = json.loads(line)
            if r.get("trainable_params") is not None and r["model"] not in out:
                out[r["model"]] = r["trainable_params"]
    return out


def one_metrics(f):
    m = M.full(f.y_true.to_numpy(), f.y_pred.to_numpy(), f.protein.to_numpy())
    o = m["overall"]
    return {"macro_spearman": m["macro_spearman"], "pooled_spearman": o["spearman"], "pearson": o["pearson"], "r2": o["r2"], "mae": o["mae"], "rmse": o["rmse"],
            "n_measurements": int(len(f)), "n_unique_rna_sites": int(f.sequence_id.nunique())}, m["per_protein"]


def fold_of(split):
    return split.split("_")[1] if split[0] in "CD" and "_" in split else "all"


def notes(split, model):
    n = []
    if split[0] == "C":
        n += [LIM_M1, LIM_M4, LIM_M3]
    elif split[0] == "D":
        n += [LIM_M1, LIM_M3]
    else:
        n += [LIM_M1]
    if model.startswith("gnn_ensemble") or model.endswith("ensemble"):
        n.append(LIM_ENS)
    return " | ".join(n)


def main():
    lab = labels()
    par = params()
    rows, prow = [], []
    pat = re.compile(r"^(?P<split>.+)_seed(?P<seed>[^_]+)_(?P<part>val|test)\.csv$")
    for mdir in sorted(PRED.iterdir()):
        model = mdir.name
        for p in sorted(mdir.glob("*.csv")):
            mt = pat.match(p.name)
            split, seed, part = mt["split"], mt["seed"], mt["part"]
            f = pd.read_csv(p)
            mm, pp = one_metrics(f)
            kind = "ensemble" if seed == "ens" else "single_seed"
            base = {"model": model, "label": lab[model][0], "role": lab[model][1], "split": split, "fold_heldout_protein": fold_of(split), "partition": part, "seed": seed, "kind": kind,
                    "n_seeds": 1 if kind == "single_seed" else None, "trainable_params": par.get(model), "limitations": notes(split, model)}
            rows.append({**base, **mm})
            for pr, v in pp.items():
                prow.append({"model": model, "label": lab[model][0], "split": split, "partition": part, "seed": seed, "kind": kind, "protein": pr, "spearman": v["spearman"], "pearson": v["pearson"], "r2": v["r2"], "mae": v["mae"], "rmse": v["rmse"], "n_measurements": v["n"]})
    R = pd.DataFrame(rows)
    PR = pd.DataFrame(prow)
    agg = []
    for (model, split, part), g in R[R.kind == "single_seed"].groupby(["model", "split", "partition"]):
        if len(g) < 2:
            continue
        r = {"model": model, "label": g.label.iloc[0], "role": g.role.iloc[0], "split": split, "fold_heldout_protein": fold_of(split), "partition": part, "seed": "mean_sd", "kind": "mean_sd_over_seeds", "n_seeds": len(g),
             "trainable_params": g.trainable_params.iloc[0], "limitations": g.limitations.iloc[0], "seeds_used": ",".join(sorted(g.seed, key=lambda x: int(x)))}
        for k in METS:
            r[k] = g[k].mean()
            r[k + "_sd"] = g[k].std(ddof=1)
        r["n_measurements"] = int(g.n_measurements.iloc[0])
        r["n_unique_rna_sites"] = int(g.n_unique_rna_sites.iloc[0])
        agg.append(r)
    R2 = pd.concat([R, pd.DataFrame(agg)], ignore_index=True)
    grp = []
    for part in ["test", "val"]:
        for model in R.model.unique():
            for proto in ["C", "D"]:
                sub = R[(R.model == model) & (R.partition == part) & (R.split.str.startswith(proto + "_"))]
                if sub.empty or sub.split.nunique() < 3:
                    continue
                sub1 = sub[sub.kind == "single_seed"]
                seeds = sorted(set.intersection(*[set(sub1[sub1.split == s].seed) for s in sub1.split.unique()]), key=lambda x: int(x)) if not sub1.empty else []
                if not seeds:
                    continue
                per_seed = []
                for sd in seeds:
                    x = sub1[sub1.seed == sd]
                    per_seed.append({k: x[k].mean() for k in METS})
                ps = pd.DataFrame(per_seed)
                r = {"model": model, "label": lab[model][0], "role": lab[model][1], "split": f"{proto}_mean3folds", "fold_heldout_protein": "mean over PP7,MS2,Qb", "partition": part,
                     "seed": "mean_sd" if len(seeds) > 1 else seeds[0], "kind": "mean_sd_over_seeds" if len(seeds) > 1 else "single_seed", "n_seeds": len(seeds), "trainable_params": par.get(model),
                     "limitations": notes(proto + "_x", model), "seeds_used": ",".join(seeds)}
                for k in METS:
                    r[k] = ps[k].mean()
                    if len(seeds) > 1:
                        r[k + "_sd"] = ps[k].std(ddof=1)
                r["n_measurements"] = int(sub1[sub1.seed == seeds[0]].n_measurements.sum())
                r["n_unique_rna_sites"] = int(sub1[sub1.seed == seeds[0]].n_unique_rna_sites.sum())
                grp.append(r)
    R3 = pd.concat([R2, pd.DataFrame(grp)], ignore_index=True)
    cols = ["model", "label", "role", "split", "fold_heldout_protein", "partition", "seed", "kind", "n_seeds", "seeds_used"] + METS + [m + "_sd" for m in METS] + ["n_measurements", "n_unique_rna_sites", "trainable_params", "limitations"]
    R3 = R3[cols]
    R3.to_csv(RES / "final_test_metrics.csv", index=False)

    PRa = []
    for (model, split, part, protein), g in PR[PR.kind == "single_seed"].groupby(["model", "split", "partition", "protein"]):
        if len(g) < 2:
            continue
        r = {"model": model, "label": g.label.iloc[0], "split": split, "partition": part, "seed": "mean_sd", "kind": "mean_sd_over_seeds", "protein": protein, "n_seeds": len(g)}
        for k in ["spearman", "pearson", "r2", "mae", "rmse"]:
            r[k] = g[k].mean()
            r[k + "_sd"] = g[k].std(ddof=1)
        r["n_measurements"] = int(g.n_measurements.iloc[0])
        PRa.append(r)
    PR["n_seeds"] = np.where(PR.kind == "single_seed", 1, np.nan)
    PRall = pd.concat([PR, pd.DataFrame(PRa)], ignore_index=True)
    PRall.to_csv(RES / "per_protein_results.csv", index=False)

    cmp_ = R3[R3.seed.isin(["mean_sd", "ens"]) | (R3.n_seeds == 1)].copy()
    cmp_ = cmp_[~((cmp_.seed != "mean_sd") & (cmp_.kind == "single_seed") & cmp_.set_index(["model", "split", "partition"]).index.isin(R3[R3.seed == "mean_sd"].set_index(["model", "split", "partition"]).index))]
    cmp_.to_csv(RES / "final_model_comparison.csv", index=False)

    def fmt(r, k):
        v = r[k]
        s = r.get(k + "_sd")
        if r["kind"] == "mean_sd_over_seeds" and pd.notna(s):
            return f"{v:.3f} +- {s:.3f} (n={int(r['n_seeds'])})"
        return f"{v:.3f} ({'ens' if r['kind'] == 'ensemble' else 'n=1'})"

    for part in ["test", "val"]:
        for k in ["macro_spearman", "rmse"]:
            sub = cmp_[cmp_.partition == part]
            w = {}
            for _, r in sub.iterrows():
                w.setdefault((r.model, r.label), {})[r.split] = fmt(r, k)
            W = pd.DataFrame(w).T
            order = ["A", "B", "E", "C_PP7", "C_MS2", "C_Qb", "C_mean3folds", "D_PP7", "D_MS2", "D_Qb", "D_mean3folds"]
            W = W[[c for c in order if c in W.columns]]
            W.index = pd.MultiIndex.from_tuples(W.index, names=["model", "label"])
            W.to_csv(RES / f"final_model_comparison_wide_{part}_{k}.csv")
    sr = R[R.kind == "single_seed"].groupby(["model", "split", "partition"]).seed.apply(lambda s: ",".join(sorted(s, key=lambda x: int(x)))).reset_index()
    sr["n_seeds"] = sr.seed.str.count(",") + 1
    sr[sr.partition == "test"].drop(columns="partition").to_csv(RES / "final_seed_reconciliation.csv", index=False)
    print(len(R3), len(PRall), len(cmp_))


if __name__ == "__main__":
    main()

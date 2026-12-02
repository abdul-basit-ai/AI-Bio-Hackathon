import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MODEL = HERE.parent
sys.path.insert(0, str(MODEL / "STATISTICAL_ANALYSIS"))
sys.path.insert(0, str(MODEL.parent))
import paired_bootstrap as PB
from MODEL.COMMON import data as D
from MODEL.COMMON import metrics as M

SEEDS = [42, 123, 2026]
AGN = ["C_PP7", "C_MS2", "C_Qb", "D_PP7", "D_MS2", "D_Qb"]
ALLSPLITS = ["A", "B", "E", "D_PP7", "D_MS2", "D_Qb", "C_PP7", "C_MS2", "C_Qb"]
HELDP = ["PP7", "MS2", "Qb"]
CORE_METRICS = ["macro_spearman", "pooled_spearman", "pearson", "r2", "mae", "rmse"]
RES = HERE / "results"


def v1_path(split, seed):
    if split in AGN:
        return MODEL / "GNN" / "protein_agnostic_cd" / "agnostic_rg_unseen_pooled" / f"{split}_seed{seed}" / "predictions_val.csv"
    if split.startswith("Bproxy_"):
        return MODEL / "GNN" / "protein_holdout_proxy" / "agnostic_scal" / f"{split}_seed{seed}" / "predictions_val.csv"
    return MODEL / "GNN" / "ensemble_diversity" / "sage_big_rg_scal" / f"{split}_seed{seed}" / "predictions_val.csv"


def v3_path(version, split, seed):
    return HERE / "runs" / version / f"{split}_seed{seed}" / "predictions_val.csv"


def files(fn, split):
    return {str(s): str(fn(split, s)) for s in SEEDS}


def point(path):
    d = pd.read_csv(path)
    m = M.full(d.y_true.to_numpy(), d.y_pred.to_numpy(), d.protein.to_numpy())
    o = m["overall"]
    return {"macro_spearman": m["macro_spearman"], "pooled_spearman": o["spearman"], "pearson": o["pearson"], "r2": o["r2"], "mae": o["mae"], "rmse": o["rmse"]}


def verdict(summ):
    r = summ[summ.metric == "macro_spearman"].iloc[0]
    d = r["diff_ens"]
    seeds = [float(x.split(":")[1]) for x in r["per_seed_diffs"].split(";")]
    excl = not bool(r["ens_ci_includes_zero"])
    agree = all(s > 0 for s in seeds) if d > 0 else all(s < 0 for s in seeds)
    if excl and agree:
        return "supported"
    if excl:
        return "suggestive"
    return "not supported"


def compare_split(name_a, fa, fb, split, n_boot=2000):
    long, summ = PB.compare(fa, fb, split=split, n_boot=n_boot)
    return long, summ


def row_table(label, fn, split):
    rows = []
    for s in SEEDS:
        p = point(fn(split, s))
        rows.append({"model": label, "split": split, "seed": s, **p})
    return rows


def protocol_report(version, split, out_rows, summ_rows, n_boot=2000):
    fa = files(lambda sp, s: v3_path(version, sp, s), split)
    fb = files(v1_path, split)
    long, summ = compare_split(version, fa, fb, split, n_boot)
    v = verdict(summ)
    for label, fn in ((version, lambda sp, s: v3_path(version, sp, s)), ("v1", v1_path)):
        out_rows += row_table(label, fn, split)
    s = summ.copy()
    s.insert(0, "split", split)
    s.insert(1, "A", version)
    s["verdict_macro_spearman"] = v
    summ_rows.append(s)
    return v


def stand_in(version, n_boot=2000):
    man = PB.manifest_rows("B", "val", "cluster_id").set_index("row_id")
    res = {}
    ys, prs, grs = [], [], []
    A = {s: [] for s in SEEDS}
    B = {s: [] for s in SEEDS}
    for p in HELDP:
        sp = f"Bproxy_{p}"
        pa = {s: PB.load_pred(v3_path(version, sp, s)) for s in SEEDS}
        pb = {s: PB.load_pred(v1_path(sp, s)) for s in SEEDS}
        rid = pa[SEEDS[0]].index.to_numpy()
        for s in SEEDS:
            assert np.array_equal(pb[s].index.to_numpy(), rid) or set(pb[s].index) == set(rid)
            A[s].append(pa[s].loc[rid, "pred"].to_numpy())
            B[s].append(pb[s].loc[rid, "pred"].to_numpy())
        ys.append(pa[SEEDS[0]].loc[rid, "y_true"].to_numpy())
        prs += [p] * len(rid)
        grs += list(man.loc[rid, "cluster_id"].astype(str))
    y = np.concatenate(ys)
    A = {str(s): np.concatenate(v) for s, v in A.items()}
    B = {str(s): np.concatenate(v) for s, v in B.items()}
    long = PB.paired_analysis(y, np.array(prs), np.array(grs), A, B, n_boot=n_boot)
    summ = PB.seed_summary(long)
    return summ, verdict(summ), A, B, y, np.array(prs)


def fmt_ms(vals):
    return f"{np.mean(vals):.4f} +- {np.std(vals, ddof=1):.4f}"


def cmd_b(args):
    out_rows, summ_rows = [], []
    sel = {}
    for v in args.versions:
        verd = protocol_report(v, "B", out_rows, summ_rows, args.n_boot)
        s = summ_rows[-1]
        r = s[s.metric == "macro_spearman"].iloc[0]
        seeds = [float(x.split(":")[1]) for x in r["per_seed_diffs"].split(";")]
        sel[v] = {"seed_diffs": seeds, "seedavg_diff": float(np.mean(seeds)), "n_pos": int(sum(x > 0 for x in seeds)),
                  "ens_diff": float(r["diff_ens"]), "ens_ci": [float(r["ens_ci_lo"]), float(r["ens_ci_hi"])], "verdict": verd,
                  "qualifies": bool(np.mean(seeds) > 0.005 and sum(x > 0 for x in seeds) >= 2)}
    pd.DataFrame(out_rows).drop_duplicates(["model", "split", "seed"]).to_csv(RES / "b_selection_points.csv", index=False)
    pd.concat(summ_rows).to_csv(RES / "b_selection_paired.csv", index=False)
    members = [v for v in args.versions if sel[v]["qualifies"]]
    json.dump({"selection": sel, "members": members}, open(RES / "bundle_members.json", "w"), indent=1)
    print(json.dumps(sel, indent=1))
    print("members", members)


def cmd_all(args):
    out_rows, summ_rows, verds = [], [], {}
    for sp in ALLSPLITS:
        verds[sp] = protocol_report("v3x_bundle", sp, out_rows, summ_rows, args.n_boot)
    summ, v, A, B, y, prs = stand_in("v3x_bundle", args.n_boot)
    s = summ.copy()
    s.insert(0, "split", "standin_B")
    s.insert(1, "A", "v3x_bundle")
    s["verdict_macro_spearman"] = v
    summ_rows.append(s)
    verds["standin_B"] = v
    for sp_p in HELDP:
        for lab, fn in (("v3x_bundle", lambda sp, s_: v3_path("v3x_bundle", sp, s_)), ("v1", v1_path)):
            out_rows += row_table(lab, fn, f"Bproxy_{sp_p}")
    pts = pd.DataFrame(out_rows).drop_duplicates(["model", "split", "seed"])
    pts.to_csv(RES / "bundle_points.csv", index=False)
    pd.concat(summ_rows).to_csv(RES / "bundle_paired.csv", index=False)
    json.dump(verds, open(RES / "bundle_verdicts.json", "w"), indent=1)
    print(json.dumps(verds, indent=1))


def cmd_ens(args):
    sp = "B"
    fa = files(lambda s_, s: v3_path("v3x_bundle", s_, s), sp)
    fb = files(v1_path, sp)
    long, summ = PB.compare(fa, fb, split=sp, a_mode="seeds", n_boot=args.n_boot)
    summ.to_csv(RES / "ensemble_B_paired.csv", index=False)
    print(summ.drop(columns=["per_seed_diffs"]).round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["b", "all", "ens"])
    ap.add_argument("--versions", nargs="+", default=["v3a_roles", "v3b_softpairs", "v3c_wtstruct", "v3d_typededges", "v3e_flank"])
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    {"b": cmd_b, "all": cmd_all, "ens": cmd_ens}[a.cmd](a)

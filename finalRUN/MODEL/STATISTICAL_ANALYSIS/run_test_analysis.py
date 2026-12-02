import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paired_bootstrap as pb

MODEL = HERE.parent
FE = MODEL / "FINAL_EVALUATION"
MANIFEST = MODEL / "RESULTS" / "final_evaluation_manifest.json"
CORE = ["macro_spearman", "pooled_spearman", "pearson", "r2", "mae", "rmse"]
LOWER = ("mae", "rmse")
AEBS = ["A", "B", "E"]
CDS = ["C_PP7", "C_MS2", "C_Qb", "D_PP7", "D_MS2", "D_Qb"]


def check_locked():
    if not MANIFEST.exists() or json.load(open(MANIFEST)).get("locked") is not True:
        raise SystemExit("refused: final_evaluation_manifest.json missing or not locked")


def load_index(path):
    raw = json.load(open(path))
    out = {}
    for model, files in raw.items():
        for f in files:
            m = re.match(r"^(?P<split>.+)_seed(?P<seed>[^_]+)_(?P<part>val|test)\.csv$", Path(f).name)
            out.setdefault(model, {}).setdefault(m["split"], {})[m["seed"]] = str(FE / f)
    return out


def seeds_of(ix, model, split):
    return ix.get(model, {}).get(split, {})


def C(cid, a, b, splits, matched, notes, **kw):
    return dict(id=cid, a=a, b=b, splits=splits, matched=matched, notes=notes, **kw)


GNN = "gnn_sage_big_rg_scal"
AGN = "gnn_agnostic_rg_unseen_pooled"

COMPARISONS = [
    C("T1_rankgauss_vs_original_target_rel_big", "gnn_rel_big_rankgauss", "gnn_rel_big_z", AEBS,
      "matched: architecture (rel, backbone+base-pair, big, protein-id head), features, loss, schedule, seeds; unmatched: target transform only",
      "A=per-protein rank-gauss, B=original-scale z target; this is the rel architecture, not the locked sage recipe"),
    C("T2_locked_gnn_vs_cnn", GNN, "cnn_ss_separate_rankgauss", AEBS,
      "matched: rank-gauss target, seeds; unmatched: architecture, parameter count, protein handling (CNN is per-protein separate models)",
      "A=locked sage GNN, B=CNN with structure"),
    C("T2_agnostic_gnn_vs_agnostic_cnn", AGN, "cnn_ss_agnostic", CDS,
      "matched: protein-agnostic, global target handling, seeds; unmatched: architecture, parameter count",
      "held-out protein reported alone"),
    C("T3a_locked_gnn_vs_extratrees_rankgauss", GNN, "extra_trees_rankgauss", AEBS,
      "matched: per-protein rank-gauss target, seeds; unmatched: model class and inputs",
      "A=locked GNN, B=ExtraTrees rank-gauss (best classical on validation)"),
    C("T3b_locked_gnn_vs_lightgbm_rankgauss_tlbaseline", GNN, "tl_data_only_lightgbm", ["B"],
      "matched: rank-gauss target; unmatched: model class, inputs (transfer-learning data-only features), seeds 42/123 paired and 2026 against 7 only in the seed-averaged level",
      "LightGBM is only available as the data-only arm of the external-affinity pair (B)"),
    C("T3_agnostic_gnn_vs_agnostic_trees", AGN, "extra_trees_agnostic_z", CDS,
      "matched: protein-agnostic, seeds; unmatched: model class, target handling (trees use global z)",
      "held-out protein reported alone"),
    C("T4_backbone_plus_basepair_vs_backbone_only", "gnn_backbone_basepair_rel_mean", "gnn_backbone_only_rel_mean", AEBS,
      "matched: independently trained pair, same architecture and recipe (rel, mean pooling), seeds; unmatched: base-pair edges only",
      "A=backbone+base-pair, B=backbone-only; mean-pool rel recipe, not the locked sage recipe"),
    C("T5_gnn_coral_vs_gnn", "gnn_hybrid_coral", "gnn_rel_big_rankgauss", ["B"],
      "matched: base architecture (rel big rank-gauss), target, seeds; unmatched: frozen CORAL features added",
      "A=GNN+CORAL gated hybrid, B=base rel GNN"),
    C("T5b_gnn_coral_vs_locked_gnn", "gnn_hybrid_coral", GNN, ["B"],
      "unmatched: architecture, scalars, CORAL features", "A=GNN+CORAL hybrid, B=locked sage GNN"),
    C("T6_gnn_omni_vs_gnn", "gnn_hybrid_omni", "gnn_rel_big_rankgauss", ["B"],
      "matched: base architecture (rel big rank-gauss), target, seeds; unmatched: frozen Omni features added",
      "A=GNN+Omni gated hybrid, B=base rel GNN"),
    C("T6b_gnn_omni_vs_locked_gnn", "gnn_hybrid_omni", GNN, ["B"],
      "unmatched: architecture, scalars, Omni features", "A=GNN+Omni hybrid, B=locked sage GNN"),
    C("T7_ext_affinity_vs_data_only", "tl_ext_affinity", "tl_data_only", ["B"],
      "matched: model-class selection per seed, hyperparameters, split, seeds 42/123/7, strict overlap removal; unmatched: external affinity feature only",
      "final-evaluation predictions are on the rscore scale (learner chosen per seed on validation), so all metrics are valid"),
    C("T7_ext_affinity_vs_data_only_extratrees", "tl_ext_affinity_extra_trees", "tl_data_only_extra_trees", ["B"],
      "as T7 restricted to ExtraTrees", "final-evaluation predictions are on the rscore scale (learner chosen per seed on validation), so all metrics are valid"),
    C("T7_ext_affinity_vs_data_only_lightgbm", "tl_ext_affinity_lightgbm", "tl_data_only_lightgbm", ["B"],
      "as T7 restricted to LightGBM", "final-evaluation predictions are on the rscore scale (learner chosen per seed on validation), so all metrics are valid"),
    C("T8a_3seed_ensemble_vs_single_seed", "gnn_sage_3seed_ensemble", GNN, AEBS,
      "matched: ensemble contains the single seeds (not independent of them); equal-weight mean, no fitted weights",
      "A=3-seed ensemble file broadcast against each single seed; verdict from the seed-averaged paired difference", use_level="seedmean", a_broadcast=True),
    C("T8b_4arch_ensemble_vs_single_seed", "gnn_ensemble_4arch_x3seed", GNN, ["B"],
      "unmatched: ensemble of sage, gat, gine, rel x 3 seeds, members and architecture chosen on B validation (m4); contains the single seed",
      "A=4-architecture ensemble broadcast against each single sage seed", use_level="seedmean", a_broadcast=True),
    C("T8c_4arch_ensemble_vs_3seed_ensemble", "gnn_ensemble_4arch_x3seed", "gnn_sage_3seed_ensemble", ["B"],
      "unmatched: architectures; both fixed ensembles, a single comparison without seed replication",
      "members of the 4-architecture ensemble were selected on B validation (m4)", fixed_pair=True),
    C("R1_locked_gnn_vs_ridge", GNN, "ridge_baseline", AEBS,
      "unmatched: model class; ridge is deterministic and broadcast against the three GNN seeds", "A=locked GNN, B=ridge on assay-only descriptors", b_broadcast=True, b_deterministic=True),
    C("R1_agnostic_gnn_vs_ridge", AGN, "ridge_baseline", CDS,
      "unmatched: model class; ridge is deterministic and broadcast against the three GNN seeds", "held-out protein reported alone", b_broadcast=True, b_deterministic=True),
    C("R2_locked_gnn_vs_omni_rankgauss", GNN, "omni_b10_rg", AEBS,
      "unmatched: architecture; Omni is a frozen block-10 head, rank-gauss target", "A=locked GNN, B=OmniBinder frozen head"),
    C("R2_agnostic_gnn_vs_omni_z", AGN, "omni_b10_z", CDS,
      "unmatched: architecture; Omni frozen head with z target", "held-out protein reported alone"),
    C("R3_locked_gnn_vs_coral_best", GNN, "coral_a4_rna4_cross0_rg", AEBS,
      "unmatched: architecture; CORAL has 3 seeds on B and 1 seed (42) on A and E, broadcast against the GNN seeds", "A=locked GNN, B=CORAL A4", b_broadcast=True),
    C("R3_agnostic_gnn_vs_coral_best", AGN, "coral_a4_rna4_cross0_rg", CDS,
      "unmatched: architecture; CORAL seed 42 only, broadcast against the GNN seeds, pooled-quantile fallback", "held-out protein reported alone", b_broadcast=True),
    C("T9_pooled_quantile_vs_global_transform_agnostic_gnn", AGN, "gnn_agnostic_rg_global", CDS,
      "matched: protein-agnostic GNN recipe; unmatched: back-mapping (pooled-quantile fallback against global transform); control has seed 42 only, broadcast",
      "A=pooled-quantile, B=global transform control", b_broadcast=True),
]


def build_files(ix, c, split):
    fa = seeds_of(ix, c["a"], split)
    fb = seeds_of(ix, c["b"], split)
    if not fa or not fb:
        return None
    if c.get("fixed_pair"):
        return {"ens": fa["ens"]}, {"ens": fb["ens"]}
    if c.get("a_broadcast"):
        ens = fa["ens"]
        return {s: ens for s in fb}, dict(fb)
    if c.get("b_broadcast"):
        fa = {k: v for k, v in fa.items() if k != "ens"}
        one = next(iter(fb.values())) if len(fb) == 1 else None
        if one is not None:
            return dict(fa), {s: one for s in fa}
        return dict(fa), dict(fb)
    return dict(fa), dict(fb)


def verdict(ci_includes_zero, diff, n_pos, n_seeds, capped):
    if ci_includes_zero is None or (isinstance(ci_includes_zero, float) and np.isnan(ci_includes_zero)):
        return "not available"
    if ci_includes_zero:
        return "not supported"
    if n_seeds <= 1 or capped:
        return "suggestive"
    consistent = (n_pos == n_seeds) if diff > 0 else (n_pos == 0)
    return "supported" if consistent else "suggestive"


def flatten(summ, long, c, split, group, n_boot, meta):
    rows = []
    sm = long[long["level"] == "seedmean"].set_index("metric")
    use_seedmean = c.get("use_level") == "seedmean"
    capped = bool(c.get("cap_single", False))
    for _, r in summ[summ["metric"].isin(CORE)].iterrows():
        m = r["metric"]
        n_seeds = int(r["n_seed_pairs"])
        if use_seedmean:
            s = sm.loc[m]
            diff, lo, hi, inc, frac = s["diff"], s["ci_lo"], s["ci_hi"], s["ci_includes_zero"], s["frac_A_gt_B"]
            level = "seedmean_of_paired_differences"
            a_val, b_val = r["A_seed_mean"], r["B_seed_mean"]
        else:
            diff, lo, hi, inc, frac = r["diff_ens"], r["ens_ci_lo"], r["ens_ci_hi"], r["ens_ci_includes_zero"], r["ens_frac_A_gt_B"]
            level = "seed_averaged_prediction"
            a_val, b_val = r["A_ens"], r["B_ens"]
        if pd.isna(diff):
            rows.append(None)
            continue
        n_pos = int(r["n_seeds_diff_positive"])
        lower = m in LOWER
        better_sign = -1 if lower else 1
        favours = "none" if (isinstance(inc, (bool, np.bool_)) and inc) else ("A" if np.sign(diff) == better_sign else "B")
        p = np.nan if pd.isna(frac) else max(2 * min(frac, 1 - frac), 2.0 / (n_boot + 1))
        rows.append({
            "comparison_id": c["id"], "split": split, "heldout_protein": split.split("_")[1] if split[0] in "CD" and "_" in split else "all",
            "metric": m, "model_A": c["a"], "model_B": c["b"], "A_value": a_val, "B_value": b_val, "diff": diff, "ci_lo": lo, "ci_hi": hi,
            "includes_zero": inc, "ci_level": level, "seedmean_ci_lo": s["ci_lo"] if use_seedmean else sm.loc[m, "ci_lo"],
            "seedmean_ci_hi": s["ci_hi"] if use_seedmean else sm.loc[m, "ci_hi"], "seed_mean": r["seed_diff_mean"], "seed_sd": r["seed_diff_sd"],
            "n_seeds_positive": n_pos, "n_seeds": n_seeds, "per_seed_diffs": r["per_seed_diffs"], "favours": favours,
            "verdict": verdict(inc, diff, n_pos, n_seeds, capped), "boot_p_two_sided": p, "group": group, "n_boot": n_boot,
            "n_rows": meta["n_rows"], "n_groups": meta["n_groups"], "matched_unmatched": c["matched"], "notes": c["notes"]})
    return [r for r in rows if r is not None]


def run_comparisons(ix, group, n_boot, boot_seed, only=None):
    out, detail, skipped = [], [], []
    for c in COMPARISONS:
        if only and c["id"] not in only:
            continue
        c = dict(c)
        for split in c["splits"]:
            files = build_files(ix, c, split)
            if files is None:
                skipped.append({"comparison": c["id"], "split": split, "reason": "model missing"})
                continue
            fa, fb = files
            ro = bool(c.get("rank_only", False))
            capped = False
            if c.get("b_broadcast") and not c.get("b_deterministic"):
                capped = len(seeds_of(ix, c["b"], split)) == 1
            c["cap_single"] = capped
            t0 = time.time()
            long, summ = pb.compare(fa, fb, split, "test", group, n_boot, boot_seed, "seeds", ro, ro)
            meta = {"n_rows": int(long["n_rows"].iloc[0]), "n_groups": int(long["n_groups"].iloc[0])}
            out += flatten(summ, long, c, split, group, n_boot, meta)
            long.insert(0, "comparison_id", c["id"])
            detail.append(long)
            print(c["id"], split, f"{time.time() - t0:.1f}s", flush=True)
    return pd.DataFrame(out), (pd.concat(detail) if detail else pd.DataFrame()), skipped


def model_cis(ix, group, n_boot, boot_seed, partition="test"):
    rows = []
    for split in AEBS + CDS:
        mf = {}
        for model, sp in ix.items():
            if split in sp:
                mf[model] = dict(sp[split])
        if not mf:
            continue
        ds = pb.assemble(mf, split, partition, group)
        ug, gcode = np.unique(ds["groups"], return_inverse=True)
        G = len(ug)
        counts = np.vstack([np.ones((1, G)), pb.draw_counts(G, n_boot, boot_seed)]) if n_boot > 0 else np.ones((1, G))
        W = counts[:, gcode]
        cols, labels = {}, []
        for model, seeds in ds["preds"].items():
            for s, p in seeds.items():
                cols[f"{model}||{s}"] = p
            real = [s for s in seeds if s != "ens"]
            if len(real) > 1:
                cols[f"{model}||seedavg"] = np.mean([seeds[s] for s in real], axis=0)
        names = list(cols)
        for i in range(0, len(names), 24):
            chunk = {n: cols[n] for n in names[i:i + 24]}
            ro = {n: False for n in chunk}
            res = pb.all_metrics(W, ds["y"], ds["protein"], gcode, chunk, ro, None)
            for n in chunk:
                model, level = n.split("||")
                for m in CORE:
                    v = res[n][m]
                    point = v[0]
                    dd = v[1:]
                    ok = ~np.isnan(dd)
                    lo, hi = (np.percentile(dd[ok], [2.5, 97.5]) if n_boot > 0 and ok.sum() > 10 else (np.nan, np.nan))
                    rows.append({"model": model, "split": split, "partition": partition, "level": level, "metric": m, "value": point,
                                 "ci_lo": lo, "ci_hi": hi, "group": group, "n_boot": n_boot, "n_rows": len(ds["y"]), "n_groups": G})
        print("model CIs", split, partition, flush=True)
    return pd.DataFrame(rows)


def gap_table(ci_test, val_point):
    t = ci_test[(ci_test.metric == "macro_spearman")][["model", "split", "level", "value", "ci_lo", "ci_hi"]].rename(columns={"value": "test", "ci_lo": "test_ci_lo", "ci_hi": "test_ci_hi"})
    v = val_point[(val_point.metric == "macro_spearman")][["model", "split", "level", "value"]].rename(columns={"value": "val"})
    g = t.merge(v, on=["model", "split", "level"], how="inner")
    g["gap_test_minus_val"] = g["test"] - g["val"]
    g["gap_ci_lo"] = g["test_ci_lo"] - g["val"]
    g["gap_ci_hi"] = g["test_ci_hi"] - g["val"]
    g["gap_ci_excludes_zero"] = ~((g["gap_ci_lo"] <= 0) & (g["gap_ci_hi"] >= 0))
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["comparisons", "models", "merge"])
    ap.add_argument("--group", default="cluster_id", choices=["cluster_id", "sequence_id"])
    ap.add_argument("--pred-index", default=str(FE / "prediction_index.json"))
    ap.add_argument("--val-pred-index", default=str(FE / "prediction_index_val.json"))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--boot-seed", type=int, default=0)
    ap.add_argument("--out-dir", default=str(HERE / "results_test"))
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    check_locked()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ix = load_index(a.pred_index)
    if a.stage == "comparisons":
        only = set(a.only.split(",")) if a.only else None
        df, det, skipped = run_comparisons(ix, a.group, a.n_boot, a.boot_seed, only)
        df.to_csv(out / f"test_comparisons_{a.group}.csv", index=False)
        det.to_csv(out / f"test_comparisons_{a.group}_detail.csv", index=False)
        if skipped:
            json.dump(skipped, open(out / f"test_comparisons_{a.group}_skipped.json", "w"), indent=1)
    elif a.stage == "models":
        ci = model_cis(ix, a.group, a.n_boot, a.boot_seed, "test")
        ci.to_csv(out / f"model_ci_test_{a.group}.csv", index=False)
        if a.group == "cluster_id":
            ixv = load_index(a.val_pred_index)
            vp = model_cis(ixv, "cluster_id", 0, a.boot_seed, "val")
            vp.to_csv(out / "model_point_val.csv", index=False)
            gap_table(ci, vp).to_csv(out / "val_test_gap.csv", index=False)
    else:
        full = pd.concat([pd.read_csv(out / f"test_comparisons_{g}.csv") for g in ["cluster_id", "sequence_id"]], ignore_index=True)
        full.to_csv(out / "test_comparisons_all.csv", index=False)
        print("rows", len(full), "primary tests", int(((full["group"] == "cluster_id") & (full["metric"] == "macro_spearman")).sum()))


if __name__ == "__main__":
    main()

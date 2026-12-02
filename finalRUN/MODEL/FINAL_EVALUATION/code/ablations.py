import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from final_specs import MODEL

RES = MODEL / "RESULTS"
METS = ["macro_spearman", "pooled_spearman", "pearson", "r2", "mae", "rmse"]
ABL = [
    ("target_processing_rank_gauss", "gnn_rel_big_z", "gnn_rel_big_rankgauss", ["A", "B", "E"], "same GNN, z target vs per-protein rank-gauss (matched pair)"),
    ("backbone_vs_basepair", "gnn_backbone_only_rel_mean", "gnn_backbone_basepair_rel_mean", ["A", "B", "E"], "same GNN, backbone edges only vs backbone + base-pair edges"),
    ("with_without_CORAL_frozen_features", "gnn_rel_big_rankgauss", "gnn_hybrid_coral", ["B"], "GNN rel big rank-gauss vs the same GNN fused with frozen CORAL features"),
    ("with_without_Omni_frozen_features", "gnn_rel_big_rankgauss", "gnn_hybrid_omni", ["B"], "GNN rel big rank-gauss vs the same GNN fused with frozen OmniBinder block-10 features"),
    ("external_affinity", "tl_data_only", "tl_ext_affinity", ["B"], "trees on descriptors, data only vs with external MS2 affinity feature (strict overlap removal), val-selected learner per seed"),
    ("row_scalars_in_gnn_head", "gnn_rel_big_rankgauss", "gnn_rel_big_rg_scal", ["B"], "GNN rel big rank-gauss without vs with the five row scalars"),
    ("omni_target_processing", "omni_b10_z", "omni_b10_rg", ["A", "B", "E"], "OmniBinder frozen head, z vs rank-gauss target"),
    ("single_vs_ensemble_4arch", "gnn_sage_big_rg_scal", "gnn_ensemble_4arch_x3seed", ["B"], "locked single GNN (mean over 3 seeds) vs 4-architecture x 3-seed ensemble"),
    ("single_vs_seed_ensemble", "gnn_sage_big_rg_scal", "gnn_sage_3seed_ensemble", ["A", "B", "E"], "locked single GNN (mean over 3 seeds) vs its 3-seed ensemble"),
    ("seed_ensemble_vs_4arch_ensemble", "gnn_sage_3seed_ensemble", "gnn_ensemble_4arch_x3seed", ["B"], "sage 3-seed ensemble vs 4-architecture x 3-seed ensemble"),
    ("gnn_vs_cnn", "cnn_ss_separate_rankgauss", "gnn_sage_big_rg_scal", ["A", "B", "E"], "best CNN vs locked GNN"),
    ("gnn_vs_classical", "extra_trees_rankgauss", "gnn_sage_big_rg_scal", ["A", "B", "E"], "best classical vs locked GNN"),
    ("gnn_vs_cnn_unseen_protein", "cnn_ss_agnostic", "gnn_agnostic_rg_unseen_pooled", ["C_PP7", "C_MS2", "C_Qb", "C_mean3folds", "D_PP7", "D_MS2", "D_Qb", "D_mean3folds"], "protein-agnostic CNN vs protein-agnostic GNN"),
    ("gnn_vs_classical_unseen_protein", "extra_trees_agnostic_z", "gnn_agnostic_rg_unseen_pooled", ["C_PP7", "C_MS2", "C_Qb", "C_mean3folds", "D_PP7", "D_MS2", "D_Qb", "D_mean3folds"], "protein-agnostic trees vs protein-agnostic GNN"),
    ("ridge_vs_gnn_unseen_protein", "ridge_baseline", "gnn_agnostic_rg_unseen_pooled", ["C_PP7", "C_MS2", "C_Qb", "C_mean3folds", "D_PP7", "D_MS2", "D_Qb", "D_mean3folds"], "assay-only ridge vs protein-agnostic GNN"),
    ("unseen_protein_transform_pooled_vs_global", "gnn_agnostic_rg_global", "gnn_agnostic_rg_unseen_pooled", ["C_PP7", "C_MS2", "C_Qb", "D_PP7", "D_MS2", "D_Qb"], "global rank-gauss control (seed 42) vs per-protein rank-gauss with pooled fallback (seed 42 only)"),
]


def get(R, model, split, part):
    s = R[(R.model == model) & (R.split == split) & (R.partition == part)]
    one = s[s.kind == "single_seed"]
    ens = s[s.kind == "ensemble"]
    if len(ens):
        return "ensemble", ens.iloc[0:1], {"ens": ens.iloc[0]}
    return "single", one, {r.seed: r for r in one.itertuples()}


def main():
    R = pd.read_csv(RES / "final_test_metrics.csv")
    R["seed"] = R["seed"].astype(str)
    R2 = R.copy()
    rows = []
    for name, a, b, splits, desc in ABL:
        for split in splits:
            for part in ["test", "val"]:
                if split.endswith("mean3folds"):
                    sub = R[(R.split == split) & (R.partition == part) & R.model.isin([a, b])]
                    if sub[sub.model == a].empty or sub[sub.model == b].empty:
                        continue
                    ra = sub[sub.model == a].iloc[0]
                    rb = sub[sub.model == b].iloc[0]
                    r = {"comparison": name, "description": desc, "split": split, "partition": part, "baseline_model": a, "variant_model": b, "pairing": "fold means", "n_paired_seeds": None}
                    for k in METS:
                        r["baseline_" + k] = ra[k]
                        r["variant_" + k] = rb[k]
                        r["diff_" + k] = rb[k] - ra[k]
                    r["baseline_kind"] = ra.kind
                    r["variant_kind"] = rb.kind
                    rows.append(r)
                    continue
                ka, fa, da = get(R, a, split, part)
                kb, fb, db = get(R, b, split, part)
                if not da or not db:
                    continue
                r = {"comparison": name, "description": desc, "split": split, "partition": part, "baseline_model": a, "variant_model": b}
                if ka == "single" and kb == "single":
                    common = sorted(set(da) & set(db), key=lambda x: int(x))
                    if not common:
                        continue
                    r["pairing"] = "paired by seed"
                    r["n_paired_seeds"] = len(common)
                    r["seeds"] = ",".join(common)
                    for k in METS:
                        va = np.array([getattr(da[s], k) for s in common])
                        vb = np.array([getattr(db[s], k) for s in common])
                        r["baseline_" + k] = va.mean()
                        r["variant_" + k] = vb.mean()
                        r["diff_" + k] = (vb - va).mean()
                        r["diff_" + k + "_sd_over_seeds"] = (vb - va).std(ddof=1) if len(common) > 1 else np.nan
                    r["n_seeds_variant_better_macro"] = int(sum(getattr(db[s], "macro_spearman") > getattr(da[s], "macro_spearman") for s in common))
                    r["baseline_kind"] = "mean over %d seeds" % len(common)
                    r["variant_kind"] = "mean over %d seeds" % len(common)
                else:
                    r["pairing"] = "mean over seeds vs ensemble/ensemble"
                    r["n_paired_seeds"] = None
                    for k in METS:
                        va = np.mean([getattr(x, k) for x in da.values()])
                        vb = np.mean([getattr(x, k) for x in db.values()])
                        r["baseline_" + k] = va
                        r["variant_" + k] = vb
                        r["diff_" + k] = vb - va
                    r["baseline_kind"] = ka if ka == "ensemble" else "mean over %d seeds" % len(da)
                    r["variant_kind"] = kb if kb == "ensemble" else "mean over %d seeds" % len(db)
                rows.append(r)
    A = pd.DataFrame(rows)
    A["note"] = "point values only; confidence intervals are added by the statistics analysis; diff = variant - baseline; rank metrics (Spearman) and absolute-error metrics (r2, mae, rmse) reported side by side"
    A.to_csv(RES / "ablation_results.csv", index=False)
    print(len(A))


if __name__ == "__main__":
    main()

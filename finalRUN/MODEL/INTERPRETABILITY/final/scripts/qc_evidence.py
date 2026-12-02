import json

import numpy as np
import pandas as pd

from fcommon import *

reg = pd.read_csv(MODEL / "RESULTS" / "experiment_registry.csv")
reg = reg[(reg.split == "B") & (reg.status == "Completed")]
M = {}
for _, r in reg.iterrows():
    M.setdefault(r.exp_id, {})[int(r.seed)] = r.val_macro_spearman


def tl(e):
    out = {}
    for s, suf in [(42, ""), (123, "_s123"), (7, "_s7")]:
        f = MODEL / "TRANSFER_LEARNING" / (e + suf) / "results" / "metrics.json"
        if not f.exists():
            continue
        out[s] = json.load(open(f))["avg_rank"]["macro_spearman"]
    return out


GR = M["GNN_protein_conditioned_rel_bbbp_id_head_big_rankgauss"]
ET_RG = 0.4039
rows = []


def add(cat, name, cfg, sc, ref_name, ref, paired=True, demo="demonstrated (within tested config)", note=""):
    seeds = sorted(sc)
    v = np.array([sc[s] for s in seeds])
    if paired and isinstance(ref, dict):
        cs = [s for s in seeds if s in ref]
        dd = np.array([sc[s] - ref[s] for s in cs])
        refv = np.mean([ref[s] for s in cs])
        dm, dsd, npos = dd.mean(), (dd.std(ddof=1) if len(dd) > 1 else np.nan), int((dd > 0).sum())
        nds = len(cs)
    else:
        refv = ref if not isinstance(ref, dict) else np.mean(list(ref.values()))
        dm, dsd, npos, nds = v.mean() - refv, np.nan, int(v.mean() > refv), 1
    rows.append({"category": cat, "experiment": name, "configuration": cfg, "n_seeds": len(v), "macro_spearman_mean": v.mean(), "macro_spearman_sd": v.std(ddof=1) if len(v) > 1 else np.nan,
                 "reference": ref_name, "reference_mean": refv, "delta_vs_reference": dm, "delta_sd_paired": dsd, "n_seeds_higher_than_ref": npos, "n_pairs": nds, "status": demo, "note": note})


C = "GNN_protein_conditioned_rel_bbbp_id_head_big_rankgauss"
add("CORAL", "CORAL_A1_pooler", "frozen final pooled vector (original representation)", M["CORAL_A1_pooler"], "GNN rank-gauss (3 seeds)", GR, paired=False)
add("CORAL", "CORAL_A2_s1_rna_prot", "frozen, after cross layer 1, RNA+protein, z target", M["CORAL_A2_s1_rna_prot"], "GNN rank-gauss", GR)
add("CORAL", "CORAL_A2_s1_rna_prot_rg", "frozen intermediate, rank-gauss target", M["CORAL_A2_s1_rna_prot_rg"], "GNN rank-gauss", GR)
add("CORAL", "CORAL_A4_rna4_cross0", "adapted last 4 RNA blocks, z target", M["CORAL_A4_rna4_cross0"], "GNN rank-gauss", GR)
add("CORAL", "CORAL_A4_rna4_cross0_rg", "adapted last 4 RNA blocks, rank-gauss target", M["CORAL_A4_rna4_cross0_rg"], "GNN rank-gauss", GR)
add("CORAL", "adaptation gain: rna4_cross0 vs frozen s1 (z target)", "paired by seed", M["CORAL_A4_rna4_cross0"], "frozen CORAL_A2_s1_rna_prot", M["CORAL_A2_s1_rna_prot"], note="gain of about +0.012 macro, at seed-sd level")
add("Omni", "OMNI_B1_fin_first", "frozen final-layer first token (original representation)", M["OMNI_B1_fin_first"], "GNN rank-gauss", GR)
add("Omni", "OMNI_B2_b10_first-prot-rna", "frozen block 10 (intermediate), z target", M["OMNI_B2_b10_first-prot-rna"], "GNN rank-gauss", GR)
add("Omni", "OMNI_RG_B2_b10_base", "frozen block 10, rank-gauss target", M["OMNI_RG_B2_b10_base"], "GNN rank-gauss", GR)
add("Omni", "OMNI_B3 adaptation block 12 lr 1e-6", "2 seeds, matched control lr 0", M["OMNI_B3_blk12_lr1e6"], "OMNI_B3_control_blk12_lr0", M["OMNI_B3_control_blk12_lr0"], note="n=2 seeds; no gain")
add("Omni", "OMNI_RG_B3 adaptation block 12 (rank-gauss)", "1 seed, matched control lr 0", M["OMNI_RG_B3_blk12_lr1e6"], "OMNI_RG_B3_control_blk12_lr0", M["OMNI_RG_B3_control_blk12_lr0"], note="single seed")
add("Omni", "OMNI_B4_lora4_r16_blk9-12", "LoRA on 4 blocks, 1 seed", M["OMNI_B4_lora4_r16_blk9-12"], "frozen block 10 (z, 3 seeds)", M["OMNI_B2_b10_first-prot-rna"], paired=False, note="single seed")
for nm, e in [("concat", "GNN_hybrid_omni_omni_b10_concat"), ("gated", "GNN_hybrid_omni_omni_b10_gated")]:
    add("Hybrid", e, f"GNN + frozen Omni block 10 ({nm}), rank-gauss", M[e], "GNN rank-gauss alone", GR)
for nm, e in [("concat", "GNN_hybrid_coral_coral_s1_concat"), ("gated", "GNN_hybrid_coral_coral_s1_gated")]:
    add("Hybrid", e, f"GNN + frozen CORAL s1 ({nm}), rank-gauss", M[e], "GNN rank-gauss alone", GR)
base = tl("B0_baseline")
add("External MS2 affinity", "TL_X1_ext_affinity", "ET+LGBM avg-rank + MS2 affinity feature (Buenrostro 2014), seeds 42/123/7", tl("X1_ext_affinity"), "same trees without the feature", base, note="96% of external labels at detection floor; 3.4% exact-match overlap with MS2 rows")
add("External MS2 affinity", "TL_X3_ext_exactonly", "affinity feature, only exact held-out matches removed (seed 42)", {42: tl("X3_ext_exactonly")[42]}, "baseline seed 42", {42: base[42]}, paired=True, note="single seed")
add("ViennaRNA", "TL_V1_vienna", "trees + ViennaRNA ensemble features, seeds 42/123/7", tl("V1_vienna"), "same trees without ViennaRNA", base, demo="demonstrated small gain, not significant", note="+0.005 mean, 2 of 3 seeds clearly positive")
add("ViennaRNA", "TL_X2_vienna_ext", "ViennaRNA + affinity (seed 42)", {42: tl("X2_vienna_ext")[42]}, "baseline seed 42", {42: base[42]}, note="single seed")
for nm, k in [("lightgbm_pca16", "lightgbm_pca16"), ("extra_trees_pca16", "extra_trees_pca16"), ("lightgbm_pca64", "lightgbm_pca64"), ("extra_trees_pca64", "extra_trees_pca64")]:
    j = json.load(open(MODEL / "CLASSICAL_ML/omni_plus_features/results_B.json"))
    ref = j[k.replace("pca16", "pca0").replace("pca64", "pca0")]["macro_spearman"]
    add("Omni features in trees", nm, "trees + train-fit PCA of Omni block 10, seed 42", {42: j[k]["macro_spearman"]}, "same trees without Omni PCA", ref, paired=False, note="single seed")
j = json.load(open(MODEL / "ENSEMBLE/results/blend_B.json"))["metrics"]
sing = M["GNN_protein_conditioned_rel_bbbp_id_head_big_rg_rank"]
add("Cross-family ensemble", "ENS_mean_families", "z-scored mean of best per family (GNN, CNN, ET, Omni, CORAL, Vienna trees)", {42: j["mean_all_families"]["macro_spearman"]}, "GNN rg_rank 3-seed mean prediction (0.456, error-analysis run)", 0.456, paired=False, note="blend below best single family")
add("Cross-family ensemble", "ENS_ridge_stack", "positive ridge stack, grouped CV on val", {42: j["ridge_stack_groupcv"]["macro_spearman"]}, "GNN rg_rank 3-seed mean prediction", 0.456, paired=False, note="blend below best single family; stack weights selected on val")
ev = pd.DataFrame(rows)
ev.to_csv(RES / "qc_evidence_table.csv", index=False)
print(ev[["category", "experiment", "n_seeds", "macro_spearman_mean", "macro_spearman_sd", "reference_mean", "delta_vs_reference", "delta_sd_paired", "n_seeds_higher_than_ref"]].round(4).to_string())

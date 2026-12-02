import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MODEL = ROOT / "MODEL"
FE = MODEL / "FINAL_EVALUATION"
sys.path.insert(0, str(ROOT))

PY = "/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python"
S3 = [42, 123, 2026]
AEB = ["A", "B", "E"]
CD = ["C_PP7", "C_MS2", "C_Qb", "D_PP7", "D_MS2", "D_Qb"]
ALL9 = ["B", "A", "E"] + CD


def sp(splits, seeds):
    return {s: list(seeds) for s in splits}


def gnn(name, label, path, group, cfgname, exp_id, splits, role, protocols, kind="gnn", desc=""):
    return dict(name=name, label=label, kind=kind, path=path, group=group, cfgname=cfgname, exp_id=exp_id, splits=splits, role=role, protocols=protocols, desc=desc)


MODELS = [
    dict(name="ridge_baseline", label="Ridge (assay-only descriptors)", kind="cls", learner="ridge", exp_id="CLS_ridge", splits=sp(ALL9, [42]), role="baseline", protocols="A,B,E familiar; C,D protein-agnostic (held-out protein one-hot zeroed, global z target)"),
    dict(name="extra_trees_rankgauss", label="ExtraTrees per-protein rank-gauss", kind="cls", learner="extra_trees_rg", exp_id="CLS_extra_trees(rank-gauss variant)", splits=sp(AEB, S3), role="best_classical", protocols="A,B,E familiar"),
    dict(name="extra_trees_agnostic_z", label="ExtraTrees global-z (protein-agnostic)", kind="cls", learner="extra_trees_z", exp_id="CLS_extra_trees", splits=sp(CD, S3), role="best_classical", protocols="C,D protein-agnostic"),
    gnn("cnn_ss_separate_rankgauss", "CNN cnn_ss separate rank-gauss", "DEEP_LEARNING/multitask/cnn_ss_separate_rankgauss", "multitask", "cnn_ss_separate_rankgauss", "DEEP_LEARNING_multitask_cnn_ss_separate_rankgauss", sp(AEB, S3), "best_cnn", "A,B,E familiar (one model per protein)", kind="dl"),
    gnn("cnn_ss_agnostic", "CNN cnn_ss protein-agnostic", "DEEP_LEARNING/cnn_ss/cnn_ss_agnostic", "cnn_ss", "cnn_ss_agnostic", "DEEP_LEARNING_cnn_ss_cnn_ss_agnostic", sp(CD, S3), "best_cnn", "C,D protein-agnostic", kind="dl"),
    gnn("gnn_backbone_only_rel_mean", "GNN backbone-only (rel, mean pool, id both)", "GNN/backbone_only/rel_mean", "backbone_only", "rel_mean", "GNN_backbone_only_rel_mean", sp(AEB, S3), "ablation_structure", "A,B,E familiar"),
    gnn("gnn_backbone_basepair_rel_mean", "GNN backbone+base-pair (rel, mean pool, id both)", "GNN/backbone_basepair/rel_mean", "backbone_basepair", "rel_mean", "GNN_backbone_basepair_rel_mean", sp(AEB, S3), "ablation_structure", "A,B,E familiar"),
    gnn("gnn_rel_big_z", "GNN rel big id-head, z target", "GNN/protein_conditioned/rel_bbbp_id_head_big", "protein_conditioned", "rel_bbbp_id_head_big", "GNN_protein_conditioned_rel_bbbp_id_head_big", sp(AEB, S3), "ablation_target", "A,B,E familiar"),
    gnn("gnn_rel_big_rankgauss", "GNN rel big id-head, rank-gauss", "GNN/protein_conditioned/rel_bbbp_id_head_big_rankgauss", "protein_conditioned", "rel_bbbp_id_head_big_rankgauss", "GNN_protein_conditioned_rel_bbbp_id_head_big_rankgauss", sp(AEB, S3), "ablation_target", "A,B,E familiar"),
    gnn("gnn_sage_big_rg_scal", "GNN LOCKED sage_big_rg_scal", "GNN/ensemble_diversity/sage_big_rg_scal", "ensemble_diversity", "sage_big_rg_scal", "GNN_ensemble_diversity_sage_big_rg_scal", sp(AEB, S3), "locked_gnn", "A,B,E familiar"),
    gnn("gnn_gat_big_rg_scal", "GNN gat_big_rg_scal (ensemble member)", "GNN/ensemble_diversity/gat_big_rg_scal", "ensemble_diversity", "gat_big_rg_scal", "GNN_ensemble_diversity_gat_big_rg_scal", sp(["B"], S3), "ensemble_member", "B"),
    gnn("gnn_gine_big_rg_scal", "GNN gine_big_rg_scal (ensemble member)", "GNN/ensemble_diversity/gine_big_rg_scal", "ensemble_diversity", "gine_big_rg_scal", "GNN_ensemble_diversity_gine_big_rg_scal", sp(["B"], S3), "ensemble_member", "B"),
    gnn("gnn_rel_big_rg_scal", "GNN rel_bbbp_id_head_big_rg_scal (ensemble member)", "GNN/protein_conditioned/rel_bbbp_id_head_big_rg_scal", "protein_conditioned", "rel_bbbp_id_head_big_rg_scal", "GNN_protein_conditioned_rel_bbbp_id_head_big_rg_scal", sp(["B"], S3), "ensemble_member", "B"),
    dict(name="coral_a4_rna4_cross0_rg", label="CORAL A4 (last 4 RNA blocks + cross 1), rank-gauss", kind="coral", exp_id="CORAL_A4_rna4_cross0_rg", splits={**sp(["B"], S3), **sp(["A", "E"] + CD, [42])}, role="best_coral", protocols="A,B,E familiar; C,D via pooled-quantile fallback"),
    dict(name="omni_b10_z", label="OmniBinder frozen block10 head, z target", kind="omni", exp_id="OMNI_B2_b10_first-prot-rna", target="z", splits=sp(ALL9, S3), role="best_omni", protocols="A,B,E familiar; C,D (z target valid)"),
    dict(name="omni_b10_rg", label="OmniBinder frozen block10 head, rank-gauss", kind="omni", exp_id="OMNI_RG_B2_b10_base", target="rg", splits=sp(AEB, S3), role="best_omni", protocols="A,B,E only (invalid for unseen protein)"),
    dict(name="tl_data_only", label="Matched external-affinity pair: data-only (val-selected learner)", kind="tl", exp_id="TL_B0_baseline", feats="", splits={"B": [42, 123, 7]}, role="external_affinity", protocols="B only"),
    dict(name="tl_ext_affinity", label="Matched external-affinity pair: affinity-enhanced (val-selected learner)", kind="tl", exp_id="TL_X1_ext_affinity", feats="ext", splits={"B": [42, 123, 7]}, role="external_affinity", protocols="B only"),
    gnn("gnn_agnostic_rg_unseen_pooled", "GNN protein-agnostic rank-gauss (primary C/D)", "GNN/protein_agnostic_cd/agnostic_rg_unseen_pooled", "protein_agnostic_cd", "agnostic_rg_unseen_pooled", "GNN_protein_agnostic_cd_agnostic_rg_unseen_pooled", sp(CD, S3), "primary_cd_gnn", "C,D protein-agnostic", kind="gnn_agn"),
    gnn("gnn_agnostic_rg_global", "GNN protein-agnostic, global rank-gauss (control)", "GNN/protein_agnostic_cd/agnostic_rg_global", "protein_agnostic_cd", "agnostic_rg_global", "GNN_protein_agnostic_cd_agnostic_rg_global", sp(CD, [42]), "control_cd_gnn", "C,D protein-agnostic", kind="gnn_agn"),
]

HYBRID_EXP = {
    "omni": {"dir": "OMNI/hybrid_gnn", "group": "hybrid_omni", "prefix": "omni_b10_", "exp_prefix": "GNN_hybrid_omni_omni_b10_"},
    "coral": {"dir": "CORAL/hybrid_gnn", "group": "hybrid_coral", "prefix": "coral_s1_", "exp_prefix": "GNN_hybrid_coral_coral_s1_"},
}

ENSEMBLES = [
    dict(name="gnn_ensemble_4arch_x3seed", label="LOCKED GNN ensemble: 4 architectures x 3 seeds, equal-weight mean", splits=["B"], members=["gnn_sage_big_rg_scal", "gnn_gat_big_rg_scal", "gnn_gine_big_rg_scal", "gnn_rel_big_rg_scal"], seeds=S3, role="locked_ensemble"),
    dict(name="gnn_sage_3seed_ensemble", label="sage_big_rg_scal 3-seed mean", splits=AEB, members=["gnn_sage_big_rg_scal"], seeds=S3, role="seed_ensemble"),
]


def registry_rows():
    import csv
    with open(MODEL / "RESULTS" / "experiment_registry.csv") as f:
        return list(csv.DictReader(f))


def pick_hybrids():
    rows = registry_rows()
    out = []
    sel = {}
    for k, h in HYBRID_EXP.items():
        best = None
        scores = {}
        for mode in ["pre", "concat", "gated"]:
            v = [float(r["val_macro_spearman"]) for r in rows if r["exp_id"] == h["exp_prefix"] + mode and r["split"] == "B"]
            scores[mode] = sum(v) / len(v)
            if best is None or scores[mode] > scores[best]:
                best = mode
        sel[k] = {"mode_scores_val_macro_B": scores, "selected_mode": best}
        out.append(gnn(f"gnn_hybrid_{k}", f"GNN + frozen {k.upper()} features ({best})", f"{h['dir']}/{h['prefix']}{best}", h["group"], f"{h['prefix']}{best}", h["exp_prefix"] + best, sp(["B"], S3), "hybrid", "B only"))
    return out, sel


def resolved_models():
    hy, sel = pick_hybrids()
    return MODELS + hy, sel

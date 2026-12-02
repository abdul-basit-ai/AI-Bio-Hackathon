import json
from pathlib import Path

M = Path(__file__).resolve().parents[1]
S = [42, 123, 2026]


def seeds(base, fmt="B_seed{}", seeds_=S, fname="predictions_val.csv"):
    return {str(s): str(M / base / fmt.format(s) / fname) for s in seeds_}


idx = {
    "gnn_rel_big_rg": seeds("GNN/protein_conditioned/rel_bbbp_id_head_big_rankgauss"),
    "gnn_rel_big_z": seeds("GNN/protein_conditioned/rel_bbbp_id_head_big"),
    "gnn_rel_big_bb_z": seeds("GNN/protein_conditioned/rel_bb_id_head_big"),
    "gnn_sage_big_rg_scal": seeds("GNN/ensemble_diversity/sage_big_rg_scal"),
    "cnn_ss_id_rg_scal": seeds("DEEP_LEARNING/ensemble_diversity/cnn_ss_id_rg_scal"),
    "et_rg": seeds("STATISTICAL_ANALYSIS/classical_rg/extra_trees"),
    "lgbm_rg": seeds("STATISTICAL_ANALYSIS/classical_rg/lightgbm"),
    "et_z_seed42": seeds("CLASSICAL_ML/extra_trees/results", seeds_=[42]),
    "lgbm_z_seed42": seeds("CLASSICAL_ML/lightgbm/results", seeds_=[42]),
    "gnn_rel_bbbp_mean_z": seeds("GNN/backbone_basepair/rel_mean"),
    "gnn_rel_bb_mean_z": seeds("GNN/backbone_only/rel_mean"),
    "gnn_sage_bbbp_mean_z": seeds("GNN/backbone_basepair/sage_mean"),
    "gnn_sage_bb_mean_z": seeds("GNN/backbone_only/sage_mean"),
    "gnn_rel_big_rg_coral_concat": seeds("CORAL/hybrid_gnn/coral_s1_concat"),
    "gnn_rel_big_rg_coral_gated": seeds("CORAL/hybrid_gnn/coral_s1_gated"),
    "gnn_rel_big_rg_omni_concat": seeds("OMNI/hybrid_gnn/omni_b10_concat"),
    "gnn_rel_big_rg_omni_gated": seeds("OMNI/hybrid_gnn/omni_b10_gated"),
}
tl = {"42": "B0_baseline", "123": "B0_baseline_s123", "7": "B0_baseline_s7"}
tx = {"42": "X1_ext_affinity", "123": "X1_ext_affinity_s123", "7": "X1_ext_affinity_s7"}
tv = {"42": "V1_vienna", "123": "V1_vienna_s123", "7": "V1_vienna_s7"}
for name, d in [("tl_data_only", tl), ("tl_ext_affinity", tx), ("tl_vienna", tv)]:
    idx[name] = {s: f"{M / 'TRANSFER_LEARNING' / v / 'predictions_val.csv'}::pred_avg" for s, v in d.items()}
out = Path(__file__).resolve().parent / "val_pred_index.json"
json.dump(idx, open(out, "w"), indent=1)
missing = [p.split("::")[0] for v in idx.values() for p in v.values() if not Path(p.split("::")[0]).exists()]
print("models", len(idx), "missing", missing)

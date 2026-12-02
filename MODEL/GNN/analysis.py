import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from MODEL.COMMON import metrics as M

MODEL = Path(__file__).resolve().parents[1]
reg = pd.read_csv(MODEL / "RESULTS" / "experiment_registry.csv")
reg = reg[reg.status == "Completed"]


def val(e, split, seed, col="val_macro_spearman"):
    r = reg[(reg.exp_id == e) & (reg.split == split) & (reg.seed == seed)]
    return float(r[col].iloc[0]) if len(r) else np.nan


def paired(a, b, split="B", seeds=(42, 123, 2026), col="val_macro_spearman"):
    d = np.array([val(b, split, s, col) - val(a, split, s, col) for s in seeds])
    return d


def ensemble(e, split, seeds=(42, 123, 2026)):
    fam = "GNN" if e.startswith("GNN") else "DEEP_LEARNING"
    dfs = []
    for s in seeds:
        r = reg[(reg.exp_id == e) & (reg.split == split) & (reg.seed == s)]
        if not len(r):
            return None
        dfs.append(pd.read_csv(Path(r.local_path.iloc[0]) / "predictions_val.csv"))
    p = np.mean([d.y_pred.values for d in dfs], 0)
    return M.full(dfs[0].y_true.values, p, dfs[0].protein.values)


if __name__ == "__main__":
    print("paired bbbp - bb (macro spearman, seeds 42,123,2026)")
    for arch in ["gcn", "sage", "gat", "gin", "rel", "gine"]:
        d = paired(f"GNN_backbone_only_{arch}_mean", f"GNN_backbone_basepair_{arch}_mean")
        dp = paired(f"GNN_backbone_only_{arch}_mean", f"GNN_backbone_basepair_{arch}_mean", col="val_spearman")
        print(arch, np.round(d, 4), "mean", round(d.mean(), 4), "pooled mean", round(dp.mean(), 4))
    for pair in [("rel_bb_id_head", "rel_bbbp_id_head"), ("rel_bb_none_head", "rel_bbbp_none_head"), ("rel_bb_dist_node", "rel_bbbp_dist_node"), ("rel_bb_id_head_big", "rel_bbbp_id_head_big")]:
        a, b = [f"GNN_protein_conditioned_{x}" for x in pair]
        d = paired(a, b)
        dp = paired(a, b, col="val_spearman")
        print(pair, np.round(d, 4), "mean", round(d.mean(), 4), "pooled mean", round(dp.mean(), 4))
    for e in ["GNN_protein_conditioned_rel_bbbp_id_head", "GNN_protein_conditioned_rel_bb_id_head", "GNN_protein_conditioned_rel_bbbp_id_head_big", "GNN_protein_conditioned_rel_bb_id_head_big", "GNN_backbone_basepair_rel_mean", "DEEP_LEARNING_cnn_ss_cnn_ss_id", "DEEP_LEARNING_transformer_tf_seq_id", "DEEP_LEARNING_multitask_cnn_ss_separate"]:
        m = ensemble(e, "B")
        if m:
            print("3-seed ensemble", e, round(m["overall"]["spearman"], 4), round(m["macro_spearman"], 4))

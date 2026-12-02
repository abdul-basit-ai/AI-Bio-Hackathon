import json

import numpy as np
import pandas as pd

from fcommon import *

reg = pd.read_csv(MODEL / "RESULTS" / "experiment_registry.csv")
reg = reg[(reg.split == "B") & (reg.status == "Completed")]
M = {}
for _, r in reg.iterrows():
    M.setdefault(r.exp_id, {})[int(r.seed)] = r.val_macro_spearman


def e(g, n):
    return M["GNN_" + g + "_" + n]


PAIRS = [
    ("edges", "no edges vs backbone edges", "GNN_backbone_only_rel_noedges_mean", "GNN_backbone_only_rel_mean", "rel, id at node+head, z target"),
    ("basepair", "backbone vs backbone+base-pair", "GNN_backbone_only_rel_mean", "GNN_backbone_basepair_rel_mean", "rel, id node+head, z"),
    ("basepair", "backbone vs backbone+base-pair", "GNN_backbone_only_sage_mean", "GNN_backbone_basepair_sage_mean", "sage, id node+head, z"),
    ("basepair", "backbone vs backbone+base-pair", "GNN_backbone_only_gat_mean", "GNN_backbone_basepair_gat_mean", "gat, id node+head, z"),
    ("basepair", "backbone vs backbone+base-pair", "GNN_backbone_only_gcn_mean", "GNN_backbone_basepair_gcn_mean", "gcn, id node+head, z"),
    ("basepair", "backbone vs backbone+base-pair", "GNN_backbone_only_gin_mean", "GNN_backbone_basepair_gin_mean", "gin, id node+head, z"),
    ("basepair", "backbone vs backbone+base-pair", "GNN_backbone_only_gine_mean", "GNN_backbone_basepair_gine_mean", "gine, id node+head, z"),
    ("basepair", "backbone vs backbone+base-pair", "GNN_protein_conditioned_rel_bb_id_head", "GNN_protein_conditioned_rel_bbbp_id_head", "rel, id at head, z"),
    ("basepair", "backbone vs backbone+base-pair", "GNN_protein_conditioned_rel_bb_id_head_big", "GNN_protein_conditioned_rel_bbbp_id_head_big", "rel big, id at head, z"),
    ("basepair", "backbone vs backbone+base-pair", "GNN_protein_conditioned_rel_bb_none_head", "GNN_protein_conditioned_rel_bbbp_none_head", "rel, no protein info, z"),
    ("basepair", "backbone vs backbone+base-pair", "GNN_protein_conditioned_rel_bb_dist_node", "GNN_protein_conditioned_rel_bbbp_dist_node", "rel, own-WT distance at node, z"),
    ("protein", "no protein info vs protein id at head", "GNN_protein_conditioned_rel_bbbp_none_head", "GNN_protein_conditioned_rel_bbbp_id_head", "rel bbbp, z"),
    ("protein", "no protein info vs protein id at head", "GNN_protein_conditioned_rel_bb_none_head", "GNN_protein_conditioned_rel_bb_id_head", "rel bb, z"),
    ("scalars", "no row scalars vs row scalars (mfe, WT distances)", "GNN_protein_conditioned_rel_bbbp_id_head_big_rankgauss", "GNN_protein_conditioned_rel_bbbp_id_head_big_rg_scal", "rel big bbbp, rank-gauss"),
    ("target", "global z vs per-protein rank-gauss", "GNN_protein_conditioned_rel_bbbp_id_head_big", "GNN_protein_conditioned_rel_bbbp_id_head_big_rankgauss", "rel big bbbp, id head"),
    ("target", "per-protein z vs per-protein rank-gauss", "GNN_protein_conditioned_rel_bbbp_id_head_big_pz", "GNN_protein_conditioned_rel_bbbp_id_head_big_rankgauss", "rel big bbbp, id head"),
]
rows = []
for grp, desc, a, b, cfg in PAIRS:
    sa, sb = M[a], M[b]
    common = sorted(set(sa) & set(sb))
    diff = np.array([sb[s] - sa[s] for s in common])
    rows.append({"group": grp, "comparison": desc, "config": cfg, "baseline_exp": a, "variant_exp": b, "seeds": ",".join(map(str, common)), "n_seeds": len(common),
                 "baseline_mean": np.mean([sa[s] for s in common]), "variant_mean": np.mean([sb[s] for s in common]),
                 "paired_diff_mean": diff.mean(), "paired_diff_sd": diff.std(ddof=1) if len(diff) > 1 else np.nan,
                 "per_seed_diffs": ";".join(f"{x:+.4f}" for x in diff), "n_positive": int((diff > 0).sum())})
out = pd.DataFrame(rows)
out.to_csv(RES / "qb_independent_ablation_pairs.csv", index=False)
print(out[["group", "config", "n_seeds", "baseline_mean", "variant_mean", "paired_diff_mean", "paired_diff_sd", "n_positive", "per_seed_diffs"]].round(4).to_string())
nb = out[out.comparison.str.startswith("backbone vs")]
print(nb.groupby(nb.n_seeds == 3).paired_diff_mean.mean())
a3 = json.load(open(MODEL / "INTERPRETABILITY/results/gnn_ablation.json"))
print(json.dumps(a3, indent=1)[:2500])

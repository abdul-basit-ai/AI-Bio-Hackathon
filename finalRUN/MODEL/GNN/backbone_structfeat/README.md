# backbone_structfeat

Backbone edges (or backbone+base-pair) with an additional per-node paired/unpaired structure feature. Not capacity-matched to the main ablation; used to test whether the structure information can enter as a node feature instead of as edges.

Validation results (mean over available seeds; sd shown when more than one seed). Model selection and early stopping on val only; test untouched.

| run | split | seeds | val spearman | val macro spearman | val pearson | val rmse |
|---|---|---|---|---|---|---|
| structfeat_rel_bb_structfeat_mean | B | 1 | 0.4609 | 0.3879 | 0.4990 | 19.484 |
| structfeat_rel_bbbp_structfeat_mean | B | 1 | 0.4560 | 0.3894 | 0.5028 | 19.293 |

Shared code: `MODEL/GNN/core.py` (data, trainer, logging, archive), `MODEL/GNN/models_gnn.py`, `MODEL/DEEP_LEARNING/models_dl.py`, `MODEL/GNN/configs.py`, `MODEL/GNN/sweep.py`.

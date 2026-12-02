# backbone_only

RNA graph with backbone edges only (base-pair adjacency zeroed; identical features, identical parameter count to backbone_basepair).

Validation results (mean over available seeds; sd shown when more than one seed). Model selection and early stopping on val only; test untouched.

| run | split | seeds | val spearman | val macro spearman | val pearson | val rmse |
|---|---|---|---|---|---|---|
| only_gat_mean | B | 3 | 0.4360 +- 0.0120 | 0.3720 +- 0.0040 | 0.4802 +- 0.0137 | 19.678 |
| only_gcn_mean | B | 3 | 0.4216 +- 0.0333 | 0.3703 +- 0.0167 | 0.4893 +- 0.0111 | 19.426 |
| only_gin_mean | B | 3 | 0.4356 +- 0.0193 | 0.3698 +- 0.0108 | 0.4850 +- 0.0177 | 19.539 |
| only_gine_mean | B | 3 | 0.4477 +- 0.0252 | 0.3729 +- 0.0081 | 0.4811 +- 0.0204 | 19.709 |
| only_rel_attn | B | 1 | 0.3885 | 0.3577 | 0.4634 | 20.061 |
| only_rel_max | B | 1 | 0.4176 | 0.3757 | 0.4883 | 19.558 |
| only_rel_mean | B | 3 | 0.4319 +- 0.0335 | 0.3840 +- 0.0149 | 0.4667 +- 0.0654 | 19.850 |
| only_rel_meanmax | B | 1 | 0.3582 | 0.3768 | 0.5123 | 19.040 |
| only_rel_noedges_mean | B | 1 | 0.3606 | 0.3327 | 0.4557 | 19.784 |
| only_rel_sum | B | 1 | 0.4244 | 0.3877 | 0.4577 | 19.963 |
| only_sage_mean | B | 3 | 0.4243 +- 0.0166 | 0.3737 +- 0.0105 | 0.5030 +- 0.0100 | 19.278 |

Shared code: `MODEL/GNN/core.py` (data, trainer, logging, archive), `MODEL/GNN/models_gnn.py`, `MODEL/DEEP_LEARNING/models_dl.py`, `MODEL/GNN/configs.py`, `MODEL/GNN/sweep.py`.

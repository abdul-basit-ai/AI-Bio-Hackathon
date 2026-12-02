# backbone_basepair

RNA graph with backbone plus base-pair edges parsed from the supplied dot-bracket structure.

Validation results (mean over available seeds; sd shown when more than one seed). Model selection and early stopping on val only; test untouched.

| run | split | seeds | val spearman | val macro spearman | val pearson | val rmse |
|---|---|---|---|---|---|---|
| basepair_gat_mean | B | 3 | 0.4381 +- 0.0265 | 0.3822 +- 0.0080 | 0.4810 +- 0.0199 | 19.720 |
| basepair_gcn_mean | B | 3 | 0.4324 +- 0.0146 | 0.3728 +- 0.0097 | 0.4849 +- 0.0211 | 19.614 |
| basepair_gin_mean | B | 3 | 0.4224 +- 0.0075 | 0.3734 +- 0.0025 | 0.4704 +- 0.0137 | 19.727 |
| basepair_gine_mean | B | 3 | 0.4366 +- 0.0107 | 0.3727 +- 0.0116 | 0.4639 +- 0.0232 | 19.908 |
| basepair_rel_attn | B | 1 | 0.4270 | 0.3733 | 0.4376 | 20.801 |
| basepair_rel_max | B | 1 | 0.4148 | 0.3733 | 0.4925 | 19.469 |
| basepair_rel_mean | B | 3 | 0.4527 +- 0.0262 | 0.3871 +- 0.0078 | 0.4962 +- 0.0206 | 19.387 |
| basepair_rel_meanmax | B | 1 | 0.4144 | 0.3638 | 0.4724 | 20.405 |
| basepair_rel_sum | B | 1 | 0.4512 | 0.3917 | 0.4390 | 20.287 |
| basepair_sage_mean | B | 3 | 0.4243 +- 0.0175 | 0.3813 +- 0.0054 | 0.5011 +- 0.0154 | 19.270 |

Shared code: `MODEL/GNN/core.py` (data, trainer, logging, archive), `MODEL/GNN/models_gnn.py`, `MODEL/DEEP_LEARNING/models_dl.py`, `MODEL/GNN/configs.py`, `MODEL/GNN/sweep.py`.

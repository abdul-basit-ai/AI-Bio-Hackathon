# top_tail



Validation results (mean over available seeds; sd shown when more than one seed). Model selection and early stopping on val only; test untouched.

| run | split | seeds | val spearman | val macro spearman | val pearson | val rmse |
|---|---|---|---|---|---|---|
| tail_rel_aux | B | 3 | 0.5300 +- 0.0017 | 0.4481 +- 0.0032 | 0.5211 +- 0.0244 | 19.505 |
| tail_rel_stage2 | B | 3 | 0.0870 +- 0.0317 | -0.0927 +- 0.0565 | -0.1846 +- 0.0247 | 25.146 |
| tail_rel_tailw | B | 3 | 0.5052 +- 0.0050 | 0.4326 +- 0.0058 | 0.4584 +- 0.0163 | 20.439 |

Shared code: `MODEL/GNN/core.py` (data, trainer, logging, archive), `MODEL/GNN/models_gnn.py`, `MODEL/DEEP_LEARNING/models_dl.py`, `MODEL/GNN/configs.py`, `MODEL/GNN/sweep.py`.

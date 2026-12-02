# ensemble_diversity



Validation results (mean over available seeds; sd shown when more than one seed). Model selection and early stopping on val only; test untouched.

| run | split | seeds | val spearman | val macro spearman | val pearson | val rmse |
|---|---|---|---|---|---|---|
| ensemble_diversity_cnn_ss_id_rg_scal | B | 3 | 0.4738 +- 0.0133 | 0.3968 +- 0.0086 | 0.3892 +- 0.0122 | 21.492 |

Shared code: `MODEL/GNN/core.py` (data, trainer, logging, archive), `MODEL/GNN/models_gnn.py`, `MODEL/DEEP_LEARNING/models_dl.py`, `MODEL/GNN/configs.py`, `MODEL/GNN/sweep.py`.

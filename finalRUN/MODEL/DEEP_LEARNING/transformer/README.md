# transformer

Small pre-norm Transformer encoder.

Validation results (mean over available seeds; sd shown when more than one seed). Model selection and early stopping on val only; test untouched.

| run | split | seeds | val spearman | val macro spearman | val pearson | val rmse |
|---|---|---|---|---|---|---|
| transformer_tf_seq_id | A | 1 | 0.4463 | 0.3998 | 0.4598 | 20.369 |
| transformer_tf_seq_id | B | 3 | 0.4016 +- 0.0349 | 0.3676 +- 0.0054 | 0.4759 +- 0.0190 | 19.835 |
| transformer_tf_seq_id | E | 1 | 0.3515 | 0.2959 | 0.3789 | 17.477 |
| transformer_tf_ss_dist | B | 1 | 0.3583 | 0.3584 | 0.3983 | 20.427 |
| transformer_tf_ss_id | B | 3 | 0.4288 +- 0.0150 | 0.3763 +- 0.0054 | 0.4833 +- 0.0221 | 19.821 |

Shared code: `MODEL/GNN/core.py` (data, trainer, logging, archive), `MODEL/GNN/models_gnn.py`, `MODEL/DEEP_LEARNING/models_dl.py`, `MODEL/GNN/configs.py`, `MODEL/GNN/sweep.py`.

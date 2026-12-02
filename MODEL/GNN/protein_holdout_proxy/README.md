# protein_holdout_proxy



Validation results (mean over available seeds; sd shown when more than one seed). Model selection and early stopping on val only; test untouched.

| run | split | seeds | val spearman | val macro spearman | val pearson | val rmse |
|---|---|---|---|---|---|---|
| holdout_proxy_aacomp_scal | Bproxy_MS2 | 3 | 0.3186 +- 0.0138 | 0.3186 +- 0.0138 | 0.4032 +- 0.0307 | 10.278 |
| holdout_proxy_aacomp_scal | Bproxy_PP7 | 3 | 0.3145 +- 0.0347 | 0.3145 +- 0.0347 | 0.3118 +- 0.0476 | 20.639 |
| holdout_proxy_aacomp_scal | Bproxy_Qb | 3 | 0.3855 +- 0.0204 | 0.3855 +- 0.0204 | 0.4886 +- 0.0141 | 33.798 |
| holdout_proxy_agnostic_scal | Binprot_MS2 | 3 | 0.4010 +- 0.0040 | 0.4010 +- 0.0040 | 0.4308 +- 0.0206 | 8.819 |
| holdout_proxy_agnostic_scal | Binprot_PP7 | 3 | 0.4840 +- 0.0068 | 0.4840 +- 0.0068 | 0.4517 +- 0.0104 | 18.173 |
| holdout_proxy_agnostic_scal | Binprot_Qb | 3 | 0.4234 +- 0.0091 | 0.4234 +- 0.0091 | 0.4399 +- 0.0176 | 29.516 |
| holdout_proxy_agnostic_scal | Bproxy_MS2 | 3 | 0.3308 +- 0.0134 | 0.3308 +- 0.0134 | 0.4099 +- 0.0060 | 10.286 |
| holdout_proxy_agnostic_scal | Bproxy_PP7 | 3 | 0.3324 +- 0.0223 | 0.3324 +- 0.0223 | 0.3474 +- 0.0447 | 20.619 |
| holdout_proxy_agnostic_scal | Bproxy_Qb | 3 | 0.3881 +- 0.0096 | 0.3881 +- 0.0096 | 0.4914 +- 0.0104 | 33.810 |

Shared code: `MODEL/GNN/core.py` (data, trainer, logging, archive), `MODEL/GNN/models_gnn.py`, `MODEL/DEEP_LEARNING/models_dl.py`, `MODEL/GNN/configs.py`, `MODEL/GNN/sweep.py`.

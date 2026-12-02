# ensemble_diversity



Validation results (mean over available seeds; sd shown when more than one seed). Model selection and early stopping on val only; test untouched.

| run | split | seeds | val spearman | val macro spearman | val pearson | val rmse |
|---|---|---|---|---|---|---|
| diversity_gat_big_rg_scal | B | 3 | 0.5322 +- 0.0113 | 0.4516 +- 0.0132 | 0.5008 +- 0.0247 | 19.630 |
| diversity_gine_big_rg_scal | B | 3 | 0.5266 +- 0.0033 | 0.4386 +- 0.0046 | 0.5086 +- 0.0293 | 19.583 |
| diversity_sage_big_rg_scal | A | 3 | 0.5308 +- 0.0039 | 0.4734 +- 0.0044 | 0.5134 +- 0.0125 | 19.857 |
| diversity_sage_big_rg_scal | B | 3 | 0.5358 +- 0.0056 | 0.4581 +- 0.0029 | 0.5093 +- 0.0475 | 19.488 |
| diversity_sage_big_rg_scal | C_MS2 | 3 | 0.5112 +- 0.0046 | 0.4869 +- 0.0068 | 0.5214 +- 0.0157 | 22.999 |
| diversity_sage_big_rg_scal | C_PP7 | 3 | 0.5325 +- 0.0119 | 0.4427 +- 0.0089 | 0.4975 +- 0.0066 | 20.643 |
| diversity_sage_big_rg_scal | C_Qb | 3 | 0.5125 +- 0.0029 | 0.4679 +- 0.0071 | 0.4800 +- 0.0131 | 14.143 |
| diversity_sage_big_rg_scal | D_MS2 | 3 | 0.4901 +- 0.0050 | 0.4667 +- 0.0049 | 0.4940 +- 0.0154 | 23.480 |
| diversity_sage_big_rg_scal | D_PP7 | 3 | 0.5142 +- 0.0080 | 0.4221 +- 0.0107 | 0.4848 +- 0.0202 | 20.809 |
| diversity_sage_big_rg_scal | D_Qb | 3 | 0.5004 +- 0.0057 | 0.4508 +- 0.0071 | 0.4571 +- 0.0081 | 14.156 |
| diversity_sage_big_rg_scal | E | 3 | 0.4531 +- 0.0014 | 0.3711 +- 0.0051 | 0.4274 +- 0.0113 | 17.355 |

Shared code: `MODEL/GNN/core.py` (data, trainer, logging, archive), `MODEL/GNN/models_gnn.py`, `MODEL/DEEP_LEARNING/models_dl.py`, `MODEL/GNN/configs.py`, `MODEL/GNN/sweep.py`.

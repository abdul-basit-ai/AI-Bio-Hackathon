# multitask

Shared encoder with per-protein heads (multihead) versus fully separate per-protein models.

Validation results (mean over available seeds; sd shown when more than one seed). Model selection and early stopping on val only; test untouched.

| run | split | seeds | val spearman | val macro spearman | val pearson | val rmse |
|---|---|---|---|---|---|---|
| multitask_cnn_onehot_separate | B | 3 | 0.3650 +- 0.0534 | 0.3448 +- 0.0076 | 0.4087 +- 0.0375 | 21.023 |
| multitask_cnn_ss_multihead | B | 3 | 0.4020 +- 0.0431 | 0.3801 +- 0.0093 | 0.4719 +- 0.0169 | 19.887 |
| multitask_cnn_ss_separate | A | 1 | 0.4144 | 0.4122 | 0.4418 | 20.654 |
| multitask_cnn_ss_separate | B | 3 | 0.3924 +- 0.0242 | 0.3818 +- 0.0035 | 0.4477 +- 0.0351 | 20.356 |
| multitask_cnn_ss_separate | D_MS2 | 1 | 0.3993 | 0.4042 | 0.4123 | 24.672 |
| multitask_cnn_ss_separate | D_PP7 | 1 | 0.4281 | 0.3684 | 0.4462 | 21.292 |
| multitask_cnn_ss_separate | D_Qb | 1 | 0.4253 | 0.3838 | 0.4118 | 15.297 |
| multitask_cnn_ss_separate | E | 1 | 0.3351 | 0.3221 | 0.3353 | 17.846 |
| multitask_cnn_ss_separate_pz | B | 3 | 0.4142 +- 0.0430 | 0.3786 +- 0.0049 | 0.4517 +- 0.0016 | 20.051 |
| multitask_cnn_ss_separate_rankgauss | A | 1 | 0.4478 | 0.4104 | 0.3856 | 21.538 |
| multitask_cnn_ss_separate_rankgauss | B | 3 | 0.4563 +- 0.0086 | 0.3922 +- 0.0053 | 0.4245 +- 0.0108 | 21.991 |
| multitask_cnn_ss_separate_rankgauss | D_MS2 | 1 | 0.4142 | 0.4060 | 0.4185 | 26.296 |
| multitask_cnn_ss_separate_rankgauss | D_PP7 | 1 | 0.4636 | 0.3710 | 0.4036 | 23.177 |
| multitask_cnn_ss_separate_rankgauss | D_Qb | 1 | 0.4561 | 0.4126 | 0.3975 | 16.711 |
| multitask_cnn_ss_separate_rankgauss | E | 1 | 0.3877 | 0.3257 | 0.3226 | 19.928 |
| multitask_cnn_ss_separate_rg_mse | B | 3 | 0.4519 +- 0.0062 | 0.3846 +- 0.0065 | 0.3869 +- 0.0509 | 22.659 |
| multitask_cnn_ss_separate_rg_rank | B | 3 | 0.4493 +- 0.0064 | 0.3884 +- 0.0059 | 0.3408 +- 0.0371 | 21.964 |
| multitask_cnn_ss_separate_z_rank | B | 3 | 0.3809 +- 0.0442 | 0.3932 +- 0.0110 | 0.4709 +- 0.0147 | 20.280 |

Shared code: `MODEL/GNN/core.py` (data, trainer, logging, archive), `MODEL/GNN/models_gnn.py`, `MODEL/DEEP_LEARNING/models_dl.py`, `MODEL/GNN/configs.py`, `MODEL/GNN/sweep.py`.

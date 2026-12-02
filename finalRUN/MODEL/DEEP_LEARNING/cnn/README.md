# cnn

One-hot sequence CNN baselines.

Validation results (mean over available seeds; sd shown when more than one seed). Model selection and early stopping on val only; test untouched.

| run | split | seeds | val spearman | val macro spearman | val pearson | val rmse |
|---|---|---|---|---|---|---|
| cnn_cnn_onehot_agnostic | B | 1 | 0.3376 | 0.3361 | 0.3638 | 20.883 |
| cnn_cnn_onehot_id | B | 1 | 0.3837 | 0.3492 | 0.4103 | 20.436 |
| cnn_cnn_plain_id | B | 1 | 0.3619 | 0.3499 | 0.4566 | 19.839 |
| cnn_ss_cnn_ss_agnostic | A | 1 | 0.3747 | 0.3790 | 0.3787 | 21.131 |
| cnn_ss_cnn_ss_agnostic | B | 3 | 0.3676 +- 0.0038 | 0.3662 +- 0.0032 | 0.3886 +- 0.0132 | 20.729 |
| cnn_ss_cnn_ss_agnostic | C_MS2 | 1 | 0.3748 | 0.3690 | 0.4359 | 23.800 |
| cnn_ss_cnn_ss_agnostic | C_PP7 | 1 | 0.3805 | 0.3743 | 0.3980 | 21.461 |
| cnn_ss_cnn_ss_agnostic | C_Qb | 1 | 0.3485 | 0.3604 | 0.4485 | 13.944 |
| cnn_ss_cnn_ss_agnostic | D_MS2 | 1 | 0.3791 | 0.3723 | 0.4306 | 24.024 |
| cnn_ss_cnn_ss_agnostic | D_PP7 | 1 | 0.3680 | 0.3638 | 0.3832 | 21.641 |
| cnn_ss_cnn_ss_agnostic | D_Qb | 1 | 0.3519 | 0.3635 | 0.3974 | 14.616 |
| cnn_ss_cnn_ss_agnostic | E | 1 | 0.3369 | 0.3350 | 0.3125 | 18.046 |
| cnn_ss_cnn_ss_dist | A | 1 | 0.3738 | 0.3796 | 0.4196 | 21.009 |
| cnn_ss_cnn_ss_dist | B | 1 | 0.3726 | 0.3699 | 0.4320 | 20.115 |
| cnn_ss_cnn_ss_dist | C_MS2 | 1 | 0.3797 | 0.3766 | 0.4571 | 23.554 |
| cnn_ss_cnn_ss_dist | C_PP7 | 1 | 0.3633 | 0.3632 | 0.4298 | 21.177 |
| cnn_ss_cnn_ss_dist | C_Qb | 1 | 0.3510 | 0.3599 | 0.4436 | 14.070 |
| cnn_ss_cnn_ss_dist | D_MS2 | 1 | 0.3683 | 0.3655 | 0.4172 | 24.093 |
| cnn_ss_cnn_ss_dist | D_PP7 | 1 | 0.3794 | 0.3638 | 0.4430 | 21.001 |
| cnn_ss_cnn_ss_dist | D_Qb | 1 | 0.3580 | 0.3666 | 0.4271 | 14.082 |
| cnn_ss_cnn_ss_dist | E | 1 | 0.3035 | 0.3123 | 0.3582 | 17.612 |
| cnn_ss_cnn_ss_id | A | 1 | 0.4442 | 0.4060 | 0.4497 | 21.468 |
| cnn_ss_cnn_ss_id | B | 3 | 0.4366 +- 0.0034 | 0.3806 +- 0.0084 | 0.4580 +- 0.0300 | 20.098 |
| cnn_ss_cnn_ss_id | C_MS2 | 1 | 0.3972 | 0.4048 | 0.5183 | 22.534 |
| cnn_ss_cnn_ss_id | C_PP7 | 1 | 0.4357 | 0.3790 | 0.5061 | 20.159 |
| cnn_ss_cnn_ss_id | C_Qb | 1 | 0.4153 | 0.3877 | 0.4849 | 13.623 |
| cnn_ss_cnn_ss_id | D_MS2 | 1 | 0.3853 | 0.3810 | 0.4436 | 23.700 |
| cnn_ss_cnn_ss_id | D_PP7 | 1 | 0.4573 | 0.3839 | 0.4731 | 21.217 |
| cnn_ss_cnn_ss_id | D_Qb | 1 | 0.3999 | 0.3619 | 0.4283 | 14.037 |
| cnn_ss_cnn_ss_id | E | 1 | 0.3252 | 0.3046 | 0.4449 | 16.930 |
| cnn_ss_cnn_ss_idhead | B | 3 | 0.4013 +- 0.0456 | 0.3798 +- 0.0012 | 0.4694 +- 0.0280 | 20.047 |

Shared code: `MODEL/GNN/core.py` (data, trainer, logging, archive), `MODEL/GNN/models_gnn.py`, `MODEL/DEEP_LEARNING/models_dl.py`, `MODEL/GNN/configs.py`, `MODEL/GNN/sweep.py`.

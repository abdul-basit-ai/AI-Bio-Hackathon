# protein_conditioned

Backbone+base-pair (and backbone-only counterparts) relational GNN with different protein conditioning schemes.

Validation results (mean over available seeds; sd shown when more than one seed). Model selection and early stopping on val only; test untouched.

| run | split | seeds | val spearman | val macro spearman | val pearson | val rmse |
|---|---|---|---|---|---|---|
| conditioned_rel_bb_dist_node | A | 1 | 0.3888 | 0.3884 | 0.4703 | 20.114 |
| conditioned_rel_bb_dist_node | B | 3 | 0.3733 +- 0.0054 | 0.3679 +- 0.0028 | 0.4378 +- 0.0071 | 20.160 |
| conditioned_rel_bb_dist_node | C_MS2 | 1 | 0.4130 | 0.3973 | 0.5132 | 22.737 |
| conditioned_rel_bb_dist_node | C_PP7 | 1 | 0.3743 | 0.3648 | 0.4861 | 20.377 |
| conditioned_rel_bb_dist_node | C_Qb | 1 | 0.4313 | 0.4141 | 0.4578 | 13.999 |
| conditioned_rel_bb_dist_node | D_MS2 | 1 | 0.3995 | 0.3903 | 0.4629 | 24.099 |
| conditioned_rel_bb_dist_node | D_PP7 | 1 | 0.3566 | 0.3503 | 0.4253 | 21.089 |
| conditioned_rel_bb_dist_node | D_Qb | 1 | 0.4117 | 0.4019 | 0.3851 | 14.871 |
| conditioned_rel_bb_dist_node | E | 1 | 0.3347 | 0.3243 | 0.3591 | 17.745 |
| conditioned_rel_bb_id_head | A | 1 | 0.4478 | 0.4075 | 0.4954 | 19.894 |
| conditioned_rel_bb_id_head | B | 3 | 0.4401 +- 0.0223 | 0.3824 +- 0.0139 | 0.5059 +- 0.0060 | 19.385 |
| conditioned_rel_bb_id_head | C_MS2 | 1 | 0.4454 | 0.4249 | 0.5243 | 22.525 |
| conditioned_rel_bb_id_head | C_PP7 | 1 | 0.4746 | 0.3913 | 0.5314 | 19.843 |
| conditioned_rel_bb_id_head | C_Qb | 1 | 0.4395 | 0.3941 | 0.4581 | 14.070 |
| conditioned_rel_bb_id_head | D_MS2 | 1 | 0.4150 | 0.4055 | 0.5004 | 22.975 |
| conditioned_rel_bb_id_head | D_PP7 | 1 | 0.4623 | 0.3770 | 0.4870 | 20.485 |
| conditioned_rel_bb_id_head | D_Qb | 1 | 0.3947 | 0.3654 | 0.4485 | 13.961 |
| conditioned_rel_bb_id_head | E | 1 | 0.4093 | 0.3467 | 0.4190 | 17.439 |
| conditioned_rel_bb_id_head_big | B | 3 | 0.4281 +- 0.0277 | 0.3694 +- 0.0155 | 0.5016 +- 0.0247 | 19.449 |
| conditioned_rel_bb_none_head | A | 1 | 0.3755 | 0.3862 | 0.4211 | 20.891 |
| conditioned_rel_bb_none_head | B | 3 | 0.3811 +- 0.0025 | 0.3787 +- 0.0024 | 0.4207 +- 0.0152 | 20.393 |
| conditioned_rel_bb_none_head | C_MS2 | 1 | 0.3989 | 0.3917 | 0.4539 | 23.743 |
| conditioned_rel_bb_none_head | C_PP7 | 1 | 0.3906 | 0.3781 | 0.4153 | 21.685 |
| conditioned_rel_bb_none_head | C_Qb | 1 | 0.3717 | 0.3824 | 0.4380 | 14.013 |
| conditioned_rel_bb_none_head | D_MS2 | 1 | 0.3971 | 0.3908 | 0.4538 | 23.714 |
| conditioned_rel_bb_none_head | D_PP7 | 1 | 0.3733 | 0.3640 | 0.4037 | 21.503 |
| conditioned_rel_bb_none_head | D_Qb | 1 | 0.3589 | 0.3696 | 0.4060 | 14.251 |
| conditioned_rel_bb_none_head | E | 1 | 0.3429 | 0.3470 | 0.3886 | 17.256 |
| conditioned_rel_bbbp_aa_both | B | 1 | 0.4477 | 0.3848 | 0.5098 | 19.238 |
| conditioned_rel_bbbp_aa_dist_both | B | 1 | 0.4761 | 0.4030 | 0.5087 | 19.464 |
| conditioned_rel_bbbp_aa_dist_head | B | 1 | 0.4728 | 0.3972 | 0.5142 | 19.183 |
| conditioned_rel_bbbp_aa_dist_node | B | 1 | 0.4684 | 0.3977 | 0.4755 | 19.861 |
| conditioned_rel_bbbp_aa_head | B | 1 | 0.4622 | 0.3934 | 0.5126 | 19.159 |
| conditioned_rel_bbbp_aa_node | B | 1 | 0.4661 | 0.3859 | 0.4954 | 19.408 |
| conditioned_rel_bbbp_dist_both | B | 1 | 0.4048 | 0.3883 | 0.4472 | 20.075 |
| conditioned_rel_bbbp_dist_head | B | 1 | 0.3767 | 0.3635 | 0.4321 | 20.337 |
| conditioned_rel_bbbp_dist_node | A | 1 | 0.3900 | 0.3950 | 0.4770 | 20.435 |
| conditioned_rel_bbbp_dist_node | B | 3 | 0.4152 +- 0.0164 | 0.3941 +- 0.0088 | 0.4691 +- 0.0098 | 19.877 |
| conditioned_rel_bbbp_dist_node | C_MS2 | 1 | 0.4082 | 0.4036 | 0.4674 | 23.561 |
| conditioned_rel_bbbp_dist_node | C_PP7 | 1 | 0.3902 | 0.3775 | 0.4780 | 20.528 |
| conditioned_rel_bbbp_dist_node | C_Qb | 1 | 0.4358 | 0.4198 | 0.4686 | 14.278 |
| conditioned_rel_bbbp_dist_node | D_MS2 | 1 | 0.3865 | 0.3802 | 0.4536 | 23.660 |
| conditioned_rel_bbbp_dist_node | D_PP7 | 1 | 0.3499 | 0.3481 | 0.4153 | 21.280 |
| conditioned_rel_bbbp_dist_node | D_Qb | 1 | 0.4212 | 0.4069 | 0.3954 | 15.332 |
| conditioned_rel_bbbp_dist_node | E | 1 | 0.3240 | 0.3186 | 0.3712 | 17.668 |
| conditioned_rel_bbbp_id_both | B | 1 | 0.4745 | 0.3938 | 0.4973 | 19.569 |
| conditioned_rel_bbbp_id_dist_both | B | 1 | 0.4831 | 0.4046 | 0.5020 | 19.447 |
| conditioned_rel_bbbp_id_dist_head | B | 1 | 0.4784 | 0.4058 | 0.4940 | 19.428 |
| conditioned_rel_bbbp_id_dist_node | B | 1 | 0.4610 | 0.3819 | 0.5055 | 19.248 |
| conditioned_rel_bbbp_id_head | A | 1 | 0.4725 | 0.4292 | 0.4919 | 19.941 |
| conditioned_rel_bbbp_id_head | B | 3 | 0.4654 +- 0.0282 | 0.4003 +- 0.0123 | 0.4991 +- 0.0110 | 19.481 |
| conditioned_rel_bbbp_id_head | C_MS2 | 1 | 0.4498 | 0.4248 | 0.5303 | 22.433 |
| conditioned_rel_bbbp_id_head | C_PP7 | 1 | 0.4908 | 0.3931 | 0.5064 | 20.249 |
| conditioned_rel_bbbp_id_head | C_Qb | 1 | 0.4758 | 0.4176 | 0.4436 | 14.258 |
| conditioned_rel_bbbp_id_head | D_MS2 | 1 | 0.4522 | 0.4348 | 0.4824 | 23.412 |
| conditioned_rel_bbbp_id_head | D_PP7 | 1 | 0.4642 | 0.3768 | 0.4743 | 20.596 |
| conditioned_rel_bbbp_id_head | D_Qb | 1 | 0.4536 | 0.3884 | 0.4171 | 15.089 |
| conditioned_rel_bbbp_id_head | E | 1 | 0.3987 | 0.3163 | 0.4398 | 17.287 |
| conditioned_rel_bbbp_id_head_big | A | 1 | 0.4765 | 0.4340 | 0.5157 | 19.578 |
| conditioned_rel_bbbp_id_head_big | B | 3 | 0.4670 +- 0.0253 | 0.3975 +- 0.0062 | 0.5092 +- 0.0190 | 19.265 |
| conditioned_rel_bbbp_id_head_big | D_MS2 | 1 | 0.4431 | 0.4283 | 0.4818 | 23.351 |
| conditioned_rel_bbbp_id_head_big | D_PP7 | 1 | 0.4838 | 0.3748 | 0.4770 | 20.751 |
| conditioned_rel_bbbp_id_head_big | D_Qb | 1 | 0.4462 | 0.4057 | 0.4082 | 14.939 |
| conditioned_rel_bbbp_id_head_big | E | 1 | 0.3924 | 0.3392 | 0.4204 | 17.225 |
| conditioned_rel_bbbp_id_head_big_pz | B | 3 | 0.4413 +- 0.0688 | 0.3978 +- 0.0159 | 0.5117 +- 0.0132 | 19.295 |
| conditioned_rel_bbbp_id_head_big_rankgauss | A | 3 | 0.5189 +- 0.0058 | 0.4748 +- 0.0026 | 0.5238 +- 0.0136 | 19.877 |
| conditioned_rel_bbbp_id_head_big_rankgauss | B | 3 | 0.5215 +- 0.0061 | 0.4427 +- 0.0057 | 0.4938 +- 0.0041 | 19.791 |
| conditioned_rel_bbbp_id_head_big_rankgauss | C_MS2 | 3 | 0.4941 +- 0.0114 | 0.4722 +- 0.0099 | 0.5109 +- 0.0187 | 23.389 |
| conditioned_rel_bbbp_id_head_big_rankgauss | C_PP7 | 3 | 0.5155 +- 0.0066 | 0.4245 +- 0.0032 | 0.5052 +- 0.0248 | 20.485 |
| conditioned_rel_bbbp_id_head_big_rankgauss | C_Qb | 3 | 0.5060 +- 0.0059 | 0.4621 +- 0.0043 | 0.4773 +- 0.0101 | 14.012 |
| conditioned_rel_bbbp_id_head_big_rankgauss | D_MS2 | 3 | 0.4704 +- 0.0153 | 0.4556 +- 0.0143 | 0.4872 +- 0.0208 | 23.669 |
| conditioned_rel_bbbp_id_head_big_rankgauss | D_PP7 | 3 | 0.5071 +- 0.0023 | 0.4176 +- 0.0044 | 0.5008 +- 0.0279 | 20.883 |
| conditioned_rel_bbbp_id_head_big_rankgauss | D_Qb | 3 | 0.4917 +- 0.0090 | 0.4449 +- 0.0078 | 0.4566 +- 0.0083 | 14.220 |
| conditioned_rel_bbbp_id_head_big_rankgauss | E | 3 | 0.4292 +- 0.0096 | 0.3530 +- 0.0109 | 0.3857 +- 0.0375 | 18.124 |
| conditioned_rel_bbbp_id_head_big_rg_mse | B | 3 | 0.5104 +- 0.0091 | 0.4391 +- 0.0039 | 0.4833 +- 0.0362 | 19.831 |
| conditioned_rel_bbbp_id_head_big_rg_rank | B | 3 | 0.5202 +- 0.0072 | 0.4417 +- 0.0040 | 0.5026 +- 0.0198 | 20.438 |
| conditioned_rel_bbbp_id_head_big_rg_scal | B | 3 | 0.5245 +- 0.0082 | 0.4511 +- 0.0017 | 0.4884 +- 0.0351 | 19.854 |
| conditioned_rel_bbbp_id_head_big_rg_swa | B | 3 | 0.5123 +- 0.0079 | 0.4366 +- 0.0068 | 0.4989 +- 0.0152 | 19.634 |
| conditioned_rel_bbbp_id_head_big_z_rank | B | 3 | 0.4618 +- 0.0116 | 0.4302 +- 0.0033 | 0.5151 +- 0.0087 | 19.447 |
| conditioned_rel_bbbp_id_head_wide_rg | B | 3 | 0.5203 +- 0.0139 | 0.4391 +- 0.0130 | 0.4940 +- 0.0084 | 19.735 |
| conditioned_rel_bbbp_id_node | B | 1 | 0.4672 | 0.3956 | 0.4733 | 19.870 |
| conditioned_rel_bbbp_idhead_head | B | 1 | 0.4635 | 0.4074 | 0.4972 | 19.457 |
| conditioned_rel_bbbp_none_head | A | 1 | 0.3852 | 0.3958 | 0.4185 | 21.235 |
| conditioned_rel_bbbp_none_head | B | 3 | 0.3806 +- 0.0112 | 0.3799 +- 0.0106 | 0.4196 +- 0.0085 | 20.228 |
| conditioned_rel_bbbp_none_head | C_MS2 | 1 | 0.4119 | 0.4091 | 0.4584 | 23.666 |
| conditioned_rel_bbbp_none_head | C_PP7 | 1 | 0.3907 | 0.3829 | 0.4242 | 21.533 |
| conditioned_rel_bbbp_none_head | C_Qb | 1 | 0.3685 | 0.3795 | 0.4568 | 13.996 |
| conditioned_rel_bbbp_none_head | D_MS2 | 1 | 0.4121 | 0.4062 | 0.4416 | 23.789 |
| conditioned_rel_bbbp_none_head | D_PP7 | 1 | 0.3875 | 0.3783 | 0.4278 | 21.110 |
| conditioned_rel_bbbp_none_head | D_Qb | 1 | 0.3584 | 0.3717 | 0.3964 | 14.564 |
| conditioned_rel_bbbp_none_head | E | 1 | 0.3136 | 0.3186 | 0.3502 | 17.686 |

Shared code: `MODEL/GNN/core.py` (data, trainer, logging, archive), `MODEL/GNN/models_gnn.py`, `MODEL/DEEP_LEARNING/models_dl.py`, `MODEL/GNN/configs.py`, `MODEL/GNN/sweep.py`.

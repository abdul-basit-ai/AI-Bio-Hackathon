# Best model per family and split (validation only, mean over seeds)

This file was generated before the final evaluation and is validation only. Test results: `final_test_metrics.csv`, `final_model_comparison.csv`, `FINAL_RESEARCH_REPORT.md`. It was not regenerated because the registry now also contains final-evaluation rows whose test values are stored in val_* columns.

## A

| family | experiment | seeds | macro Spearman | pooled Spearman | Pearson |
|---|---|---|---|---|---|
| GNN | GNN_protein_conditioned_rel_bbbp_id_head_big_rankgauss | 3 | 0.475 | 0.519 | 0.524 |
| CLASSICAL_ML | CLS_extra_trees | 1 | 0.418 | 0.362 | 0.517 |
| DEEP_LEARNING | DEEP_LEARNING_multitask_cnn_ss_separate | 1 | 0.412 | 0.414 | 0.442 |
| OMNI | OMNI_RG_B2_b10_base | 1 | 0.352 | 0.398 | 0.364 |
| CORAL | CORAL_A4_rna4_cross0_rg | 1 | 0.345 | 0.393 | 0.392 |

## B

| family | experiment | seeds | macro Spearman | pooled Spearman | Pearson |
|---|---|---|---|---|---|
| GNN | GNN_ensemble_diversity_sage_big_rg_scal | 3 | 0.458 | 0.536 | 0.509 |
| ENSEMBLE | ENS_ridge_stack | 1 | 0.437 | 0.464 | 0.516 |
| TRANSFER_LEARNING | TL_V1_vienna_s7 | 1 | 0.414 | 0.440 | 0.427 |
| DEEP_LEARNING | DEEP_LEARNING_ensemble_diversity_cnn_ss_id_rg_scal | 3 | 0.397 | 0.474 | 0.389 |
| CLASSICAL_ML | CLS_extra_trees | 1 | 0.384 | 0.357 | 0.525 |
| OMNI | OMNI_RG_B2_b10_base | 3 | 0.323 | 0.392 | 0.313 |
| CORAL | CORAL_A4_rna4_cross0_rg | 3 | 0.306 | 0.366 | 0.306 |

## Binprot_MS2

| family | experiment | seeds | macro Spearman | pooled Spearman | Pearson |
|---|---|---|---|---|---|
| GNN | GNN_protein_holdout_proxy_agnostic_scal | 3 | 0.401 | 0.401 | 0.431 |

## Binprot_PP7

| family | experiment | seeds | macro Spearman | pooled Spearman | Pearson |
|---|---|---|---|---|---|
| GNN | GNN_protein_holdout_proxy_agnostic_scal | 3 | 0.484 | 0.484 | 0.452 |

## Binprot_Qb

| family | experiment | seeds | macro Spearman | pooled Spearman | Pearson |
|---|---|---|---|---|---|
| GNN | GNN_protein_holdout_proxy_agnostic_scal | 3 | 0.423 | 0.423 | 0.440 |

## Bproxy_MS2

| family | experiment | seeds | macro Spearman | pooled Spearman | Pearson |
|---|---|---|---|---|---|
| GNN | GNN_hybrid_omni_proxy_omni_prot_concat | 3 | 0.355 | 0.355 | 0.405 |

## Bproxy_PP7

| family | experiment | seeds | macro Spearman | pooled Spearman | Pearson |
|---|---|---|---|---|---|
| GNN | GNN_hybrid_omni_proxy_omni_pca16_concat | 3 | 0.343 | 0.343 | 0.434 |

## Bproxy_Qb

| family | experiment | seeds | macro Spearman | pooled Spearman | Pearson |
|---|---|---|---|---|---|
| GNN | GNN_protein_holdout_proxy_agnostic_scal | 3 | 0.388 | 0.388 | 0.491 |

## C_MS2

| family | experiment | seeds | macro Spearman | pooled Spearman | Pearson |
|---|---|---|---|---|---|
| GNN | GNN_ensemble_diversity_sage_big_rg_scal | 3 | 0.487 | 0.511 | 0.521 |
| CLASSICAL_ML | CLS_extra_trees | 1 | 0.420 | 0.404 | 0.532 |
| DEEP_LEARNING | DEEP_LEARNING_cnn_ss_cnn_ss_id | 1 | 0.405 | 0.397 | 0.518 |
| OMNI | OMNI_B2_b10_first-prot-rna | 1 | 0.343 | 0.348 | 0.403 |
| CORAL | CORAL_A4_rna4_cross0_rg | 1 | 0.324 | 0.321 | 0.329 |

## C_PP7

| family | experiment | seeds | macro Spearman | pooled Spearman | Pearson |
|---|---|---|---|---|---|
| GNN | GNN_ensemble_diversity_sage_big_rg_scal | 3 | 0.443 | 0.532 | 0.497 |
| CLASSICAL_ML | CLS_xgboost | 1 | 0.379 | 0.330 | 0.548 |
| DEEP_LEARNING | DEEP_LEARNING_cnn_ss_cnn_ss_id | 1 | 0.379 | 0.436 | 0.506 |
| CORAL | CORAL_A4_rna4_cross0_rg | 1 | 0.316 | 0.401 | 0.349 |
| OMNI | OMNI_RG_B2_b10_base | 1 | 0.288 | 0.379 | 0.337 |

## C_Qb

| family | experiment | seeds | macro Spearman | pooled Spearman | Pearson |
|---|---|---|---|---|---|
| GNN | GNN_ensemble_diversity_sage_big_rg_scal | 3 | 0.468 | 0.513 | 0.480 |
| DEEP_LEARNING | DEEP_LEARNING_cnn_ss_cnn_ss_id | 1 | 0.388 | 0.415 | 0.485 |
| CLASSICAL_ML | CLS_random_forest | 1 | 0.385 | 0.406 | 0.482 |
| OMNI | OMNI_RG_B2_b10_base | 1 | 0.356 | 0.409 | 0.286 |
| CORAL | CORAL_A4_rna4_cross0_rg | 1 | 0.340 | 0.406 | 0.351 |

## D_MS2

| family | experiment | seeds | macro Spearman | pooled Spearman | Pearson |
|---|---|---|---|---|---|
| GNN | GNN_ensemble_diversity_sage_big_rg_scal | 3 | 0.467 | 0.490 | 0.494 |
| CLASSICAL_ML | CLS_extra_trees | 1 | 0.414 | 0.396 | 0.527 |
| DEEP_LEARNING | DEEP_LEARNING_multitask_cnn_ss_separate_rankgauss | 1 | 0.406 | 0.414 | 0.418 |
| OMNI | OMNI_RG_B2_b10_base | 1 | 0.333 | 0.348 | 0.269 |
| CORAL | CORAL_A4_rna4_cross0_rg | 1 | 0.318 | 0.322 | 0.336 |

## D_PP7

| family | experiment | seeds | macro Spearman | pooled Spearman | Pearson |
|---|---|---|---|---|---|
| GNN | GNN_ensemble_diversity_sage_big_rg_scal | 3 | 0.422 | 0.514 | 0.485 |
| DEEP_LEARNING | DEEP_LEARNING_cnn_ss_cnn_ss_id | 1 | 0.384 | 0.457 | 0.473 |
| CLASSICAL_ML | CLS_ridge | 1 | 0.370 | 0.228 | 0.446 |
| OMNI | OMNI_RG_B2_b10_base | 1 | 0.288 | 0.378 | 0.319 |
| CORAL | CORAL_A4_rna4_cross0_rg | 1 | 0.284 | 0.371 | 0.342 |

## D_Qb

| family | experiment | seeds | macro Spearman | pooled Spearman | Pearson |
|---|---|---|---|---|---|
| GNN | GNN_ensemble_diversity_sage_big_rg_scal | 3 | 0.451 | 0.500 | 0.457 |
| DEEP_LEARNING | DEEP_LEARNING_multitask_cnn_ss_separate_rankgauss | 1 | 0.413 | 0.456 | 0.398 |
| CLASSICAL_ML | CLS_extra_trees | 1 | 0.384 | 0.399 | 0.473 |
| OMNI | OMNI_RG_B2_b10_base | 1 | 0.347 | 0.405 | 0.296 |
| CORAL | CORAL_A4_rna4_cross0 | 1 | 0.325 | 0.393 | 0.343 |

## E

| family | experiment | seeds | macro Spearman | pooled Spearman | Pearson |
|---|---|---|---|---|---|
| GNN | GNN_ensemble_diversity_sage_big_rg_scal | 3 | 0.371 | 0.453 | 0.427 |
| DEEP_LEARNING | DEEP_LEARNING_cnn_ss_cnn_ss_agnostic | 1 | 0.335 | 0.337 | 0.312 |
| CLASSICAL_ML | CLS_extra_trees | 1 | 0.306 | 0.235 | 0.416 |
| OMNI | OMNI_B2_b10_first-prot-rna | 1 | 0.258 | 0.290 | 0.311 |
| CORAL | CORAL_A4_rna4_cross0_rg | 1 | 0.255 | 0.324 | 0.279 |


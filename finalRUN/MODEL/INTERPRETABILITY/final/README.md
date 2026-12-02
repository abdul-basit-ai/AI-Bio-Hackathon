# INTERPRETABILITY/final

Validation data only (split B; train rows for target statistics and probes). Test labels and test predictions are never read. Narrative: `../FINAL_FINDINGS.md`.
Python: `/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python`, run from `MODEL/INTERPRETABILITY/final` with `OMP_NUM_THREADS=2`.

| step | command | outputs (results/ unless noted) |
|---|---|---|
| Q-A rank-gauss analysis | `python scripts/qa_ranktransform.py` | qa_train_distribution.csv, qa_loss_share_null.csv, qa_matched_pair_metrics.csv, qa_matched_pair_summary.csv, qa_paired_seed_differences.csv, qa_cluster_bootstrap_rg_minus_z.csv, qa_val_residual_share.csv, qa_per_protein_3seed_mean_pred.csv |
| figure a | `python scripts/fig_a_distributions.py` | figures/fig_a_rscore_distributions_rankgauss.{png,svg} |
| Q-B nearest-train distance | `python scripts/qb_distance.py; python scripts/qb_distance_perf.py` | qb_val_nn_distance_rows.csv, qb_performance_by_nn_distance.csv, qb_abs_rank_error_vs_covariates_spearman.csv |
| figure b | `python scripts/fig_b_distance.py` | figures/fig_b_performance_vs_train_distance.{png,svg} |
| Q-B independent ablations | `python scripts/qb_ablation_pairs.py` | qb_independent_ablation_pairs.csv |
| figure c | `python scripts/fig_c_ablation.py` | figures/fig_c_structural_ablation.{png,svg} |
| Q-C probe (GPU, under 1 GB) | `python scripts/qc_probe_extract.py; python scripts/qc_probe.py` | qc_gnn_pooled_B.npz, qc_probe_offset_vs_within.csv |
| Q-C evidence | `python scripts/qc_assay_mismatch.py; python scripts/qc_evidence.py` | qc_assay_mismatch.json, qc_evidence_table.csv |
| figure d | `python scripts/fig_d_evidence.py` | qc_explanations_demonstrated_vs_hypothesis.csv, figures/fig_d_external_information_evidence.{png,svg} |

Inputs reused: registry (MODEL/RESULTS/experiment_registry.csv), predictions_val.csv and best.pt of the GNN runs listed in FINAL_FINDINGS.md, OMNI/cache/block10.npy, TRANSFER_LEARNING audit and metrics, CLASSICAL_ML/target_transform and omni_plus_features results, ENSEMBLE/results/blend_B.json, earlier INTERPRETABILITY results.

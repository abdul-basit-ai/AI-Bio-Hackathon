# Statistical uncertainty tooling (validation dry run, split B)

Status: tooling built and validated on VALIDATION predictions only. No test label or test prediction was read. The `test` stage refuses to run unless `MODEL/RESULTS/final_evaluation_manifest.json` exists with `"locked": true` (verified: currently refuses).

## Files
- `paired_bootstrap.py`: function `compare()` / `paired_analysis()` and CLI. Grouped paired bootstrap (default groups = `cluster_id` of the split manifest, alternative `sequence_id`), 2000 resamples by default, identical draws for both models (draws depend only on boot seed and number of groups, so also identical across comparisons on one split). Per-resample ranks are recomputed with a tie-aware weighted-rank routine (exactly equal to Spearman on the explicitly duplicated resample, tested against scipy).
- `comparisons.yaml`: one line per comparison (id, model A, model B, flags). Diff is always A minus B; A is the richer or proposed model; for MAE and RMSE a negative diff means A is better (`frac_A_better` accounts for this).
- `run_comparisons.py --stage {val,test} --pred-index <json> [--split B] [--group cluster_id|sequence_id]`: runs the suite. Index format `{model_name: {seed: path}}` or `{model_name: [paths]}` (seed parsed from `seedNNN` or `_sNNN/` in the path; `path::column` selects a prediction column).
- `make_val_pred_index.py` builds `val_pred_index.json` (validation files). `run_classical_rg.py` re-runs rank-gauss ExtraTrees and LightGBM. `replicate_reliability.py`. `tests/test_paired_bootstrap.py` (7 tests; run with `python -m pytest MODEL/STATISTICAL_ANALYSIS/tests`; pytest is not in the venv, a copy was installed under /tmp/pytest_pkgs and added through PYTHONPATH).
- Results: `results/val_dryrun_statistical_uncertainty.csv` (one row per comparison and metric, cluster_id groups), `..._detail.csv` (every level: ensemble, each seed, seedmean), `..._sequence_id.csv` (site-level groups; CIs almost identical), `results/replicate_reliability*.csv`.

## Output columns (summary csv)
`diff_ens`, `ens_ci_lo/hi`, `ens_ci_includes_zero`, `ens_frac_A_gt_B`: seed-averaged (mean prediction over seeds) model A against seed-averaged model B; the CI reflects finite-set uncertainty (resampling clusters) for the ensemble predictions. `seed_diff_mean`, `seed_diff_sd`, `n_seeds_diff_positive`, `per_seed_diffs`: seed variation (point differences of seed-matched pairs, no resampling). `seedmean_ci_*`: bootstrap CI of the average over seed pairs of the paired difference (single-model uncertainty averaged over seeds). Metrics: `macro_spearman` (primary), `pooled_spearman`, `pearson`, `r2`, `mae`, `rmse` (pooled), `spearman_<protein>` (joint draws), `within_<protein>_spearman` and `_mae` (draws resample only clusters that contain that protein, for held-out-protein protocols C and D, where the held-out protein is reported on its own).

## Comparisons: exact predictions used (all split B validation, 3507 rows, 1312 clusters, 1387 sequences; seeds matched by seed value)
Paths relative to `MODEL/`. Seeds 42/123/2026 unless stated.
1. C1 rank-gauss vs global-z: A `GNN/protein_conditioned/rel_bbbp_id_head_big_rankgauss` (exp GNN_protein_conditioned_rel_bbbp_id_head_big_rankgauss), B `.../rel_bbbp_id_head_big`. Matched: architecture (rel, backbone+base-pair, id at head, big), features (no row scalars), Huber, schedule, seeds. Differs: target only. This is the rel architecture, not the locked sage recipe (no z-target version of the locked recipe exists).
2. C2 GNN vs CNN: A `GNN/ensemble_diversity/sage_big_rg_scal` (locked), B `DEEP_LEARNING/ensemble_diversity/cnn_ss_id_rg_scal`. Matched: target (rank-gauss), row scalars, protein-id, loss, seeds, training recipe. Not matched: architecture and parameter count.
3. C3 GNN vs classical: A locked sage; B `STATISTICAL_ANALYSIS/classical_rg/{extra_trees,lightgbm}/B_seed{42,123,2026}` (C3a, C3b; re-run here with the same code and hyperparameters as `CLASSICAL_ML/target_transform/run.py` rank-gauss branch, features `COMMON/features.build_features`, quantiles and scaler fitted on partition train only, val used for evaluation only; predictions mapped back to the rscore scale through train quantiles; `pred_rg` column keeps the raw output). C3c: registry ExtraTrees `CLASSICAL_ML/extra_trees/results/B_seed42`, z-target, seed 42 only (target not matched; pooled-Spearman gap is inflated by missing per-protein calibration). Registry classical results exist only for the z-target at seed 42; the rank-gauss tree scripts saved no predictions, hence the re-run. Not matched: model class; ExtraTrees and LightGBM random seeds only affect the forests. Best classical by val macro: ExtraTrees 0.4018 mean, LightGBM 0.3984 mean (registry z-target ExtraTrees 0.384).
4. C4 backbone-only vs backbone+base-pair (independently trained, A = with base pairs): C4a `GNN/protein_conditioned/rel_bbbp_id_head_big` vs `.../rel_bb_id_head_big` (z-target; matched in everything but edges); C4b `GNN/backbone_basepair/rel_mean` vs `GNN/backbone_only/rel_mean` (id both); C4c `.../sage_mean` pair. No rank-gauss no-pair retrain exists for the locked recipe.
5. C5 GNN vs GNN+CORAL: A `CORAL/hybrid_gnn/coral_s1_{concat,gated}`, B `GNN/protein_conditioned/rel_bbbp_id_head_big_rankgauss` (the base architecture of the hybrids: rel big, rank-gauss, no row scalars). Matched: architecture, target, seeds; differs: frozen CORAL stage-1 features (3072-d) added. Not the locked sage GNN (hybrids were built on rel).
6. C6 GNN vs GNN+Omni: A `OMNI/hybrid_gnn/omni_b10_{concat,gated}`, B same rel baseline as C5 (frozen Omni block-10 features, 9216-d).
7. C7 data-only vs external-enhanced: A `TRANSFER_LEARNING/X1_ext_affinity{,_s123,_s7}` (external MS2 affinity feature) or C7b `V1_vienna*`, B `TRANSFER_LEARNING/B0_baseline{,_s123,_s7}`; seeds 42/123/7 (not 2026). LightGBM+ExtraTrees rank-gauss trees, same features other than the added one. Predictions are the averaged within-set ranks (`pred_avg`), so only Spearman metrics are valid; Pearson, R2, MAE and RMSE are reported as NaN. Matched: model class, hyperparameters, split, seeds.
8. C8 single GNN vs ensemble: A = mean prediction of the three locked sage seeds, B = each single seed (`a_mode: mean`). The ensemble-level row is empty by construction; use the seed-level and `seedmean` columns (`A_seed_mean` is the ensemble value). The ensemble contains the single seed, so the difference is not independent of it.

## Dry-run results (macro Spearman, difference A minus B, 95% paired cluster-bootstrap CI of the seed-averaged predictions; per-seed mean +- sd and positive seeds)
| comparison | A (ens) | B (ens) | diff | 95% CI | zero in CI | per-seed diff | seeds positive |
|---|---|---|---|---|---|---|---|
| C1 rank-gauss vs z | 0.4517 | 0.4225 | +0.029 | 0.012 to 0.046 | no | +0.045 +- 0.012 | 3/3 |
| C2 GNN vs CNN | 0.4670 | 0.4120 | +0.055 | 0.033 to 0.077 | no | +0.061 +- 0.006 | 3/3 |
| C3a GNN vs ExtraTrees rg | 0.4670 | 0.4031 | +0.064 | 0.041 to 0.088 | no | +0.056 +- 0.003 | 3/3 |
| C3b GNN vs LightGBM rg | 0.4670 | 0.4023 | +0.065 | 0.044 to 0.086 | no | +0.060 +- 0.001 | 3/3 |
| C3c GNN vs ExtraTrees z (seed 42) | 0.4670 | 0.3840 | +0.083 | 0.060 to 0.108 | no | +0.074 (1 seed) | 1/1 |
| C4a bbbp vs bb (rel big, z) | 0.4225 | 0.3851 | +0.037 | 0.021 to 0.054 | no | +0.028 +- 0.013 | 3/3 |
| C4b bbbp vs bb (rel mean, z) | 0.3978 | 0.3986 | -0.001 | -0.015 to 0.014 | yes | +0.003 +- 0.010 | 2/3 |
| C4c bbbp vs bb (sage mean, z) | 0.3937 | 0.3883 | +0.005 | -0.005 to 0.016 | yes | +0.008 +- 0.014 | 2/3 |
| C5a GNN+CORAL concat vs GNN | 0.3654 | 0.4517 | -0.086 | -0.113 to -0.061 | no | -0.095 +- 0.007 | 0/3 |
| C5b GNN+CORAL gated vs GNN | 0.3657 | 0.4517 | -0.086 | -0.111 to -0.060 | no | -0.095 +- 0.009 | 0/3 |
| C6a GNN+Omni concat vs GNN | 0.4201 | 0.4517 | -0.032 | -0.051 to -0.011 | no | -0.038 +- 0.007 | 0/3 |
| C6b GNN+Omni gated vs GNN | 0.4315 | 0.4517 | -0.020 | -0.038 to -0.003 | no | -0.033 +- 0.011 | 0/3 |
| C7a ext affinity vs data only | 0.4109 | 0.4109 | +0.000 | -0.005 to 0.005 | yes | -0.000 +- 0.006 | 1/3 |
| C7b ViennaRNA vs data only | 0.4160 | 0.4109 | +0.005 | -0.004 to 0.014 | yes | +0.005 +- 0.005 | 2/3 |
| C8 ensemble vs single seed | 0.4670 | 0.4581 (seed mean) | +0.009 | seedmean CI 0.004 to 0.014 | no | +0.009 +- 0.003 | 3/3 |

Interpretation limits: the CI covers the finite validation set (cluster resampling) for the fixed trained models; it does not include retraining variance beyond the seeds shown (3). Seed-mean predictions are better than single seeds, so the ensemble-level gap is smaller than the single-seed gap where the weaker model gains more from averaging (C1: +0.029 against +0.045). C4 shows that the base-pair gain depends on the configuration (+0.037 for rel big, none for the two id-both pairs); no general claim. All numbers are validation numbers on split B, not test results. Cluster-level and sequence-level groupings give nearly identical CIs (e.g. C1 0.012 to 0.047).

## Replicate reliability recheck (`results/replicate_reliability.csv`)
Groups of repeated (aptamer_rna, rbp): 55 groups, 155 measurements (46 pairs, 4 groups of 6, 1 of 7, 4 of 8), identical to the `replicate_group` column; the 9 groups of 6 to 8 contribute 63 measurements and are consistent with repeated control sequences. Three methods plus the earlier one (Spearman, 2000 group-bootstrap 95% CI):
| subset | groups, measurements | first two (row order) | random single pair | all within-group pairs (symmetrised) | group-mean leave-one-out |
|---|---|---|---|---|---|
| all | 55, 155 | 0.664 (0.42 to 0.83) | 0.465 (0.19 to 0.70) | 0.786 (0.44 to 0.85) | 0.636 (0.34 to 0.79) |
| PP7 | 19, 54 | 0.674 | 0.353 (-0.14 to 0.68) | 0.685 (-0.05 to 0.76) | 0.544 (-0.05 to 0.71) |
| MS2 | 20, 54 | 0.863 | 0.733 (0.34 to 0.92) | 0.546 (-0.02 to 0.83) | 0.718 (0.31 to 0.89) |
| Qb | 16, 47 | 0.424 | 0.247 (-0.38 to 0.73) | 0.486 (-0.11 to 0.66) | 0.360 (-0.27 to 0.63) |
Reconciliation: the earlier 0.66 (MS2 0.86, PP7 0.67, Qb 0.42) is reproduced exactly by taking the first two measurements in row order per group; the presentation figure (`PRESENTATION/figures/data/fig10_replicate_agreement.csv`) reproduces the random-single-pair numbers (0.466; this run 0.465). The figure's all-pairs 0.89 used one ordering per pair (i<j) with shared measurements across pairs; symmetrising both orders gives 0.786 and it remains dominated by the nine large groups (63 of 155 measurements, 193 of 239 pairs); restricted to groups of size 2 only, agreement is 0.36 (CI 0.02 to 0.64) for pairs, against 0.85 to 0.90 for the large groups. The point estimates differ by method from 0.36 to 0.79 for the pooled set and per-protein CIs are wide (n = 16 to 20 groups), so per-protein differences are not established. Interpretation: an indicative reliability measure of two-measurement agreement on a small set of repeated (mostly control-like) sequences with a different value distribution than the library, not a mathematical upper bound on model performance, and the earlier claim that Qb sits at its ceiling is not supported. Group-mean leave-one-out compares one measurement with the mean of the others (less noisy reference); it is the closest of the three to the quantity "single measurement versus truth".

# Test section (final held-out evaluation, manifest locked)

Status: applied to the locked TEST predictions of `MODEL/FINAL_EVALUATION` after `MODEL/RESULTS/final_evaluation_manifest.json` had `"locked": true`. The tool was not changed (`paired_bootstrap.py` and its tests are untouched), no model was retrained, re-selected, re-weighted or dropped, and nothing was changed in response to test numbers. The test stage refuses to run when the manifest is missing or not locked.

## Inputs (exact)
- Test predictions: `MODEL/FINAL_EVALUATION/prediction_index.json` (28 models; paths relative to `MODEL/FINAL_EVALUATION`; files `predictions/<model>/<split>_seed<seed>_test.csv`, seed token `ens` for the pre-built ensembles).
- Validation predictions (point values for the gap table only): `MODEL/FINAL_EVALUATION/prediction_index_val.json`.
- Groups: `cluster_id` (primary) and `sequence_id` (sensitivity) of the split manifests in `Splitdata`; 2000 resamples, boot seed 0, draws identical for both models of a pair and across comparisons on one split. Within-protein draws for C and D folds resample only clusters containing the held-out protein (every test row of a C/D fold is the held-out protein, so macro Spearman equals the Spearman within the held-out protein).
- Comparison definitions: `COMPARISONS` in `run_test_analysis.py` (this replaces `comparisons.yaml` for test because the final-evaluation model names, protocols and broadcast rules differ from the validation dry run; `comparisons.yaml` is unchanged).

## Reproduce
```
cd MODEL/STATISTICAL_ANALYSIS
PY=/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
$PY run_test_analysis.py --stage comparisons --group cluster_id
$PY run_test_analysis.py --stage comparisons --group sequence_id
$PY run_test_analysis.py --stage models --group cluster_id
$PY run_test_analysis.py --stage models --group sequence_id
$PY run_test_analysis.py --stage merge
$PY finalize_test_outputs.py
$PY check_final_metrics.py results_test
```
Outputs: `results_test/test_comparisons_{cluster_id,sequence_id,all}.csv` and `_detail.csv` (every level: ensemble, each seed, seedmean, all six metrics plus per-protein Spearman), `results_test/model_ci_test_{cluster_id,sequence_id}.csv` (per model, split, seed and seed-averaged level), `results_test/model_point_val.csv`, `results_test/val_test_gap.csv`, `results_test/metric_recomputation_check.csv`, `logs_test/`. Deliverables copied to `MODEL/RESULTS/`: `statistical_uncertainty.csv` (long format), `statistical_model_ci_test.csv`, `val_test_gap.csv`.

## Comparisons run (25 comparison ids, 70 comparison-by-split units)
Difference is always A minus B. Matched and unmatched elements are in the `matched_unmatched` and `notes` columns of `statistical_uncertainty.csv`.
- T1 rank-gauss vs original-target GNN (rel big id-head; matched in everything but the target): A, B, E.
- T2 locked sage GNN vs CNN (unmatched architecture): A, B, E; agnostic GNN vs agnostic CNN: C and D folds.
- T3a locked GNN vs ExtraTrees rank-gauss: A, B, E; T3b vs LightGBM (only available as the data-only arm of the external-affinity pair, so features and seeds 42/123/7 differ; seeds 42 and 123 are paired): B; agnostic GNN vs agnostic trees (global z): C and D folds. LightGBM rank-gauss is not available on A and E.
- T4 backbone+base-pair vs backbone-only (independently trained, mean-pool rel recipe, matched except for the edges): A, B, E.
- T5 GNN+CORAL vs its base rel GNN (matched) and T5b vs the locked GNN (unmatched): B. T6 and T6b the same with Omni: B.
- T7 external-affinity vs data-only (matched pair, strict overlap removal, seeds 42/123/7): B, for the val-selected learner and for the ExtraTrees-only and LightGBM-only arms. The final-evaluation predictions of this pair are on the rscore scale (verified: ExtraTrees arm equals the rank-gauss ExtraTrees predictions to 1e-13), so all six metrics are valid, unlike the validation dry run.
- T8a single locked seed vs 3-seed ensemble (A, B, E), T8b single seed vs 4-architecture ensemble (B), T8c 4-architecture vs 3-seed ensemble (B, no seed replication). The ensemble contains the single seed, so these are not independent comparisons; the verdict uses the seed-averaged paired difference.
- Additional references: R1 locked GNN vs ridge (ridge deterministic, broadcast against the three GNN seeds), R2 vs Omni, R3 vs CORAL best (A, E and all C/D folds have CORAL seed 42 only: broadcast, capped at 'suggestive'), A/B/E and agnostic versions on C/D; T9 pooled-quantile vs global transform agnostic GNN (control has seed 42 only: capped at 'suggestive').

## Verdict rule
Computed on the seed-averaged prediction CI (cluster bootstrap of the difference between seed-averaged predictions of A and B; for T8a/T8b the CI of the average of the per-seed paired differences). 'supported': the CI excludes zero and the sign of the difference is the same for every seed pair; 'suggestive': the CI excludes zero but seeds disagree, only one seed pair exists, or a reference model has one seed only (broadcast); 'not supported': the CI includes zero. The same rule is applied to all six metrics; macro Spearman is the primary metric. For MAE and RMSE a negative difference means A is better (`favours` column). Seed variation (`seed_mean`, `seed_sd`, `n_seeds_positive`, point differences without resampling) and finite-test-set uncertainty (CI, bootstrap over clusters) are reported separately. CIs do not include retraining variance beyond the seeds shown and do not remove the dependence of the test sets on the selection described in M1 to M4 of `leakage_audit.md`.

## Multiple comparisons
70 comparison-by-split units on the primary metric (25 comparison ids; every unit also has five secondary metrics and a sequence_id replicate that are not counted). No correction is built into the CIs. Bonferroni at 0.05/70 = 0.0007 is below the resolution of 2000 draws (smallest two-sided bootstrap p is 0.001), so it cannot be evaluated here; Benjamini-Hochberg q-values over the 70 primary p-values are in `bh_q_primary`: 45 of 70 units have q < 0.05. Supported or suggestive units with q >= 0.05: T1 A (q 0.050) and B (0.060), T8c (0.051), T9 D_Qb (0.067). Verdicts should be read as uncorrected 95% intervals.

## Independent metric recomputation
`check_final_metrics.py` recomputes macro Spearman, pooled Spearman, Pearson, R2, MAE and RMSE with scipy and numpy directly from the prediction files for every single-seed and ensemble row of `final_test_metrics.csv` (test and val), and the seed mean and sd rows from the recomputed per-seed values: 4104 values compared, 0 mismatches above 1e-6 (maximum absolute difference 1.4e-14). The pre-built ensemble files equal the mean of their members to 7e-15. The point differences of `ablation_results.csv` equal the seed means of this analysis for every shared comparison (to 4 decimals); the ridge and global-control rows differ because `ablation_results.csv` pairs only seed 42 while this analysis broadcasts the single-seed reference over the three GNN seeds.

# GNN_prior (v2-prior) versus sage_big_rg_scal (v1): findings

## Status
Post-hoc addition. The v1 baseline test results had already been observed when this model was specified. Features and rules were fixed beforehand (all 11, no selection, no tuning; `VERSION.md`), evaluated on TEST once, and the addendum manifest `MODEL/RESULTS/final_evaluation_manifest_gnn_prior_addendum.json` was locked before any test prediction. The original manifest is unchanged. Test numbers are therefore not an independent confirmation. They also share the limitations M1 to M4 of `leakage_audit.md` with v1.

## Setup
- 11 `tmpl_*` features (from public crystal complexes PP7 2QUX, MS2 1ZDI, Qb 4L8H; no label used) appended to the 5 row scalars: 16 row scalars, global z-score over TRAIN rows. Head first layer drawn as in v1 plus 11 columns: +2816 parameters (id form 181,193 to 184,009; agnostic form 242,585 to 245,401).
- Id form (A, B, E): dense GraphSAGE, locked recipe. Agnostic form (C, D): mirrors baseline `agnostic_rg_unseen_pooled`, which uses `rel` layers, no protein-id embedding, target `rg_unseen_pooled`. Seeds 42, 123, 2026, train on train, early stop on validation macro Spearman, no tuning.
- Alignment: our table has 25,063 rows, the third-party CSV 25,062. variant_id is not unique (9,896 ids); the missing key is (ms2_LitGreenleaf_95_d1_1, apt_aaab661d0c, PP7), row_id 17065 (an MS2-library hairpin measured against PP7). We recomputed the features for the full table with a copy of the script (read before running, `python -I`, separate directory); the result equals the friend CSV on every shared row (max abs difference 0) and equals the other agent's aligned file. Protein equals rbp and aptamer_id equals ours on all rows.
- For C/D the template features are the only protein-specific input of the agnostic model and come from the crystal structure of the held-out protein; the v1 baseline has no such information.

## Validation sanity check (not used for any change; mean of 3 seeds, macro Spearman)
| split | v1 | GNN_prior | diff |
|---|---|---|---|
| A | 0.4734 | 0.4695 | -0.004 |
| B | 0.4581 | 0.4567 | -0.001 |
| E | 0.3711 | 0.3705 | -0.001 |
| C_PP7 | 0.4068 | 0.4204 | +0.014 |
| C_MS2 | 0.4588 | 0.4810 | +0.022 |
| C_Qb | 0.4485 | 0.4688 | +0.020 |
| D_PP7 | 0.4012 | 0.4025 | +0.001 |
| D_MS2 | 0.4510 | 0.4723 | +0.021 |
| D_Qb | 0.4263 | 0.4493 | +0.023 |
C and D validation contains only the two seen proteins, so it measures new RNAs for seen proteins, not the held-out protein. Re-predicting validation from the saved checkpoints reproduced the saved predictions to 1e-14.

## TEST results (macro Spearman; C/D = Spearman within the held-out protein)
Mean +- sd over 3 seeds, and the 3-seed ensemble (equal-weight mean of rscore predictions). Full table including pooled Spearman, Pearson, R2, MAE, RMSE, n measurements, n unique RNA sites, parameters: `results/test_metrics.csv`; per protein: `results/test_per_protein.csv`.
| split | n meas. | n sites | v1 mean +- sd | GNN_prior mean +- sd | v1 ens | GNN_prior ens |
|---|---|---|---|---|---|---|
| A | 3771 | 1480 | 0.4406 +- 0.0052 | 0.4340 +- 0.0051 | 0.4492 | 0.4456 |
| B | 3434 | 1354 | 0.3966 +- 0.0125 | 0.4073 +- 0.0146 | 0.4068 | 0.4232 |
| E | 4038 | 1584 | 0.3919 +- 0.0139 | 0.3889 +- 0.0051 | 0.4151 | 0.4046 |
| C_PP7 | 8542 | 8507 | 0.3710 +- 0.0077 | 0.3840 +- 0.0196 | 0.3838 | 0.3917 |
| C_MS2 | 8526 | 8492 | 0.3245 +- 0.0110 | 0.3476 +- 0.0106 | 0.3418 | 0.3575 |
| C_Qb | 7995 | 7964 | 0.3880 +- 0.0096 | 0.4186 +- 0.0096 | 0.3929 | 0.4315 |
| D_PP7 | 1159 | 1159 | 0.2710 +- 0.0046 | 0.2782 +- 0.0089 | 0.2813 | 0.2898 |
| D_MS2 | 1174 | 1173 | 0.3622 +- 0.0085 | 0.3503 +- 0.0178 | 0.3798 | 0.3722 |
| D_Qb | 1101 | 1100 | 0.3368 +- 0.0097 | 0.3601 +- 0.0172 | 0.3479 | 0.3628 |
Mean over the three folds: C 0.3612 (v1) to 0.3834 (GNN_prior); D 0.3233 to 0.3295. R2, MAE and RMSE for C and D are calibration dependent (scale not identifiable for an unseen protein) and should not be read as absolute accuracy.

## Paired comparison with v1 (GNN_prior minus v1)
`compare_v1.py` uses `MODEL/STATISTICAL_ANALYSIS/paired_bootstrap.py`: cluster_id groups, 2000 resamples, identical draws, boot seed 0; CI of the seed-averaged (3-seed ensemble) predictions; seed-matched differences per seed; verdict rule as before (supported: CI excludes zero and all seed differences share the sign; suggestive: CI excludes zero, seeds disagree; not supported: CI includes zero). v1 predictions: `FINAL_EVALUATION/predictions/gnn_sage_big_rg_scal` and `gnn_agnostic_rg_unseen_pooled` (read only).
| split | diff (ens) | 95% CI | seed-matched diffs (42, 123, 2026) | verdict | p | BH q (9 units) |
|---|---|---|---|---|---|---|
| A | -0.004 | -0.015 to 0.007 | -0.010, -0.006, -0.004 | not supported | 0.53 | 0.68 |
| B | +0.016 | 0.001 to 0.032 | -0.010, +0.002, +0.040 | suggestive | 0.037 | 0.11 |
| E | -0.011 | -0.025 to 0.005 | +0.007, +0.000, -0.016 | not supported | 0.18 | 0.32 |
| C_PP7 | +0.008 | -0.002 to 0.017 | +0.013, -0.006, +0.032 | not supported | 0.10 | 0.23 |
| C_MS2 | +0.016 | 0.004 to 0.027 | +0.041, +0.017, +0.011 | supported | 0.010 | 0.045 |
| C_Qb | +0.039 | 0.025 to 0.053 | +0.041, +0.018, +0.033 | supported | 0.001 | 0.009 |
| D_PP7 | +0.009 | -0.022 to 0.040 | -0.003, +0.005, +0.020 | not supported | 0.60 | 0.68 |
| D_MS2 | -0.008 | -0.043 to 0.027 | -0.023, -0.008, -0.006 | not supported | 0.71 | 0.71 |
| D_Qb | +0.015 | -0.012 to 0.042 | +0.027, -0.002, +0.045 | not supported | 0.32 | 0.48 |
Multiplicity: 9 comparison units on the primary metric (one per split), 6 metrics each and a sequence_id replicate (`*_sequence_id.csv`, same verdicts) not counted; CIs are uncorrected. Bonferroni at 0.05/9 = 0.0056 would keep only C_Qb. The GNN_prior 3-seed ensemble versus the v1 3-seed ensemble is the "diff (ens)" column. Secondary metrics (`comparison_vs_v1_test.csv`): RMSE and MAE improve for several C/D folds (RMSE: C_PP7 -1.32, C_Qb -0.75 supported; D_MS2 -2.41 and D_Qb -0.50 suggestive), partly a calibration effect for unseen proteins.

Per-protein Spearman difference on A/B/E (ensemble, from `comparison_vs_v1_test_detail.csv`): B PP7 +0.024 (CI 0.002 to 0.046), B MS2 +0.011, B Qb +0.014; A and E mixed, E MS2 -0.020, E Qb -0.022 (all CIs include zero except B PP7).

## Interpretation
- Familiar proteins, new RNAs (A, B, E): no reliable gain. A and E are slightly negative (not supported), B is +0.016 with a CI barely excluding zero, seeds disagreeing (one seed negative), BH q 0.11: suggestive at most. This agrees with the expectation that the features add little where the protein is known: the 5 existing scalars already contain edit distances to the three wild types, which overlap strongly with `tmpl_base_id_w`, `n_sub_base`, `n_changed_span` and `len_diff`, and the id embedding plus graph learn the protein-specific site map from data.
- Held-out protein (C, D): positive point estimates in 5 of 6 folds, mean of the three C folds +0.022 and of D +0.006. Supported only for C_MS2 (+0.016) and C_Qb (+0.039). C_PP7 is positive but the CI includes zero and one seed is negative. D (the stricter test with new RNAs and no shared RNA) shows no supported gain; D_MS2 is negative. The gain, where present, therefore appears for the unseen protein with RNAs that also occur in training (C: 80 to 81 percent of test RNAs are in training against another protein), not for new neighbourhoods or new RNAs in D. The validation gains for C/D (+0.014 to +0.023, except D_PP7) did not carry over to D on test, as validation contains only seen proteins and is not a proxy for the held-out protein.
- The C/D gain uses crystal information of the held-out protein that the baseline does not have; it should be described as prior-knowledge-assisted, not as a like-for-like architecture gain.
- Seeds: seed sd of 0.005 to 0.020 is of the size of many differences; per-seed differences change sign in 5 of 9 splits (B, E, C_PP7, D_PP7, D_Qb). All three seeds agree in sign for A (negative), D_MS2 (negative), C_MS2 and C_Qb (positive).

## Limitations
Post-hoc status (above); three seeds and no retraining uncertainty in the CIs; the template features are computed from public crystal structures of the same three proteins as the assay, so for C/D this is domain knowledge about the held-out protein, not a protein-agnostic gain; test sets share rows with other protocols' train/val (M1) and 80 to 81 percent of C test RNAs occur in training (M4); R2, MAE and RMSE in C/D are calibration dependent (M3); the agnostic baseline uses `rel` layers, so the id-form and agnostic-form comparisons are on different architectures; nothing was tuned or selected, and nothing changed after the test results were seen. A coordinator should integrate into the reports.

## Baseline integrity
`sha256` of all non-figure files under `MODEL/GNN`, `MODEL/FINAL_EVALUATION` and `final_evaluation_manifest.json` was identical before and after (code, runs, checkpoints, predictions). Between the two checks another process added/modified documentation and figure files under `MODEL/GNN` (`GNN_ARCHITECTURE_DETAILED.md`, `architecture_figures/*`, mtime 12:01 to 12:06 UTC); these were not produced by this work.

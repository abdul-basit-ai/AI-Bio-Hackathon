# Findings: crystal-template features added to the locked GNN (validation only)

Features: 11 `tmpl_*` numbers per (hairpin, protein) row computed by a collaborator from sequence, dot-bracket, protein name and the public crystal structures (PP7 2QUX, MS2 1ZDI, Qb 4L8H). Credit for the features, the idea and the script (`friend_features/share_template_features/`) goes to the collaborator; we only read the script, verified it, and trained the twin models. Test partitions were not read; no test labels or predictions were opened. All numbers are validation numbers.

## 1. Data alignment and verification

- Our table (`rawdata/interactions.csv`) has 25,063 rows; `template_features.csv` has 25,062. `variant_id` alone is NOT a key (9,896 distinct values over 25,063 rows: the same variant is measured against several proteins); `(variant_id, aptamer_id, protein)` is unique in both files.
- The one row missing from the collaborator's file is `row_id` 17065: `ms2_LitGreenleaf_95_d1_1`, `apt_aaab661d0c`, protein PP7 (sequence GCAUGAGGAGCAAACACGU, structure `((.......))........`). No extra rows, no duplicates. The other 25,062 rows are in the same order as our table; `protein == rbp` and `aptamer_id` agree on every row.
- I read the script fully before running anything: no label column is touched (only sequence, structure, protein, `wild_types.csv`, three PDB files); no network, subprocess, eval or exec; one dead branch (`... if False else ...`). It was run only from a copy in `/tmp/tmpl_copy` with `python -I` (gemmi, rapidfuzz in `/tmp/site`), on a table built from our `interactions.csv` (all 25,063 rows, 7 s).
- Reproducibility: the recomputed features equal the collaborator's csv on all 25,062 rows (max absolute difference 0.0). The missing row was computed with the same copy (base_id_w 0.439, bb_kept_w 0.367, n_sub_base 1, n_del_base 2, strong_kept 3, strong_lost 3, n_insert 0, n_changed_span 8, pair_state_w 0.324, transversion_w 0.141, len_diff -6). NaN or inf: none. Result: `template_features_aligned.csv` (25,063 rows, row_id order; `source` column marks the one recomputed row).

## 2. Setup (fixed before looking at results; see VERSION.md)

v1 = `sage_big_rg_scal` retrained in this code path; v2 = same model with the 11 features appended to the 5 row scalars (global z-score on train rows of the split, the same line that standardises the 5 scalars; all 11 features, no selection, no tuning); shuffled control = v2 with the 11 features permuted across rows within each protein. Seeds 42, 123, 2026, 7, 11 (a run is about 40 to 80 s). The v1 twin reproduces the original runs: 36 runs compared with `MODEL/GNN/...` (B, A, E, Bproxy, C and D agnostic, seeds 42, 123, 2026): same best epochs, macro Spearman differences up to 0.0014 (GPU nondeterminism), typically below 0.0001 (`results/v1twin_reproduction.csv`). The 3-seed B ensemble of the twin is 0.4670, as in the stored statistical dry run.

Statistics: `MODEL/STATISTICAL_ANALYSIS/paired_bootstrap.py` (not modified), groups = `cluster_id`, 2000 resamples, identical draws for both models; CI is of the difference (v2 minus comparator) of the seed-averaged predictions (5 seeds). Verdict: `supported` only if the CI excludes zero and all 5 seed differences have the same sign; `suggestive` if the CI excludes zero but seeds disagree; else `not supported`. Per-seed lists below are in seed order 42, 123, 2026, 7, 11. Full tables with all metrics: `results/tables.md`, `results/summary_all.csv`, bootstrap detail `results/long_*.csv`.

## 3. Split B, id-embedding GNN (all 3 proteins seen)

| | v1 | v2 | v2 - v1 | 95% CI | per-seed macro v1 | per-seed macro v2 | per-seed diff | verdict |
|---|---|---|---|---|---|---|---|---|
| macro Spearman, seed-avg ensemble | 0.4670 | 0.4703 | +0.0033 | -0.0082 to 0.0148 | .4579 .4609 .4553 .4440 .4544 | .4579 .4535 .4589 .4464 .4597 | .0000 -.0074 +.0035 +.0024 +.0053 | not supported (3/5 seeds up) |
| macro Spearman, mean of single seeds | 0.4545 | 0.4553 | +0.0008 (sd 0.0049) | -0.0087 to 0.0101 | | | | |

Pooled metrics on the seed-averaged predictions (v2 vs v1, 95% CI): pooled Spearman 0.5573 vs 0.5502 (+0.0070, -0.0037 to 0.0172); Pearson 0.5401 vs 0.5501 (-0.0100, -0.0258 to 0.0050); R2 0.2662 vs 0.2819 (-0.0157, -0.0337 to 0.0021); RMSE 18.99 vs 18.79 (+0.20, -0.03 to 0.45); MAE 8.57 vs 8.60 (-0.03, -0.14 to 0.08). All CIs include zero.

Within protein (v2 vs v1): PP7 0.5053 vs 0.5092 (-0.0039, CI -0.026 to 0.018, 0/5 seeds up); MS2 0.4270 vs 0.4352 (-0.0082, -0.030 to 0.012, 2/5); Qb 0.4787 vs 0.4566 (+0.0221, 0.0040 to 0.0406, 5/5, verdict supported for Qb alone). One of three protein-level contrasts positive is a post-hoc split, not the primary result.

Shuffled control on B: shuffled 0.4614 (seed-avg), v2 - shuffled +0.0090 (CI -0.0039 to 0.0220, 4/5 seeds); shuffled - v1 -0.0057 (-0.0160 to 0.0049), single-seed mean 0.4428 vs v1 0.4545 (seed-mean CI of the difference -0.0200 to -0.0029). So the extra 11 inputs by themselves do not help or slightly hurt on B, and real features recover to the v1 level, nothing more.

## 4. Unseen-protein stand-in on B (train on two proteins, evaluate the third; agnostic GNN, no protein id)

Predictions of the three leave-one-protein-out models are stacked into one B-validation-sized set (each row scored by the model that never saw its protein). Spearman only (held-out predictions stay on the normal-score scale; rmse, MAE, R2 are not meaningful). Early stopping on the two seen proteins' validation rows. Held-out proteins are all unseen at training; the template features are the only protein-specific input.

| held-out | v1 | v2 | v2 - v1 | 95% CI (within-protein clusters) | per-seed diff | seeds up | verdict |
|---|---|---|---|---|---|---|---|
| PP7 | 0.3435 | 0.3177 | -0.0258 | -0.0468 to -0.0037 | -.0384 -.0569 +.0003 -.0072 -.0094 | 1/5 | suggestive (v2 worse) |
| MS2 | 0.3342 | 0.3461 | +0.0119 | -0.0151 to 0.0397 | -.0253 -.0155 +.0291 +.0200 +.0222 | 3/5 | not supported |
| Qb | 0.3935 | 0.4091 | +0.0156 | -0.0141 to 0.0448 | +.0129 +.0092 +.0193 +.0416 -.0034 | 4/5 | not supported |
| macro (3 proteins) | 0.3571 | 0.3576 | +0.0006 | -0.0147 to 0.0158 | -.0169 -.0210 +.0162 +.0181 +.0031 | 3/5 | not supported |

(Seed-avg ensemble values; mean of single seeds 0.3438 vs 0.3437.) Shuffled control: shuffled 0.3431, v2 - shuffled +0.0145 (0.0005 to 0.0296, 5/5 seeds; Qb +0.0260 with CI 0.0028 to 0.0489; PP7 +0.0039; MS2 +0.0137), shuffled - v1 -0.0140 (-0.0273 to -0.0014, 0/5, PP7 -0.0297). So v2 beats the shuffled copy, but only because the shuffled copy is worse than having no features; v2 is not better than v1. The collaborator's own held-out protein result (+0.031, PP7 and Qb about +0.045) is not reproduced here: Qb and MS2 move up by 0.012 to 0.016 inside the noise, PP7 goes down. The v1 agnostic scalars already contain the own-WT edit distance and the three WT distances, which is the overlap the collaborator flagged (section 7).

## 5. A, E (id GNN) and D, C folds (agnostic GNN), validation, seen proteins only

For C_X and D_X the held-out protein is absent from training and validation, so these numbers measure new-RNA generalisation for seen proteins, not transfer to the unseen protein. The agnostic variant (`agnostic_rg_unseen_pooled` recipe) has no protein id, which is why the template features can matter more there. A and E use the id GNN (as in the lock). Macro Spearman, seed-averaged ensemble.

| split | model | v1 | v2 | v2 - v1 | 95% CI | per-seed diff (42,123,2026,7,11) | seeds up | verdict | shuffled | v2 - shuf (CI) |
|---|---|---|---|---|---|---|---|---|---|---|
| A | id | 0.4872 | 0.4823 | -0.0049 | -0.0154 to 0.0061 | -.0006 -.0140 +.0009 +.0024 -.0085 | 2/5 | not supported | not run | |
| E | id | 0.3907 | 0.3760 | -0.0147 | -0.0361 to 0.0054 | -.0024 +.0019 -.0031 -.0059 -.0069 | 1/5 | not supported | not run | |
| D_PP7 | agnostic | 0.4229 | 0.4189 | -0.0040 | -0.0203 to 0.0099 | -.0032 +.0165 -.0097 +.0017 -.0123 | 2/5 | not supported | 0.4067 | +0.0122 (-0.0047 to 0.0282) |
| D_MS2 | agnostic | 0.4574 | 0.4889 | +0.0315 | 0.0125 to 0.0512 | +.0288 +.0183 +.0170 +.0291 +.0316 | 5/5 | supported | 0.4671 | +0.0218 (0.0045 to 0.0398) |
| D_Qb | agnostic | 0.4486 | 0.4665 | +0.0179 | 0.0032 to 0.0338 | +.0162 +.0264 +.0264 +.0156 +.0199 | 5/5 | supported | 0.4544 | +0.0121 (-0.0020 to 0.0268) |
| C_PP7 | agnostic | 0.4180 | 0.4358 | +0.0178 | 0.0037 to 0.0326 | +.0066 +.0153 +.0189 +.0091 +.0109 | 5/5 | supported | 0.4214 | +0.0144 (-0.0041 to 0.0323) |
| C_MS2 | agnostic | 0.4684 | 0.4960 | +0.0276 | 0.0097 to 0.0457 | +.0308 +.0171 +.0186 +.0176 +.0315 | 5/5 | supported | 0.4883 | +0.0077 (-0.0075 to 0.0245) |
| C_Qb | agnostic | 0.4695 | 0.4850 | +0.0156 | -0.0007 to 0.0318 | +.0105 +.0229 +.0274 +.0141 +.0150 | 5/5 | not supported (CI touches 0) | 0.4711 | +0.0140 (-0.0017 to 0.0294) |

Across the six agnostic folds v2 - v1 averages +0.018 (five of six positive, four CIs exclude zero), shuffled - v1 averages +0.004 and v2 - shuffled +0.014 (all six positive in the ensemble, one of six CIs excludes zero, D_MS2). Pooled metrics for these splits are in `results/tables.md`; v2 has the better pooled Spearman and error on the MS2 folds (e.g. C_MS2 RMSE 22.21 vs 22.96, CI -1.20 to -0.32) but worse R2 and RMSE on the Qb folds (C_Qb RMSE 14.01 vs 13.68, CI 0.07 to 0.64), so calibration is not uniformly improved. The lock's own A and E numbers (id GNN) show no gain, with E slightly lower (not supported).

## 6. Verdicts

| setting | verdict |
|---|---|
| B, id GNN, macro | not supported (+0.003, CI includes zero, 3/5 seeds up) |
| B unseen-protein stand-in, macro | not supported (+0.001); PP7 suggestive worse (-0.026); MS2, Qb not supported |
| A, id GNN | not supported (-0.005) |
| E, id GNN | not supported (-0.015) |
| D_MS2, D_Qb, C_PP7, C_MS2 (agnostic, seen proteins) | supported (+0.016 to +0.031, 5/5 seeds) versus the agnostic v1, but a shuffled copy recovers a part of it |
| D_PP7 (agnostic), C_Qb (agnostic) | not supported |
| shuffled control | does not reproduce v2's gain in the unseen-protein stand-in and B (shuffled is worse than v1 there), but gets a small positive gain over the agnostic v1 in five of six C and D folds, so the agnostic C/D gain is partly extra input, and partly protein-identity information carried by the per-protein feature marginals |

## 7. Overlap with the wild-type distance scalars

Regressing each feature on the five row scalars (and protein dummies for all rows) on B train rows (`results/feature_overlap_with_scalars.csv`): the length and edit-type features are largely predictable from the scalars (R2 for len_diff 0.64 to 0.82, n_insert 0.21 to 0.73, n_changed_span 0.48 to 0.60), whereas the contact-weighted ones are mostly new information (R2 for base_id_w 0.03 to 0.15, n_sub_base 0.05 to 0.16, transversion_w 0.05 to 0.11, strong_kept and strong_lost 0.04 to 0.27). So the features are not redundant with the scalars, but the extra information did not translate into a measurable gain except in the agnostic C/D validation.

## 8. Interpretation, decision and limitations

Interpretation: with the protein-id GNN, the template features add nothing detectable (B +0.003, A -0.005, E -0.015, all CIs include zero), and in the unseen-protein stand-in they are not better than the existing scalars (mean change 0.000; PP7 worse, MS2 and Qb slightly better). The positive results are in the agnostic C and D validation folds, where the lock's protein-id model is not the comparator and where the held-out protein is never in validation. Those folds are not a test of unseen-protein transfer, and the shuffled control shows that a part of the gain does not depend on which row gets which feature values (feature marginals per protein alone carry protein identity to an otherwise protein-blind net).

Recommendation: v2 should not replace v1 as the locked recipe. The single recipe for seen proteins stays `sage_big_rg_scal (v1)`; v2 is worth carrying only as an optional variant for the protein-agnostic model, pending a decision by the user, because the agnostic C/D folds show a consistent but modest gain that survives the shuffled control only partially (+0.014 on average, individual CIs mostly include zero).

Limitations: validation only (a test run needs the user's explicit approval; the test partitions were not touched); seed variance (sd of paired seed differences 0.003 to 0.020) is comparable to the effects; CIs are over validation clusters and ignore retraining variance beyond the 5 seeds; 8 settings and many sub-tests were examined, so a single supported verdict out of that set should be read with that multiplicity in mind; the shuffled control was run for B, the unseen-protein stand-in and the six C and D folds, not for A and E; the unseen-protein stand-in reuses B's validation neighbourhoods, it is not the official C or D test; standardisation used global train-row statistics (per-protein standardisation, the collaborator's suggestion, not tried by design); the head's first layer has 11 extra columns (+2,816 parameters), so v2 is not parameter-identical; no hyperparameter was tuned for v2.

Attribution: the 11 crystal-template features, `make_template_features.py`, `wild_types.csv` and the crystal files were supplied by the collaborator and are third-party material, used unmodified (script run only from a copy).

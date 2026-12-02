# Final research report (authoritative)

Project: predict the continuous `rscore` of an RNA hairpin against one of three coat proteins (PP7, MS2, Qb) and test whether outside information improves assay-specific function prediction. Date of this report: 2026-12-02. This file supersedes `RESEARCH_REPORT.md` (the running validation-only draft) wherever the two differ; see the errata in section 25.

## How to read this report

- Test results are the authoritative performance numbers. They come from the locked evaluation (`final_evaluation_manifest.json`, version 1, locked before any test prediction; lock time 2026-12-02T09:36:19Z, corroborated by file timestamps only) and are in `final_test_metrics.csv`, `final_model_comparison.csv`, `per_protein_results.csv`, `ablation_results.csv`, `statistical_uncertainty.csv`, `statistical_model_ci_test.csv`, `val_test_gap.csv` (all in `MODEL/RESULTS/`).
- Validation numbers are labelled validation. They are optimistic: the validation rows were used for early stopping, recipe selection, ensemble-member selection and reporting.
- Primary metric: macro per-protein Spearman (Spearman computed inside each protein, then averaged). For protocols C and D the test set contains only the held-out protein, so macro Spearman equals the within-protein Spearman of that protein. MAE, RMSE and R2 are on the original rscore scale.
- "3 seeds" means seeds 42, 123, 2026 (trees pair: 42, 123, 7), reported as mean +- sd over seeds (ddof 1). "Seed-averaged prediction" means the mean of the three seeds' predictions, which is an ensemble and scores higher than the average of single seeds. Confidence intervals (CI) are 95% paired grouped bootstrap intervals (2,000 resamples, resampling `cluster_id` groups, identical draws for both models of a pair). A CI covers finite-test-set uncertainty for the trained models; it does not cover retraining variance beyond the seeds shown, and it does not remove the dependence described in the limitations (M1 to M4).
- Verdict labels: supported = CI of the seed-averaged difference excludes zero and every seed pair has the same sign; suggestive = CI excludes zero but seeds disagree, only one seed pair exists, or a reference model has one seed (broadcast); not supported = CI includes zero. Seventy comparison-by-split units were tested without multiplicity correction; Benjamini-Hochberg q-values are given and 45 of 70 units have q < 0.05 (section 17).
- No state-of-the-art claim is made and no comparison with the original published numbers is made, because metrics and protocols are not comparable.

## 1. Executive summary

- Task and data: 25,063 measurements, 9,850 distinct RNAs, three proteins, five frozen split protocols (A random sites, B RNA-neighbourhood holdout (primary), C leave-one-protein-out, D dual cold, E distance-from-wild-type). Splits were never modified (hashes verified; `validate.py` 166/166).
- Leakage audit: PASS WITH LIMITATIONS (`leakage_audit.md`). One critical issue (protein-id models cannot represent a held-out protein) was corrected by new protein-agnostic models; four major limitations (M1 to M4) apply to the test numbers.
- Best individual model: the locked GNN `sage_big_rg_scal` (graph of nucleotides with backbone and base-pair edges, protein-id embedding and five row scalars after pooling, per-protein rank-gauss target). Primary held-out result on B: test macro Spearman 0.397 +- 0.012 (mean +- sd of three seeds; seeds 0.409, 0.396, 0.384), against validation 0.458 +- 0.003. The numerically best single architecture on B test was not the locked one (rel_big_rg_scal 0.407 +- 0.010, gat 0.401 +- 0.010, rel rank-gauss 0.404 +- 0.008); the differences are within seed noise and nothing was changed after seeing test.
- Best ensembles: 3-seed ensemble of the locked recipe 0.407 (95% CI 0.367 to 0.448); 4-architecture x 3-seed ensemble 0.418 (0.378 to 0.458), B only. Validation values were 0.467 and 0.470.
- Validation-test gap on B is real: -0.060 for the seed-averaged locked GNN (CI -0.100 to -0.019) and -0.052 for the 4-architecture ensemble (-0.091 to -0.012). On E the locked GNN rose from validation to test (+0.025, CI -0.011 to +0.059, indistinguishable from noise, and E has no buffer, so part of the E result is near-duplicate extrapolation).
- Across protocols (locked GNN single-seed mean, test): A 0.441, B 0.397, E 0.392. C and D (held-out protein; protein-agnostic GNN, 3 seeds): C 0.361, D 0.323 mean within-protein Spearman; the R2 of unseen-protein predictions is negative on 3 of 6 folds and on average (mean over folds -0.280 for C, -0.320 for D) because the unseen protein's score scale is not identifiable.
- Supported by uncertainty estimates (test, seed-averaged paired CI): the GNN beats a CNN on A, B, E (+0.055, +0.063, +0.062) and beats rank-gauss ExtraTrees on A, B, E (+0.029, +0.030, +0.063); the 4-architecture ensemble beats a single locked seed on B (+0.021, CI 0.011 to 0.031); per-protein rank-gauss improves ranking on A (+0.019) and B (+0.024) but not on E; base-pair edges help on A (+0.020) and E (+0.047) but not on B (+0.002). Not established: most advantages of the protein-agnostic GNN over trees or CNN on C and D folds; the 4-architecture ensemble over the 3-seed ensemble (suggestive, q = 0.051).
- Ranking is not absolute accuracy: rank-gauss improves ranking but RMSE and R2 are worse on A and E (significantly worse on E: RMSE +0.369, R2 -0.031) and not distinguishable on B.
- External information (what was tested: frozen and adapted CORAL and OmniBinder, GNN+CORAL and GNN+Omni hybrids, one external MS2 affinity library, ViennaRNA features, cross-family blends): no reliable improvement. Adding frozen CORAL to the GNN lowers B test macro Spearman by 0.067 (CI -0.099 to -0.034, supported); frozen Omni by 0.012 (CI -0.031 to +0.006, not supported); external MS2 affinity +0.005 (CI -0.001 to +0.011, not supported). This conclusion is limited to what was tested.
- Biology (descriptive, no causal claims): one shared RNA scoring axis across proteins (importance profiles correlate 0.97 to 0.99); lower predicted folding energy goes with higher rscore, but models fail on the most stable folds and on ordering the top 10% of binders; replicate agreement differs by method (0.47 to 0.79) and protein.
- Main limitations: validation sets shared across protocols (M1), absolute scale of an unseen protein not identifiable (M3), C is not a clean unseen-protein test (M4), B does not test novel RNA folds (96.31% of B test sequences share an exact dot-bracket string with train), E has no buffer, several results are single-seed, the Omni adaptation sweep is thin.

## 2. Implemented architectures

All code under `MODEL/`; shared utilities in `MODEL/COMMON/` (data access, features, metrics, registry, S3 helpers).

| family | folder | what was implemented |
|---|---|---|
| Classical ML | `CLASSICAL_ML/` | ridge, elastic net, random forest, ExtraTrees, LightGBM, XGBoost, CatBoost, SVR on one-hot sequence, k-mer 1 to 3 frequencies, 12 structure descriptors, GC, mfe, three wild-type edit distances, own-wild-type distance, protein one-hot; target-transform variants |
| Deep learning | `DEEP_LEARNING/` | CNN, sequence+structure CNN (`cnn_ss`), small Transformer, BiGRU, multitask variants; protein-id, separate-head and protein-agnostic versions |
| GNN | `GNN/` | nucleotide graph (node = nucleotide with letter and position embeddings; backbone edges; base-pair edges from the supplied dot-bracket); GCN, GraphSAGE, GAT, GIN, GINE, relation-aware message passing; mean, sum, max, attention pooling; protein conditioning none, id at node, id at head (after pooling), per-protein head; row scalars (mfe, three wild-type distances, own-wild-type distance) at the head; hybrids with frozen CORAL or Omni features |
| CORAL | `CORAL/` | pretrained CORAL (DNABERT-2 RNA encoder + ESM-2 protein encoder with cross-modal layers): A1 final pooler, A2 frozen intermediate stage-1 features, A3 and A4 adaptation of the last RNA blocks (A4: last 4 RNA blocks + cross layer 1) |
| OmniBinder | `OMNI/` | OmniBinder-XL: B1 frozen final first token, B2 frozen intermediate blocks (best: block 10 with first token, protein mean, RNA mean), B3 and B4 adaptation of blocks and LoRA; GNN hybrids |
| Transfer learning | `TRANSFER_LEARNING/` | external MS2 affinity feature (Buenrostro 2014, 129,248 19-nt variants), ViennaRNA features, protein-transfer matrix |
| Ensembles | `ENSEMBLE/` | family blends on validation (mean, ridge stack with grouped CV) |
| Protein-agnostic GNN for C and D | `GNN/protein_agnostic_cd/` | new in the final phase: same graph network without any protein identity, with the five row scalars; per-protein rank-gauss on the two development proteins, back-mapped for an unseen protein with pooled training quantiles (primary), or one global rank-gauss (control) |
| Interpretability | `INTERPRETABILITY/` | SHAP and permutation importance, edge/region/nucleotide masking, error analysis, linear probes, distance-to-train analysis |

Locked GNN (`GNN/LOCKED_CONFIG.md`): dense GraphSAGE, hidden 128, 4 residual blocks with LayerNorm and GELU, dropout 0.2, mean pooling, head MLP 256 with a 16-d protein-id embedding and five standardised row scalars concatenated after pooling; per-protein rank-gauss target fitted on training rows; Huber loss (delta 1); AdamW lr 2e-3, weight decay 1e-2, batch 128, OneCycle, 60 epochs maximum, patience 12 on validation macro Spearman, gradient clip 1.0. 181,193 trainable parameters. The protein-agnostic variant has 242,585 parameters. For reference: CNN separate 304,131; CORAL A4 60,877,313 trainable; Omni heads 2,376,065; ridge 214 (`final_test_metrics.csv`).

## 3. Completed experiments

The registry (`experiment_registry.csv`) holds the development experiments (about 714 rows: 637 completed, 71 screening-only, 4 skipped, 2 failed) plus 216 final-evaluation rows (family FINAL_EVALUATION, split TEST_*; test values are stored in the registry's val_* columns of those rows, so `model_comparison.csv` and `best_models.md` were not regenerated, see section 25). Per-family folders contain `README.md`, `FINDINGS.md` and run directories with `config.yaml`, `metrics.json` and predictions.

## 4. Failed and skipped experiments

Six runs were killed or dropped, all in the Omni adaptation and layer-weighting sweeps (host out-of-memory, undertrained cold heads, time budget). The list is in `failed_experiments.md`. They are one reason the Omni adaptation sweep is thin (section 9).

## 5. Best model: validation selection, test result, and the validation-test gap

Selection was made on B validation: the locked recipe `sage_big_rg_scal` (B validation macro Spearman 0.458 +- 0.003, three seeds). The next two recipes were within seed noise, so the lock was a selection by point estimate, not a significant win.

### 5.1 Primary protocol B, locked test evaluation

Test: 3,434 measurements, 1,354 unique RNA sites, 1,124 clusters. Validation values in the last but one column are optimistic.

| model | split | seeds | test macro Spearman (mean +- sd over seeds, or single value) | test macro Spearman of the seed-averaged prediction (95% CI) | test pooled Spearman | test R2 | test RMSE | test MAE | validation macro Spearman (optimistic) | test rows |
|---|---|---|---|---|---|---|---|---|---|---|
| Ridge (assay-only descriptors) | B | seed 42 | 0.343 | 0.343 (0.301 to 0.384) | 0.229 | 0.153 | 20.73 | 12.39 | 0.366 | 3434 |
| ExtraTrees, per-protein rank-gauss | B | 3 seeds | 0.376 +- 0.002 | 0.377 (0.335 to 0.421) | 0.451 | 0.050 | 21.96 | 9.06 | 0.402 | 3434 |
| CNN seq+structure, separate heads, rank-gauss | B | 3 seeds | 0.315 +- 0.003 | 0.344 (0.303 to 0.384) | 0.379 | 0.061 | 21.83 | 9.78 | 0.392 | 3434 |
| GNN backbone-only (rel, mean pool) | B | 3 seeds | 0.362 +- 0.016 | 0.387 (0.348 to 0.427) | 0.413 | 0.187 | 20.30 | 9.61 | 0.384 | 3434 |
| GNN backbone+base-pair (rel, mean pool) | B | 3 seeds | 0.374 +- 0.007 | 0.389 (0.348 to 0.429) | 0.425 | 0.201 | 20.12 | 9.47 | 0.387 | 3434 |
| GNN rel big, z target | B | 3 seeds | 0.368 +- 0.005 | 0.391 (0.350 to 0.431) | 0.425 | 0.181 | 20.38 | 9.20 | 0.398 | 3434 |
| GNN rel big, rank-gauss | B | 3 seeds | 0.404 +- 0.008 | 0.415 (0.374 to 0.456) | 0.485 | 0.188 | 20.29 | 8.77 | 0.443 | 3434 |
| GNN rel big, rank-gauss + row scalars | B | 3 seeds | 0.407 +- 0.010 | 0.413 (0.371 to 0.453) | 0.492 | 0.171 | 20.51 | 8.66 | 0.451 | 3434 |
| GNN locked sage_big_rg_scal | B | 3 seeds | 0.397 +- 0.012 | 0.407 (0.367 to 0.448) | 0.487 | 0.181 | 20.38 | 8.66 | 0.458 | 3434 |
| GNN gat_big_rg_scal | B | 3 seeds | 0.401 +- 0.010 | 0.411 (0.370 to 0.453) | 0.488 | 0.190 | 20.26 | 8.51 | 0.452 | 3434 |
| GNN gine_big_rg_scal | B | 3 seeds | 0.387 +- 0.011 | 0.405 (0.363 to 0.445) | 0.484 | 0.213 | 19.98 | 8.56 | 0.439 | 3434 |
| Locked GNN, 3-seed ensemble | B | ensemble | 0.407 | 0.407 (0.367 to 0.448) | 0.503 | 0.218 | 19.91 | 8.47 | 0.467 | 3434 |
| Locked GNN ensemble, 4 architectures x 3 seeds | B | ensemble | 0.418 | 0.418 (0.378 to 0.458) | 0.513 | 0.238 | 19.66 | 8.29 | 0.470 | 3434 |
| CORAL A4 (last 4 RNA blocks), rank-gauss | B | 3 seeds | 0.277 +- 0.007 | 0.288 (0.247 to 0.332) | 0.349 | 0.067 | 21.75 | 9.44 | 0.306 | 3434 |
| OmniBinder frozen block 10, z | B | 3 seeds | 0.272 +- 0.005 | 0.285 (0.245 to 0.323) | 0.331 | 0.087 | 21.52 | 10.35 | 0.312 | 3434 |
| OmniBinder frozen block 10, rank-gauss | B | 3 seeds | 0.286 +- 0.012 | 0.297 (0.259 to 0.335) | 0.368 | 0.058 | 21.85 | 9.54 | 0.323 | 3434 |
| GNN + frozen Omni (gated) | B | 3 seeds | 0.377 +- 0.005 | 0.403 (0.363 to 0.442) | 0.453 | 0.157 | 20.68 | 9.21 | 0.409 | 3434 |
| GNN + frozen CORAL (gated) | B | 3 seeds | 0.324 +- 0.015 | 0.349 (0.308 to 0.391) | 0.382 | 0.051 | 21.94 | 9.57 | 0.348 | 3434 |
| Trees, data only (external-affinity pair) | B | 3 seeds | 0.366 +- 0.011 | 0.376 (0.334 to 0.419) | 0.443 | 0.059 | 21.84 | 9.05 | 0.403 | 3434 |
| Trees + external MS2 affinity | B | 3 seeds | 0.369 +- 0.006 | 0.381 (0.339 to 0.423) | 0.447 | 0.059 | 21.85 | 9.03 | 0.405 | 3434 |
| ExtraTrees data only | B | 3 seeds | 0.373 +- 0.002 | 0.374 (0.332 to 0.418) | 0.449 | 0.047 | 21.98 | 9.08 | 0.403 | 3434 |
| ExtraTrees + external affinity | B | 3 seeds | 0.373 +- 0.001 | 0.375 (0.332 to 0.418) | 0.450 | 0.048 | 21.98 | 9.07 | 0.402 | 3434 |
| LightGBM data only | B | 3 seeds | 0.356 +- 0.003 | 0.361 (0.318 to 0.403) | 0.434 | 0.084 | 21.56 | 8.98 | 0.398 | 3434 |
| LightGBM + external affinity | B | 3 seeds | 0.358 +- 0.005 | 0.362 (0.320 to 0.406) | 0.437 | 0.076 | 21.65 | 8.98 | 0.400 | 3434 |

Reading: ridge 0.343, ExtraTrees rank-gauss 0.376, CNN 0.315 (seed-averaged 0.344), locked GNN 0.397 (seed-averaged 0.407), 4-architecture ensemble 0.418. The CIs of neighbouring GNN variants overlap heavily; only the larger gaps (GNN versus CNN, CORAL, Omni, ridge) are separated by the paired intervals in section 17. Single-seed spread of the locked recipe: 0.409 (CI 0.369 to 0.449), 0.396 (0.356 to 0.437), 0.384 (0.342 to 0.425).

### 5.2 Validation-test gap (honest)

Test minus validation, macro Spearman. The validation value is the score of the same predictions on the validation partition.

| model | split | seeds / level | validation macro Spearman | test macro Spearman (95% CI) | test minus validation (95% CI) | CI excludes zero |
|---|---|---|---|---|---|---|
| GNN locked sage_big_rg_scal | A | seed-averaged | 0.483 | 0.449 (0.411 to 0.487) | -0.034 (-0.072 to +0.004) | no |
| GNN locked sage_big_rg_scal | B | seed-averaged | 0.467 | 0.407 (0.367 to 0.448) | -0.060 (-0.100 to -0.019) | yes |
| GNN locked sage_big_rg_scal | E | seed-averaged | 0.390 | 0.415 (0.379 to 0.449) | +0.025 (-0.011 to +0.059) | no |
| Locked GNN, 3-seed ensemble | A | ensemble | 0.483 | 0.449 (0.411 to 0.487) | -0.034 (-0.072 to +0.004) | no |
| Locked GNN, 3-seed ensemble | B | ensemble | 0.467 | 0.407 (0.367 to 0.448) | -0.060 (-0.100 to -0.019) | yes |
| Locked GNN, 3-seed ensemble | E | ensemble | 0.390 | 0.415 (0.379 to 0.449) | +0.025 (-0.011 to +0.059) | no |
| Locked GNN ensemble, 4 architectures x 3 seeds | B | ensemble | 0.470 | 0.418 (0.378 to 0.458) | -0.052 (-0.091 to -0.012) | yes |
| GNN gat_big_rg_scal | B | seed-averaged | 0.469 | 0.411 (0.370 to 0.453) | -0.058 (-0.098 to -0.016) | yes |
| GNN gine_big_rg_scal | B | seed-averaged | 0.455 | 0.405 (0.363 to 0.445) | -0.050 (-0.092 to -0.010) | yes |
| GNN rel big, rank-gauss | A | seed-averaged | 0.483 | 0.443 (0.406 to 0.479) | -0.040 (-0.077 to -0.004) | yes |
| GNN rel big, rank-gauss | B | seed-averaged | 0.452 | 0.415 (0.374 to 0.456) | -0.036 (-0.078 to +0.004) | no |
| GNN rel big, rank-gauss | E | seed-averaged | 0.367 | 0.381 (0.346 to 0.415) | +0.013 (-0.022 to +0.048) | no |
| GNN rel big, z target | A | seed-averaged | 0.454 | 0.424 (0.387 to 0.462) | -0.030 (-0.067 to +0.008) | no |
| GNN rel big, z target | B | seed-averaged | 0.423 | 0.391 (0.350 to 0.431) | -0.031 (-0.072 to +0.009) | no |
| GNN rel big, z target | E | seed-averaged | 0.352 | 0.366 (0.330 to 0.400) | +0.014 (-0.022 to +0.048) | no |
| GNN backbone-only (rel, mean pool) | A | seed-averaged | 0.429 | 0.396 (0.355 to 0.437) | -0.033 (-0.074 to +0.008) | no |
| GNN backbone-only (rel, mean pool) | B | seed-averaged | 0.399 | 0.387 (0.348 to 0.427) | -0.012 (-0.051 to +0.028) | no |
| GNN backbone-only (rel, mean pool) | E | seed-averaged | 0.355 | 0.315 (0.274 to 0.353) | -0.040 (-0.081 to -0.002) | yes |
| GNN backbone+base-pair (rel, mean pool) | A | seed-averaged | 0.432 | 0.416 (0.376 to 0.458) | -0.015 (-0.055 to +0.026) | no |
| GNN backbone+base-pair (rel, mean pool) | B | seed-averaged | 0.398 | 0.389 (0.348 to 0.429) | -0.009 (-0.049 to +0.031) | no |
| GNN backbone+base-pair (rel, mean pool) | E | seed-averaged | 0.341 | 0.362 (0.325 to 0.397) | +0.020 (-0.017 to +0.055) | no |
| ExtraTrees, per-protein rank-gauss | A | seed-averaged | 0.444 | 0.420 (0.382 to 0.457) | -0.024 (-0.062 to +0.013) | no |
| ExtraTrees, per-protein rank-gauss | B | seed-averaged | 0.403 | 0.377 (0.335 to 0.421) | -0.026 (-0.068 to +0.017) | no |
| ExtraTrees, per-protein rank-gauss | E | seed-averaged | 0.306 | 0.352 (0.317 to 0.385) | +0.045 (+0.010 to +0.079) | yes |
| CNN seq+structure, separate heads, rank-gauss | A | seed-averaged | 0.437 | 0.394 (0.356 to 0.431) | -0.043 (-0.081 to -0.006) | yes |
| CNN seq+structure, separate heads, rank-gauss | B | seed-averaged | 0.419 | 0.344 (0.303 to 0.384) | -0.075 (-0.116 to -0.036) | yes |
| CNN seq+structure, separate heads, rank-gauss | E | seed-averaged | 0.345 | 0.353 (0.318 to 0.387) | +0.008 (-0.027 to +0.042) | no |
| OmniBinder frozen block 10, rank-gauss | A | seed-averaged | 0.368 | 0.337 (0.299 to 0.375) | -0.031 (-0.069 to +0.007) | no |
| OmniBinder frozen block 10, rank-gauss | B | seed-averaged | 0.336 | 0.297 (0.259 to 0.335) | -0.039 (-0.077 to -0.001) | yes |
| OmniBinder frozen block 10, rank-gauss | E | seed-averaged | 0.256 | 0.285 (0.251 to 0.319) | +0.030 (-0.005 to +0.064) | no |
| CORAL A4 (last 4 RNA blocks), rank-gauss | B | seed-averaged | 0.319 | 0.288 (0.247 to 0.332) | -0.031 (-0.072 to +0.013) | no |
| GNN + frozen Omni (gated) | B | seed-averaged | 0.432 | 0.403 (0.363 to 0.442) | -0.028 (-0.069 to +0.010) | no |
| GNN + frozen CORAL (gated) | B | seed-averaged | 0.366 | 0.349 (0.308 to 0.391) | -0.017 (-0.058 to +0.025) | no |
| Trees, data only (external-affinity pair) | B | seed-averaged | 0.412 | 0.376 (0.334 to 0.419) | -0.036 (-0.078 to +0.007) | no |
| Trees + external MS2 affinity | B | seed-averaged | 0.413 | 0.381 (0.339 to 0.423) | -0.032 (-0.074 to +0.010) | no |

- Locked GNN on B: validation 0.458 (mean of seeds) to test 0.397 (mean of seeds), -0.062; seed-averaged prediction 0.467 to 0.407; 4-architecture ensemble 0.470 to 0.418. The decrease is smaller for most weaker models (trees about -0.026, ridge -0.024): the most heavily selected models lose most. This is consistent with selection and early stopping on validation but is not isolated by an experiment.
- On A, test is lower than validation by 0.02 to 0.05 for most models. On E the GNN rose (single-seed mean 0.371 to 0.392; seed-averaged 0.390 to 0.415) but the CI of the gap includes zero, so the rise is not distinguishable from noise. E has no buffer between partitions: 30.9% of E test sequences and 32.6% of E validation sequences are within 2 edits of a training sequence (`Splitdata/SPLIT_AND_LEAKAGE_GUIDE.md`). E results, including the rise, are partly near-duplicate extrapolation and must not be read as clean far-from-wild-type generalisation. E test is 57.7% PP7, 24.6% Qb, 17.2% MS2.

## 6. Performance across generalisation protocols (test)

### 6.1 Familiar-protein protocols A and E

| model | split | seeds | test macro Spearman (mean +- sd over seeds, or single value) | test macro Spearman of the seed-averaged prediction (95% CI) | test pooled Spearman | test R2 | test RMSE | test MAE | validation macro Spearman (optimistic) | test rows |
|---|---|---|---|---|---|---|---|---|---|---|
| Ridge (assay-only descriptors) | A | seed 42 | 0.338 | 0.338 (0.299 to 0.378) | 0.239 | 0.168 | 20.73 | 12.44 | 0.358 | 3771 |
| ExtraTrees, per-protein rank-gauss | A | 3 seeds | 0.419 +- 0.000 | 0.420 (0.382 to 0.457) | 0.487 | 0.150 | 20.95 | 8.91 | 0.443 | 3771 |
| CNN seq+structure, separate heads, rank-gauss | A | 3 seeds | 0.375 +- 0.009 | 0.394 (0.356 to 0.431) | 0.435 | 0.101 | 21.54 | 9.50 | 0.416 | 3771 |
| GNN backbone-only (rel, mean pool) | A | 3 seeds | 0.380 +- 0.003 | 0.396 (0.355 to 0.437) | 0.448 | 0.253 | 19.63 | 9.02 | 0.406 | 3771 |
| GNN backbone+base-pair (rel, mean pool) | A | 3 seeds | 0.398 +- 0.015 | 0.416 (0.376 to 0.458) | 0.468 | 0.264 | 19.49 | 9.31 | 0.416 | 3771 |
| GNN rel big, z target | A | 3 seeds | 0.410 +- 0.003 | 0.424 (0.387 to 0.462) | 0.476 | 0.268 | 19.43 | 9.03 | 0.438 | 3771 |
| GNN rel big, rank-gauss | A | 3 seeds | 0.430 +- 0.010 | 0.443 (0.406 to 0.479) | 0.507 | 0.228 | 19.97 | 9.01 | 0.475 | 3771 |
| GNN locked sage_big_rg_scal | A | 3 seeds | 0.441 +- 0.005 | 0.449 (0.411 to 0.487) | 0.524 | 0.266 | 19.47 | 8.56 | 0.473 | 3771 |
| Locked GNN, 3-seed ensemble | A | ensemble | 0.449 | 0.449 (0.411 to 0.487) | 0.534 | 0.293 | 19.11 | 8.42 | 0.483 | 3771 |
| CORAL A4 (last 4 RNA blocks), rank-gauss | A | seed 42 | 0.315 | 0.315 (0.273 to 0.352) | 0.385 | 0.089 | 21.69 | 9.58 | 0.345 | 3771 |
| OmniBinder frozen block 10, z | A | 3 seeds | 0.316 +- 0.012 | 0.329 (0.289 to 0.367) | 0.370 | 0.117 | 21.35 | 10.20 | 0.332 | 3771 |
| OmniBinder frozen block 10, rank-gauss | A | 3 seeds | 0.328 +- 0.005 | 0.337 (0.299 to 0.375) | 0.396 | 0.064 | 21.99 | 9.56 | 0.358 | 3771 |
| Ridge (assay-only descriptors) | E | seed 42 | 0.291 | 0.291 (0.253 to 0.327) | 0.182 | 0.101 | 20.50 | 12.66 | 0.283 | 4038 |
| ExtraTrees, per-protein rank-gauss | E | 3 seeds | 0.350 +- 0.002 | 0.352 (0.317 to 0.385) | 0.433 | 0.028 | 21.32 | 8.94 | 0.304 | 4038 |
| CNN seq+structure, separate heads, rank-gauss | E | 3 seeds | 0.328 +- 0.017 | 0.353 (0.318 to 0.387) | 0.384 | -0.011 | 21.74 | 9.69 | 0.321 | 4038 |
| GNN backbone-only (rel, mean pool) | E | 3 seeds | 0.297 +- 0.011 | 0.315 (0.274 to 0.353) | 0.380 | 0.160 | 19.83 | 9.25 | 0.341 | 4038 |
| GNN backbone+base-pair (rel, mean pool) | E | 3 seeds | 0.336 +- 0.011 | 0.362 (0.325 to 0.397) | 0.411 | 0.155 | 19.88 | 9.14 | 0.324 | 4038 |
| GNN rel big, z target | E | 3 seeds | 0.347 +- 0.013 | 0.366 (0.330 to 0.400) | 0.422 | 0.160 | 19.82 | 9.07 | 0.337 | 4038 |
| GNN rel big, rank-gauss | E | 3 seeds | 0.361 +- 0.008 | 0.381 (0.346 to 0.415) | 0.442 | 0.112 | 20.38 | 8.79 | 0.353 | 4038 |
| GNN locked sage_big_rg_scal | E | 3 seeds | 0.392 +- 0.014 | 0.415 (0.379 to 0.449) | 0.471 | 0.139 | 20.07 | 8.62 | 0.371 | 4038 |
| Locked GNN, 3-seed ensemble | E | ensemble | 0.415 | 0.415 (0.379 to 0.449) | 0.490 | 0.166 | 19.76 | 8.48 | 0.390 | 4038 |
| CORAL A4 (last 4 RNA blocks), rank-gauss | E | seed 42 | 0.251 | 0.251 (0.214 to 0.287) | 0.331 | 0.025 | 21.35 | 9.62 | 0.255 | 4038 |
| OmniBinder frozen block 10, z | E | 3 seeds | 0.256 +- 0.007 | 0.260 (0.227 to 0.294) | 0.306 | 0.063 | 20.94 | 10.32 | 0.257 | 4038 |
| OmniBinder frozen block 10, rank-gauss | E | 3 seeds | 0.274 +- 0.010 | 0.285 (0.251 to 0.319) | 0.352 | -0.003 | 21.66 | 9.41 | 0.245 | 4038 |

A is an easy interpolation split (66.5% of A test sequences have a training sequence within 2 edits); it shows how much an easy split inflates scores and is not a generalisation test.

### 6.2 Held-out-protein protocols C and D (protein-agnostic models only)

The held-out protein contributes no label, no statistic and no identity. Models: protein-agnostic GNN (primary: per-protein rank-gauss on development proteins, pooled quantile back-map; control: global rank-gauss), ExtraTrees with global z target and the held-out one-hot zeroed, agnostic CNN, ridge, CORAL A4 (one seed), Omni block 10 with z target. Id-embedding models (including the locked GNN) are invalid here and were not evaluated. The R2, RMSE and MAE columns are calibration dependent (audit M3): the absolute scale of an unseen protein is not identifiable, and R2 is negative in many folds.

| model | split | seeds | test macro Spearman (mean +- sd over seeds, or single value) | test macro Spearman of the seed-averaged prediction (95% CI) | test pooled Spearman | test R2 | test RMSE | test MAE | validation macro Spearman (optimistic) | test rows |
|---|---|---|---|---|---|---|---|---|---|---|
| Ridge (assay-only descriptors) | C_PP7 | seed 42 | 0.353 | 0.353 (0.326 to 0.382) | 0.353 | 0.064 | 20.23 | 13.26 | 0.368 | 8542 |
| ExtraTrees, global z (protein-agnostic) | C_PP7 | 3 seeds | 0.369 +- 0.001 | 0.369 (0.341 to 0.399) | 0.369 | -0.010 | 21.01 | 11.86 | 0.369 | 8542 |
| CNN seq+structure, protein-agnostic | C_PP7 | 3 seeds | 0.355 +- 0.015 | 0.372 (0.345 to 0.400) | 0.355 | 0.143 | 19.36 | 10.43 | 0.366 | 8542 |
| GNN protein-agnostic rank-gauss (primary C/D) | C_PP7 | 3 seeds | 0.371 +- 0.008 | 0.384 (0.357 to 0.412) | 0.371 | -0.061 | 21.52 | 10.60 | 0.407 | 8542 |
| GNN protein-agnostic, global rank-gauss (control) | C_PP7 | seed 42 | 0.341 | 0.341 (0.314 to 0.369) | 0.341 | -0.303 | 23.88 | 12.01 | 0.405 | 8542 |
| CORAL A4 (last 4 RNA blocks), rank-gauss | C_PP7 | seed 42 | 0.352 | 0.352 (0.328 to 0.375) | 0.352 | 0.076 | 20.10 | 9.82 | 0.316 | 8542 |
| OmniBinder frozen block 10, z | C_PP7 | 3 seeds | 0.289 +- 0.021 | 0.292 (0.265 to 0.319) | 0.289 | -4.415 | 46.57 | 38.49 | 0.279 | 8542 |
| Ridge (assay-only descriptors) | C_MS2 | seed 42 | 0.309 | 0.309 (0.285 to 0.334) | 0.309 | -0.831 | 13.46 | 10.17 | 0.371 | 8526 |
| ExtraTrees, global z (protein-agnostic) | C_MS2 | 3 seeds | 0.323 +- 0.002 | 0.323 (0.298 to 0.347) | 0.323 | -1.742 | 16.47 | 9.81 | 0.420 | 8526 |
| CNN seq+structure, protein-agnostic | C_MS2 | 3 seeds | 0.307 +- 0.020 | 0.327 (0.301 to 0.353) | 0.307 | -0.726 | 13.04 | 7.82 | 0.370 | 8526 |
| GNN protein-agnostic rank-gauss (primary C/D) | C_MS2 | 3 seeds | 0.325 +- 0.011 | 0.342 (0.316 to 0.368) | 0.325 | -0.788 | 13.26 | 7.49 | 0.459 | 8526 |
| GNN protein-agnostic, global rank-gauss (control) | C_MS2 | seed 42 | 0.310 | 0.310 (0.286 to 0.333) | 0.310 | -0.979 | 13.99 | 8.05 | 0.457 | 8526 |
| CORAL A4 (last 4 RNA blocks), rank-gauss | C_MS2 | seed 42 | 0.298 | 0.298 (0.273 to 0.323) | 0.298 | -0.256 | 11.15 | 6.75 | 0.324 | 8526 |
| OmniBinder frozen block 10, z | C_MS2 | 3 seeds | 0.235 +- 0.010 | 0.240 (0.211 to 0.268) | 0.235 | -24.051 | 49.72 | 42.41 | 0.337 | 8526 |
| Ridge (assay-only descriptors) | C_Qb | seed 42 | 0.360 | 0.360 (0.333 to 0.385) | 0.360 | 0.046 | 32.33 | 17.79 | 0.337 | 7995 |
| ExtraTrees, global z (protein-agnostic) | C_Qb | 3 seeds | 0.363 +- 0.001 | 0.364 (0.337 to 0.390) | 0.363 | 0.058 | 32.13 | 16.96 | 0.382 | 7995 |
| CNN seq+structure, protein-agnostic | C_Qb | 3 seeds | 0.341 +- 0.019 | 0.360 (0.333 to 0.387) | 0.341 | 0.013 | 32.89 | 17.36 | 0.371 | 7995 |
| GNN protein-agnostic rank-gauss (primary C/D) | C_Qb | 3 seeds | 0.388 +- 0.010 | 0.393 (0.363 to 0.422) | 0.388 | 0.009 | 32.96 | 16.74 | 0.449 | 7995 |
| GNN protein-agnostic, global rank-gauss (control) | C_Qb | seed 42 | 0.367 | 0.367 (0.337 to 0.397) | 0.367 | 0.038 | 32.47 | 16.66 | 0.447 | 7995 |
| CORAL A4 (last 4 RNA blocks), rank-gauss | C_Qb | seed 42 | 0.332 | 0.332 (0.305 to 0.359) | 0.332 | -0.092 | 34.60 | 17.44 | 0.340 | 7995 |
| OmniBinder frozen block 10, z | C_Qb | 3 seeds | 0.270 +- 0.012 | 0.285 (0.259 to 0.313) | 0.270 | 0.032 | 32.57 | 18.31 | 0.327 | 7995 |
| Ridge (assay-only descriptors) | C_mean3folds | seed 42 | 0.341 |  | 0.341 | -0.240 | 22.01 | 13.74 | 0.359 | 25063 |
| ExtraTrees, global z (protein-agnostic) | C_mean3folds | 3 seeds | 0.352 +- 0.001 |  | 0.352 | -0.565 | 23.21 | 12.88 | 0.390 | 25063 |
| CNN seq+structure, protein-agnostic | C_mean3folds | 3 seeds | 0.334 +- 0.005 |  | 0.334 | -0.190 | 21.76 | 11.87 | 0.369 | 25063 |
| GNN protein-agnostic rank-gauss (primary C/D) | C_mean3folds | 3 seeds | 0.361 +- 0.005 |  | 0.361 | -0.280 | 22.58 | 11.61 | 0.438 | 25063 |
| GNN protein-agnostic, global rank-gauss (control) | C_mean3folds | seed 42 | 0.339 |  | 0.339 | -0.415 | 23.44 | 12.24 | 0.437 | 25063 |
| CORAL A4 (last 4 RNA blocks), rank-gauss | C_mean3folds | seed 42 | 0.327 |  | 0.327 | -0.091 | 21.95 | 11.34 | 0.326 | 25063 |
| OmniBinder frozen block 10, z | C_mean3folds | 3 seeds | 0.265 +- 0.012 |  | 0.265 | -9.478 | 42.96 | 33.07 | 0.314 | 25063 |
| Ridge (assay-only descriptors) | D_PP7 | seed 42 | 0.302 | 0.302 (0.246 to 0.360) | 0.302 | 0.069 | 20.23 | 12.69 | 0.370 | 1159 |
| ExtraTrees, global z (protein-agnostic) | D_PP7 | 3 seeds | 0.316 +- 0.002 | 0.318 (0.259 to 0.372) | 0.316 | 0.106 | 19.83 | 11.49 | 0.365 | 1159 |
| CNN seq+structure, protein-agnostic | D_PP7 | 3 seeds | 0.269 +- 0.019 | 0.288 (0.231 to 0.347) | 0.269 | 0.111 | 19.76 | 10.20 | 0.359 | 1159 |
| GNN protein-agnostic rank-gauss (primary C/D) | D_PP7 | 3 seeds | 0.271 +- 0.005 | 0.281 (0.217 to 0.343) | 0.271 | 0.043 | 20.51 | 9.41 | 0.401 | 1159 |
| GNN protein-agnostic, global rank-gauss (control) | D_PP7 | seed 42 | 0.305 | 0.305 (0.244 to 0.365) | 0.305 | 0.162 | 19.19 | 9.71 | 0.367 | 1159 |
| CORAL A4 (last 4 RNA blocks), rank-gauss | D_PP7 | seed 42 | 0.254 | 0.254 (0.194 to 0.313) | 0.254 | 0.056 | 20.37 | 9.56 | 0.284 | 1159 |
| OmniBinder frozen block 10, z | D_PP7 | 3 seeds | 0.270 +- 0.011 | 0.278 (0.216 to 0.339) | 0.270 | -2.560 | 38.83 | 30.22 | 0.275 | 1159 |
| Ridge (assay-only descriptors) | D_MS2 | seed 42 | 0.345 | 0.345 (0.291 to 0.395) | 0.345 | -1.001 | 13.07 | 9.94 | 0.375 | 1174 |
| ExtraTrees, global z (protein-agnostic) | D_MS2 | 3 seeds | 0.355 +- 0.003 | 0.357 (0.304 to 0.410) | 0.355 | -0.896 | 12.73 | 9.10 | 0.414 | 1174 |
| CNN seq+structure, protein-agnostic | D_MS2 | 3 seeds | 0.295 +- 0.007 | 0.310 (0.254 to 0.366) | 0.295 | -0.391 | 10.86 | 6.84 | 0.370 | 1174 |
| GNN protein-agnostic rank-gauss (primary C/D) | D_MS2 | 3 seeds | 0.362 +- 0.009 | 0.380 (0.324 to 0.430) | 0.362 | -1.065 | 13.21 | 7.04 | 0.451 | 1174 |
| GNN protein-agnostic, global rank-gauss (control) | D_MS2 | seed 42 | 0.315 | 0.315 (0.256 to 0.376) | 0.315 | -0.450 | 11.13 | 6.34 | 0.454 | 1174 |
| CORAL A4 (last 4 RNA blocks), rank-gauss | D_MS2 | seed 42 | 0.244 | 0.244 (0.185 to 0.300) | 0.244 | -0.715 | 12.10 | 7.16 | 0.318 | 1174 |
| OmniBinder frozen block 10, z | D_MS2 | 3 seeds | 0.282 +- 0.008 | 0.285 (0.231 to 0.337) | 0.282 | -40.630 | 58.78 | 50.37 | 0.327 | 1174 |
| Ridge (assay-only descriptors) | D_Qb | seed 42 | 0.340 | 0.340 (0.279 to 0.396) | 0.340 | 0.096 | 29.95 | 16.09 | 0.345 | 1101 |
| ExtraTrees, global z (protein-agnostic) | D_Qb | 3 seeds | 0.333 +- 0.001 | 0.335 (0.274 to 0.394) | 0.333 | 0.109 | 29.72 | 15.98 | 0.386 | 1101 |
| CNN seq+structure, protein-agnostic | D_Qb | 3 seeds | 0.316 +- 0.024 | 0.337 (0.276 to 0.397) | 0.316 | 0.026 | 31.08 | 15.67 | 0.365 | 1101 |
| GNN protein-agnostic rank-gauss (primary C/D) | D_Qb | 3 seeds | 0.337 +- 0.010 | 0.348 (0.287 to 0.406) | 0.337 | 0.061 | 30.51 | 14.60 | 0.426 | 1101 |
| GNN protein-agnostic, global rank-gauss (control) | D_Qb | seed 42 | 0.317 | 0.317 (0.254 to 0.377) | 0.317 | 0.104 | 29.81 | 14.50 | 0.435 | 1101 |
| CORAL A4 (last 4 RNA blocks), rank-gauss | D_Qb | seed 42 | 0.258 | 0.258 (0.197 to 0.316) | 0.258 | -0.047 | 32.22 | 15.52 | 0.324 | 1101 |
| OmniBinder frozen block 10, z | D_Qb | 3 seeds | 0.262 +- 0.010 | 0.270 (0.208 to 0.330) | 0.262 | 0.056 | 30.58 | 16.27 | 0.305 | 1101 |
| Ridge (assay-only descriptors) | D_mean3folds | seed 42 | 0.329 |  | 0.329 | -0.279 | 21.08 | 12.91 | 0.363 | 3434 |
| ExtraTrees, global z (protein-agnostic) | D_mean3folds | 3 seeds | 0.335 +- 0.001 |  | 0.335 | -0.227 | 20.76 | 12.19 | 0.388 | 3434 |
| CNN seq+structure, protein-agnostic | D_mean3folds | 3 seeds | 0.293 +- 0.008 |  | 0.293 | -0.085 | 20.56 | 10.90 | 0.365 | 3434 |
| GNN protein-agnostic rank-gauss (primary C/D) | D_mean3folds | 3 seeds | 0.323 +- 0.004 |  | 0.323 | -0.320 | 21.41 | 10.35 | 0.426 | 3434 |
| GNN protein-agnostic, global rank-gauss (control) | D_mean3folds | seed 42 | 0.312 |  | 0.312 | -0.062 | 20.04 | 10.18 | 0.419 | 3434 |
| CORAL A4 (last 4 RNA blocks), rank-gauss | D_mean3folds | seed 42 | 0.252 |  | 0.252 | -0.235 | 21.56 | 10.75 | 0.309 | 3434 |
| OmniBinder frozen block 10, z | D_mean3folds | 3 seeds | 0.271 +- 0.002 |  | 0.271 | -14.378 | 42.73 | 32.29 | 0.302 | 3434 |

Agnostic GNN, mean over three folds: C 0.361 +- 0.005 (folds PP7 0.371, MS2 0.325, Qb 0.388), D 0.323 +- 0.004 (PP7 0.271, MS2 0.362, Qb 0.337); seed-averaged CIs in the table. D folds have 1,101 to 1,174 measurements and wide CIs (about +-0.06). Paired comparisons within each held-out protein:

| comparison | split | model A | model B | A minus B (95% paired CI) | seed-matched mean +- sd, seeds positive | verdict | BH q |
|---|---|---|---|---|---|---|---|
| T2_agnostic_gnn_vs_agnostic_cnn | C_PP7 | GNN protein-agnostic rank-gauss (primary C/D) | CNN seq+structure, protein-agnostic | +0.012 (-0.003 to +0.027) | +0.016 +- 0.023, 2/3 | not supported | 0.149 |
| T2_agnostic_gnn_vs_agnostic_cnn | C_MS2 | GNN protein-agnostic rank-gauss (primary C/D) | CNN seq+structure, protein-agnostic | +0.015 (-0.003 to +0.033) | +0.018 +- 0.031, 2/3 | not supported | 0.137 |
| T2_agnostic_gnn_vs_agnostic_cnn | C_Qb | GNN protein-agnostic rank-gauss (primary C/D) | CNN seq+structure, protein-agnostic | +0.033 (+0.014 to +0.054) | +0.047 +- 0.011, 3/3 | supported | 0.002 |
| T2_agnostic_gnn_vs_agnostic_cnn | D_PP7 | GNN protein-agnostic rank-gauss (primary C/D) | CNN seq+structure, protein-agnostic | -0.007 (-0.058 to +0.044) | +0.002 +- 0.016, 1/3 | not supported | 0.850 |
| T2_agnostic_gnn_vs_agnostic_cnn | D_MS2 | GNN protein-agnostic rank-gauss (primary C/D) | CNN seq+structure, protein-agnostic | +0.069 (+0.026 to +0.113) | +0.067 +- 0.004, 3/3 | supported | 0.005 |
| T2_agnostic_gnn_vs_agnostic_cnn | D_Qb | GNN protein-agnostic rank-gauss (primary C/D) | CNN seq+structure, protein-agnostic | +0.011 (-0.031 to +0.053) | +0.021 +- 0.034, 2/3 | not supported | 0.662 |
| T3_agnostic_gnn_vs_agnostic_trees | C_PP7 | GNN protein-agnostic rank-gauss (primary C/D) | ExtraTrees, global z (protein-agnostic) | +0.014 (-0.001 to +0.030) | +0.002 +- 0.008, 1/3 | not supported | 0.104 |
| T3_agnostic_gnn_vs_agnostic_trees | C_MS2 | GNN protein-agnostic rank-gauss (primary C/D) | ExtraTrees, global z (protein-agnostic) | +0.019 (+0.002 to +0.037) | +0.002 +- 0.010, 2/3 | suggestive | 0.041 |
| T3_agnostic_gnn_vs_agnostic_trees | C_Qb | GNN protein-agnostic rank-gauss (primary C/D) | ExtraTrees, global z (protein-agnostic) | +0.029 (+0.009 to +0.048) | +0.024 +- 0.010, 3/3 | supported | 0.009 |
| T3_agnostic_gnn_vs_agnostic_trees | D_PP7 | GNN protein-agnostic rank-gauss (primary C/D) | ExtraTrees, global z (protein-agnostic) | -0.037 (-0.097 to +0.022) | -0.045 +- 0.004, 0/3 | not supported | 0.269 |
| T3_agnostic_gnn_vs_agnostic_trees | D_MS2 | GNN protein-agnostic rank-gauss (primary C/D) | ExtraTrees, global z (protein-agnostic) | +0.023 (-0.019 to +0.062) | +0.007 +- 0.009, 2/3 | not supported | 0.349 |
| T3_agnostic_gnn_vs_agnostic_trees | D_Qb | GNN protein-agnostic rank-gauss (primary C/D) | ExtraTrees, global z (protein-agnostic) | +0.013 (-0.028 to +0.057) | +0.004 +- 0.011, 2/3 | not supported | 0.565 |
| R1_agnostic_gnn_vs_ridge | C_PP7 | GNN protein-agnostic rank-gauss (primary C/D) | Ridge (assay-only descriptors) | +0.031 (+0.013 to +0.051) | +0.018 +- 0.008, 3/3 | supported | 0.002 |
| R1_agnostic_gnn_vs_ridge | C_MS2 | GNN protein-agnostic rank-gauss (primary C/D) | Ridge (assay-only descriptors) | +0.032 (+0.014 to +0.052) | +0.015 +- 0.011, 3/3 | supported | 0.002 |
| R1_agnostic_gnn_vs_ridge | C_Qb | GNN protein-agnostic rank-gauss (primary C/D) | Ridge (assay-only descriptors) | +0.033 (+0.012 to +0.055) | +0.028 +- 0.010, 3/3 | supported | 0.004 |
| R1_agnostic_gnn_vs_ridge | D_PP7 | GNN protein-agnostic rank-gauss (primary C/D) | Ridge (assay-only descriptors) | -0.021 (-0.068 to +0.025) | -0.031 +- 0.005, 0/3 | not supported | 0.453 |
| R1_agnostic_gnn_vs_ridge | D_MS2 | GNN protein-agnostic rank-gauss (primary C/D) | Ridge (assay-only descriptors) | +0.035 (-0.007 to +0.077) | +0.017 +- 0.009, 3/3 | not supported | 0.143 |
| R1_agnostic_gnn_vs_ridge | D_Qb | GNN protein-agnostic rank-gauss (primary C/D) | Ridge (assay-only descriptors) | +0.007 (-0.033 to +0.048) | -0.004 +- 0.010, 1/3 | not supported | 0.705 |
| R2_agnostic_gnn_vs_omni_z | C_PP7 | GNN protein-agnostic rank-gauss (primary C/D) | OmniBinder frozen block 10, z | +0.092 (+0.071 to +0.115) | +0.082 +- 0.020, 3/3 | supported | 0.002 |
| R2_agnostic_gnn_vs_omni_z | C_MS2 | GNN protein-agnostic rank-gauss (primary C/D) | OmniBinder frozen block 10, z | +0.102 (+0.078 to +0.125) | +0.089 +- 0.019, 3/3 | supported | 0.002 |
| R2_agnostic_gnn_vs_omni_z | C_Qb | GNN protein-agnostic rank-gauss (primary C/D) | OmniBinder frozen block 10, z | +0.107 (+0.082 to +0.135) | +0.118 +- 0.021, 3/3 | supported | 0.002 |
| R2_agnostic_gnn_vs_omni_z | D_PP7 | GNN protein-agnostic rank-gauss (primary C/D) | OmniBinder frozen block 10, z | +0.003 (-0.071 to +0.079) | +0.001 +- 0.006, 2/3 | not supported | 0.932 |
| R2_agnostic_gnn_vs_omni_z | D_MS2 | GNN protein-agnostic rank-gauss (primary C/D) | OmniBinder frozen block 10, z | +0.094 (+0.039 to +0.146) | +0.080 +- 0.008, 3/3 | supported | 0.004 |
| R2_agnostic_gnn_vs_omni_z | D_Qb | GNN protein-agnostic rank-gauss (primary C/D) | OmniBinder frozen block 10, z | +0.078 (+0.024 to +0.133) | +0.075 +- 0.003, 3/3 | supported | 0.004 |
| R3_agnostic_gnn_vs_coral_best | C_PP7 | GNN protein-agnostic rank-gauss (primary C/D) | CORAL A4 (last 4 RNA blocks), rank-gauss | +0.032 (+0.013 to +0.052) | +0.019 +- 0.008, 3/3 | suggestive | 0.002 |
| R3_agnostic_gnn_vs_coral_best | C_MS2 | GNN protein-agnostic rank-gauss (primary C/D) | CORAL A4 (last 4 RNA blocks), rank-gauss | +0.044 (+0.025 to +0.063) | +0.027 +- 0.011, 3/3 | suggestive | 0.002 |
| R3_agnostic_gnn_vs_coral_best | C_Qb | GNN protein-agnostic rank-gauss (primary C/D) | CORAL A4 (last 4 RNA blocks), rank-gauss | +0.061 (+0.038 to +0.084) | +0.056 +- 0.010, 3/3 | suggestive | 0.002 |
| R3_agnostic_gnn_vs_coral_best | D_PP7 | GNN protein-agnostic rank-gauss (primary C/D) | CORAL A4 (last 4 RNA blocks), rank-gauss | +0.027 (-0.041 to +0.093) | +0.017 +- 0.005, 3/3 | not supported | 0.506 |
| R3_agnostic_gnn_vs_coral_best | D_MS2 | GNN protein-agnostic rank-gauss (primary C/D) | CORAL A4 (last 4 RNA blocks), rank-gauss | +0.135 (+0.077 to +0.193) | +0.118 +- 0.009, 3/3 | suggestive | 0.002 |
| R3_agnostic_gnn_vs_coral_best | D_Qb | GNN protein-agnostic rank-gauss (primary C/D) | CORAL A4 (last 4 RNA blocks), rank-gauss | +0.090 (+0.036 to +0.145) | +0.079 +- 0.010, 3/3 | suggestive | 0.002 |
| T9_pooled_quantile_vs_global_transform_agnostic_gnn | C_PP7 | GNN protein-agnostic rank-gauss (primary C/D) | GNN protein-agnostic, global rank-gauss (control) | +0.043 (+0.026 to +0.060) | +0.030 +- 0.008, 3/3 | suggestive | 0.002 |
| T9_pooled_quantile_vs_global_transform_agnostic_gnn | C_MS2 | GNN protein-agnostic rank-gauss (primary C/D) | GNN protein-agnostic, global rank-gauss (control) | +0.032 (+0.018 to +0.046) | +0.014 +- 0.011, 3/3 | suggestive | 0.002 |
| T9_pooled_quantile_vs_global_transform_agnostic_gnn | C_Qb | GNN protein-agnostic rank-gauss (primary C/D) | GNN protein-agnostic, global rank-gauss (control) | +0.026 (+0.015 to +0.037) | +0.021 +- 0.010, 3/3 | suggestive | 0.002 |
| T9_pooled_quantile_vs_global_transform_agnostic_gnn | D_PP7 | GNN protein-agnostic rank-gauss (primary C/D) | GNN protein-agnostic, global rank-gauss (control) | -0.024 (-0.062 to +0.011) | -0.034 +- 0.005, 0/3 | not supported | 0.239 |
| T9_pooled_quantile_vs_global_transform_agnostic_gnn | D_MS2 | GNN protein-agnostic rank-gauss (primary C/D) | GNN protein-agnostic, global rank-gauss (control) | +0.064 (+0.020 to +0.106) | +0.047 +- 0.009, 3/3 | suggestive | 0.002 |
| T9_pooled_quantile_vs_global_transform_agnostic_gnn | D_Qb | GNN protein-agnostic rank-gauss (primary C/D) | GNN protein-agnostic, global rank-gauss (control) | +0.031 (+0.001 to +0.063) | +0.020 +- 0.010, 3/3 | suggestive | 0.067 |

Reading: the agnostic GNN is at or above ExtraTrees in most folds but the advantage is established only for C_Qb (+0.029, supported) and suggestive for C_MS2 (+0.019, 2 of 3 seeds, q 0.041); it is not established on any D fold (D_PP7 is -0.037, CI -0.097 to +0.022). Against the agnostic CNN it is supported for C_Qb and D_MS2 only. Against ridge it is supported on the three C folds (+0.031 to +0.033) and on no D fold. Omni z heads are clearly lower on C folds and D_MS2, D_Qb. The pooled-quantile back-mapping beats the global transform on 5 of 6 folds (suggestive; the control has one seed) but not D_PP7.

Caveats that apply to every C and D number (audit M1 to M4): validation of C and D contains only development proteins and does not measure unseen-protein transfer; C test shares 80.1% to 80.8% of its RNAs with training rows measured against another protein (M4), so D is the stricter test; B test equals the union of the three D test folds; the recipe was selected while all three proteins' labels were visible on B (the weights are blind, the design was not); three proteins make this a case study per fold, not a statistic over proteins; in all three C folds two clusters (U00207, U00923) have members in both train and validation, exactly 3 edits apart (a minor limitation of C validation, no cluster check exists in `validate.py` for C). Development evidence outside the official protocols: on the B proxy (train on two proteins, score the third on B validation rows) the agnostic GNN reached a mean of about 0.35 (PP7 0.33, MS2 0.33, Qb 0.39), roughly 80% of the in-protein reference of 0.436 (validation).

## 7. CORAL versus OmniBinder

Test macro Spearman (seeds: CORAL A4 has 3 seeds on B and one seed elsewhere; Omni has 3 seeds everywhere).

| protocol | CORAL A4 rank-gauss | Omni block 10 rank-gauss | Omni block 10 z |
|---|---|---|---|
| A | 0.315 (1 seed) | 0.328 +- 0.005 | 0.316 +- 0.012 |
| B | 0.277 +- 0.007 | 0.286 +- 0.012 | 0.272 +- 0.005 |
| E | 0.251 (1 seed) | 0.274 +- 0.010 | 0.256 +- 0.007 |
| C mean of 3 folds | 0.327 (1 seed; pooled-quantile fallback) | not valid for unseen protein | 0.265 +- 0.012 |
| D mean of 3 folds | 0.252 (1 seed) | not valid for unseen protein | 0.271 +- 0.002 |

Validation on B: Omni 0.323 (rank-gauss), 0.312 (z); CORAL A4 0.306. No paired bootstrap between CORAL and Omni was run, and the seed-averaged CIs on B overlap (CORAL 0.288, 0.247 to 0.332; Omni 0.297, 0.259 to 0.335). The ordering flips between protocols (Omni ahead on A, B, E; CORAL ahead on C, behind on D). The defensible statement is that both are far below the data-trained GNN (locked GNN minus Omni rank-gauss on B +0.109, CI 0.077 to 0.144; minus CORAL +0.119, CI 0.081 to 0.158; supported) and that CORAL and Omni are not separable here. Omni z heads on C and D have extreme R2 (down to -40) because the Omni head output is not calibrated for an unseen protein.

## 8. Frozen versus intermediate representations (validation, split B)

Test was run only for the best configuration of each model, so this comparison is validation evidence (`INTERPRETABILITY/final/results/qc_evidence_table.csv`). Macro Spearman: CORAL final pooler 0.170 (1 seed), frozen intermediate stage-1 0.287 +- 0.011 (3 seeds); Omni final first token 0.268, frozen block 10 0.312 (3 seeds). Intermediate layers beat final-layer pooling for both models by about 0.04 to 0.12. Both remain far below the GNN (0.443 matched, 0.458 locked recipe).

## 9. Shallow versus deeper adaptation (validation, split B)

CORAL adapting the last 4 RNA blocks: macro 0.299 +- 0.014 against frozen intermediate 0.287 +- 0.011, a gain of +0.012 +- 0.011 (3 of 3 seeds positive, at seed-sd level); with rank-gauss 0.306 against 0.279. Omni block 12 adaptation against a matched lr-0 control: +0.004 +- 0.009 (2 seeds); rank-gauss -0.005 (1 seed); adapting 2 or 4 blocks and LoRA were at or below the control (LoRA -0.033, 1 seed). The adaptation sweep for Omni is thin (one extraction depth, one learning rate for full fine-tuning, one LoRA setting, 1 to 2 seeds, six aborted runs): "no gain from adaptation" holds for the tested settings only and is not evidence that deeper or longer adaptation cannot help.

## 10. With versus without the GNN (test, split B)

| comparison | difference in macro Spearman (95% CI) | seed-matched mean +- sd, seeds positive | verdict |
|---|---|---|---|
| GNN+CORAL (frozen, gated) minus its base rel GNN | -0.067 (-0.099 to -0.034) | -0.080 +- 0.023, 0/3 | supported (harmful) |
| GNN+CORAL minus locked GNN | -0.058 (-0.088 to -0.026) | -0.073 +- 0.009, 0/3 | supported (harmful) |
| GNN+Omni (frozen block 10, gated) minus its base rel GNN | -0.012 (-0.031 to +0.006) | -0.027 +- 0.005, 0/3 | not supported (CI includes zero) |
| GNN+Omni minus locked GNN | -0.004 (-0.026 to +0.017) | -0.019 +- 0.014, 0/3 | not supported |

Validation showed the same sign in every seed (GNN 0.443; Omni concat 0.405, gated 0.410; CORAL 0.348). On test the Omni hybrid shrinks to a difference that cannot be distinguished from zero at the seed-averaged level although every seed pair is negative. The hybrids were built on the rel architecture without row scalars; their variant (gated) was chosen on B validation. Conclusion: adding these frozen features did not help, and the CORAL features hurt.

## 11. Backbone-only versus backbone plus base-pair GNN (test)

Independently retrained matched pair (rel architecture, mean pooling, protein id at node and head, z target, three seeds), differing only in the edge set:

| split | backbone+base-pair minus backbone-only (95% CI) | seed-matched mean +- sd, seeds positive | verdict |
|---|---|---|---|
| A | +0.020 (+0.004 to +0.036) | +0.019 +- 0.012, 3/3 | supported |
| B | +0.002 (-0.015 to +0.018) | +0.013 +- 0.021, 2/3 | not supported |
| E | +0.047 (+0.026 to +0.068) | +0.040 +- 0.017, 3/3 | supported |

Base-pair edges give only a small average benefit and it is configuration dependent: supported on A and E, not on B. Validation evidence points the same way (paired change +0.003 to +0.010 across six architectures, mean +0.0045; +0.018 to +0.028 when the protein id enters at the head; +0.001 for the protein-agnostic variant; the interaction is suggestive at the level of one to two seed sd). A single no-edge control (nucleotide and position embeddings only, validation, one seed) was 0.068 below its same-seed backbone model, so local backbone context matters; no no-edge retraining exists for the locked rank-gauss recipe. Inference-time masking is a different quantity: zeroing pair edges on the trained rank-gauss models drops validation macro Spearman from 0.442 to 0.210 (backbone edges 0.321, all edges 0.134) although retraining without pair edges costs at most about 0.03, so the information is largely recoverable from sequence and backbone context.

## 12. Classical machine learning versus deep learning (test)

| comparison | split | difference (95% CI) | verdict |
|---|---|---|---|
| locked GNN minus CNN (separate rank-gauss) | A, B, E | +0.055 (0.034 to 0.076), +0.063 (0.035 to 0.090), +0.062 (0.038 to 0.087) | supported, supported, supported |
| locked GNN minus ExtraTrees rank-gauss | A, B, E | +0.029 (0.008 to 0.050), +0.030 (0.004 to 0.055), +0.063 (0.040 to 0.087) | supported, supported (q 0.048), supported |
| locked GNN minus LightGBM (data-only arm of the affinity pair, seeds 42 and 123 paired) | B | +0.046 (0.020 to 0.075) | supported |
| locked GNN minus ridge | A, B, E | +0.112, +0.064, +0.124 (CIs 0.034 to 0.152) | supported |
| agnostic GNN minus agnostic CNN | C, D folds | see section 6.2 | supported on C_Qb and D_MS2 only |
| agnostic GNN minus agnostic ExtraTrees | C, D folds | see section 6.2 | supported C_Qb, suggestive C_MS2, others not supported |

The CNN is not above the trees on test: ExtraTrees rank-gauss 0.376 against CNN 0.315 (seed-averaged 0.377 against 0.344) on B, and equal on E (0.352 and 0.353 seed-averaged). The earlier ordering "GNN above CNN above trees" came from validation and does not hold for the CNN on test. The GNN-versus-tree gap on B (+0.030, CI lower bound +0.004) is real but small; classical models with rank-gauss targets are competitive.

## 13. External biological information: what was tested, results, explanations

### 13.1 What was tested

Frozen and adapted CORAL (final pooler, frozen intermediate, last-4-block adaptation); frozen and adapted OmniBinder (final token, intermediate blocks, block-12 adaptation, multi-block adaptation, LoRA); GNN hybrids with frozen CORAL or Omni features (concat and gated); Omni PCA features added to trees; one external affinity library (Buenrostro 2014, MS2, 129,248 variants, strict overlap removal on B); ViennaRNA thermodynamic features; cross-family blends (mean and ridge stack). Everything else (fine-tuning on affinity data, larger LoRA sweeps, affinity data for PP7 or Qb, unpooled token features, other pretrained models, stronger regularisation of the projection) was not run.

### 13.2 Results

| test or validation | item | result | label |
|---|---|---|---|
| test, B | CORAL A4 and Omni block 10 alone | 0.277 and 0.286 against GNN 0.397 | supported (section 7) |
| test, B | GNN+CORAL, GNN+Omni | -0.067 and -0.012 against the base GNN | supported / not supported |
| test, B | external MS2 affinity, data-only versus enhanced trees (matched pair, 3 seeds, strict removal) | +0.005 (-0.001 to +0.011); ExtraTrees arm +0.000 (-0.005 to +0.005); LightGBM arm +0.002 (-0.007 to +0.011) | not supported |
| validation, B | ViennaRNA features | +0.005 (0.414 against 0.409; 2 of 3 seeds positive) | not significant; not run on test |
| validation, B | cross-family blend | mean 0.424, ridge stack 0.437, both below the GNN | not run on test |
| validation, B | Omni PCA-16 or 64 added to trees | -0.004 to -0.017 (1 seed) | no gain |
| validation, B proxy | Omni protein tokens, AA composition for an unseen protein | no gain; Omni tokens collapse on Qb | no gain |

Conclusion, restricted to what was tested: none of these information sources gave a reliable improvement over the data-trained models, and two of them (CORAL features in a GNN) reduced performance. This does not show that external information is useless in general.

### 13.3 Explanations: demonstrated versus hypothesis

Demonstrated by experiments in this repository (validation unless noted):
- Weak original representations: final-layer pooled features are the weakest (CORAL 0.170, Omni 0.268).
- No reliable adaptation gain at the tested settings (section 9).
- Harm when frozen features are added to the GNN (all seeds on validation; CORAL also on test).
- Less within-protein linear information than the raw sequence: ridge probes with grouped CV give within-protein macro Spearman 0.28 for Omni RNA-mean and 9216-d sets, 0.33 for one-hot sequence, 0.36 to 0.39 for the GNN pooled vector; removing the per-protein feature mean leaves Omni unchanged (0.284 to 0.269).
- Strong protein-offset content in Omni features (protein identity decodable with accuracy 1.00; 54% of feature variance in the 9216-d set).
- Low overlap and censoring of the external library: 95.8% of its labels sit at the detection floor, only 293 of 8,526 MS2 rows are exact matches, 21% of MS2 train and validation rows are 19 nt and 78% are 8 or more edits from the wild type.
- Disagreement with the assay on identical sequences: external -dG against rscore on exact-match rows, Spearman MS2 -0.04 (95% CI -0.17 to +0.10, n = 234), PP7 -0.08 (n = 248), Qb +0.01 (n = 220).

Hypotheses (plausible, not isolated by any experiment): overfitting of the 3,072 to 9,216-dimensional projection on about 16k rows; binding affinity versus cellular reporter assay mismatch as the cause of the disagreement; short RNAs and distribution differences with the pretraining data; local wild-type landscape of the affinity library versus distant variants; pooling losing information (unpooled features not tested); between-protein calibration versus within-protein ranking (not reproduced by the linear probe, so it remains an interpretation); pretraining corpora overlapping this assay (cannot be audited).

## 14. Cross-assay findings

The external MS2 affinity library and the hackathon reporter assay measure different things. Evidence: the near-wild-type window shows a correlation of 0.30 (n = 74, Hamming 6 or less) but -0.08 over all windowed rows; on exact-match sequences the correlation is about zero (section 13.3); after strict overlap removal (4,108 of 129,248 external sequences within 2 edits of any validation or test RNA were removed for B; zero validation or test sequences remain within 2 edits or share a 19-mer) the affinity feature gave no gain on B validation (0.409 against 0.409, three seeds) or test (section 13.2). The strict removal was run for B only, so the matched pair is valid only on B. The gap between binding affinity and cellular rscore is a hypothesis for the null result, not a demonstrated cause.

## 15. Interpretability and biology (descriptive, no causal claims; validation, B, unless stated)

- Why per-protein rank-gauss helps (matched rel pair, three seeds): the rscore distribution has a heavy negative tail (skew -4.4, -2.2, -2.3 for PP7, MS2, Qb; 6.1% of training rows below -50); those rows hold 77% of squared deviation under the global-z target but only about 21% under rank-gauss. It is not scale equalisation: per-protein z with the tail kept gives 0.3978 against global z 0.3975 and rank-gauss 0.4427. Gains concentrate at the top of each protein's range (AUROC for the true top 10%: 0.585 to 0.648). Rank-gauss does not remove measurement noise (no noise estimate was altered), and the objective-alignment explanation (equal weight per rank resembles Spearman) is a hypothesis.
- Why the GNN works: local backbone context (no-edge control 0.068 lower), small and conditional base-pair benefit (section 11), protein identity acts mostly as an offset (permutation drop 0.02 to 0.06) with a small protein-specific refinement (about +0.02 with base-pair edges), row scalars add +0.009 (3 of 3 seeds). Ablations that retrain are distinguished from inference-time masking (section 11).
- Nucleotide and region sensitivity (single-nucleotide masking): largest at the 5' overhang (0.15 to 0.17), then stem without bulge, hairpin loop and 3' overhang (0.11 to 0.14), bulge or internal loop lowest (0.07 to 0.08) per nucleotide masked; ordering depends on the measure (region-length-normalised sensitivity puts the bulge second). Tree and GNN agree at region level (rank correlation 0.75 to 0.79) and weakly per position.
- Shared recognition across proteins: SHAP importance profiles correlate 0.97 to 0.99 across proteins; a descriptor model trained on one protein transfers to another at Spearman 0.28 to 0.34 (0.34 to 0.46 within protein).
- Folding energy and stable folds: lower mfe, higher predicted rscore (raw Spearman -0.35, -0.27, -0.23 for PP7, MS2, Qb) but models fail on the most stable folds (mfe below -10: Spearman about 0 to 0.2).
- Strong binders: recall of the true top 10% inside the predicted top 10% is 0.38 (PP7), 0.18 (MS2), 0.18 (Qb) against 0.10 by chance; within-top-10% Spearman 0.14, 0.00, -0.17; loss changes did not fix this.
- Protein-dependent reliability: replicate agreement differs by protein and method (section 21).
- Distance to training: macro Spearman falls from 0.532 at 3 edits to 0.404 at 5 edits and 0.393 at 6 or more (validation, locked recipe, seed-averaged; CIs wide beyond 4 edits; confounded with length and mfe). Only 3 to 7 edits are observed in B.
- Novel RNA folds have not been independently evaluated. In B, 97.76% of validation sequences and 96.31% of test sequences share an exact dot-bracket structure with some training sequence (sequence level, `Splitdata/SPLIT_AND_LEAKAGE_GUIDE.md`; at row level 97.7% of 3,507 validation rows and 96.6% of 3,434 test rows, computed read-only from the manifest and the sequence table, labels not read). On validation, rows with an unseen fold (n = 80) scored macro 0.393 against 0.469 on seen-fold rows; on test 116 rows (44 distinct unseen folds) exist; no performance analysis of those rows was run for this report. Fold-level generalisation was not tested by the v1 split.

## 16. Scientific insights

1. Target handling, not outside information, produced the largest reliable gain of the project: per-protein rank-gauss lifts ranking on A and B (supported), but not absolute error.
2. A structure-aware GNN with protein conditioning after pooling beats a CNN and rank-gauss trees on A, B and E (supported), by 0.03 to 0.06.
3. The reliable gains from ensembling (seeds, architectures) are as large as many architectural differences: 4-architecture ensemble +0.021 over a single locked seed on B.
4. Frozen pretrained RNA-protein models do not help in this assay and can hurt when fused (CORAL), within the settings tested.
5. A shared RNA scoring axis across the three proteins exists, so a protein-agnostic model transfers partially to an unseen protein (C 0.361, D 0.323 within-protein Spearman), but the absolute scale of an unseen protein cannot be recovered (negative R2).
6. Validation scores overstate test performance for the most selected models; the honest estimate on B is about 0.40 for a single locked model and about 0.42 for the 4-architecture ensemble.

## 17. Ablations with paired CIs and verdict labels (test)

Differences are A minus B on the primary metric; values in the A and B columns are macro Spearman of seed-averaged predictions (or of the ensemble). "Seed-matched" are point differences per seed pair (no resampling): seed variation is reported separately from finite-test-set uncertainty. The 70 comparison-by-split units are listed in the appendix (section 26). Of 70 units, 34 are supported, 15 suggestive and 21 not supported; BH q < 0.05 for 45. Supported or suggestive units with q at or above 0.05: T1 A (q 0.050) and B (0.060), T8c (0.051), T9 D_Qb (0.067). Bonferroni at 0.05/70 is below the resolution of 2,000 draws, so verdicts are uncorrected 95% intervals.

### 17.1 Key comparisons requested in the final-phase plan

| comparison | split | model A | model B | A minus B (95% paired CI) | seed-matched mean +- sd, seeds positive | verdict | BH q |
|---|---|---|---|---|---|---|---|
| T1_rankgauss_vs_original_target_rel_big | A | GNN rel big, rank-gauss | GNN rel big, z target | +0.019 (+0.002 to +0.037) | +0.021 +- 0.009, 3/3 | supported | 0.050 |
| T1_rankgauss_vs_original_target_rel_big | B | GNN rel big, rank-gauss | GNN rel big, z target | +0.024 (+0.001 to +0.046) | +0.036 +- 0.006, 3/3 | supported | 0.060 |
| T1_rankgauss_vs_original_target_rel_big | E | GNN rel big, rank-gauss | GNN rel big, z target | +0.015 (-0.008 to +0.038) | +0.014 +- 0.010, 3/3 | not supported | 0.244 |
| T2_locked_gnn_vs_cnn | A | GNN locked sage_big_rg_scal | CNN seq+structure, separate heads, rank-gauss | +0.055 (+0.034 to +0.076) | +0.066 +- 0.013, 3/3 | supported | 0.002 |
| T2_locked_gnn_vs_cnn | B | GNN locked sage_big_rg_scal | CNN seq+structure, separate heads, rank-gauss | +0.063 (+0.035 to +0.090) | +0.082 +- 0.013, 3/3 | supported | 0.002 |
| T2_locked_gnn_vs_cnn | E | GNN locked sage_big_rg_scal | CNN seq+structure, separate heads, rank-gauss | +0.062 (+0.038 to +0.087) | +0.064 +- 0.022, 3/3 | supported | 0.002 |
| T3a_locked_gnn_vs_extratrees_rankgauss | A | GNN locked sage_big_rg_scal | ExtraTrees, per-protein rank-gauss | +0.029 (+0.008 to +0.050) | +0.022 +- 0.005, 3/3 | supported | 0.012 |
| T3a_locked_gnn_vs_extratrees_rankgauss | B | GNN locked sage_big_rg_scal | ExtraTrees, per-protein rank-gauss | +0.030 (+0.004 to +0.055) | +0.021 +- 0.015, 3/3 | supported | 0.048 |
| T3a_locked_gnn_vs_extratrees_rankgauss | E | GNN locked sage_big_rg_scal | ExtraTrees, per-protein rank-gauss | +0.063 (+0.040 to +0.087) | +0.042 +- 0.016, 3/3 | supported | 0.002 |
| T4_backbone_plus_basepair_vs_backbone_only | A | GNN backbone+base-pair (rel, mean pool) | GNN backbone-only (rel, mean pool) | +0.020 (+0.004 to +0.036) | +0.019 +- 0.012, 3/3 | supported | 0.031 |
| T4_backbone_plus_basepair_vs_backbone_only | B | GNN backbone+base-pair (rel, mean pool) | GNN backbone-only (rel, mean pool) | +0.002 (-0.015 to +0.018) | +0.013 +- 0.021, 2/3 | not supported | 0.860 |
| T4_backbone_plus_basepair_vs_backbone_only | E | GNN backbone+base-pair (rel, mean pool) | GNN backbone-only (rel, mean pool) | +0.047 (+0.026 to +0.068) | +0.040 +- 0.017, 3/3 | supported | 0.002 |
| T5_gnn_coral_vs_gnn | B | GNN + frozen CORAL (gated) | GNN rel big, rank-gauss | -0.067 (-0.099 to -0.034) | -0.080 +- 0.023, 0/3 | supported | 0.002 |
| T6_gnn_omni_vs_gnn | B | GNN + frozen Omni (gated) | GNN rel big, rank-gauss | -0.012 (-0.031 to +0.006) | -0.027 +- 0.005, 0/3 | not supported | 0.230 |
| T7_ext_affinity_vs_data_only | B | Trees + external MS2 affinity | Trees, data only (external-affinity pair) | +0.005 (-0.001 to +0.011) | +0.003 +- 0.014, 1/3 | not supported | 0.172 |
| T8a_3seed_ensemble_vs_single_seed | A | Locked GNN, 3-seed ensemble | GNN locked sage_big_rg_scal | +0.009 (+0.005 to +0.012) | +0.009 +- 0.005, 3/3 | supported | 0.002 |
| T8a_3seed_ensemble_vs_single_seed | B | Locked GNN, 3-seed ensemble | GNN locked sage_big_rg_scal | +0.010 (+0.004 to +0.016) | +0.010 +- 0.012, 2/3 | suggestive | 0.002 |
| T8a_3seed_ensemble_vs_single_seed | E | Locked GNN, 3-seed ensemble | GNN locked sage_big_rg_scal | +0.023 (+0.016 to +0.031) | +0.023 +- 0.014, 3/3 | supported | 0.002 |
| T8b_4arch_ensemble_vs_single_seed | B | Locked GNN ensemble, 4 architectures x 3 seeds | GNN locked sage_big_rg_scal | +0.021 (+0.011 to +0.031) | +0.021 +- 0.012, 3/3 | supported | 0.002 |
| T8c_4arch_ensemble_vs_3seed_ensemble | B | Locked GNN ensemble, 4 architectures x 3 seeds | Locked GNN, 3-seed ensemble | +0.011 (+0.001 to +0.022) | +0.011 +- n/a, 1/1 | suggestive | 0.051 |

Notes: T1 uses the rel architecture (no z-target version of the locked recipe exists); T2, T3 compare architectures, not parameter-matched models; T5 and T6 use the rel hybrids; T7 predictions are on the rscore scale (verified), the pair has seeds 42, 123, 7; T8 pairs are not independent because an ensemble contains the single seed.

### 17.2 Rank-gauss: ranking versus absolute accuracy

Matched pair (rel big, protein-id head, three seeds): ranking improves, absolute error does not.

| split | metric | rank-gauss | original target | difference (95% CI) | seeds positive | verdict | favours |
|---|---|---|---|---|---|---|---|
| A | pooled_spearman | 0.518 | 0.489 | +0.029 (+0.012 to +0.045) | 3/3 | supported | A |
| A | pearson | 0.545 | 0.551 | -0.005 (-0.029 to +0.020) | 1/3 | not supported | none |
| A | r2 | 0.283 | 0.297 | -0.014 (-0.044 to +0.017) | 0/3 | not supported | none |
| A | mae | 8.749 | 8.843 | -0.094 (-0.295 to +0.110) | 1/3 | not supported | none |
| A | rmse | 19.246 | 19.057 | +0.189 (-0.225 to +0.595) | 3/3 | not supported | none |
| B | pooled_spearman | 0.501 | 0.442 | +0.059 (+0.038 to +0.080) | 3/3 | supported | A |
| B | pearson | 0.503 | 0.472 | +0.031 (+0.002 to +0.058) | 2/3 | suggestive | A |
| B | r2 | 0.230 | 0.211 | +0.019 (-0.010 to +0.047) | 2/3 | not supported | none |
| B | mae | 8.525 | 8.950 | -0.425 (-0.591 to -0.254) | 1/3 | suggestive | A |
| B | rmse | 19.764 | 20.008 | -0.244 (-0.620 to +0.129) | 1/3 | not supported | none |
| E | pooled_spearman | 0.461 | 0.437 | +0.024 (+0.001 to +0.046) | 2/3 | suggestive | A |
| E | pearson | 0.440 | 0.446 | -0.006 (-0.034 to +0.019) | 1/3 | not supported | none |
| E | r2 | 0.152 | 0.184 | -0.031 (-0.058 to -0.005) | 0/3 | supported | B |
| E | mae | 8.588 | 8.838 | -0.250 (-0.411 to -0.092) | 0/3 | supported | A |
| E | rmse | 19.912 | 19.544 | +0.369 (+0.065 to +0.678) | 3/3 | supported | B |

Summary: macro Spearman +0.019 (A, supported), +0.024 (B, supported), +0.015 (E, not supported); pooled Spearman supported on A and B. Original-scale RMSE and R2 get worse on A (RMSE +0.189, R2 -0.014; CIs include zero) and significantly worse on E (RMSE +0.369, CI +0.065 to +0.678; R2 -0.031, CI -0.058 to -0.005); on B the point estimates are slightly better and not distinguishable. On validation (B, bootstrap on mean predictions) RMSE was worse by +0.32 (CI -0.06 to +0.70) and R2 worse in 3 of 3 seeds; both models predict the rows below -50 far too high. Ranking and absolute accuracy are separate. For held-out proteins (C, D) R2 is negative on about half of the folds and on average for the agnostic GNN and for trees: the unseen-protein scale is not identifiable.

### 17.3 Reference comparisons (locked or agnostic GNN against baselines)

| comparison | split | model A | model B | A minus B (95% paired CI) | seed-matched mean +- sd, seeds positive | verdict | BH q |
|---|---|---|---|---|---|---|---|
| T3b_locked_gnn_vs_lightgbm_rankgauss_tlbaseline | B | GNN locked sage_big_rg_scal | LightGBM data only | +0.046 (+0.020 to +0.075) | +0.047 +- 0.006, 2/2 | supported | 0.002 |
| T5b_gnn_coral_vs_locked_gnn | B | GNN + frozen CORAL (gated) | GNN locked sage_big_rg_scal | -0.058 (-0.088 to -0.026) | -0.073 +- 0.009, 0/3 | supported | 0.002 |
| T6b_gnn_omni_vs_locked_gnn | B | GNN + frozen Omni (gated) | GNN locked sage_big_rg_scal | -0.004 (-0.026 to +0.017) | -0.019 +- 0.014, 0/3 | not supported | 0.775 |
| T7_ext_affinity_vs_data_only_extratrees | B | ExtraTrees + external affinity | ExtraTrees data only | +0.000 (-0.005 to +0.005) | -0.000 +- 0.003, 1/3 | not supported | 0.989 |
| T7_ext_affinity_vs_data_only_lightgbm | B | LightGBM + external affinity | LightGBM data only | +0.002 (-0.007 to +0.011) | +0.001 +- 0.004, 1/3 | not supported | 0.752 |
| R1_locked_gnn_vs_ridge | A | GNN locked sage_big_rg_scal | Ridge (assay-only descriptors) | +0.112 (+0.087 to +0.137) | +0.103 +- 0.005, 3/3 | supported | 0.002 |
| R1_locked_gnn_vs_ridge | B | GNN locked sage_big_rg_scal | Ridge (assay-only descriptors) | +0.064 (+0.034 to +0.094) | +0.054 +- 0.012, 3/3 | supported | 0.002 |
| R1_locked_gnn_vs_ridge | E | GNN locked sage_big_rg_scal | Ridge (assay-only descriptors) | +0.124 (+0.094 to +0.152) | +0.101 +- 0.014, 3/3 | supported | 0.002 |
| R2_locked_gnn_vs_omni_rankgauss | A | GNN locked sage_big_rg_scal | OmniBinder frozen block 10, rank-gauss | +0.112 (+0.086 to +0.140) | +0.113 +- 0.011, 3/3 | supported | 0.002 |
| R2_locked_gnn_vs_omni_rankgauss | B | GNN locked sage_big_rg_scal | OmniBinder frozen block 10, rank-gauss | +0.109 (+0.077 to +0.144) | +0.111 +- 0.019, 3/3 | supported | 0.002 |
| R2_locked_gnn_vs_omni_rankgauss | E | GNN locked sage_big_rg_scal | OmniBinder frozen block 10, rank-gauss | +0.130 (+0.099 to +0.158) | +0.118 +- 0.004, 3/3 | supported | 0.002 |
| R3_locked_gnn_vs_coral_best | A | GNN locked sage_big_rg_scal | CORAL A4 (last 4 RNA blocks), rank-gauss | +0.135 (+0.103 to +0.165) | +0.126 +- 0.005, 3/3 | suggestive | 0.002 |
| R3_locked_gnn_vs_coral_best | B | GNN locked sage_big_rg_scal | CORAL A4 (last 4 RNA blocks), rank-gauss | +0.119 (+0.081 to +0.158) | +0.120 +- 0.007, 3/3 | supported | 0.002 |
| R3_locked_gnn_vs_coral_best | E | GNN locked sage_big_rg_scal | CORAL A4 (last 4 RNA blocks), rank-gauss | +0.164 (+0.132 to +0.198) | +0.141 +- 0.014, 3/3 | suggestive | 0.002 |

## 18. Limitations

See `limitations.md` for each limitation with evidence and implication. Main ones: M1 to M4 of the audit; shared validation sets; test-set exposure across protocols; single-seed items; protein-agnostic constraint for C and D; thin Omni adaptation sweep; replicate analysis; B-only comparisons; E has no buffer; B does not test novel folds.

## 19. Next research hypotheses

1. A fold-novel split (needs approval; the v1 split cannot test it): do GNN advantages persist when 96% of test folds are not seen in training?
2. Stronger regularised low-dimensional pretrained branches or unpooled token features, to test the projection-overfitting hypothesis.
3. Fine-tuning on affinity data directly, and matched-assay external data for PP7 and Qb.
4. Ranking losses restricted to the top binders (tail-weighted loss raised within-top Spearman from 0.033 to 0.087 on validation at a cost of 0.019 macro).
5. Calibration of unseen-protein scores from a few labelled measurements (not allowed in the present protocols, therefore a different benchmark).
6. A wider Omni adaptation sweep (learning rates, ranks, depths, seeds).
7. Replicate-aware noise modelling with more repeated measurements.

## 20. Exact reproducibility commands

Environment: `PY=/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python`; repository root `/home/ec2-user/SageMaker/finalRUN`.

Splits (frozen; verification only):
```
cd /home/ec2-user/SageMaker/finalRUN
$PY code/splitting/validate.py
```
Leakage audit:
```
cd MODEL/FINAL_EVALUATION/audit
for s in check1_split_integrity check2_contamination check3_run_dir_consistency check4_rank_gauss check5a_scalar_provenance check5b_existing_cd_checkpoints check5c_leak_invariance check5d_compile_agnostic check6_external_overlap check7_replicates check8_seeds check8b_ensemble_recompute; do $PY $s.py; done
```
Locked GNN (one split, one seed; repeat for B A E D_* C_* and seeds 42 123 2026):
```
cd /home/ec2-user/SageMaker/finalRUN
$PY MODEL/GNN/sweep.py --name sage_big_rg_scal --split B --seed 42 --force
```
Protein-agnostic GNN for C and D (one fold, one seed):
```
$PY MODEL/GNN/protein_agnostic_cd/agnostic_cd.py --name agnostic_rg_unseen_pooled --split C_PP7 --seed 42 --force
$PY MODEL/GNN/protein_agnostic_cd/predict_rows.py --name agnostic_rg_unseen_pooled --split C_PP7 --seed 42 --partition val --out /tmp/p.csv
```
Locked final evaluation (manifest already locked; do not rebuild it):
```
cd MODEL/FINAL_EVALUATION/code
$PY run_gnn_family.py --model all ; $PY run_omni.py ; $PY run_classical.py --model all ; $PY run_tl.py
for sd in 42 123 2026; do $PY run_coral.py --split B --seed $sd; done
for s in A E C_PP7 C_MS2 C_Qb D_PP7 D_MS2 D_Qb; do $PY run_coral.py --split $s --seed 42; done
$PY make_ensembles.py ; $PY compute_metrics.py ; $PY ablations.py ; $PY register_final.py
```
Statistical analysis on the locked predictions:
```
cd MODEL/STATISTICAL_ANALYSIS
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
$PY run_test_analysis.py --stage comparisons --group cluster_id
$PY run_test_analysis.py --stage comparisons --group sequence_id
$PY run_test_analysis.py --stage models --group cluster_id
$PY run_test_analysis.py --stage models --group sequence_id
$PY run_test_analysis.py --stage merge
$PY finalize_test_outputs.py
$PY check_final_metrics.py results_test
```
Metric recomputation check: 4,104 values recomputed from the prediction files, 0 mismatches above 1e-6. Interpretability: commands in `MODEL/INTERPRETABILITY/final/README.md`. Presentation figures: `MODEL/PRESENTATION/figures/FIGURE_INDEX.md`. Per-experiment commands: each experiment folder's `README.md` or `repro.sh`.

## 21. Replicate reliability

55 (sequence, protein) groups, 155 measurements, from only 24 distinct sequences (46 groups with 2 measurements, 9 groups with 6 to 8 measurements holding 63 measurements); the groups equal the `replicate_group` column. Bootstrap 95% CIs over groups (2,000 draws); `STATISTICAL_ANALYSIS/results/replicate_reliability*.csv`.

| subset | first two measurements | random single pair | all within-group pairs (symmetrised) | leave-one-out vs mean of others |
|---|---|---|---|---|
| all (55 groups) | 0.664 (0.42 to 0.83) | 0.465 (0.19 to 0.70) | 0.786 (0.44 to 0.85) | 0.636 (0.34 to 0.79) |
| PP7 (19) | 0.674 | 0.353 (-0.14 to 0.68) | 0.685 (-0.04 to 0.76) | 0.544 (-0.05 to 0.71) |
| MS2 (20) | 0.863 | 0.733 (0.34 to 0.92) | 0.546 (-0.02 to 0.83) | 0.718 (0.31 to 0.89) |
| Qb (16) | 0.424 | 0.247 (-0.38 to 0.73) | 0.486 (-0.11 to 0.66) | 0.360 (-0.27 to 0.63) |
| groups of 2 only (46) | 0.578 | 0.368 | 0.361 | 0.361 |
| groups of 6 to 8 only (9) | 0.900 | 0.834 | 0.851 | 0.882 |

Agreement is method dependent (0.47 to 0.79 pooled) and dominated by the nine large groups. It is an indicative reliability measure, not a mathematical upper bound on model performance: the 24 sequences are wild types, literature variants and controls with a different value distribution, pooled values mix proteins, and per-protein CIs are very wide. The earlier statement that Qb sits at its noise ceiling is not supported. `docs/README.md` quotes rho 0.757, which is a clipped Pearson correlation; the Spearman of the first two measurements is 0.664.

## 22. Seeds: what is 3-seed, single-seed, or an ensemble

From `final_seed_reconciliation.csv`. 3 seeds (42, 123, 2026) on A, B, E: ExtraTrees rank-gauss, CNN separate rank-gauss, GNN backbone-only, GNN backbone+base-pair, rel big z, rel big rank-gauss, locked sage_big_rg_scal, Omni z and rank-gauss. 3 seeds on B only: gat, gine and rel `big_rg_scal`, GNN+Omni and GNN+CORAL hybrids, CORAL A4, and the external-affinity pair (seeds 42, 123, 7). 3 seeds on all six C and D folds: protein-agnostic GNN (primary), agnostic CNN, agnostic ExtraTrees, Omni z. Single seed (42): ridge (deterministic), global-transform agnostic GNN control, CORAL A4 on A, E and the six C and D folds. Ensembles (equal-weight mean of member predictions, no fitted weights, members and the 4-architecture combination chosen on B validation): 3-seed locked ensemble on A, B, E; 4-architecture x 3-seed ensemble on B only. Comparisons that use a one-seed reference are broadcast against the three seeds of the other model and capped at suggestive.

## 23. Audit summary

PASS WITH LIMITATIONS (`leakage_audit.md`). Passed: split hashes and `validate.py` 166/166; identical sequences, replicate groups and sequence-protein pairs never straddle partitions (A, B, D, E; C train/val); B minimum edit distance 3 for val-train, test-train, val-test; no training script reads excluded or test rows; all learned preprocessing fitted on training rows; early stopping on validation only; no cross-split checkpoint reuse; no target-derived inputs. Corrected: C1 (protein-id GNN on held-out protein) by the protein-agnostic models. Limitations M1 to M4 and m1 to m5 are in `limitations.md`.

## 24. S3 locations

Bucket `s3://interfacehack-a51-905180523122-us-west-2/`, prefix `finalRUN/`. Verified listing summary and key URIs are recorded in `MODEL/RESULTS/s3_artifacts_manifest.json`. Key locations: `finalRUN/MODEL/RESULTS/` (reports, tables, manifest), `finalRUN/MODEL/FINAL_EVALUATION/` (predictions, run log, retrained checkpoints, audit), `finalRUN/MODEL/STATISTICAL_ANALYSIS/`, `finalRUN/MODEL/INTERPRETABILITY/`, `finalRUN/MODEL/PRESENTATION/`, `finalRUN/MODEL/GNN/` (including the locked checkpoints under `ensemble_diversity/sage_big_rg_scal/` and `protein_agnostic_cd/`), `finalRUN/Splitdata/`. Archive status at the time of writing: Verified on 2026-12-02 with `aws s3 ls --recursive --summarize` and `aws s3 sync --dryrun`: 5735 objects, 0.89 GB in the listed MODEL families; no pending uploads for FINAL_EVALUATION (predictions, retrained checkpoints, audit), STATISTICAL_ANALYSIS, INTERPRETABILITY, PRESENTATION and GNN/protein_agnostic_cd (30 checkpoints); 27 locked sage_big_rg_scal checkpoints present; all final report files uploaded and sizes compared with the local copies. Known differences: the S3 copy of experiment_registry.csv is older than the local one (registry is still being written by the evaluation tooling) and four README.md files under GNN/ensemble_diversity differ from local. This manifest was listed before it was itself uploaded, so counts exclude its own update.

## 25. Errata (conflicts between older text and the test files, audit or split guide)

Where text conflicts, the test CSVs, the audit and `Splitdata/SPLIT_AND_LEAKAGE_GUIDE.md` are authoritative.

1. `RESULTS/RESEARCH_REPORT.md` header and sections 1 to 10, `GNN/LOCKED_CONFIG.md` ("test partitions were not touched"), `FINDINGS.md` files and the first sections of `researchreportsimple.md` describe validation-only status; test has since been evaluated once. Their numbers (for example "4-GNN ensemble 0.470", "locked GNN 0.458", "A 0.473, E 0.371") are validation; test equivalents are 0.418, 0.397, 0.441 and 0.392.
2. `researchreportsimple.md` section 6 table was headed as scores without saying validation; corrected to say validation and a test table was added.
3. Ordering "GNN above CNN above trees" (`RESEARCH_REPORT.md` section 5) does not hold on test: CNN is below ExtraTrees on A and B.
4. `scientific_findings.md` items 1, 3, 4, 5, 8, 10 were corrected in its own "Corrections" section (blend 0.424 and 0.437; tree rank-gauss gain +0.018 and +0.027; seed-mean equality 0.409 and 0.409; backbone seed-42 value 0.401; fold sharing 97.7%; replicate numbers). Item 11 ("realistic ceiling for unseen-protein transfer") is a conjecture, not a result. Item 17 ("no measurable gain from architecture diversity") is softened by the test: 4-architecture ensemble over 3-seed ensemble +0.011 (CI 0.001 to 0.022, suggestive, q 0.051) on B.
5. `GNN/FINDINGS.md`: "0.333 versus 0.384 for backbone edges (seed 42)" mixes a seed-42 value with a 3-seed mean; the seed-42 value is 0.401 (gap 0.068, not 0.051).
6. `INTERPRETABILITY/FINDINGS.md`: "roughly 96% of val folds occur in training" is 97.76% of B validation sequences (97.7% of rows); B test is 96.31% of sequences (96.6% of rows).
7. `RESEARCH_REPORT.md`: "CORAL gains about 0.03 from adapting the last 4 RNA blocks" refers to pooled Spearman with rank-gauss targets (0.346 to 0.366); in macro Spearman the gain is +0.012 +- 0.011 (z target) and +0.027 (rank-gauss), at seed-sd level.
8. Replicate agreement: the presentation figure data (`PRESENTATION/figures/data/fig10_replicate_agreement.csv`) uses an all-pairs value of 0.89 from an unsymmetrised ordering; the symmetrised all-pairs value is 0.786. The first-two value 0.664 is reproducible (the figure index says it was not recoverable; the statistical analysis reproduces it). `docs/README.md` reports 0.757, a clipped Pearson correlation. Earlier statements that Qb sits at its noise ceiling are withdrawn.
9. Validation dry run (`STATISTICAL_ANALYSIS/README.md` top table, B validation) and the test table differ in size: for example rank-gauss over z +0.029 on validation, +0.024 on test; T7 predictions in the dry run supported Spearman only, while the final-evaluation predictions are on the rscore scale and all metrics are valid.
10. Audit text describes ridge-stacked ensemble weights (ENSEMBLE bullet); the locked final ensembles use equal weights without fitted weights (`final_evaluation_manifest.json`, `ensemble_rule`).
11. Split E has no buffer: 30.9% of E test sequences and 32.6% of E validation sequences are within 2 edits of train; earlier text treated E as a clean far-from-wild-type test. E results, including the E rise from validation to test, are partly near-duplicate extrapolation.
12. In all three C folds, 2 clusters (U00207, U00923) have members in both train and validation (3 edits apart); `validate.py` has no cluster check for C. Minor limitation of C validation only.
13. Structure sharing: use 97.76% (B validation) and 96.31% (B test) of sequences with an exact dot-bracket match in train (guide); earlier "97.7%" is the row-level figure.
14. E test composition is PP7 57.7%, Qb 24.6%, MS2 17.2% (`Splitdata/v1/README.md` quotes family shares of test that are shares of each family's sequences, not the composition).
15. The locked ensemble uses equal weights, not the ridge-stack weights of the earlier blend code (see item 10).
16. The manifest lock time 09:36:19Z is corroborated by file timestamps only (manifest 09:36:19, first test prediction 09:38:01, first retrained checkpoint 09:38:08, audit written 09:23:07); no external timestamp exists.
17. `model_comparison.csv` and `best_models.md` were not regenerated: the registry now holds 216 final-evaluation rows whose test values sit in val_* columns, so `build_tables.py` would mix test and validation numbers. Use `final_*.csv` for test.
18. Seed statements: the research report's earlier "three seeds" holds for the locked recipe; after the final evaluation more models have three seeds on A, B, E (section 22) but CORAL on A, E, C, D, ridge and the global-transform control remain single-seed.

## 26. Appendix: all 70 comparison-by-split units (primary metric, cluster_id groups)

Macro Spearman; A minus B; seed-matched = per-seed point differences; q = Benjamini-Hochberg over the 70 units.

| comparison | split | model A | model B | A minus B (95% paired CI) | seed-matched mean +- sd, seeds positive | verdict | BH q |
|---|---|---|---|---|---|---|---|
| T1_rankgauss_vs_original_target_rel_big | A | GNN rel big, rank-gauss | GNN rel big, z target | +0.019 (+0.002 to +0.037) | +0.021 +- 0.009, 3/3 | supported | 0.050 |
| T1_rankgauss_vs_original_target_rel_big | B | GNN rel big, rank-gauss | GNN rel big, z target | +0.024 (+0.001 to +0.046) | +0.036 +- 0.006, 3/3 | supported | 0.060 |
| T1_rankgauss_vs_original_target_rel_big | E | GNN rel big, rank-gauss | GNN rel big, z target | +0.015 (-0.008 to +0.038) | +0.014 +- 0.010, 3/3 | not supported | 0.244 |
| T2_locked_gnn_vs_cnn | A | GNN locked sage_big_rg_scal | CNN seq+structure, separate heads, rank-gauss | +0.055 (+0.034 to +0.076) | +0.066 +- 0.013, 3/3 | supported | 0.002 |
| T2_locked_gnn_vs_cnn | B | GNN locked sage_big_rg_scal | CNN seq+structure, separate heads, rank-gauss | +0.063 (+0.035 to +0.090) | +0.082 +- 0.013, 3/3 | supported | 0.002 |
| T2_locked_gnn_vs_cnn | E | GNN locked sage_big_rg_scal | CNN seq+structure, separate heads, rank-gauss | +0.062 (+0.038 to +0.087) | +0.064 +- 0.022, 3/3 | supported | 0.002 |
| T2_agnostic_gnn_vs_agnostic_cnn | C_PP7 | GNN protein-agnostic rank-gauss (primary C/D) | CNN seq+structure, protein-agnostic | +0.012 (-0.003 to +0.027) | +0.016 +- 0.023, 2/3 | not supported | 0.149 |
| T2_agnostic_gnn_vs_agnostic_cnn | C_MS2 | GNN protein-agnostic rank-gauss (primary C/D) | CNN seq+structure, protein-agnostic | +0.015 (-0.003 to +0.033) | +0.018 +- 0.031, 2/3 | not supported | 0.137 |
| T2_agnostic_gnn_vs_agnostic_cnn | C_Qb | GNN protein-agnostic rank-gauss (primary C/D) | CNN seq+structure, protein-agnostic | +0.033 (+0.014 to +0.054) | +0.047 +- 0.011, 3/3 | supported | 0.002 |
| T2_agnostic_gnn_vs_agnostic_cnn | D_PP7 | GNN protein-agnostic rank-gauss (primary C/D) | CNN seq+structure, protein-agnostic | -0.007 (-0.058 to +0.044) | +0.002 +- 0.016, 1/3 | not supported | 0.850 |
| T2_agnostic_gnn_vs_agnostic_cnn | D_MS2 | GNN protein-agnostic rank-gauss (primary C/D) | CNN seq+structure, protein-agnostic | +0.069 (+0.026 to +0.113) | +0.067 +- 0.004, 3/3 | supported | 0.005 |
| T2_agnostic_gnn_vs_agnostic_cnn | D_Qb | GNN protein-agnostic rank-gauss (primary C/D) | CNN seq+structure, protein-agnostic | +0.011 (-0.031 to +0.053) | +0.021 +- 0.034, 2/3 | not supported | 0.662 |
| T3a_locked_gnn_vs_extratrees_rankgauss | A | GNN locked sage_big_rg_scal | ExtraTrees, per-protein rank-gauss | +0.029 (+0.008 to +0.050) | +0.022 +- 0.005, 3/3 | supported | 0.012 |
| T3a_locked_gnn_vs_extratrees_rankgauss | B | GNN locked sage_big_rg_scal | ExtraTrees, per-protein rank-gauss | +0.030 (+0.004 to +0.055) | +0.021 +- 0.015, 3/3 | supported | 0.048 |
| T3a_locked_gnn_vs_extratrees_rankgauss | E | GNN locked sage_big_rg_scal | ExtraTrees, per-protein rank-gauss | +0.063 (+0.040 to +0.087) | +0.042 +- 0.016, 3/3 | supported | 0.002 |
| T3b_locked_gnn_vs_lightgbm_rankgauss_tlbaseline | B | GNN locked sage_big_rg_scal | LightGBM data only | +0.046 (+0.020 to +0.075) | +0.047 +- 0.006, 2/2 | supported | 0.002 |
| T3_agnostic_gnn_vs_agnostic_trees | C_PP7 | GNN protein-agnostic rank-gauss (primary C/D) | ExtraTrees, global z (protein-agnostic) | +0.014 (-0.001 to +0.030) | +0.002 +- 0.008, 1/3 | not supported | 0.104 |
| T3_agnostic_gnn_vs_agnostic_trees | C_MS2 | GNN protein-agnostic rank-gauss (primary C/D) | ExtraTrees, global z (protein-agnostic) | +0.019 (+0.002 to +0.037) | +0.002 +- 0.010, 2/3 | suggestive | 0.041 |
| T3_agnostic_gnn_vs_agnostic_trees | C_Qb | GNN protein-agnostic rank-gauss (primary C/D) | ExtraTrees, global z (protein-agnostic) | +0.029 (+0.009 to +0.048) | +0.024 +- 0.010, 3/3 | supported | 0.009 |
| T3_agnostic_gnn_vs_agnostic_trees | D_PP7 | GNN protein-agnostic rank-gauss (primary C/D) | ExtraTrees, global z (protein-agnostic) | -0.037 (-0.097 to +0.022) | -0.045 +- 0.004, 0/3 | not supported | 0.269 |
| T3_agnostic_gnn_vs_agnostic_trees | D_MS2 | GNN protein-agnostic rank-gauss (primary C/D) | ExtraTrees, global z (protein-agnostic) | +0.023 (-0.019 to +0.062) | +0.007 +- 0.009, 2/3 | not supported | 0.349 |
| T3_agnostic_gnn_vs_agnostic_trees | D_Qb | GNN protein-agnostic rank-gauss (primary C/D) | ExtraTrees, global z (protein-agnostic) | +0.013 (-0.028 to +0.057) | +0.004 +- 0.011, 2/3 | not supported | 0.565 |
| T4_backbone_plus_basepair_vs_backbone_only | A | GNN backbone+base-pair (rel, mean pool) | GNN backbone-only (rel, mean pool) | +0.020 (+0.004 to +0.036) | +0.019 +- 0.012, 3/3 | supported | 0.031 |
| T4_backbone_plus_basepair_vs_backbone_only | B | GNN backbone+base-pair (rel, mean pool) | GNN backbone-only (rel, mean pool) | +0.002 (-0.015 to +0.018) | +0.013 +- 0.021, 2/3 | not supported | 0.860 |
| T4_backbone_plus_basepair_vs_backbone_only | E | GNN backbone+base-pair (rel, mean pool) | GNN backbone-only (rel, mean pool) | +0.047 (+0.026 to +0.068) | +0.040 +- 0.017, 3/3 | supported | 0.002 |
| T5_gnn_coral_vs_gnn | B | GNN + frozen CORAL (gated) | GNN rel big, rank-gauss | -0.067 (-0.099 to -0.034) | -0.080 +- 0.023, 0/3 | supported | 0.002 |
| T5b_gnn_coral_vs_locked_gnn | B | GNN + frozen CORAL (gated) | GNN locked sage_big_rg_scal | -0.058 (-0.088 to -0.026) | -0.073 +- 0.009, 0/3 | supported | 0.002 |
| T6_gnn_omni_vs_gnn | B | GNN + frozen Omni (gated) | GNN rel big, rank-gauss | -0.012 (-0.031 to +0.006) | -0.027 +- 0.005, 0/3 | not supported | 0.230 |
| T6b_gnn_omni_vs_locked_gnn | B | GNN + frozen Omni (gated) | GNN locked sage_big_rg_scal | -0.004 (-0.026 to +0.017) | -0.019 +- 0.014, 0/3 | not supported | 0.775 |
| T7_ext_affinity_vs_data_only | B | Trees + external MS2 affinity | Trees, data only (external-affinity pair) | +0.005 (-0.001 to +0.011) | +0.003 +- 0.014, 1/3 | not supported | 0.172 |
| T7_ext_affinity_vs_data_only_extratrees | B | ExtraTrees + external affinity | ExtraTrees data only | +0.000 (-0.005 to +0.005) | -0.000 +- 0.003, 1/3 | not supported | 0.989 |
| T7_ext_affinity_vs_data_only_lightgbm | B | LightGBM + external affinity | LightGBM data only | +0.002 (-0.007 to +0.011) | +0.001 +- 0.004, 1/3 | not supported | 0.752 |
| T8a_3seed_ensemble_vs_single_seed | A | Locked GNN, 3-seed ensemble | GNN locked sage_big_rg_scal | +0.009 (+0.005 to +0.012) | +0.009 +- 0.005, 3/3 | supported | 0.002 |
| T8a_3seed_ensemble_vs_single_seed | B | Locked GNN, 3-seed ensemble | GNN locked sage_big_rg_scal | +0.010 (+0.004 to +0.016) | +0.010 +- 0.012, 2/3 | suggestive | 0.002 |
| T8a_3seed_ensemble_vs_single_seed | E | Locked GNN, 3-seed ensemble | GNN locked sage_big_rg_scal | +0.023 (+0.016 to +0.031) | +0.023 +- 0.014, 3/3 | supported | 0.002 |
| T8b_4arch_ensemble_vs_single_seed | B | Locked GNN ensemble, 4 architectures x 3 seeds | GNN locked sage_big_rg_scal | +0.021 (+0.011 to +0.031) | +0.021 +- 0.012, 3/3 | supported | 0.002 |
| T8c_4arch_ensemble_vs_3seed_ensemble | B | Locked GNN ensemble, 4 architectures x 3 seeds | Locked GNN, 3-seed ensemble | +0.011 (+0.001 to +0.022) | +0.011 +- n/a, 1/1 | suggestive | 0.051 |
| R1_locked_gnn_vs_ridge | A | GNN locked sage_big_rg_scal | Ridge (assay-only descriptors) | +0.112 (+0.087 to +0.137) | +0.103 +- 0.005, 3/3 | supported | 0.002 |
| R1_locked_gnn_vs_ridge | B | GNN locked sage_big_rg_scal | Ridge (assay-only descriptors) | +0.064 (+0.034 to +0.094) | +0.054 +- 0.012, 3/3 | supported | 0.002 |
| R1_locked_gnn_vs_ridge | E | GNN locked sage_big_rg_scal | Ridge (assay-only descriptors) | +0.124 (+0.094 to +0.152) | +0.101 +- 0.014, 3/3 | supported | 0.002 |
| R1_agnostic_gnn_vs_ridge | C_PP7 | GNN protein-agnostic rank-gauss (primary C/D) | Ridge (assay-only descriptors) | +0.031 (+0.013 to +0.051) | +0.018 +- 0.008, 3/3 | supported | 0.002 |
| R1_agnostic_gnn_vs_ridge | C_MS2 | GNN protein-agnostic rank-gauss (primary C/D) | Ridge (assay-only descriptors) | +0.032 (+0.014 to +0.052) | +0.015 +- 0.011, 3/3 | supported | 0.002 |
| R1_agnostic_gnn_vs_ridge | C_Qb | GNN protein-agnostic rank-gauss (primary C/D) | Ridge (assay-only descriptors) | +0.033 (+0.012 to +0.055) | +0.028 +- 0.010, 3/3 | supported | 0.004 |
| R1_agnostic_gnn_vs_ridge | D_PP7 | GNN protein-agnostic rank-gauss (primary C/D) | Ridge (assay-only descriptors) | -0.021 (-0.068 to +0.025) | -0.031 +- 0.005, 0/3 | not supported | 0.453 |
| R1_agnostic_gnn_vs_ridge | D_MS2 | GNN protein-agnostic rank-gauss (primary C/D) | Ridge (assay-only descriptors) | +0.035 (-0.007 to +0.077) | +0.017 +- 0.009, 3/3 | not supported | 0.143 |
| R1_agnostic_gnn_vs_ridge | D_Qb | GNN protein-agnostic rank-gauss (primary C/D) | Ridge (assay-only descriptors) | +0.007 (-0.033 to +0.048) | -0.004 +- 0.010, 1/3 | not supported | 0.705 |
| R2_locked_gnn_vs_omni_rankgauss | A | GNN locked sage_big_rg_scal | OmniBinder frozen block 10, rank-gauss | +0.112 (+0.086 to +0.140) | +0.113 +- 0.011, 3/3 | supported | 0.002 |
| R2_locked_gnn_vs_omni_rankgauss | B | GNN locked sage_big_rg_scal | OmniBinder frozen block 10, rank-gauss | +0.109 (+0.077 to +0.144) | +0.111 +- 0.019, 3/3 | supported | 0.002 |
| R2_locked_gnn_vs_omni_rankgauss | E | GNN locked sage_big_rg_scal | OmniBinder frozen block 10, rank-gauss | +0.130 (+0.099 to +0.158) | +0.118 +- 0.004, 3/3 | supported | 0.002 |
| R2_agnostic_gnn_vs_omni_z | C_PP7 | GNN protein-agnostic rank-gauss (primary C/D) | OmniBinder frozen block 10, z | +0.092 (+0.071 to +0.115) | +0.082 +- 0.020, 3/3 | supported | 0.002 |
| R2_agnostic_gnn_vs_omni_z | C_MS2 | GNN protein-agnostic rank-gauss (primary C/D) | OmniBinder frozen block 10, z | +0.102 (+0.078 to +0.125) | +0.089 +- 0.019, 3/3 | supported | 0.002 |
| R2_agnostic_gnn_vs_omni_z | C_Qb | GNN protein-agnostic rank-gauss (primary C/D) | OmniBinder frozen block 10, z | +0.107 (+0.082 to +0.135) | +0.118 +- 0.021, 3/3 | supported | 0.002 |
| R2_agnostic_gnn_vs_omni_z | D_PP7 | GNN protein-agnostic rank-gauss (primary C/D) | OmniBinder frozen block 10, z | +0.003 (-0.071 to +0.079) | +0.001 +- 0.006, 2/3 | not supported | 0.932 |
| R2_agnostic_gnn_vs_omni_z | D_MS2 | GNN protein-agnostic rank-gauss (primary C/D) | OmniBinder frozen block 10, z | +0.094 (+0.039 to +0.146) | +0.080 +- 0.008, 3/3 | supported | 0.004 |
| R2_agnostic_gnn_vs_omni_z | D_Qb | GNN protein-agnostic rank-gauss (primary C/D) | OmniBinder frozen block 10, z | +0.078 (+0.024 to +0.133) | +0.075 +- 0.003, 3/3 | supported | 0.004 |
| R3_locked_gnn_vs_coral_best | A | GNN locked sage_big_rg_scal | CORAL A4 (last 4 RNA blocks), rank-gauss | +0.135 (+0.103 to +0.165) | +0.126 +- 0.005, 3/3 | suggestive | 0.002 |
| R3_locked_gnn_vs_coral_best | B | GNN locked sage_big_rg_scal | CORAL A4 (last 4 RNA blocks), rank-gauss | +0.119 (+0.081 to +0.158) | +0.120 +- 0.007, 3/3 | supported | 0.002 |
| R3_locked_gnn_vs_coral_best | E | GNN locked sage_big_rg_scal | CORAL A4 (last 4 RNA blocks), rank-gauss | +0.164 (+0.132 to +0.198) | +0.141 +- 0.014, 3/3 | suggestive | 0.002 |
| R3_agnostic_gnn_vs_coral_best | C_PP7 | GNN protein-agnostic rank-gauss (primary C/D) | CORAL A4 (last 4 RNA blocks), rank-gauss | +0.032 (+0.013 to +0.052) | +0.019 +- 0.008, 3/3 | suggestive | 0.002 |
| R3_agnostic_gnn_vs_coral_best | C_MS2 | GNN protein-agnostic rank-gauss (primary C/D) | CORAL A4 (last 4 RNA blocks), rank-gauss | +0.044 (+0.025 to +0.063) | +0.027 +- 0.011, 3/3 | suggestive | 0.002 |
| R3_agnostic_gnn_vs_coral_best | C_Qb | GNN protein-agnostic rank-gauss (primary C/D) | CORAL A4 (last 4 RNA blocks), rank-gauss | +0.061 (+0.038 to +0.084) | +0.056 +- 0.010, 3/3 | suggestive | 0.002 |
| R3_agnostic_gnn_vs_coral_best | D_PP7 | GNN protein-agnostic rank-gauss (primary C/D) | CORAL A4 (last 4 RNA blocks), rank-gauss | +0.027 (-0.041 to +0.093) | +0.017 +- 0.005, 3/3 | not supported | 0.506 |
| R3_agnostic_gnn_vs_coral_best | D_MS2 | GNN protein-agnostic rank-gauss (primary C/D) | CORAL A4 (last 4 RNA blocks), rank-gauss | +0.135 (+0.077 to +0.193) | +0.118 +- 0.009, 3/3 | suggestive | 0.002 |
| R3_agnostic_gnn_vs_coral_best | D_Qb | GNN protein-agnostic rank-gauss (primary C/D) | CORAL A4 (last 4 RNA blocks), rank-gauss | +0.090 (+0.036 to +0.145) | +0.079 +- 0.010, 3/3 | suggestive | 0.002 |
| T9_pooled_quantile_vs_global_transform_agnostic_gnn | C_PP7 | GNN protein-agnostic rank-gauss (primary C/D) | GNN protein-agnostic, global rank-gauss (control) | +0.043 (+0.026 to +0.060) | +0.030 +- 0.008, 3/3 | suggestive | 0.002 |
| T9_pooled_quantile_vs_global_transform_agnostic_gnn | C_MS2 | GNN protein-agnostic rank-gauss (primary C/D) | GNN protein-agnostic, global rank-gauss (control) | +0.032 (+0.018 to +0.046) | +0.014 +- 0.011, 3/3 | suggestive | 0.002 |
| T9_pooled_quantile_vs_global_transform_agnostic_gnn | C_Qb | GNN protein-agnostic rank-gauss (primary C/D) | GNN protein-agnostic, global rank-gauss (control) | +0.026 (+0.015 to +0.037) | +0.021 +- 0.010, 3/3 | suggestive | 0.002 |
| T9_pooled_quantile_vs_global_transform_agnostic_gnn | D_PP7 | GNN protein-agnostic rank-gauss (primary C/D) | GNN protein-agnostic, global rank-gauss (control) | -0.024 (-0.062 to +0.011) | -0.034 +- 0.005, 0/3 | not supported | 0.239 |
| T9_pooled_quantile_vs_global_transform_agnostic_gnn | D_MS2 | GNN protein-agnostic rank-gauss (primary C/D) | GNN protein-agnostic, global rank-gauss (control) | +0.064 (+0.020 to +0.106) | +0.047 +- 0.009, 3/3 | suggestive | 0.002 |
| T9_pooled_quantile_vs_global_transform_agnostic_gnn | D_Qb | GNN protein-agnostic rank-gauss (primary C/D) | GNN protein-agnostic, global rank-gauss (control) | +0.031 (+0.001 to +0.063) | +0.020 +- 0.010, 3/3 | suggestive | 0.067 |

## Additional errata from the detailed architecture check (GNN/GNN_ARCHITECTURE_DETAILED.md)
- The protein-agnostic GNN used for C and D is not the SAGE network: its config `GNN_BIG` has arch "rel" (separate weights for backbone and base-pair neighbours) with 242,585 parameters, against 181,193 for the locked SAGE recipe. Statements that the C/D model is "the locked recipe without the protein id" should read "the relation-aware agnostic variant".
- The pooled-quantile fallback for a protein without training rows exists only in `protein_agnostic_cd/agnostic_cd.py`; `core.make_target` would pass an unseen protein through unmapped.
- The SAGE layer adds no self loop (the node's own state enters through a separate matrix); dot-bracket symbols are not node features (the structure enters only through the edges); no mixed precision is used; the residual block is post-norm; the OneCycle schedule spans all 60 epochs even when early stopping ends training sooner.
- The locked recipe has no component-by-component matched ablation: the backbone-only vs base-pair and row-scalar results come from related `rel`-architecture runs.


## 27. Addendum (2026-12-02, after the main evaluation): model families, GNN_prior, template features v2

### B1. Status of this addendum
Everything here comes after the locked manifest. GNN_prior was specified after the baseline test numbers were known, so its test numbers are post-hoc (addendum manifest `final_evaluation_manifest_gnn_prior_addendum.json`, locked 2026-12-02T12:20:12Z, original manifest unchanged). The locked model stays `sage_big_rg_scal`.

### B2. Model family comparison on TEST
All numbers are macro per-protein Spearman on the locked test partitions unless stated. "Single-seed mean" is the mean over seeds 42, 123, 2026. "3-seed ensemble" averages the three seeds' predictions.

### 1. Seen proteins (A: new RNA sites, B: neighbourhood split, primary, E: far from wild type)

| Model | A | B | E |
|---|---|---|---|
| Sequence+structure CNN (cnn_ss, separate heads, rank-gauss) | 0.375 | 0.315 | 0.328 |
| GNN baseline `sage_big_rg_scal`, single-seed mean | 0.441 | 0.397 | 0.392 |
| GNN baseline, 3-seed ensemble | 0.449 | 0.407 | 0.415 |
| GNN_prior (baseline + 11 template priors), single-seed mean | 0.434 | 0.407 | 0.389 |
| GNN_prior, 3-seed ensemble | 0.446 | 0.423 | 0.405 |
| GNN + frozen OmniBinder features (gated) | – | 0.377 | – |
| GNN + frozen CORAL features (gated) | – | 0.324 | – |

Other metrics on B test (single-seed mean, except where noted):

| Model | Pooled Spearman | R2 | RMSE |
|---|---|---|---|
| CNN cnn_ss | 0.379 | 0.061 | 21.83 |
| GNN baseline | 0.487 | 0.181 | 20.38 |
| GNN baseline, 3-seed ensemble | 0.503 | 0.218 | 19.91 |
| GNN_prior | 0.495 | 0.180 | 20.39 |
| GNN_prior, 3-seed ensemble | 0.512 | 0.203 | 20.11 |
| GNN + Omni features | 0.453 | 0.157 | 20.68 |
| GNN + CORAL features | 0.382 | 0.051 | 21.94 |

### 2. Held-out protein (C: unseen protein, familiar RNAs; D: unseen protein and new RNAs), 3-seed ensemble

| Model | C_PP7 | C_MS2 | C_Qb | C mean | D_PP7 | D_MS2 | D_Qb | D mean |
|---|---|---|---|---|---|---|---|---|
| GNN baseline (protein-agnostic form) | 0.384 | 0.342 | 0.393 | 0.361 | 0.281 | 0.380 | 0.348 | 0.323 |
| GNN_prior | 0.392 | 0.358 | 0.432 | 0.383 | 0.290 | 0.372 | 0.363 | 0.330 |

### 3. Reading the table

- GNN beats the sequence+structure CNN by about 0.07 to 0.09 macro Spearman on B and A.
- GNN_prior versus the baseline: the paired bootstrap supports a gain only on C_MS2 and C_Qb. B is suggestive (+0.016, CI 0.001 to 0.032, one seed negative). A, E and D are not supported. GNN_prior was run after the baseline test numbers were known, so it is a post-hoc addendum.
- Pretrained features did not help: GNN + Omni (0.377) and GNN + CORAL (0.324) are below the plain GNN (0.397) on B test. These add frozen pretrained features through a gate. They do not replace the learned nucleotide embedding, and a GNN with the learned embedding swapped for a pretrained one was not run as a separate model.
- The hybrids were tested on B only. The CNN has no C/D rows in this table.
- Sources: `final_test_metrics.csv`, `MODEL/GNN_prior/results/test_metrics.csv`, `MODEL/GNN_prior/FINDINGS.md`.

### B3. GNN_prior TEST results (macro Spearman; C/D = Spearman within the held-out protein)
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

### B4. Template-feature v2 (validation only)
Adding the same 11 crystal-template features to the locked GNN (5 seeds, shuffled-feature control): not supported on B (+0.003), A (-0.005), E (-0.015) and the unseen-protein stand-in (+0.001). Supported gains only in the protein-agnostic C and D validation folds (D_MS2, D_Qb, C_PP7, C_MS2, +0.016 to +0.032), which a shuffled control partly reproduces. Details: `MODEL/GNN_templatefeat/FINDINGS.md`. No test run was authorised for v2.

### B5. Failed and skipped experiments
- OMNI_B3_aborted_nocache_warm_bs32_lr1e5 | B | seed 42 | Failed | e12_a12 first attempt, killed by host OOM during epoch 1
- OMNI_B3_aborted_cold_nocache | B | seed 42 | Skipped | cold head from scratch with live block, lr 3e-4 head, killed: head undertrained (val 0.10-0.15 after 1.5 epochs)
- OMNI_B3_aborted_bs128_warm | B | seed 42 | Skipped | warm head bs128 lr 1e-6/3e-5, killed after 0.5 epoch at val 0.274 once head-only control showed same drop
- OMNI_B3_aborted_hf_lr1e6 | B | seed 42 | Skipped | head frozen block lr 1e-6, killed at val 0.29
- OMNI_B3_aborted_cold_lr3e6 | B | seed 42 | Skipped | planned lr 3e-6 sweep point, dropped to save time (I/O bound)
- OMNI_B2_aborted_wsum_oom | B | seed 42 | Failed | wsum over 5-6 layers killed by host OOM before memory-lean loader; rerun succeeded as OMNI_B2_wsum_spread

## Appendix A. Plain-language guide (data, splits, metrics)

### A1. The data in plain words
- Each row is one experiment: a short RNA hairpin (14 to 27 letters) tested against one of three coat proteins (PP7, MS2 or Qb).
- 25,063 rows, 9,850 different RNAs, many RNAs measured against more than one protein.
- The number we predict is `rscore`: how strongly the RNA switches off a fluorescent reporter in the cell assay. It is not a binding strength and not a probability. Higher means more repression. About 6% of rows are strongly negative (below -50), which makes the numbers very skewed.
- Inputs: the RNA sequence, its folded shape (dot-bracket), its folding energy (mfe), how many letters differ from each protein's natural (wild-type) RNA, and which protein.

### A2. Why splits matter
If similar RNAs are in both training and evaluation, a model can look good just by memorising. So each split decides what the model never sees. We use the saved split files in `Splitdata/v1/`. They were frozen and never changed after being made. Each split has three parts:
- train: the model learns from these rows.
- val (validation): we measure and choose between models on these rows. This is where every number below comes from.
- test: used once, in the locked final evaluation (sections 1 to 26).
Some rows are excluded on purpose, as a safety gap between train and val/test.

| Split | What we train on | What we predict (validation) | What this tests | Size (rows: train / val / test) |
|---|---|---|---|---|
| **B (main)** | RNAs from some "families" of similar sequences | RNAs that are at least 3 letters different from every training RNA | Does the model work on genuinely new RNA sequences? | 16,148 / 3,507 / 3,434 (1,974 excluded) |
| **A** | A random 70% of RNA sequences | Other RNA sequences (exact copies never shared, but near-copies can be) | Easiest check. Can leak through near-duplicates, so scores look high | 17,543 / 3,749 / 3,771 |
| **C** (3 versions) | Two proteins' data (for example MS2 and PP7) | In validation: new RNAs for those same two proteins. The third protein (for example Qb) is only in test | Held-out protein. Validation does not measure it | C_Qb: 14,131 / 2,388 / 7,995 |
| **D** (3 versions) | Two proteins, with RNAs far from the held-out ones | Same as C in validation. Test is a new protein with new RNA neighbourhoods | Hardest: new RNA and new protein together | D_Qb: 11,002 / 2,388 / 1,101 (10,572 excluded) |
| **E** | RNAs at most 8 letters from the wild type | RNAs exactly 9 letters away (test: 10 or more) | Can the model extrapolate to RNAs far from nature? | 19,369 / 1,656 / 4,038 |

Important: in C and D, the validation part only contains the proteins the model was trained on. So the C and D numbers in this report measure "new RNAs, familiar proteins", not "unseen protein". Only the test part shows unseen-protein behaviour (sections 1 to 26). For a fair look at unseen proteins, we made a stand-in (section 5).

### A3. How to read the scores
- **Spearman**: how well the model puts the RNAs in the right order, from -1 to 1. 0 is guessing, 1 is perfect. This is our main number.
- **Macro Spearman**: Spearman worked out for each protein separately, then averaged. Fairer than a single pooled number, which also rewards telling the proteins apart.
- How good is good? Only 55 RNA-protein pairs were measured more than once (155 measurements). How well repeats agree depends on how you count: 0.47 (one random pair per group) to 0.89 (all pairs, dominated by a few groups with 6 to 8 repeats), with wide uncertainty. The audit fixed the numbers: first two measurements 0.66, random single pair 0.47, all pairs 0.79 (the 0.89 above was an unsymmetrised version), leave-one-out 0.64, from 55 groups, 155 measurements and only 24 distinct RNAs. Repeat agreement is an indicative reliability guide, not a hard limit.
- Differences below about 0.02 to 0.03 are noise (seeds, or "random starts", change results by that much).

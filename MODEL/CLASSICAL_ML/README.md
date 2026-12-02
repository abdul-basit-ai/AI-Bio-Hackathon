# CLASSICAL_ML

## What we did and why
We started this family as a simple baseline. The question: how far do hand-made descriptors of the RNA plus a protein label go, with no deep learning?
We ran 8 classical regressors on the same 213 features, on all frozen splits (A, B, C_*, D_*, E), seed 42.
We then tried per-protein target transforms and added OMNI embedding PCA components to the trees (split B only).
Headline: all models sit at about 0.36 to 0.38 validation macro Spearman on B. ExtraTrees with rank-gauss target is the strongest on locked test B (0.376, 3 seeds), below the locked GNN (about 0.40). Ridge is the floor (test 0.343).

## Models we tried and results

All numbers are VAL (validation), seed 42, one run each, unless the TEST column says otherwise. Macro = mean per-protein Spearman (primary metric). Split B is the primary split. Source: `sweep_seed42.log`, `target_transform/results_B.json`, `omni_plus_features/results_B.json` and `MODEL/RESULTS/experiment_registry.csv`.

| Name | Idea | Key setting | B macro (VAL) | B pooled (VAL) | A macro (VAL) | E macro (VAL) | B macro (TEST) |
|---|---|---|---|---|---|---|---|
| ridge | Linear, L2 | alpha=10 | 0.366 | 0.267 | 0.358 | 0.283 | 0.343 (seed 42) |
| elastic_net | Linear, L1+L2 | alpha=0.01, l1_ratio=0.3, max_iter=5000 | 0.361 | 0.256 | 0.358 | 0.288 | not run |
| random_forest | Bagged trees | 300 trees, min_samples_leaf=3, max_features=0.3 | 0.380 | 0.363 | 0.412 | 0.289 | not run |
| extra_trees | Random-split trees | 400 trees, min_samples_leaf=2, max_features=0.5 | 0.384 | 0.357 | 0.418 | 0.306 | not run |
| lightgbm | Gradient boosting | 600 trees, lr 0.03, 31 leaves, subsample 0.8, colsample 0.5, lambda 1 | 0.368 | 0.332 | 0.391 | 0.267 | not run |
| xgboost | Gradient boosting | 600 trees, lr 0.03, depth 6, subsample 0.8, colsample 0.5, hist | 0.357 | 0.316 | 0.397 | 0.273 | not run |
| catboost | Gradient boosting | 800 iterations, lr 0.05, depth 6 | 0.374 | 0.345 | 0.382 | 0.275 | not run |
| svr | Kernel regression | RBF, C=3, epsilon=0.1, gamma=scale | 0.365 | 0.403 | 0.407 | 0.302 | not run |
| kernel_ridge | Kernel ridge, RBF | alpha=1; defined in the script | no result found in the folder or registry | - | - | - | - |
| target_transform | LightGBM and ExtraTrees with 3 targets: per-protein z, clipped z (2nd percentile to max), rank-gauss | same settings as above | LightGBM / ExtraTrees: z 0.379 / 0.377; clipped z 0.385 / 0.380; rank-gauss 0.397 / 0.404 | - | - | - | ExtraTrees rank-gauss, 3 seeds: 0.376 +- 0.002 (VAL 0.402) |
| omni_plus_features | Same two trees plus PCA of OMNI block-10 embeddings, rank-gauss target | PCA 16 or 64 components | LightGBM / ExtraTrees: PCA 16 0.392 / 0.400; PCA 64 0.380 / 0.399 | - | - | - | not run |

![Classical models, split B, VAL macro Spearman](figures/classical_val_B.png)

Figure: VAL macro Spearman on split B for the 8 classical models (seed 42); linear baselines are gray.

Note: C_* and D_* (held-out protein) macro values are in `sweep_seed42.log` (all between 0.34 and 0.42). TEST numbers are locked, from `MODEL/RESULTS/FINAL_RESEARCH_REPORT.md` section 5.1. For comparison, the locked GNN on test B has a single-seed mean of 0.397 (seed-averaged 0.407). Project-wide test comparison: `MODEL/RESULTS/figures/fig03_model_comparison_test.png`.

So what: trees beat linear models, but only by about 0.02 macro; rank-gauss target helps trees (+0.02); OMNI PCA gives no gain. All differences inside this folder are from one seed, so small gaps are noise-level.

## Model by model

Shared for all models (`run_classical.py`, `MODEL/COMMON/features.py`):
- Input RNA: yes. Sequence one-hot (padded to MAXLEN x 4), 1-, 2-, 3-mer frequencies, 12 structure descriptors from dot-bracket (length, paired fraction, stems, loops, hairpin loop size and similar), GC fraction, MFE, edit distances to the three wild types, edit distance to own protein's wild type.
- Input protein: yes, as a 3-way one-hot id (one model for all proteins). For C and D splits the held-out protein's column is zeroed.
- 213 features in total (from registry `trainable_params`). Features are standardised with train statistics.
- Output: one `rscore` value per row.
- Target handling in the sweep: global z-score with train mean and std (all proteins pooled). Predictions are mapped back.
- Training: sklearn / lightgbm / xgboost / catboost defaults except the settings in the table above. Seed 42. No early stopping. Run time: ridge about 0.1 s, trees 5 to 14 s for boosting, 43 to 86 s for forests, 170 s for SVR (split B).

Per model (all: RNA yes, protein id yes, one pooled model):
- **ridge**: linear model, alpha 10. VAL B macro 0.366, test 0.343.
- **elastic_net**: linear, L1 ratio 0.3. VAL B macro 0.361.
- **random_forest**: 300 trees. VAL B macro 0.380.
- **extra_trees**: 400 trees. VAL B macro 0.384 (best of the sweep on B, A and E).
- **lightgbm / xgboost / catboost**: boosted trees. VAL B macro 0.368 / 0.357 / 0.374.
- **svr**: RBF SVR. VAL B macro 0.365, but highest pooled Spearman (0.403), so it ranks proteins apart better than it ranks within a protein.
- **target_transform**: same features, LightGBM and ExtraTrees (settings as above, seed 42, 2 threads). Target is transformed per protein using train rows only: z, clip, or rank-gauss (empirical rank mapped to normal quantile). Rank-gauss is best.
- **omni_plus_features**: same, with rank-gauss target. PCA (fit on train) of the OMNI `block10.npy` embedding cache (read from `MODEL/OMNI/cache`) is appended to the 213 features. This adds a learned RNA embedding. No benefit.

## Files

| File | What it does |
|---|---|
| `run_classical.py` | Trains one model on one or more splits, writes `<model>/results/<split>_seed42/metrics.json` and `predictions_val.csv`, and logs to the registry |
| `sweep_seed42.log` | Printed output of the full sweep (8 models x 9 splits) |
| `<model>/results/` | Per-split metrics and validation predictions |
| `target_transform/run.py`, `results_B.json` | Target transform test on split B |
| `omni_plus_features/run.py`, `results_B.json` | OMNI PCA test on split B |
| `catboost_info/` | CatBoost training logs |

Rerun: `python run_classical.py --models ridge,lightgbm --splits B --seed 42 --threads 2` (from this folder; other models and splits are comma lists). Variants: `python target_transform/run.py B` and `python omni_plus_features/run.py B`.

## Caveats
- Validation numbers are optimistic (VAL was used to pick models). Test numbers exist only for ridge and ExtraTrees rank-gauss (3 seeds; the report notes the trees pair uses seeds 42, 123, 7).
- This folder has seed 42 only, so differences of about 0.01 are not reliable.
- Every model sees protein identity as a feature, but not as a separate model per protein. On C and D splits the held-out protein is an all-zero id.
- The `target_transform` and `omni_plus_features` runs write only JSON, not registry rows or predictions.

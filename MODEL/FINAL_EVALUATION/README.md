# FINAL_EVALUATION: locked test evaluation

## What we did and why
- We scored all final models once on the held-out TEST rows of the frozen splits (A, B, C, D, E).
- Before any test prediction, we wrote and locked a manifest (`MODEL/RESULTS/final_evaluation_manifest.json`, version 1, locked at 2026-12-02T09:36:19Z UTC). It fixes the data hashes, checkpoints, hyperparameters, seeds and ensemble rule.
- After the lock, no model, transform, hyperparameter or ensemble weight was allowed to change because of test numbers.
- Before the lock, an independent leakage audit was done (`MODEL/RESULTS/leakage_audit.md`). Verdict: PASS WITH LIMITATIONS.
- Models without a saved checkpoint were retrained with the same recipe and seed. Their validation score was compared with the registry value.

## What was run
- 28 models in the test index: locked GNN `sage_big_rg_scal`, other GNNs (gat, gine, rel), ridge, ExtraTrees, CNN, CORAL, OmniBinder heads, GNN+CORAL and GNN+Omni hybrids, external-affinity pair, protein-agnostic models for C and D, and two ensembles.
- Ensembles are an equal-weight mean of member predictions. No fitted weights.
- C and D use only protein-agnostic models (no protein id), because the held-out protein id was never trained.

## What was evaluated and results
All numbers are locked TEST macro Spearman, from `MODEL/RESULTS/final_test_metrics.csv`.

Locked model `sage_big_rg_scal`, mean +- sd over seeds 42, 123, 2026. Validation is shown for contrast (it was used for early stopping and selection, so it is optimistic). Ensembles are an equal-weight mean of member predictions, with no fitted weights. They give one value, no seed sd.

| model or group | split | test rows | TEST | validation mean | note |
|---|---|---|---|---|---|
| locked GNN `sage_big_rg_scal` | A (RNA-site) | 3771 | 0.441 +- 0.005 | 0.473 | 3 seeds |
| locked GNN | B (neighbourhood, primary) | 3434 | 0.397 +- 0.012 | 0.458 | 3 seeds |
| locked GNN | E (WT-distance) | 4038 | 0.392 +- 0.014 | 0.371 | 3 seeds |
| 3-seed sage ensemble | A | 3771 | 0.449 | | |
| 3-seed sage ensemble | B | 3434 | 0.407 | | |
| 3-seed sage ensemble | E | 4038 | 0.415 | | |
| 4-architecture x 3-seed ensemble | B only | 3434 | 0.418 | | members chosen on B validation |
| agnostic GNN (pooled rank-gauss) | C, mean over PP7/MS2/Qb folds | | 0.361 | | protein-agnostic, 3 seeds |
| agnostic GNN (pooled rank-gauss) | D, mean over folds | | 0.323 | | protein-agnostic, 3 seeds |
| agnostic ExtraTrees (global z) | C | | 0.352 | | protein-agnostic |
| agnostic ExtraTrees (global z) | D | | 0.335 | | protein-agnostic |

The test index holds 28 models: the locked GNN, other GNNs (gat, gine, rel), ridge, ExtraTrees, CNN, CORAL, OmniBinder heads, GNN+CORAL and GNN+Omni hybrids, the external-affinity pair, the protein-agnostic models for C and D, and two ensembles. C and D use only protein-agnostic models (no protein id), because the held-out protein id was never trained.
For C and D the macro Spearman is the Spearman within the held-out protein. MAE, RMSE and R2 there depend on calibration and should not be interpreted.

![Model comparison on the locked TEST partitions](../PRESENTATION/figures/fig03_model_comparison_test.png)

Figure: all final models on TEST with 95% CIs (top A, B, E; bottom C and D per held-out protein).

![Generalisation across protocols A to E on TEST](../PRESENTATION/figures/fig09_generalisation_test.png)

Figure: TEST scores and the locked GNN validation-to-test gap on A, B and E.

## Independent leakage audit (summary)
- Verdict: PASS WITH LIMITATIONS, given before test access. No leakage of test labels into training, scaling, quantile fitting, early stopping or checkpoint choice was found.
- Split hashes match; `validate.py` passed 166/166.
- Critical issue C1: existing protein-id GNNs cannot be used on the held-out protein of C and D (its id embedding is untrained). Fixed by new protein-agnostic models. A label-scramble test showed predictions did not depend on held-out labels.
- Main limitations: M1 (test sets share rows with train/val of other protocols; recipe chosen on B validation; B test equals the union of the three D tests), M2 (rank-gauss tree runs had absolute-error metrics on the wrong scale in the registry; fixed by mapping back), M3 (absolute scale of an unseen protein is not identifiable), M4 (80-81% of C test RNAs appear in training against another protein; D is stricter).
- Audit scripts and outputs: `audit/` (see `audit/README.md`).

## Step by step
1. Audit (`audit/`). Input: splits, registry, training code. Output: verdict and conditions. Method: hash checks, split checks, code reading, contamination matrices, checkpoint tests.
2. Lock manifest (`code/build_manifest.py`). Input: split files, checkpoints, settings. Output: manifest with sha256 hashes and `locked: true`.
3. Predictions (`code/run_*.py`). Input: manifest, checkpoints or retraining on train rows with early stopping on val. Output: `predictions/<model>/<split>_seed<seed>_{test,val}.csv` on the rscore scale.
4. Retraining check. Every reloaded or retrained model with a registry entry reproduced its registry val macro Spearman within 0.005 (see `run_log.jsonl`).
5. Ensembles and metrics (`make_ensembles.py`, `compute_metrics.py`, `ablations.py`, `register_final.py`). Output: CSV files in `MODEL/RESULTS/`.
6. Statistics: see `MODEL/STATISTICAL_ANALYSIS/README.md`.

## Files
| path | content |
|---|---|
| `code/` | all evaluation scripts |
| `predictions/` | per-model prediction CSVs (test and val) |
| `prediction_index*.json` | index of prediction files (test, val, full) |
| `run_log.jsonl` | one line per run, with rerun val vs registry val |
| `retrained_checkpoints/`, `retrained_checkpoints_sha256.json` | retrained checkpoints and hashes |
| `audit/` | leakage audit scripts and evidence |
| `MODEL/RESULTS/final_test_metrics.csv`, `final_model_comparison.csv`, `per_protein_results.csv`, `ablation_results.csv`, `final_seed_reconciliation.csv` | metric tables |

## Caveats
- Seeds: 3 seeds (42, 123, 2026) for the locked recipe on A, B, E. Several other models have 3 seeds on B only. CORAL on A, E, C, D and the ridge have one seed.
- The 4-architecture ensemble exists for B only. Its members were chosen on B validation.
- Test numbers carry the limitations M1 to M4 above. Test sets are not fully independent of development.
- C and D validation partitions hold only seen proteins and cannot be compared with C and D test.
- External-affinity strict overlap removal was run for B only.

## Reproduce
```
cd MODEL/FINAL_EVALUATION/code
PY=/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python
$PY build_manifest.py    # only once, before test access
$PY run_gnn_family.py --model all ; $PY run_omni.py ; $PY run_classical.py --model all ; $PY run_tl.py
for sd in 42 123 2026; do $PY run_coral.py --split B --seed $sd; done
for s in A E C_PP7 C_MS2 C_Qb D_PP7 D_MS2 D_Qb; do $PY run_coral.py --split $s --seed 42; done
$PY make_ensembles.py ; $PY compute_metrics.py ; $PY ablations.py ; $PY register_final.py
```
Deviations: CPU threads pinned to one core per stream; none of the model recipes changed.

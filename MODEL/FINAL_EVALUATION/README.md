<div align="center">

# 🔒 Final Evaluation
### Locked test scores: every final model scored once on the held-out TEST rows

![stage](https://img.shields.io/badge/stage-locked%20test%20evaluation-red)
![seeds](https://img.shields.io/badge/seeds-42%20%7C%20123%20%7C%202026-orange)
![models](https://img.shields.io/badge/models%20scored-28-blue)
![audit](https://img.shields.io/badge/leakage%20audit-PASS%20WITH%20LIMITATIONS-yellow)

</div>

> We scored all final models once on the held-out TEST rows. The locked GNN is best on A, B and E, and test is below validation on A and B.

⬅️ [Main README](../../README.md) · [MODEL overview](../README.md)

<p align="center">
  <img src="../PRESENTATION/figures/fig03_model_comparison_test.png" width="760" alt="All final models on TEST with 95% CIs">
</p>
<p align="center"><sub>All final models on locked TEST with 95% CIs (top A, B, E; bottom C and D per held-out protein). Macro Spearman, TEST.</sub></p>

---

## 🎯 At a glance

| | |
|---|---|
| **Question** | How well do the final models do on data they never saw, with no test peeking? |
| **What we did** | Locked a manifest ([`MODEL/RESULTS/final_evaluation_manifest.json`](../RESULTS/final_evaluation_manifest.json), v1, 2026-12-02T09:36:19Z UTC) before any test prediction. Then scored 28 models once on splits A, B, C, D, E. |
| **Best result** | Locked GNN `sage_big_rg_scal`: A 0.441 +- 0.005, B 0.397 +- 0.012, E 0.392 +- 0.014 (TEST, 3 seeds). Ensembles reach 0.449 (A), 0.418 (B, 4 architectures), 0.415 (E). |
| **Verdict** | Leakage audit: PASS WITH LIMITATIONS. Test numbers are honest but not fully independent of development. |
| **Protein input** | A, B, E: protein id embedding. C, D: protein-agnostic models only (held-out protein id was never trained). |

---

## 📊 What was evaluated

All numbers are locked TEST macro Spearman.

**Split B (primary), TEST, ranked**

| rank | model | TEST B |
|:---:|---|:---:|
| 🥇 | 4-architecture x 3-seed ensemble (B only, members chosen on B validation) | **`0.418`** |
| 🥈 | 3-seed sage ensemble (equal-weight mean of seeds, no fitted weights) | `0.407` |
| 🥉 | Locked GNN `sage_big_rg_scal` (mean +- sd over seeds 42, 123, 2026) | `0.397` |

**Splits A and E, TEST** (best per column in bold)

| model | A | E |
|---|:---:|:---:|
| sage seed ensemble (as in the B table) | **`0.449`** | **`0.415`** |
| Locked GNN `sage_big_rg_scal` | `0.441` | `0.392` |

**Unseen proteins, C and D, TEST** (protein-agnostic models only; best per column in bold)

| model | C | D |
|---|:---:|:---:|
| Agnostic GNN (pooled rank-gauss), mean over folds | **`0.361`** | `0.323` |
| Agnostic ExtraTrees (global z) | `0.352` | **`0.335`** |

- **Other models in the index**: other GNNs (gat, gine, rel), ridge, ExtraTrees, CNN, CORAL, OmniBinder heads, GNN+CORAL and GNN+Omni hybrids, external-affinity pair. 28 models in total, including two ensembles.

<details>
<summary><b>📊 Full results table (all numbers, seeds, splits)</b></summary>

All numbers are locked TEST macro Spearman, from [`MODEL/RESULTS/final_test_metrics.csv`](../RESULTS/final_test_metrics.csv).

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

- Locked model: mean +- sd over seeds 42, 123, 2026. Validation is shown for contrast (used for early stopping and selection, so optimistic).
- Ensembles are an equal-weight mean of member predictions, no fitted weights. They give one value, no seed sd.
- The test index holds 28 models: the locked GNN, other GNNs (gat, gine, rel), ridge, ExtraTrees, CNN, CORAL, OmniBinder heads, GNN+CORAL and GNN+Omni hybrids, the external-affinity pair, the protein-agnostic models for C and D, and two ensembles.
- C and D use only protein-agnostic models (no protein id), because the held-out protein id was never trained.
- For C and D the macro Spearman is the Spearman within the held-out protein. MAE, RMSE and R2 there depend on calibration and should not be interpreted.

</details>

<p align="center">
  <img src="../PRESENTATION/figures/fig09_generalisation_test.png" width="700" alt="Generalisation across protocols A to E on TEST">
</p>
<p align="center"><sub>TEST scores and the locked GNN validation-to-test gap on A, B and E.</sub></p>

---

## 🧩 How the evaluation works

### Rules
- **Lock:** manifest fixes data hashes, checkpoints, hyperparameters, seeds and ensemble rule.
- **After the lock:** no model, transform, hyperparameter or ensemble weight changed because of test numbers.
- **Missing checkpoints:** retrained with the same recipe and seed, then val score compared with the registry value.

### Independent leakage audit (before test access)
- **Verdict:** PASS WITH LIMITATIONS. No leakage of test labels into training, scaling, quantile fitting, early stopping or checkpoint choice.
- **Checks:** split hashes match; `validate.py` passed 166/166.
- **C1 (critical):** protein-id GNNs cannot be used on the held-out protein of C and D (untrained id embedding). Fixed by new protein-agnostic models. A label-scramble test showed predictions did not depend on held-out labels.
- **M1:** test sets share rows with train/val of other protocols; recipe chosen on B validation; B test equals the union of the three D tests.
- **M2:** rank-gauss tree runs had absolute-error metrics on the wrong scale in the registry; fixed by mapping back.
- **M3:** absolute scale of an unseen protein is not identifiable.
- **M4:** 80-81% of C test RNAs appear in training against another protein; D is stricter.
- **Scripts and outputs:** [`audit/`](audit/) (see [`audit/README.md`](audit/README.md)).

### Step by step
1. **Audit** (`audit/`). Input: splits, registry, training code. Output: verdict and conditions. Method: hash checks, split checks, code reading, contamination matrices, checkpoint tests.
2. **Lock manifest** (`code/build_manifest.py`). Input: split files, checkpoints, settings. Output: manifest with sha256 hashes and `locked: true`.
3. **Predictions** (`code/run_*.py`). Input: manifest, checkpoints or retraining on train rows with early stopping on val. Output: `predictions/<model>/<split>_seed<seed>_{test,val}.csv` on the rscore scale.
4. **Retraining check.** Every reloaded or retrained model with a registry entry reproduced its registry val macro Spearman within 0.005 (see `run_log.jsonl`).
5. **Ensembles and metrics** (`make_ensembles.py`, `compute_metrics.py`, `ablations.py`, `register_final.py`). Output: CSV files in `MODEL/RESULTS/`.
6. **Statistics:** see [`MODEL/STATISTICAL_ANALYSIS/README.md`](../STATISTICAL_ANALYSIS/README.md).

---

## 📁 Files and how to rerun

<details>
<summary><b>📁 File list and commands</b></summary>

| path | content |
|---|---|
| [`code/`](code/) | all evaluation scripts |
| [`predictions/`](predictions/) | per-model prediction CSVs (test and val) |
| `prediction_index*.json` | index of prediction files (test, val, full) |
| [`run_log.jsonl`](run_log.jsonl) | one line per run, with rerun val vs registry val |
| [`retrained_checkpoints/`](retrained_checkpoints/), [`retrained_checkpoints_sha256.json`](retrained_checkpoints_sha256.json) | retrained checkpoints and hashes |
| [`audit/`](audit/) | leakage audit scripts and evidence |
| `MODEL/RESULTS/final_test_metrics.csv`, `final_model_comparison.csv`, `per_protein_results.csv`, `ablation_results.csv`, `final_seed_reconciliation.csv` | metric tables |

```bash
cd MODEL/FINAL_EVALUATION/code
PY=/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python
$PY build_manifest.py    # only once, before test access
$PY run_gnn_family.py --model all ; $PY run_omni.py ; $PY run_classical.py --model all ; $PY run_tl.py
for sd in 42 123 2026; do $PY run_coral.py --split B --seed $sd; done
for s in A E C_PP7 C_MS2 C_Qb D_PP7 D_MS2 D_Qb; do $PY run_coral.py --split $s --seed 42; done
$PY make_ensembles.py ; $PY compute_metrics.py ; $PY ablations.py ; $PY register_final.py
```

Deviations: CPU threads pinned to one core per stream; none of the model recipes changed.

</details>

---

## ⚠️ Caveats

> **Read this before quoting numbers.**
> - Seeds: 3 seeds (42, 123, 2026) for the locked recipe on A, B, E. Several other models have 3 seeds on B only. CORAL on A, E, C, D and the ridge have one seed.
> - The 4-architecture ensemble exists for B only. Its members were chosen on B validation.
> - Test numbers carry the limitations M1 to M4 above. Test sets are not fully independent of development.
> - C and D validation partitions hold only seen proteins and cannot be compared with C and D test.
> - External-affinity strict overlap removal was run for B only.

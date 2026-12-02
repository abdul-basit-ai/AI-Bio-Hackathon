<div align="center">

# 📐 Statistical Analysis
### Paired grouped bootstrap: which model differences on TEST are real

![method](https://img.shields.io/badge/method-paired%20cluster%20bootstrap-blue)
![resamples](https://img.shields.io/badge/resamples-2000-blue)
![units](https://img.shields.io/badge/primary%20units-70-orange)
![partition](https://img.shields.io/badge/partition-locked%20TEST-red)

</div>

> We checked which model differences on TEST are real. The GNN beats CNN, trees and ridge. CORAL hybrids are worse. Edges, Omni and external affinity show no reliable gain.

⬅️ [Main README](../../README.md) · [MODEL overview](../README.md)

<p align="center">
  <img src="../PRESENTATION/figures/fig03_model_comparison_test.png" width="760" alt="Model comparison with paired bootstrap CIs on TEST">
</p>
<p align="center"><sub>TEST scores with 95% cluster-bootstrap CIs for the compared models (A, B, E top; C, D bottom).</sub></p>

---

## 🎯 At a glance

| | |
|---|---|
| **Question** | Is a higher test score for one model proof that it is better? |
| **What we did** | Paired bootstrap that resamples whole clusters (`cluster_id`); both models see the same draws. 2000 resamples, boot seed 0. Difference is A minus B. |
| **Best result** | Locked GNN vs CNN +0.063 (95% CI 0.035 to 0.090), 3/3 seeds, supported (TEST, B). |
| **Verdict** | Over 70 primary units: 34 supported, 15 suggestive, 21 not supported. 45 of 70 have BH q < 0.05. |
| **Protein input** | Not a model family. It compares saved predictions only (protein-aware on A, B, E; protein-agnostic on C, D). |

---

## 📊 Comparisons we ran

All TEST, split B, macro Spearman, grouped by `cluster_id`. Difference is A minus B.

| id | comparison (A vs B) | diff | verdict |
|---|---|:---:|---|
| T2 | locked GNN vs CNN | `+0.063` | ✅ supported |
| R1 | locked GNN vs ridge | `+0.064` | ✅ supported |
| T3b | locked GNN vs LightGBM | `+0.046` | ✅ supported |
| T3a | locked GNN vs ExtraTrees rank-gauss | `+0.030` | ✅ supported |
| T1 | rank-gauss vs original target | `+0.024` | ✅ supported (BH q 0.060) |
| T8b | 4-arch ensemble vs single seed | `+0.021` | ✅ supported |
| T8a | 3-seed ensemble vs single seed | `+0.010` | 🟡 suggestive |
| T5b | GNN+CORAL vs locked GNN | `-0.058` | ✅ supported (CORAL worse) |
| T4, T6b, T7 | base pairs `+0.002`, GNN+Omni `-0.004`, external affinity `+0.005` | | ⚪ all not supported |

<details>
<summary><b>📊 Full results table (all numbers, seeds, splits)</b></summary>

All rows are locked TEST, split B, macro Spearman, grouped by `cluster_id`, 2000 resamples. Source: [`MODEL/RESULTS/statistical_uncertainty.csv`](../RESULTS/statistical_uncertainty.csv). Seeds 42, 123, 2026 unless stated (T7 uses 42, 123, 7).

| comparison (A vs B) | diff | 95% CI | seeds A>B | verdict | BH q |
|---|---|---|---|---|---|
| T2 locked GNN vs CNN | +0.063 | 0.035 to 0.090 | 3/3 | supported | 0.002 |
| T3a locked GNN vs ExtraTrees rank-gauss | +0.030 | 0.004 to 0.055 | 3/3 | supported | 0.048 |
| T3b locked GNN vs LightGBM (seeds 42, 123 paired) | +0.046 | 0.020 to 0.075 | 2/2 | supported | 0.002 |
| T1 rank-gauss vs original target (rel big) | +0.024 | 0.001 to 0.046 | 3/3 | supported | 0.060 |
| T4 base pairs vs backbone only | +0.002 | -0.015 to 0.018 | 2/3 | not supported | 0.860 |
| T5b GNN+CORAL vs locked GNN | -0.058 | -0.088 to -0.026 | 0/3 | supported (CORAL worse) | 0.002 |
| T6b GNN+Omni vs locked GNN | -0.004 | -0.026 to 0.017 | 0/3 | not supported | 0.775 |
| T7 external affinity vs data only | +0.005 | -0.001 to 0.011 | 1/3 | not supported | 0.172 |
| T8a 3-seed ensemble vs single seed | +0.010 | 0.004 to 0.016 | 2/3 | suggestive | 0.002 |
| T8b 4-arch ensemble vs single seed | +0.021 | 0.011 to 0.031 | 3/3 | supported | 0.002 |
| R1 locked GNN vs ridge | +0.064 | 0.034 to 0.094 | 3/3 | supported | 0.002 |

- Over all 70 primary units: 34 supported, 15 suggestive, 21 not supported. 45 of 70 have BH q < 0.05.
- Supported or suggestive units with q at or above 0.05 include T1 on A (0.050) and B (0.060), T8c (0.051), T9 on D_Qb (0.067).
- The earlier validation dry run (B, 3 seeds) gave the same direction for T1, T2, T3, T5, T6 (negative), T7 (null) and T8. T4 depended on the configuration (+0.037 for rel big, about 0 for the two id-both pairs). Values are in `results/val_dryrun_statistical_uncertainty.csv`.

</details>

<p align="center">
  <img src="../PRESENTATION/figures/fig08_external_information.png" width="700" alt="External information paired differences on TEST">
</p>
<p align="center"><sub>Paired differences for T5 to T7 on TEST split B (left). Hybrids with CORAL are clearly worse, the others include zero.</sub></p>

<p align="center">
  <img src="../PRESENTATION/figures/fig06_rankgauss_ablation.png" width="700" alt="Rank-gauss vs original target, paired on TEST">
</p>
<p align="center"><sub>T1 on A, B and E with paired CIs (rel architecture, not the locked sage). Ranking improves on A and B; E is not supported.</sub></p>

---

## 🧩 How the analysis works

### The verdict rule
The CI is the 95% interval of the difference between the seed-averaged predictions of A and B. For T8a and T8b it is the interval of the average of the per-seed differences.
- **supported:** interval does not contain zero, and every seed pair has the same sign.
- **suggestive:** interval does not contain zero, but seeds disagree, or only one seed pair exists, or a reference model has one seed only (its single seed is reused for all three).
- **not supported:** interval contains zero.
- The same rule is applied to all six metrics. Macro Spearman is primary. For MAE and RMSE a negative difference means A is better.

### What was run
- **Validation dry run** on split B: 8 comparison families (`comparisons.yaml`), 3507 rows, 1312 clusters. Not test results.
- **Locked TEST analysis:** 25 comparison ids, 70 comparison-by-split units, defined in `COMPARISONS` in `run_test_analysis.py`.
- **Examples:** T1 rank-gauss vs original target, T2 GNN vs CNN, T3 GNN vs ExtraTrees / LightGBM, T4 base pairs vs backbone only, T5 and T6 GNN+CORAL / GNN+Omni vs GNN, T7 external affinity vs data only, T8 ensemble vs single seed, R1 to R3 references (ridge, Omni, CORAL), T9 transform control.
- **Sensitivity run** grouped by `sequence_id` (not counted in the multiple-comparison count).
- **Checks:** independent metric recomputation and a replicate-reliability recheck.

### Lock
- The tool was built and checked on validation predictions only.
- It refuses to run on test unless [`MODEL/RESULTS/final_evaluation_manifest.json`](../RESULTS/final_evaluation_manifest.json) exists and says `"locked": true`. The lock was written 2026-12-02T09:36:19Z UTC, before any test prediction.
- After the lock, the tool, models and comparisons were not changed because of test numbers.

### Step by step
1. **Build the bootstrap** (`paired_bootstrap.py`). Input: two prediction files, group ids. Method: draw clusters with replacement, recompute metrics per draw (tie-aware weighted ranks, tested against scipy; `tests/`). Output: difference, CI, fraction of draws with A better.
2. **Dry run on validation** (`run_comparisons.py --stage val`, `comparisons.yaml`, `val_pred_index.json`). Output: `results/`.
3. **Lock check.** The test stage reads the manifest and stops if it is not locked.
4. **Test run** (`run_test_analysis.py`). Input: `MODEL/FINAL_EVALUATION/prediction_index.json` and split manifests. Output: `results_test/test_comparisons_*.csv`, `model_ci_test_*.csv`. For C and D folds only clusters containing the held-out protein are resampled.
5. **Verdict and multiple comparisons** (`finalize_test_outputs.py`). BH q-values over the 70 primary p-values. Bonferroni (0.05/70) is below the resolution of 2000 draws (smallest two-sided p is 0.001), so it was not evaluated. CIs themselves are not corrected.
6. **Metric check** (`check_final_metrics.py`). Recomputes all six metrics with scipy and numpy: 4104 values compared, 0 mismatches above 1e-6.
7. **Deliverables** copied to `MODEL/RESULTS/`: `statistical_uncertainty.csv`, `statistical_model_ci_test.csv`, `val_test_gap.csv`.

---

## 📁 Files and how to rerun

<details>
<summary><b>📁 File list and commands</b></summary>

| path | content |
|---|---|
| [`paired_bootstrap.py`](paired_bootstrap.py) | bootstrap function and CLI |
| [`comparisons.yaml`](comparisons.yaml), [`run_comparisons.py`](run_comparisons.py) | validation comparison suite |
| [`run_test_analysis.py`](run_test_analysis.py) | test comparison definitions and runner |
| [`finalize_test_outputs.py`](finalize_test_outputs.py), [`check_final_metrics.py`](check_final_metrics.py) | verdicts, BH q-values, metric recomputation |
| [`classical_rg/`](classical_rg/), [`run_classical_rg.py`](run_classical_rg.py) | rank-gauss ExtraTrees and LightGBM re-run for the validation dry run |
| [`replicate_reliability.py`](replicate_reliability.py), `results/replicate_reliability*.csv` | replicate agreement recheck |
| [`results/`](results/), [`results_test/`](results_test/), [`logs_test/`](logs_test/) | validation and test outputs |
| [`tests/test_paired_bootstrap.py`](tests/test_paired_bootstrap.py) | 7 unit tests |

Reproduce (test stage):

```bash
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

</details>

---

## ⚠️ Caveats

> **Read this before quoting numbers.**
> - The CI covers finite-test-set uncertainty for the fixed trained models. It does not include retraining variance beyond the 3 seeds.
> - It does not remove the dependence of the test sets on development choices (M1 to M4 in [`MODEL/RESULTS/leakage_audit.md`](../RESULTS/leakage_audit.md)). Read verdicts as uncorrected 95% intervals.
> - Some comparisons are not matched (T2 architecture, T3 model class, T5b and T6b hybrids built on rel, not on the locked sage). Ensembles contain the single seed, so T8 is not an independent comparison.
> - Reference models with one seed (ridge, CORAL on A, E, C, D, the T9 control) are capped at "suggestive".
> - Replicate reliability: the pooled value ranges from 0.36 to 0.79 depending on method, and per-protein CIs are wide. It is not an upper bound on model performance.

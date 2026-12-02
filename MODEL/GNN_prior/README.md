<div align="center">

# 💎 GNN_prior (v2-prior): GNN plus crystal-structure features
### The locked GNN plus label-free features from public crystal complexes

![version](https://img.shields.io/badge/version-v2--prior-blue)
![gain](https://img.shields.io/badge/TEST%20C__Qb%20gain-%2B0.039%20supported-green)
![run](https://img.shields.io/badge/TEST%20run-one--time%20post--hoc-yellow)
![seeds](https://img.shields.io/badge/seeds-42%20%7C%20123%20%7C%202026-orange)

</div>

> Added 11 label-free crystal-complex features to the locked GNN. No reliable gain for seen proteins, a small one for some held-out proteins.

⬅️ [Main README](../../README.md) · [MODEL overview](../README.md)

<p align="center">
  <img src="figures/gnn_prior_vs_v1_test.png" width="760" alt="GNN_prior versus v1 on locked TEST, per split">
</p>
<p align="center"><sub>3-seed ensemble TEST macro Spearman for v1 (gray) and GNN_prior (blue) on each split.</sub></p>

---

## 🎯 At a glance

| | |
|---|---|
| **Question** | The locked GNN (`sage_big_rg_scal`, v1) has only 5 row scalars. Do 11 label-free features from public crystal complexes (PP7 2QUX, MS2 1ZDI, Qb 4L8H) help? |
| **What we did** | Added all 11 to the row scalars (16 in total), no selection, no tuning. A collaborator supplied the template features. Rules fixed before any result (`VERSION.md`). |
| **Best result** | Ensemble gain over v1 (locked TEST, 3 seeds): C_Qb +0.039 [0.025, 0.053], C_MS2 +0.016 [0.004, 0.027]. On B: +0.016 [0.001, 0.032], suggestive. |
| **Verdict** | No reliable gain on A, B, E (seen proteins). Gain on held-out protein only for C_MS2 and C_Qb; D shows no supported gain. |
| **Protein input** | Id form (A, B, E): protein-id embedding. Agnostic form (C, D): no id embedding; the 11 template features carry the protein's crystal information. |

---

## 🧪 Models we tried

The two forms are scored on different splits, so they are not ranked against each other. Earlier validation-only results are kept apart from TEST.

| model | form | what changes | TEST result |
|---|---|---|---|
| **`sage_big_rg_scal_prior`** | id form | v1 recipe plus 11 `tmpl_*` features | A `0.4340` · B `0.4073` · E `0.3889` (mean of 3 seeds) |
| **`agnostic_rg_unseen_pooled_prior`** | agnostic form | v1 agnostic recipe plus the same 11 features | mean over folds: C `0.3834` · D `0.3295` (3 seeds) |

**Earlier validation-only try** (`GNN_templatefeat`): same 11 features, 5 seeds, shuffled control. Not supported on B (+0.003), A (-0.005), E (-0.015) (VAL).

So what: the features add nothing reliable when the protein is known. They help a little for a held-out protein, but that uses crystal knowledge of that protein, so it is not a like-for-like gain.

<details>
<summary><b>📊 Full results table (all numbers, seeds, splits)</b></summary>

All numbers are locked TEST, macro Spearman (C/D: Spearman within the held-out protein), 3 seeds (42, 123, 2026), mean +- sd, and 3-seed ensemble. Source: `FINDINGS.md`, `results/test_metrics.csv`. Difference = ensemble GNN_prior minus ensemble v1, paired cluster bootstrap (2000 resamples).

| model | key setting | split | v1 mean +- sd | GNN_prior mean +- sd | v1 ens | GNN_prior ens | diff (ens) [95% CI] | verdict |
|---|---|---|---|---|---|---|---|---|
| `sage_big_rg_scal_prior` (id form) | v1 recipe plus 11 `tmpl_*` features; protein-id embedding; 16 row scalars; 181,193 to 184,009 params | A | 0.4406 +- 0.0052 | 0.4340 +- 0.0051 | 0.4492 | 0.4456 | -0.004 [-0.015, 0.007] | not supported |
| | | B | 0.3966 +- 0.0125 | 0.4073 +- 0.0146 | 0.4068 | 0.4232 | +0.016 [0.001, 0.032] | suggestive |
| | | E | 0.3919 +- 0.0139 | 0.3889 +- 0.0051 | 0.4151 | 0.4046 | -0.011 [-0.025, 0.005] | not supported |
| `agnostic_rg_unseen_pooled_prior` (agnostic form) | v1 agnostic recipe plus the same 11 features; `rel` layers; no protein-id embedding; target `rg_unseen_pooled`; 242,585 to 245,401 params | C_PP7 | 0.3710 +- 0.0077 | 0.3840 +- 0.0196 | 0.3838 | 0.3917 | +0.008 [-0.002, 0.017] | not supported |
| | | C_MS2 | 0.3245 +- 0.0110 | 0.3476 +- 0.0106 | 0.3418 | 0.3575 | +0.016 [0.004, 0.027] | supported |
| | | C_Qb | 0.3880 +- 0.0096 | 0.4186 +- 0.0096 | 0.3929 | 0.4315 | +0.039 [0.025, 0.053] | supported |
| | | D_PP7 | 0.2710 +- 0.0046 | 0.2782 +- 0.0089 | 0.2813 | 0.2898 | +0.009 [-0.022, 0.040] | not supported |
| | | D_MS2 | 0.3622 +- 0.0085 | 0.3503 +- 0.0178 | 0.3798 | 0.3722 | -0.008 [-0.043, 0.027] | not supported |
| | | D_Qb | 0.3368 +- 0.0097 | 0.3601 +- 0.0172 | 0.3479 | 0.3628 | +0.015 [-0.012, 0.042] | not supported |

- v1 baselines are untouched, in MODEL/GNN: `sage_big_rg_scal` and `agnostic_rg_unseen_pooled`.
- Mean over folds: C 0.3612 (v1) to 0.3834 (prior); D 0.3233 to 0.3295. Validation sanity check (VAL, 3 seeds, `results/val_sanity.csv`): A -0.004, B -0.001, E -0.001, C/D +0.001 to +0.023.
- Only C_Qb survives a Bonferroni correction (0.05/9).

### Earlier validation-only test (GNN_templatefeat, folder not present locally)

From `MODEL/RESULTS/FINAL_RESEARCH_REPORT.md` section 27 B4: the same 11 features added to the locked GNN, 5 seeds, with a shuffled-feature control, validation only.
- Not supported on B (+0.003), A (-0.005), E (-0.015) and the unseen-protein stand-in (+0.001).
- Supported gains only in protein-agnostic C and D validation folds (+0.016 to +0.032), which the shuffled control partly reproduces.
- No test run was authorised for that version.

</details>

---

## 🧩 How each model works

### Id form (A, B, E)
- **Input:** RNA sequence and dot-bracket graph (dense GraphSAGE), 16 row scalars (5 v1 scalars: mfe, three WT edit distances, own-WT distance; plus 11 `tmpl_*`).
- **Protein:** id embedding at the head (one model for all three proteins).
- **Architecture:** dense GraphSAGE, hidden 128, 4 residual blocks, dropout 0.2, mean pooling, head after pooling and protein-id embedding; head first layer has 11 extra columns (+2816 weights). 181,193 to 184,009 params.
- **Target:** per-protein rank-gauss from train rows. Features: global z-score over TRAIN rows.
- **Training:** Huber delta 1, AdamW lr 2e-3, wd 1e-2, batch 128, OneCycle, 60 epochs, patience 12 on validation macro Spearman, grad clip 1, seeds 42, 123, 2026.
- **Result (TEST):** A 0.4340, B 0.4073, E 0.3889 (mean of 3 seeds).

### Agnostic form (C, D)
- **Input:** RNA graph and 16 row scalars.
- **Protein:** none (no id embedding). The 11 template features are the only protein-specific input and come from the held-out protein's crystal structure.
- **Architecture:** as the baseline `agnostic_rg_unseen_pooled`: `rel` layers (not sage), no protein-id embedding. 242,585 to 245,401 params.
- **Target:** `rg_unseen_pooled`. Other training settings as above.
- **Result (TEST):** C mean 0.3834, D mean 0.3295.

---

## 📁 Files and how to rerun

<details>
<summary><b>Show files and commands</b></summary>

| file or folder | what it does |
|---|---|
| [`VERSION.md`](VERSION.md), [`FINDINGS.md`](FINDINGS.md) | rules fixed before results; full findings |
| [`core.py`](core.py), [`models_gnn.py`](models_gnn.py), [`models_hybrid.py`](models_hybrid.py), [`configs.py`](configs.py) | copies of baseline code with the 11-feature change |
| [`sweep.py`](sweep.py) | trains the id form (A, B, E) |
| [`protein_agnostic_cd/`](protein_agnostic_cd/) | agnostic form for C and D (`agnostic_cd.py`, `predict_rows.py`) |
| [`data/template_features_aligned.csv`](data/template_features_aligned.csv) | the 11 features for all 25,063 rows |
| [`predict_split.py`](predict_split.py) | val or test predictions (test needs a locked addendum manifest) |
| [`compute_metrics.py`](compute_metrics.py), [`compare_v1.py`](compare_v1.py), [`make_addendum.py`](make_addendum.py) | metrics, paired comparison with v1, addendum manifest |
| [`runs/`](runs/), [`predictions/`](predictions/), [`results/`](results/), [`logs/`](logs/) | checkpoints and validation predictions; test predictions; tables; logs |

Rerun (from `/home/ec2-user/SageMaker/finalRUN`):

```bash
PY=/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
$PY MODEL/GNN_prior/sweep.py --name sage_big_rg_scal_prior --split A B E --seed 42 123 2026
$PY MODEL/GNN_prior/protein_agnostic_cd/agnostic_cd.py --split C_PP7 C_MS2 C_Qb D_PP7 D_MS2 D_Qb --seed 42 123 2026
$PY MODEL/GNN_prior/predict_split.py --partition val
$PY MODEL/GNN_prior/make_addendum.py
$PY MODEL/GNN_prior/predict_split.py --partition test
$PY MODEL/GNN_prior/compute_metrics.py
$PY MODEL/GNN_prior/compare_v1.py cluster_id
$PY MODEL/GNN_prior/compare_v1.py sequence_id
```

`predict_split.py --partition test` refuses unless `MODEL/RESULTS/final_evaluation_manifest_gnn_prior_addendum.json` has `"locked": true`. The feature CSV is regenerated from the collaborator's `make_template_features.py` (sha256 9038f686...), run with `python -I` on a copy in a separate directory over `rawdata/interactions.csv`.

</details>

---

## ⚠️ Caveats

> **Read this before quoting numbers.**
> - One-time post-hoc TEST run: v1 test results were already known, and test was run once after the addendum manifest was locked. Not an independent confirmation.
> - C and D validation holds only seen proteins, so validation gains (+0.014 to +0.023) did not predict D test results.
> - For C and D the gain uses crystal information of the held-out protein that the baseline lacks. Call it prior-knowledge-assisted.
> - Seed sd (0.005 to 0.020) is as large as many differences; per-seed differences change sign in 5 of 9 splits. CIs do not include retraining noise.
> - Test sets share rows with other protocols' train/val, and 80 to 81 percent of C test RNAs occur in training (limits M1, M4 of `leakage_audit.md`). R2, MAE, RMSE in C/D depend on calibration.

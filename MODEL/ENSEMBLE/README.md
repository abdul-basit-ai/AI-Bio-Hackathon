<div align="center">

# 🤝 Family ensembles
### Validation blends of the best run of each model family

![scope](https://img.shields.io/badge/scope-VAL%20only%2C%20split%20B-lightgrey)
![best](https://img.shields.io/badge/VAL%20B%20best-single__GNN%200.456-blue)
![blend](https://img.shields.io/badge/best%20blend-ridge%20stack%200.437-orange)
![verdict](https://img.shields.io/badge/verdict-GNN%20better%20alone-green)

</div>

> Blended the best run of each model family on split B. The blend did not beat the GNN alone.

⬅️ [Main README](../../README.md) · [MODEL overview](../README.md)

<p align="center">
  <img src="figures/ensemble_val_B.png" width="760" alt="Family blends vs single families, split B, VAL">
</p>
<p align="center"><sub>VAL macro Spearman on split B (one blend run); blends are blue, single families are gray.</sub></p>

---

## 🎯 At a glance

| | |
|---|---|
| **Question** | Do the model families make different errors, so that blending them helps? |
| **What we did** | Took the best registry run of each family and blended their validation predictions on split B. |
| **Best result** | Single GNN 0.456 macro Spearman (VAL, B). Best blend: positive ridge stack 0.437. Mean of all families 0.424. |
| **Verdict** | Weak families pull the blend down; the GNN is better alone. |
| **Protein input** | Inherited from each base model (see their folders); the blend itself has none. |

Seed ensembles and the 4-architecture GNN ensemble matter more for the final model and are reported elsewhere (see Caveats and below).

---

## 🧪 Models we tried

VAL only, split B, 3507 validation rows, one blend run. Ranked by macro Spearman.

| rank | name | type | idea | macro Spearman (VAL, B) |
|:---:|---|---|---|:---:|
| 🥇 | **single_GNN** | single family | one family alone | **0.456** |
| 🥈 | ridge_stack_groupcv | blend | positive ridge on z-scored family predictions | 0.437 |
| 🥉 | mean_all_families | blend | equal-weight average of per-protein z-scored predictions | 0.424 |
|  | single_DEEP_LEARNING | single family | one family alone | 0.420 |
|  | single_TRANSFER_LEARNING | single family | one family alone | 0.406 |
|  | single_CLASSICAL_ML (extra_trees) | single family | one family alone | 0.384 |
|  | single_OMNI | single family | one family alone | 0.322 |
|  | single_CORAL | single family | one family alone | 0.301 |

Locked-test ensembles (3-seed GNN ensemble 0.407, 4-architecture x 3-seed GNN ensemble 0.418 on B) are in `MODEL/RESULTS/FINAL_RESEARCH_REPORT.md` and `MODEL/RESULTS/final_model_comparison.csv`. The evaluation code is in `MODEL/FINAL_EVALUATION`.

<details>
<summary><b>📊 Full results table (all numbers, seeds, splits)</b></summary>

VAL only, split B, validation rows (3507), one blend run (`results/blend_B.json`). No test data used. Single families use the same z-scoring, for comparison.

| Name | Idea | Key setting | Macro Spearman (VAL) | Pooled Spearman (VAL) |
|---|---|---|---|---|
| single_GNN | One family alone | none | 0.456 | 0.507 |
| ridge_stack_groupcv | Positive-weight ridge on the z-scored predictions | alpha=10, positive weights, 5-fold GroupKFold on `cluster_id`, out-of-fold scores | 0.437 | 0.464 |
| mean_all_families | Average of per-protein z-scored predictions of the best run of each family | equal weights | 0.424 | 0.448 |
| single_DEEP_LEARNING | One family alone | none | 0.420 | 0.445 |
| single_TRANSFER_LEARNING | One family alone | none | 0.406 | 0.414 |
| single_CLASSICAL_ML (extra_trees) | One family alone | none | 0.384 | 0.404 |
| single_OMNI | One family alone | none | 0.322 | 0.333 |
| single_CORAL | One family alone | none | 0.301 | 0.314 |

Members chosen: CLS_extra_trees, CORAL_A4_rna4_cross0, DEEP_LEARNING_multitask_cnn_ss_separate_z_rank, GNN_protein_conditioned_rel_bbbp_id_head_big_rg_rank, OMNI_B2_b10_first-prot-rna, TL_V1_vienna.

</details>

---

## 🧩 How each model works

### mean_all_families
- **Input:** saved validation predictions (`predictions_val.csv`) of one run per family. Base models use RNA and protein as in their own folders.
- **Output:** one z-scored score per row.
- **Architecture:** per family, take the registry experiment with the best VAL macro Spearman (mean over seeds if several); z-score predictions inside each protein; average over families.
- **Target:** y is z-scored per protein for scoring.
- **Training:** none.
- **Result:** macro 0.424 (VAL, B).

### ridge_stack_groupcv
- **Input:** same as above.
- **Architecture:** positive Ridge (alpha 10) fits weights on the z-scored family predictions; scored out of fold with 5-fold GroupKFold by `cluster_id`.
- **Result:** macro 0.437 (VAL, B). The script prints fitted weights on all rows; they are not stored in the JSON.

---

## 📁 Files and how to rerun

<details>
<summary><b>Show files and commands</b></summary>

| File | What it does |
|---|---|
| [`blend.py`](blend.py) | Reads the registry, picks the best run per family, blends, writes `results/blend_<split>.json` and two registry rows (ENS_mean_families, ENS_ridge_stack) |
| [`results/blend_B.json`](results/blend_B.json) | Output for split B |

Rerun (from this folder; needs `MODEL/RESULTS/experiment_registry.csv` and the saved validation predictions of each family):

```bash
python blend.py B
```

</details>

---

## ⚠️ Caveats

> **Read this before quoting numbers.**
> - VAL only. The best run per family is picked on the same validation rows that are then scored, so the numbers are optimistic. The stack uses grouped CV, the plain mean does not need fitting.
> - Only split B was run.
> - The stack weights are fitted on validation predictions, so a stack could not be applied to test without refitting.
> - Predictions are z-scored per protein over the validation rows, so this is an analysis of validation ranking, not a ready-to-deploy predictor.

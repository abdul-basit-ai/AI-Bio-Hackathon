# ENSEMBLE

## What we did and why
We asked: do the model families make different errors, so that blending them helps?
We took the best run of each family from the registry and blended their validation predictions on split B.
Headline (VAL, split B): the blend of all families (0.424 macro) is worse than the best single family, the GNN (0.456). A positive ridge stack with grouped CV gives 0.437, also below the GNN alone. So the family blend did not help.
The ensembles that matter for the final model (seed ensembles and the 4-architecture GNN ensemble) are reported elsewhere, see below.

## Models we tried and results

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

![Family blends vs single families, split B, VAL](figures/ensemble_val_B.png)

Figure: VAL macro Spearman on split B; blends are blue, single families are gray.

Members chosen: CLS_extra_trees, CORAL_A4_rna4_cross0, DEEP_LEARNING_multitask_cnn_ss_separate_z_rank, GNN_protein_conditioned_rel_bbbp_id_head_big_rg_rank, OMNI_B2_b10_first-prot-rna, TL_V1_vienna.

So what: weak families pull the blend down; the GNN is better alone.
Locked-test ensembles (3-seed GNN ensemble 0.407, 4-architecture x 3-seed GNN ensemble 0.418 on B) are in `MODEL/RESULTS/FINAL_RESEARCH_REPORT.md` and `MODEL/RESULTS/final_model_comparison.csv`, and the evaluation code is in `MODEL/FINAL_EVALUATION`.

## Model by model

**mean_all_families**
- Input: saved validation predictions (`predictions_val.csv`) of one run per family. The base models use RNA and protein as described in their own folders.
- Output: one z-scored score per row.
- Architecture: for each family, take the registry experiment with the best VAL macro Spearman (mean over seeds if there are several); z-score predictions inside each protein; average over families.
- Target: y is z-scored per protein for scoring.
- Training: none.
- Result: macro 0.424 (VAL, B).

**ridge_stack_groupcv**
- Same inputs. Positive Ridge (alpha 10) fits weights on the z-scored family predictions; scored out of fold with 5-fold GroupKFold by `cluster_id`.
- Result: macro 0.437 (VAL, B). The script also prints fitted weights on all rows; they are not stored in the JSON.

## Files

| File | What it does |
|---|---|
| `blend.py` | Reads the registry, picks the best run per family, blends, writes `results/blend_<split>.json` and two registry rows (ENS_mean_families, ENS_ridge_stack) |
| `results/blend_B.json` | Output for split B |

Rerun: `python blend.py B` (from this folder; needs `MODEL/RESULTS/experiment_registry.csv` and the saved validation predictions of each family).

## Caveats
- VAL only. The best run per family is picked on the same validation rows that are then scored, so the numbers are optimistic. The stack uses grouped CV, the plain mean does not need fitting.
- Only split B was run.
- The stack weights are fitted on validation predictions, so a stack could not be applied to test without refitting.
- Predictions are z-scored per protein over the validation rows, so this is an analysis of validation ranking, not a ready-to-deploy predictor.

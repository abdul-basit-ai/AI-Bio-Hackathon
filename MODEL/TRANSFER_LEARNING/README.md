# TRANSFER_LEARNING: external data and extra features

## What we did and why
Question: can outside information help predict rscore? We tested two sources. (1) A public MS2 hairpin affinity library (Buenrostro et al. 2014, 129,248 variants). (2) ViennaRNA folding features computed from sequence only.
We added these as extra features to a tree model (LightGBM + ExtraTrees) on split B, and checked how much the external library overlaps our data.
Outcome (validation only, 3 seeds): external affinity gives no gain (mean 0.409 vs 0.409 baseline). ViennaRNA gives a small gain (+0.005, 0.414), not proven. We did not try pretrain-then-finetune. No locked TEST run.

## Models we tried and results
All use the RNA (hand-built features from `COMMON.features`) with no learned protein embedding. Protein enters through `COMMON.features` (the baseline recipe; protein identity is part of the features) and the target is rank-gauss per protein. One model pair is trained on all proteins. All numbers are VAL, split B, macro per-protein Spearman. Seeds 42, 7, 123 where available. Source: `FINDINGS.md`, `*/results/metrics.json`. No test numbers.

| Name | Idea | Extra features | LGBM (seed 42) | ET (seed 42) | avg-rank (seed 42) | avg-rank seeds 42 / 7 / 123 | mean |
|---|---|---|---|---|---|---|---|
| B0_baseline | Current feature recipe | none | 0.3968 | 0.4039 | 0.4085 | 0.4085 / 0.4087 / 0.4101 | 0.409 |
| V1_vienna | Add ViennaRNA features | MFE, ensemble energy, gap, diversity, P(MFE), per-position unpaired and max pair probability | 0.4061 | 0.4106 | 0.4164 | 0.4164 / 0.4160 / 0.4092 | 0.414 |
| X1_ext_affinity | Add predicted MS2 affinity | affinity model prediction on best 19-nt window, window Hamming and position, OOF flag. Mode strict | 0.3892 | 0.4021 | 0.4042 | 0.4042 / 0.4149 / 0.4082 | 0.409 |
| X2_vienna_ext | Both of the above | Vienna + affinity | 0.4034 | 0.4072 | 0.4134 | 1 seed | |
| X3_ext_exactonly | X1, but only exact held-out matches removed from the library | affinity, as X1 | 0.3906 | 0.4060 | 0.4075 | 1 seed | |

Models inside each: LightGBM (600 trees, lr 0.03, 31 leaves, subsample 0.8, colsample 0.5) and ExtraTrees (400 trees, min leaf 2, max features 0.5). Final prediction = average of the two ranks (`avg`). Affinity model: LightGBM (400 trees, lr 0.05), 5-fold, out-of-fold predictions for in-library rows.

Protein transfer matrix (`protein_transfer_matrix`, train on one protein, test on another, no protein id, ExtraTrees, VAL Spearman, no_own_wt variant): PP7 to PP7 0.468, MS2 to MS2 0.337, Qb to Qb 0.386; cross-protein values range 0.278 to 0.341.
Overlap audit: 293 of 8,526 MS2 rows (3.4%) match the library exactly; 896 (10.5%) are within edit distance 2.

So what: external MS2 data is real but too narrow (near-WT only, 96% of labels at the detection floor, one protein) to help. Vienna features are a marginal gain.

![TRANSFER_LEARNING VAL macro Spearman per experiment, split B, seed 42](figures/readme_figure.png)

Figure: VAL avg-rank macro Spearman (seed 42, split B) for each experiment (grey = baseline).

## Model by model
Common setup. Input: our feature matrix (standardised on train rows) with optional extra columns. Output: predicted rank-gauss score for the val rows. Target: per-protein rank-gauss built from train rows only. Training: no epochs or early stopping (tree models), fixed hyperparameters above, seed set by `--seed`. Split B only.

- **B0_baseline.** Input: baseline RNA features and protein-aware features. Result: avg 0.4085 (seed 42).
- **V1_vienna.** Adds Vienna columns from `data/vienna_ours.csv` (RNA sequence only, no protein input). Result: avg 0.4164 (seed 42), mean 0.414.
- **X1_ext_affinity.** Library sequences within Levenshtein 2 of any val or test RNA are removed (strict); the affinity model trains on the rest; train RNAs near WT get 5-fold out-of-fold predictions. Missing values filled with the train median plus a flag. Result: 0.4042 (seed 42), mean 0.409. The predicted affinity correlates with val MS2 rscore at 0.30 only for windows within Hamming 6 of WT (n=74) and not beyond (audit/affinity_vs_rscore.json). It also correlates positively with PP7 and Qb near WT, so it is a generic "similar to MS2 WT" signal.
- **X2_vienna_ext.** Both feature sets. Result: 0.4134.
- **X3_ext_exactonly.** Only exact held-out matches removed. Result: 0.4075.
- **protein_transfer_matrix.** ExtraTrees (300 trees) trained on one protein's train rows and scored on another's val rows. Shows how much is shared across proteins.

## Files
| Path | What |
|---|---|
| `run.py` | Runs one experiment (features, LGBM + ET, writes metrics, registry, S3 archive) |
| `prep_ext.py` | Converts the Table S2 spreadsheet to `data/ms2_ext.csv` |
| `vienna_feats.py` | Computes ViennaRNA features |
| `ext_feature.py` | Affinity model and per-RNA affinity feature |
| `audit/` | Overlap audit and affinity vs rscore check |
| `protein_transfer_matrix/` | Cross-protein transfer script and JSON |
| `seeds.sh`, `seeds.log` | Extra seeds 7 and 123 |
| `<exp>/`, `<exp>_s7/`, `<exp>_s123/` | Per-run config, metrics, val predictions |

Rerun: `python MODEL/TRANSFER_LEARNING/run.py --exp X1_ext_affinity --split B --feats ext --mode strict --seed 42` (use `--feats vienna` for Vienna). Data prep: `prep_ext.py`, then `vienna_feats.py` (commands in FINDINGS.md).

## Caveats
- Validation only, split B only. Splits A, C, D, E were not run.
- Differences are within seed noise (about 0.005 to 0.01). The Vienna gain has 2 of 3 seeds clearly positive and no significance test.
- Leakage control: library neighbours of val and test RNAs were removed, but train RNAs near WT get predictions from a model that saw their neighbours. This asymmetry remains.
- Affinity labels are heavily censored (affinity model CV Spearman only 0.26 to 0.29) and the library covers only MS2.
- Pretrain-then-finetune of a CNN or GNN was not done. The judgement that it would not help is untested.

<div align="center">

# 🌍 TRANSFER_LEARNING
### External data and extra features added to a tree model

![family](https://img.shields.io/badge/family-Transfer%20Learning-blue)
![best](https://img.shields.io/badge/best-VAL%20B%200.414%20V1__vienna-green)
![seeds](https://img.shields.io/badge/seeds-42%20%7C%207%20%7C%20123-orange)
![status](https://img.shields.io/badge/status-gain%20not%20proven-lightgrey)

</div>

> Tested outside data and ViennaRNA features on a tree model. External affinity gave no gain, Vienna a small unproven one.

⬅️ [Main README](../../README.md) · [MODEL overview](../README.md) · 📖 [Findings](FINDINGS.md)

<p align="center">
  <img src="figures/readme_figure.png" width="760" alt="VAL avg-rank macro Spearman per transfer experiment, split B">
</p>
<p align="center"><sub>VAL avg-rank macro Spearman, split B, seed 42, per experiment (grey = baseline).</sub></p>

---

## 🎯 At a glance

| | |
|---|---|
| **Question** | Can outside information help predict rscore? |
| **What we did** | Added a public MS2 hairpin affinity library (Buenrostro et al. 2014, 129,248 variants) and ViennaRNA folding features (sequence only) to LightGBM + ExtraTrees on split B. Also checked library overlap with our data. |
| **Best result** | V1_vienna 0.414 mean avg-rank macro Spearman (VAL, B, 3 seeds) vs baseline 0.409. |
| **Verdict** | External affinity: no gain (0.409 vs 0.409). Vienna: +0.005, not proven. Pretrain-then-finetune was not tried. No locked TEST run. |
| **Protein input** | Protein-agnostic learned input: no embedding. Protein identity enters only through `COMMON.features` (baseline recipe). One model pair for all proteins. |

---

## 🧪 Models we tried

Ranked by avg-rank macro Spearman (VAL, split B): the mean over seeds where there are several, otherwise the single run. Ties share a medal.

| rank | experiment | what it adds | avg-rank macro Spearman (VAL, B) | seeds |
|:---:|---|---|:---:|:---:|
| 🥇 | **V1_vienna** | ViennaRNA features (energy, pairing probabilities) | **`0.414`** | 3 |
| 🥈 | X2_vienna_ext | Vienna plus affinity | `0.4134` | 1 |
| 🥉 | B0_baseline | current feature recipe, no extras | `0.409` | 3 |
| 🥉 | X1_ext_affinity | predicted MS2 affinity from the library | `0.409` | 3 |
| | X3_ext_exactonly | X1 but only exact held-out matches removed | `0.4075` | 1 |

Not ranked (different setup): **protein_transfer_matrix**, train on one protein, test on another. Same protein `0.337` to `0.468`, cross `0.278` to `0.341` (VAL).

**So what:** external MS2 data is real but too narrow (near-WT only, 96% of labels at the detection floor, one protein) to help. Vienna features are a marginal gain.

<details>
<summary><b>📊 Full results table (all numbers, seeds, splits)</b></summary>

All numbers are VAL, split B, macro per-protein Spearman. Seeds 42, 7, 123 where available. Source: `FINDINGS.md`, `*/results/metrics.json`. No test numbers. The target is rank-gauss per protein.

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

</details>

---

## 🧩 How each model works

**Common setup**
- **Input:** our feature matrix (standardised on train rows, hand-built `COMMON.features`) with optional extra columns.
- **Output:** predicted rank-gauss score for the val rows.
- **Target:** per-protein rank-gauss built from train rows only.
- **Training:** tree models, no epochs or early stopping, fixed hyperparameters, seed set by `--seed`. Split B only.

### B0_baseline
- **Input:** baseline RNA features and protein-aware features.
- **Result:** avg 0.4085 (seed 42).

### V1_vienna
- **Input:** adds Vienna columns from `data/vienna_ours.csv` (RNA sequence only, no protein input).
- **Result:** avg 0.4164 (seed 42), mean 0.414.

### X1_ext_affinity (and X2, X3)
- **Leakage control:** library sequences within Levenshtein 2 of any val or test RNA are removed (strict). The affinity model trains on the rest. Train RNAs near WT get 5-fold out-of-fold predictions. Missing values filled with train median plus a flag.
- **Result:** X1 0.4042 (seed 42), mean 0.409. X2 (both feature sets) 0.4134. X3 (only exact held-out matches removed) 0.4075.
- **Audit:** predicted affinity correlates with val MS2 rscore at 0.30 only for windows within Hamming 6 of WT (n=74), not beyond (audit/affinity_vs_rscore.json).
- **Reading:** it also correlates positively with PP7 and Qb near WT, so it is a generic "similar to MS2 WT" signal.

### protein_transfer_matrix
- **Setup:** ExtraTrees (300 trees) trained on one protein's train rows, scored on another's val rows.
- **Shows:** how much is shared across proteins.

---

## 📁 Files and how to rerun

<details>
<summary><b>Show files and commands</b></summary>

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

Rerun (use `--feats vienna` for Vienna). Data prep: `prep_ext.py`, then `vienna_feats.py` (commands in FINDINGS.md).

```
python MODEL/TRANSFER_LEARNING/run.py --exp X1_ext_affinity --split B --feats ext --mode strict --seed 42
```

</details>

---

## ⚠️ Caveats

> **Read this before quoting numbers.**
> - Validation only, split B only. Splits A, C, D, E were not run.
> - Differences are within seed noise (about 0.005 to 0.01). The Vienna gain has 2 of 3 seeds clearly positive and no significance test.
> - Leakage control: library neighbours of val and test RNAs were removed, but train RNAs near WT get predictions from a model that saw their neighbours. This asymmetry remains.
> - Affinity labels are heavily censored (affinity model CV Spearman only 0.26 to 0.29) and the library covers only MS2.
> - Pretrain-then-finetune of a CNN or GNN was not done. The judgement that it would not help is untested.

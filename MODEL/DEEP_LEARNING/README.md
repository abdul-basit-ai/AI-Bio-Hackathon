<div align="center">

# 🧠 DEEP_LEARNING
### From-scratch neural baselines: CNN, Transformer and BiGRU

![family](https://img.shields.io/badge/family-Deep%20Learning-blue)
![best](https://img.shields.io/badge/best-VAL%20B%200.3968-green)
![seeds](https://img.shields.io/badge/seeds-42%20%7C%20123%20%7C%202026-orange)
![status](https://img.shields.io/badge/status-below%20GNN-lightgrey)

</div>

> Tested small CNN, Transformer and BiGRU models trained from scratch. They stay below the GNN.

⬅️ [Main README](../../README.md) · [MODEL overview](../README.md) · 📖 [Findings](FINDINGS.md)

<p align="center">
  <img src="figures/readme_figure.png" width="760" alt="VAL macro Spearman per deep learning model, split B">
</p>
<p align="center"><sub>VAL macro Spearman on split B for every model (grey = no structure input).</sub></p>

---

## 🎯 At a glance

| | |
|---|---|
| **Question** | Does a small CNN, Transformer or BiGRU on one-hot sequence (with or without dot-bracket structure) get close to the GNN? Does multi-protein training or a rank-gauss target help a CNN? |
| **What we did** | Trained neural baselines on split B, 27-position RNA, one-hot ACGU, plus 3 dot-bracket channels when `struct=true`. |
| **Best result** | `cnn_ss_id_rg_scal` 0.3968 +- 0.0086 macro Spearman (VAL, B, 3 seeds). 3-seed ensembles: 0.402 (cnn_ss_id), 0.407 (cnn_ss_separate), 0.419 (cnn_ss_separate_rankgauss). |
| **Verdict** | Best single CNNs reach about 0.38-0.39 (0.42 as 3-seed ensemble), below the GNN. Structure adds about 0.03. Multi-task heads are not better than separate per-protein models. No locked TEST numbers exist. |
| **Protein input** | Differs per model: none (agnostic), id embedding, id picks the head, own-WT distance scalar, or separate models per protein. |

---

## 🧪 Models we tried

Ranked by macro Spearman (VAL, split B). Ties share a medal; the range row is placed by its top value.

| rank | model (folder) | what it is | macro Spearman (VAL, B) | seeds |
|:---:|---|---|:---:|:---:|
| 🥇 | **`cnn_ss_id_rg_scal`** (`ensemble_diversity`) | cnn_ss_id + rank-gauss + 5 scalars | **`0.397`** | 3 |
| 🥈 | Multi-task and separate (`multitask`) | shared heads vs one CNN per protein | `0.380` to `0.393` | 3 |
| 🥉 | Rank-gauss separate CNNs | best target variant | `0.392` | 3 |
| | Residual CNN + structure (`cnn_ss`), id | adds dot-bracket | `0.381` | 3 |
| | Residual CNN + structure (`cnn_ss`), idhead | adds dot-bracket | `0.380` | 3 |
| | Transformer (`transformer`), with structure | small, 2 layers | `0.376` | 3 |
| | CNN + own-WT distance (`cnn_ss_dist`) | one scalar as protein input | `0.370` | 1 |
| | Transformer (`transformer`), seq only | small Transformer, sequence only | `0.368` | 3 |
| | Residual CNN + structure (`cnn_ss`), agnostic | adds dot-bracket | `0.366` | 3 |
| | CNN, one-hot only (`cnn`), plain | no structure input | `0.350` | 1 |
| | CNN, one-hot only (`cnn`), with id | no structure input | `0.349` | 1 |
| | BiGRU (`gru_ss_id`) | worst of the family | `0.338` | 1 |
| | CNN, one-hot only (`cnn`), agnostic | no structure input | `0.336` | 1 |

**So what:** structure input and rank-gauss targets help a little. Architecture (CNN, Transformer, GRU) matters little. None beats the GNN.

<details>
<summary><b>📊 Full results table (all numbers, seeds, splits)</b></summary>

All numbers are VAL (validation), split B, macro per-protein Spearman, mean +- sd over seeds 42, 123, 2026 unless stated. Source: folder READMEs, `FINDINGS.md`, `MODEL/RESULTS/experiment_registry.csv`. Test was not used.

| Name (folder) | Idea | Key setting | Protein input | Seeds | VAL macro Spearman | VAL pooled Spearman |
|---|---|---|---|---|---|---|
| cnn/cnn_onehot_agnostic | One-hot CNN, no structure | cond=none | none | 1 | 0.3361 | 0.3376 |
| cnn/cnn_onehot_id | Same, with protein id | cond=id | id embedding | 1 | 0.3492 | 0.3837 |
| cnn/cnn_plain_id | Same without residual blocks | residual=false, cond=id | id embedding | 1 | 0.3499 | 0.3619 |
| cnn_ss/cnn_ss_agnostic | Residual CNN + structure | struct=true, cond=none | none | 3 | 0.3662 +- 0.0032 | 0.3676 |
| cnn_ss/cnn_ss_id | Residual CNN + structure + id | cond=id | id embedding | 3 | 0.3806 +- 0.0084 | 0.4366 |
| cnn_ss/cnn_ss_idhead | Shared CNN, 3 output heads | cond=idhead | id picks the head | 3 | 0.3798 +- 0.0012 | 0.4013 |
| cnn_ss/cnn_ss_dist | CNN + own-WT edit distance scalar | cond=dist | one scalar (distance to own protein WT) | 1 | 0.3699 | 0.3726 |
| transformer/tf_seq_id | Small Transformer, sequence only | cond=id | id embedding | 3 | 0.3676 +- 0.0054 | 0.4016 |
| transformer/tf_ss_id | Transformer + structure | cond=id | id embedding | 3 | 0.3763 +- 0.0054 | 0.4288 |
| transformer/tf_ss_dist | Transformer + structure + dist | cond=dist | scalar | 1 | 0.3584 | 0.3583 |
| gru/gru_ss_id | BiGRU + structure | cond=id | id embedding | 1 | 0.3376 | 0.3791 |
| multitask/cnn_onehot_separate | One CNN per protein, no structure | per_protein=true | separate models | 3 | 0.3448 +- 0.0076 | 0.3650 |
| multitask/cnn_ss_separate | One CNN+structure per protein (z + Huber) | per_protein=true | separate models | 3 | 0.3818 +- 0.0035 | 0.3924 |
| multitask/cnn_ss_multihead | Shared encoder, per-protein heads | cond=idhead | id picks the head | 3 | 0.3801 +- 0.0093 | 0.4020 |
| multitask/cnn_ss_separate_pz | Separate CNNs, per-protein z target | see Model by model | separate models | 3 | 0.3786 +- 0.0049 | 0.4142 |
| multitask/cnn_ss_separate_rankgauss | Separate CNNs, rank-gauss target | see Model by model | separate models | 3 | 0.3922 +- 0.0053 | 0.4563 |
| multitask/cnn_ss_separate_rg_mse | Separate CNNs, rank-gauss + MSE | see Model by model | separate models | 3 | 0.3846 +- 0.0065 | 0.4519 |
| multitask/cnn_ss_separate_rg_rank | Separate CNNs, rank-gauss + ranking loss | see Model by model | separate models | 3 | 0.3884 +- 0.0059 | 0.4493 |
| multitask/cnn_ss_separate_z_rank | Separate CNNs, z + ranking loss | see Model by model | separate models | 3 | 0.3932 +- 0.0110 | 0.3809 |
| ensemble_diversity/cnn_ss_id_rg_scal | cnn_ss_id + rank-gauss + 5 scalar features | scalars=true, target=rg | id embedding | 3 | 0.3968 +- 0.0086 | 0.4738 |

3-seed prediction ensembles (from FINDINGS.md): cnn_ss_id 0.402, cnn_ss_separate 0.407, cnn_ss_separate_rankgauss 0.419 macro.

Other splits (seed 42, macro): A best 0.412 (separate CNN); E agnostic 0.335 vs id 0.305; C and D have only seen proteins in val, so they do not measure unseen-protein transfer.

</details>

---

## 🧩 How each model works

**Shared by all models**
- **Input:** sequence padded to 27, mask, one-hot ACGU (4 channels), plus dot-bracket one-hot (3 channels) when `struct=true`.
- **Output:** one scalar rscore (transformed target space).
- **Head:** Linear(enc + cond) - GELU - Dropout(0.1) - Linear(128 -> 1; 3 for idhead). Hidden 64, dropout 0.1.
- **Training** (config.yaml, `GNN/configs.py`, `GNN/core.py`): AdamW lr 2e-3, wd 0.01, batch 128, OneCycleLR, up to 60 epochs, early stopping patience 12 on val macro Spearman, Huber loss (delta 1) unless stated. Default target: global z-score of rscore.

### CNN (cnn, cnn_ss)
- **Architecture:** input conv (kernel 5) to 64 channels, then 2 residual blocks (two conv k=5, GELU, dropout, BatchNorm, skip). Plain variant: 2 non-residual conv blocks.
- **Pooling:** masked mean and max concatenated (128 dims).
- **Protein input:** cond=id: 16-dim embedding concatenated to the pooled vector. cond=dist: own-WT edit distance as one scalar. cond=none: nothing.
- **Size:** about 101k to 103k parameters (registry).
- **Result:** cnn_ss_id VAL macro 0.381 (B, 3 seeds); one-hot only 0.349 (1 seed).

### Transformer
- **Architecture:** Linear(7 or 4 -> 64) plus learned position embedding, 2 pre-norm encoder layers, 4 heads, feed-forward 128, GELU. Masked mean pooling (64 dims). About 80k parameters.
- **Result:** tf_ss_id 0.376, tf_seq_id 0.368 (B, 3 seeds).

### BiGRU
- **Architecture:** 1 layer bidirectional GRU (32 per direction), masked mean, Linear 64 -> 128. cond=id, structure on. About 35k parameters.
- **Result:** 0.338 (B, 1 seed). Worst of the family.

### Multi-task and separate (multitask/)
- **multihead / idhead:** one shared CNN encoder, 3 output units, the one for the row's protein is used. Result 0.380 (3 seeds).
- **separate:** three independent CNNs (per_protein=true), each trained on one protein only, about 304k parameters in total. Result 0.382 (3 seeds). Early-stopping epochs differ per protein.
- **Target variants** (built from train rows only, predictions mapped back through train quantiles): pz = per-protein z; rankgauss = per-protein rank-gauss + Huber; rg_mse = rank-gauss + MSE; rg_rank = rank-gauss + Huber + pairwise ranking loss (weight 1.0); z_rank = z + Huber + ranking.
- **Result:** best rankgauss 0.392; z_rank 0.393 has lower pooled Spearman (0.381) and larger sd.

### ensemble_diversity/cnn_ss_id_rg_scal
- **Input:** cnn_ss_id plus rank-gauss target plus 5 normalised scalars appended before the head: MFE, edit distance to PP7, MS2 and Qb WT, and own-WT distance.
- **Result:** 0.3968 +- 0.0086 (B, 3 seeds).
- **Why:** built to add diversity to the GNN ensemble (see GNN folder).

---

## 📁 Files and how to rerun

<details>
<summary><b>Show files and commands</b></summary>

| Path | What |
|---|---|
| `models_dl.py` | CNN, Transformer, GRU definitions |
| `FINDINGS.md` | Written conclusions (validation only) |
| `cnn/ cnn_ss/ transformer/ gru/ multitask/ ensemble_diversity/` | One folder per group; each run folder has config.yaml, repro.sh, predictions_val.csv, training_log.csv, results, best.pt |
| `../GNN/core.py, configs.py, sweep.py` | Shared trainer, configs and runner |

Rerun one run (add `--force` to overwrite):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python MODEL/GNN/sweep.py --name cnn_ss_id --split B --seed 42
```

</details>

---

## ⚠️ Caveats

> **Read this before quoting numbers.**
> - All numbers are validation. Early stopping and model choice used val macro Spearman, so they are slightly optimistic. No test run for this family.
> - Seed noise is about 0.005 to 0.01 macro, so most differences (for example multihead vs separate, 0.380 vs 0.382) are not significant. Several rows have only 1 seed.
> - Protein id models (id, idhead, multihead) only work for proteins seen in training (splits A, B, E). Under split E the id models degrade (0.305 vs 0.335 agnostic).
> - Pooled Spearman is influenced by per-protein offsets and by the quantile back-map in rank-gauss runs; compare macro first.
> - On C and D, validation contains only seen proteins, so those numbers do not show unseen-protein ability.

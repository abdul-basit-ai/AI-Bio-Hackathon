<div align="center">

# 🪸 CORAL family
### Pretrained protein-RNA interaction model: DNABERT-2 + ESM-2 + cross-attention

![family](https://img.shields.io/badge/family-Foundation%20Model-blue)
![best](https://img.shields.io/badge/best-VAL%20B%20macro%200.306-green)
![seeds](https://img.shields.io/badge/seeds-42%20%7C%20123%20%7C%202026-orange)
![status](https://img.shields.io/badge/status-below%20GNN-lightgrey)

</div>

> Tested a pretrained protein-RNA interaction model. It is weak: only its RNA encoder helps, and it stays below the GNN and LightGBM.

⬅️ [Main README](../../README.md) · [MODEL overview](../README.md) · 📖 [Findings](FINDINGS.md)

<p align="center">
  <img src="figures/coral_macro_val.png" width="760" alt="Macro Spearman (VAL, split B) for the CORAL variants and the references">
</p>
<p align="center"><sub>Macro Spearman, split B, VAL, for the CORAL rows (blue) and the LightGBM and GNN references (gray).</sub></p>

---

## 🎯 At a glance

| | |
|---|---|
| **Question** | Can CORAL's learned representation predict `rscore` better than models trained from scratch? |
| **What we did** | Ladder: A1 final pooled vector, A2 intermediate layers, A3/A4 adapt (fine-tune) parts of it. Also a per-protein rank-gauss target and a hybrid of the GNN with frozen CORAL features. |
| **Best result** | A4 last 4 RNA blocks: macro Spearman about 0.30 (0.299 +- 0.010, VAL, B, 3 seeds). With rank-gauss `rna4_cross0`: 0.306 +- 0.010. |
| **Verdict** | Below the GNN (about 0.44 macro) and LightGBM (0.368 macro). Only the RNA encoder (DNABERT-2) helps; cross-attention adds nothing beyond protein identity. |
| **Protein input** | ESM-2 protein sequence (protein identity, one of PP7/MS2/Qb). One shared model for all proteins. RNA is DNABERT-2 tokens; dot-bracket structure is not used. |

All numbers are validation (VAL). No locked TEST evaluation was run for CORAL.

---

## 🧪 Models we tried

CORAL variants ranked by macro Spearman (VAL, split B). Pooled Spearman is shown for context. Ties share a medal; the range row is placed by its top value.

| rank | model | what it is | pooled (VAL, B) | macro (VAL, B) | seeds |
|:---:|---|---|:---:|:---:|:---:|
| 🥇 | **A4 last 4 RNA + cross 1, rank-gauss** | `rna4_cross0` with per-protein rank-gauss | `0.366 +- 0.009` | **`0.306 +- 0.010`** | 3 |
| 🥈 | A4 last 4 RNA blocks (best) | adapt last 4 DNABERT-2 blocks | `0.351 +- 0.012` | `0.299 +- 0.010` | 3 |
| 🥈 | A4 last 4 RNA + cross 1 | `rna4_cross0` | `0.347 +- 0.004` | `0.299 +- 0.014` | 3 |
| | A2 frozen intermediate, s1 RNA+prot | features from s0 / s1 / s2 + MLP head | `0.317 +- 0.011` | `0.287 +- 0.011` | 3 |
| | A4 both cross layers (+ RNA / ESM-2 blocks, LoRA) | deeper adaptation, no gain | | `0.195 to 0.282` | |
| | A3 adapt one cross layer | fine-tune cross layer 1 or 2 (numbers: cross layer 1) | `0.313` | `0.256` | 1 |
| | A1 pooler (frozen) | final pooled CORAL vector + MLP head | `0.188` | `0.170` | |

Not ranked:

| row | what it is | pooled (VAL, B) | macro (VAL, B) | seeds |
|---|---|:---:|:---:|:---:|
| Hybrid GNN + CORAL | GNN with frozen CORAL features, concat / gated; below GNN alone | | `0.348` | 3 |
| Reference: LightGBM | tree model | `0.332` | `0.368` | |
| Reference: best GNN | graph model | about `0.52` | about `0.44` | |

<details>
<summary><b>📊 Full results table (all numbers, seeds, splits)</b></summary>

All VAL, split B (primary), Spearman pooled / macro per protein. Source: `FINDINGS.md`. Seed 42 unless 3 seeds (42/123/2026, mean +- std).

| Name | Idea and key setting | Split / label | Seeds | Pooled Spearman | Macro Spearman |
|---|---|---|---|---|---|
| A1 pooler | Frozen CORAL pooled output + MLP head; 1.8M trainable (head) | B, VAL | 1 | 0.188 | 0.170 |
| A2 s0 RNA only | Frozen features before cross layers (s0), + MLP head | B, VAL | 1 | 0.280 | 0.277 |
| A2 s1 RNA only | Frozen features after cross 1 (s1) | B, VAL | 1 | 0.275 | 0.291 |
| A2 s1 protein only | Frozen s1, protein only | B, VAL | 1 | 0.279 | 0.220 |
| A2 s1 RNA+prot | Frozen s1, RNA mean/CLS/max + protein mean | B, VAL | 3 | 0.317 +- 0.011 | 0.287 +- 0.011 |
| A2 s2 RNA+prot | Frozen features after cross 2 (s2) | B, VAL | 1 | 0.312 | 0.265 |
| A2 s0+s1 | Frozen s0 + s1 means | B, VAL | 3 | 0.321 +- 0.020 | 0.282 +- 0.010 |
| A3 cross layer 1 adapted | Adapt one cross layer, read after it; 23.1M trainable | B, VAL | 1 | 0.313 | 0.256 |
| A3 cross layer 2 adapted | Adapt cross layer 2 | B, VAL | 1 | 0.281 | 0.238 |
| A4 both cross layers | Adapt both cross layers; 42.0M | B, VAL | 1 | 0.287 | 0.195 |
| A4 both cross + last 2 RNA | rna2; 60.9M | B, VAL | 1 | 0.336 | 0.279 |
| A4 + last 2 ESM-2 | rna2+prot2; 70.7M | B, VAL | 1 | 0.332 | 0.282 |
| A4 LoRA r8 | LoRA r8 on last 4 RNA blocks + cross; 5.1M | B, VAL | 1 | 0.337 | 0.271 |
| A4 last 4 RNA only | rna4_only; adapt last 4 DNABERT-2 blocks; 42.0M | B, VAL | 3 | 0.351 +- 0.012 | 0.299 +- 0.010 |
| A4 last 8 RNA only | rna8_only; 79.8M | B, VAL | 1 | 0.329 | 0.276 |
| A4 last 4 RNA + cross 1 (best) | rna4_cross0, read after cross layer 1; 60.9M | B, VAL | 3 | 0.347 +- 0.004 | 0.299 +- 0.014 |
| A2 s1 RNA+prot, rank-gauss | Per-protein rank-gauss target (folders `*_rg`) | B, VAL | 3 | 0.346 +- 0.003 | 0.279 +- 0.005 |
| A4 rna4_cross0, rank-gauss | Per-protein rank-gauss target (folders `*_rg`) | B, VAL | 3 | 0.366 +- 0.009 | 0.306 +- 0.010 |
| Hybrid GNN + CORAL pre-only MLP | `hybrid_gnn/`, frozen CORAL s1 features; mean of README rows | B, VAL | 3 | 0.331 | 0.271 |
| Hybrid concat | `hybrid_gnn/`, mean | B, VAL | 3 | 0.421 | 0.348 |
| Hybrid gated | `hybrid_gnn/`, mean | B, VAL | 3 | 0.417 | 0.348 |
| Reference: LightGBM | Tree model, registry | B, VAL | 1 | 0.332 | 0.368 |
| Reference: best GNN | Graph model, registry; about | B, VAL | 1 | about 0.52 | about 0.44 |

Other splits (A4 rna4_cross0, seed 42, VAL, macro, z target to rank-gauss): A 0.332 to 0.345, D_PP7 0.266 to 0.284, D_MS2 0.312 to 0.318, D_Qb 0.325 to 0.324, C_PP7 0.270 to 0.316, C_MS2 0.316 to 0.324, C_Qb 0.317 to 0.340, E 0.231 to 0.255. Full table in `FINDINGS.md`.

So what: CORAL stays well below the GNN and tree models. Adapting the RNA encoder gives about +0.03 over frozen heads, which is near seed noise.

</details>

---

## 🧩 How each model works

### A1 pooler (frozen)
- **Input:** RNA + protein, through CORAL, final pooled vector.
- **Output:** one rscore (standardised).
- **Architecture:** frozen CORAL (DNABERT-2-117M, 12 blocks, 768d; ESM-2 150M, 30 blocks, 640d projected to 768d; 2 cross-modal layers; BERT pooler; 2-way matching head unused). MLP head: 2 layers, hidden 1024, GELU, dropout 0.6.
- **Training:** rscore standardised on train (global z), Huber, AdamW lr 1e-4, wd 0.1, early stopping on val Spearman.
- **Result:** 0.188 / 0.170. The pooler discards RNA detail.

### A2 frozen intermediate features
- **Input:** features cached once from stage s0, s1 or s2 (RNA mean, CLS, max; protein mean).
- **Architecture:** same MLP head (about 4.2M params for RNA+prot). Target and training as A1.
- **Result:** s1 RNA+prot 0.317 / 0.287 (3 seeds). Protein pool only adds a per-protein offset; macro does not change.

### A3 adapt one cross layer
- **Input:** RNA + protein. Cross layer 1 (or 2) trainable, readout after it.
- **Training:** bf16, batch 64, pretrained lr 2e-5, head lr 3e-4, 12 epochs, patience 4, grad clip 1.
- **Result:** 0.313 / 0.256. Overfits training neighbourhoods (train Spearman 0.42-0.49 vs val 0.30).

### A4 deep adaptation
- **Variants:** both cross layers; plus last 2 RNA (and ESM-2) blocks; LoRA r8 (lr 2e-4); last 4 or 8 RNA blocks, with or without cross layer 1.
- **Training:** as A3.
- **Result:** best is last 4 RNA blocks, 0.347 to 0.351 pooled, 0.299 macro (3 seeds). 8 blocks, ESM-2 blocks and LoRA do not improve.

### Rank-gauss follow-up
- Same models, target is a per-protein rank-gauss fitted on train rows only. Predictions mapped back through train quantiles (pooled quantiles for an unseen protein, as in C splits).
- **Result:** pooled +0.02 to +0.03. Macro +0.007 for A4 (inside noise), -0.008 for frozen.

### Hybrid GNN + frozen CORAL s1 features (`hybrid_gnn/`)
- **Input:** RNA graph + protein id (cond id at head) + frozen CORAL features (dim 3072).
- **Architecture:** relational GNN, 4 layers, hidden 128, mean pool, head hidden 256, dropout 0.2. Modes: pre (CORAL features only through MLP), concat, gated.
- **Training:** per-protein rank-gauss, Huber. lr 0.002, wd 0.01, batch 128, up to 60 epochs, patience 12, select on macro.
- **Result:** concat and gated about 0.348 macro, below the GNN alone. Conclusion in `MODEL/GNN/FINDINGS.md`.

---

## 📁 Files and how to rerun

<details>
<summary><b>Show files and commands</b></summary>

| Path | What |
|---|---|
| `FINDINGS.md` | Full tables, interpretation, caveats |
| `common/` | `coral_lib.py` (load CORAL), `model.py` (CoralRegressor, LoRA), `extract_features.py`, `run_frozen.py`, `head_lib.py`, `train_adapt.py`, `target_rg.py`, `aggregate.py`, `run_*.sh`, logs |
| `cache/frozen_all_rows.npz` | Cached frozen features for 25,063 rows |
| `frozen/`, `frozen_intermediate/`, `intermediate/`, `deep_intermediate/`, `lora/` | A1, A2, A3, A4, LoRA runs; per run `results/<exp>/<split>_seed<seed>/` with config, metrics, val predictions, manifest |
| `frozen_intermediate_rg/`, `deep_intermediate_rg/` | Rank-gauss runs |
| `hybrid_gnn/` | Hybrid GNN runs (code is in `MODEL/GNN/`) |

Rerun (from `FINDINGS.md`):
- Features: `python MODEL/CORAL/common/extract_features.py`
- Frozen head: `python MODEL/CORAL/common/run_frozen.py --exp CORAL_A2_s1_rna_prot --folder frozen_intermediate --spec s1_rna_mean,s1_rna_cls,s1_rna_max,s1_prot_mean --split B --seed 42`
- Adaptation: `python MODEL/CORAL/common/train_adapt.py --exp CORAL_A4_rna4_cross0 --folder deep_intermediate --rna_blocks 4 --cross 0 --n_layers 1 --split B --seed 42` (add `--target rg` for rank-gauss)

Weights: the pretrained weights were removed locally (see `MODEL/WEIGHTS.md`). Restore DNABERT-2 and ESM-2 with `MODEL/COMMON/download_weights.sh`. The CORAL adapter `coral-epoch-9` must be placed by hand at `cml_work/work/coral_weights/coral-epoch-9` (repo `github.com/MarioCatalano99/Coral`). Check with `sha256sum -c weights_sha256.txt`. The cached features allow inspecting frozen results without weights; reruns need them.

</details>

---

## ⚠️ Caveats

> **Read this before quoting numbers.**
> - VAL only. Early stopping and reporting use the same val set, so there is a small selection bias.
> - Differences below about 0.03 are within seed and epoch noise (seed std 0.004 to 0.02). Only some rows have 3 seeds. Cross-split numbers are seed 42.
> - Pooled Spearman is inflated by protein offsets. Use macro. The frozen protein vector helps pooled score mainly through protein identity.
> - Early A3/A4 runs had a bug (no gradient to encoder blocks). It was fixed and the affected runs were rerun. Reported numbers are from fixed code.
> - No grouped bootstrap CIs were computed. Registry rows for some seed-42 runs differ slightly from `FINDINGS.md` (for example the A4 rna4_cross0 B seed 42 row); the 3-seed means in `FINDINGS.md` are the reference.

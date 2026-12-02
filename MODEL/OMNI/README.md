<div align="center">

# 🤖 OMNI: OmniBinder-XL
### Large pretrained RNA-protein binding model, tested as a B1 to B4 ladder (frozen features to adaptation)

![family](https://img.shields.io/badge/family-Foundation%20Model-blue)
![best](https://img.shields.io/badge/best-VAL%20B%200.392%20%2F%200.323%20macro-green)
![seeds](https://img.shields.io/badge/seeds-42%20%7C%20123%20%7C%202026-orange)
![status](https://img.shields.io/badge/status-below%20GNN-lightgrey)

</div>

> Tested a large pretrained RNA-protein binding model. Intermediate blocks beat the original feature, but everything stays well below the best GNN.

⬅️ [Main README](../../README.md) · [MODEL overview](../README.md) · 📖 [Findings](FINDINGS.md)

<p align="center">
  <img src="figures/omni_macro_val.png" width="760" alt="Macro Spearman (VAL, split B) for the OMNI variants and the references">
</p>
<p align="center"><sub>Macro Spearman, split B, VAL, for the OMNI rows (blue) and the LightGBM and GNN references (gray).</sub></p>

---

## 🎯 At a glance

| | |
|---|---|
| **Question** | Does OmniBinder-XL's pretrained knowledge help predict `rscore` for PP7, MS2 and Qb? |
| **What we did** | Climbed a ladder: B1 frozen final-layer feature, B2 frozen intermediate blocks, B3/B4 adapt one or more blocks (full fine-tuning or LoRA). Later added a per-protein rank-gauss target and a hybrid with the GNN. |
| **Best result** | B2 block 10, rank-gauss: 0.392 +- 0.009 Spearman, 0.323 macro (VAL, B, 3 seeds). Best GNN reference: 0.497 / 0.413 (seed 42). |
| **Verdict** | Intermediate blocks beat the original feature (about 0.33 to 0.38 Spearman, VAL, B). Adapting blocks gave no gain. Far below the GNN. |
| **Protein input** | Amino-acid sequence, placed inside the Omni input text (`<protein>AA<EOS><RNA>SEQ<EOS>`, RNA written with T). Not a protein id. One shared model, except the "per-protein output heads" variant (three output units). |

All numbers are VAL (validation partition), split B. No test data was touched. Source: `FINDINGS.md`. Spearman = pooled; macro = mean of per-protein Spearman.

---

## 🧪 Models we tried

Ranked by Spearman (pooled, VAL, split B), the one metric given for every row; macro is shown where available. Ties share a medal; the range row is placed by its top value. For B3 rows the control (block lr 0) is shown next to the adapted run.

| rank | model | what it is | Spearman (VAL, B) | macro (VAL, B) | seeds |
|:---:|---|---|:---:|:---:|:---:|
| 🥇 | **B2 block 10, rank-gauss** | per-protein rank-gauss target | **`0.392 +- 0.009`** | `0.323` | 3 |
| 🥇 | **B2 block 10, 3-seed ensemble** | average of seeds | **`0.392`** | `0.322` | |
| 🥉 | B2 block 10 (best frozen) | first + protein-mean + RNA-mean pooling | `0.377` | `0.312` | 3 |
| | B2 other blocks | block 22, concat 4+10, learnable block weights | `0.357 to 0.376` | | |
| | B3 block 12, rank-gauss | | `0.363` vs control `0.361` | | 1 |
| | B3 adapt block 12 | fine-tune 1 block at lr 1e-6 | `0.341` vs control `0.337` | | 2 |
| | B4 LoRA r16, blocks 9-12 | 2.75M trainable | `0.334` | `0.279` | 1 |
| | B4 adapt blocks 9-12 | fine-tune 4 blocks | `0.331` | | 1 |
| | B1 frozen final layer | ln_f output, first token, MLP head | `0.329` | `0.268` | 3 |
| | B4 adapt blocks 11-12 | fine-tune 2 blocks | `0.309` | | 1 |

Not ranked:

| row | what it is | Spearman (VAL, B) | macro (VAL, B) | seeds |
|---|---|:---:|:---:|:---:|
| Hybrid GNN + Omni block-10 | pre / concat / gated, no gain over GNN alone | numbers in `MODEL/GNN/FINDINGS.md` | | |
| Reference: LightGBM | tree model | `0.332` | `0.368` | seed 42 |
| Reference: best GNN | graph model | `0.497` | `0.413` | seed 42 |

<details>
<summary><b>📊 Full results table (all numbers, seeds, splits)</b></summary>

| Name | Folder | Idea and key setting | Split / label | Seeds | Spearman | Macro Spearman |
|---|---|---|---|---|---|---|
| B1 first token | `frozen` | Final ln_f output, MLP head; first token | B, VAL | 3 | 0.329 +- 0.007 | 0.268 |
| B1 first + RNA-mean | `frozen` | Same, first + RNA-mean | B, VAL | 3 | 0.320 +- 0.023 | 0.261 |
| B2 block 10, first + protein-mean + RNA-mean | `frozen_intermediate` | Features from block 10 (best) | B, VAL | 3 | 0.377 +- 0.005 | 0.312 |
| B2 block 22, same pooling | `frozen_intermediate` | Block 22 | B, VAL | 3 | 0.373 +- 0.005 | 0.306 |
| B2 concat blocks 4+10 | `frozen_intermediate` | Concat of two blocks | B, VAL | 3 | 0.376 +- 0.006 | 0.306 |
| B2 learnable weights, blocks 4,8,12,16,20 | `frozen_intermediate` | Learnable block weights | B, VAL | 3 | 0.357 +- 0.029 | 0.298 |
| B2 block 10, ensemble of 3 seeds | `frozen_intermediate` | Average of 3 seeds | B, VAL | 3 | 0.392 | 0.322 |
| B3 adapt block 12 (lr 1e-6) | `intermediate` | Fine-tune 1 block, cold head, 94.4M trainable | B, VAL | 2 | 0.341 | 0.293 |
| B3 control (lr 0) | `intermediate` | Same pipeline, block lr 0 | B, VAL | 2 | 0.337 | 0.289 |
| B4 adapt blocks 11-12 | `deep_intermediate` | Fine-tune 2 blocks, lr 1e-6 | B, VAL | 1 | 0.309 | 0.281 |
| B4 adapt blocks 9-12 | `deep_intermediate` | Fine-tune 4 blocks, lr 1e-6 | B, VAL | 1 | 0.331 | 0.290 |
| B4 LoRA r16, blocks 9-12 (2.75M trainable) | `lora` | LoRA rank 16, alpha 32, lr 1e-4 | B, VAL | 1 | 0.334 | 0.279 |
| B2 block 10, rank-gauss, low reg | `frozen_rg` | B2 block 10, per-protein rank-gauss target | B, VAL | 3 | 0.392 +- 0.009 | 0.323 |
| B2 block 10, rank-gauss, per-protein heads | `frozen_rg` | Same, variant phead | B, VAL | 3 | 0.392 +- 0.011 | 0.318 |
| B2 block 10, rank-gauss, hireg | `frozen_rg` | Same, variant hireg | B, VAL | 3 | 0.377 | 0.313 |
| B2 block 10, rank-gauss, very strong reg | `frozen_rg` | Same, variant vhireg | B, VAL | 3 | 0.380 | 0.316 |
| B3 block 12, rank-gauss (lr 1e-6 vs lr 0) | `intermediate_rg` | B3 control with rank-gauss | B, VAL | 1 | 0.363 vs 0.361 | 0.302 vs 0.308 |
| Hybrid GNN + Omni block-10 | `hybrid_gnn` | pre / concat / gated; results are in `MODEL/GNN/FINDINGS.md` | B, VAL | 3 | see GNN FINDINGS | see GNN FINDINGS |
| Reference: LightGBM | none | Tree model | B, VAL | 1 (seed 42) | 0.332 | 0.368 |
| Reference: best GNN | none | Graph model | B, VAL | 1 (seed 42) | 0.497 | 0.413 |

Other splits, rank-gauss block 10, seed 42, VAL, Spearman / macro: A 0.398/0.352, D_PP7 0.378/0.288, D_MS2 0.348/0.333, D_Qb 0.405/0.347, C_PP7 0.379/0.288, C_MS2 0.346/0.342, C_Qb 0.409/0.356, E 0.330/0.249.

So what: intermediate blocks help by about +0.05 Spearman over the original feature, but within-protein ranking (macro) stays below LightGBM and far below the GNN. Adaptation did not help.

</details>

---

## 🧩 How each model works

Common head (all frozen and cold-head runs): Dropout -> Linear(d,256) -> GELU -> Dropout -> Linear(256,64) -> GELU -> Dropout -> Linear(64,1). Features are standardised with train-row statistics. AdamW lr 3e-4, batch 128, up to 60 epochs, patience 10 on val Spearman (B1 config). Loss Huber. The original Omni head and rescaling are bypassed.

### B1 frozen
- **Input:** RNA + protein sequence through Omni; final ln_f output, first token (d=3072; 803k head params), optionally + RNA-mean.
- **Output:** one rscore (standardised).
- **Training:** train-standardised rscore, common head, nothing in Omni trained.
- **Result:** 0.329 Spearman (3 seeds, VAL).

### B2 frozen intermediate
- **Input:** hidden state of one block, pooled as first token + protein-mean + RNA-mean (9216 inputs; 2.38M head params).
- **Output and target:** as B1; low reg (p 0.1, wd 0.01) was the best setting.
- **Variants:** block 10, block 22, concat 4+10, softmax-weighted blocks 4/8/12/16/20.
- **Result:** block 10 gives 0.377 (3 seeds, VAL). Differences between layers 4-22 are about head noise; "best layer" is weakly supported.

### B3 shallow adaptation
- **Input:** as B2, extraction at block 12. Blocks 1-11 are frozen and read from cache; block 12 (94.4M params, fp32 master weights, bf16 autocast) is recomputed each step.
- **Training:** cold-start head, Linear(9216,256) ... as above. Block lr 1e-6, head lr 3e-4, huber, batch 128, 10-14 epochs, eval every half epoch, patience 4-6 evals. Control: block lr 0.
- **Result:** 0.341 vs control 0.337 (2 seeds, VAL).

### B4 deep adaptation and LoRA
- **Training:** as B3 but blocks 11-12 (188.8M) or 9-12 (377.5M) trained at lr 1e-6.
- **LoRA:** rank 16, alpha 32, dropout 0.05, on attention and MLP projections of blocks 9-12; lr 1e-4; 2.75M trainable (plus 2.38M head). Seed 42 only.
- **Result:** 0.309 / 0.331 / 0.334 (1 seed, VAL).

### Rank-gauss variants (`frozen_rg`, `intermediate_rg`)
- **Input:** same as B2/B3.
- **Target:** per-protein rank-gauss fitted on train rows; predictions mapped back through train quantiles. Early stopping on val Spearman of mapped-back predictions.
- **Result:** +0.015 Spearman, +0.011 macro for block 10 (0.392 / 0.323, 3 seeds, VAL). Stronger reg and per-protein heads did not help.

### Hybrid GNN + Omni (`hybrid_gnn`)
- Frozen block-10 features added to the GNN (pre, concat, gated), rank-gauss target, Huber loss. Seeds 42/123/2026, split B.
- Conclusion in `MODEL/GNN/FINDINGS.md`: the pretrained branch does not help over the GNN alone. Numbers not repeated here.

---

## 📁 Files and how to rerun

<details>
<summary><b>Show files and commands</b></summary>

| Path | What it is |
|---|---|
| `FINDINGS.md` | Full results and interpretation |
| `common/` | Shared code: `omni_lib.py`, `extract_features.py`, `cache_hidden.py`, `head_runner.py`, `adapt_runner.py`, run scripts (`run_official_b.sh`, `run_seeds_b.sh`, `run_splits.sh`), `register*.py` |
| `cache/` | Derived feature cache, about 35 GB (final_ln, block1..24, hid_b4/b8/b11, zero-shot dG). Kept locally. Not read for this README. |
| `frozen`, `frozen_intermediate`, `intermediate`, `deep_intermediate`, `lora`, `frozen_rg`, `intermediate_rg`, `hybrid_gnn` | One folder per experiment: config.yaml, scripts, metrics, val predictions, logs |

Weights: the pretrained `omnibinder-XL.pt` (4.3 GB) was removed locally. `common/omni_lib.py` expects it at `cml_work/work/omni_w/omnibinder-XL.pt`. See `MODEL/WEIGHTS.md`. Run `COMMON/download_weights.sh` for the weights with a public source (ESM-2). OmniBinder-XL itself has no recorded URL: get it from the OmniBinder authors and check its sha256 with `sha256sum -c weights_sha256.txt` from `/`. The cache means the frozen heads can be rerun without the weights; extraction and adaptation need them.

Rerun (Python `cml_work/work/venv_coral/bin/python`):
- Features: `common/extract_features.py` (about 5 min) and `common/cache_hidden.py` (about 7 min, 30 GB).
- Frozen runs: `common/run_official_b.sh`, `common/run_seeds_b.sh`, `common/run_splits.sh`.
- Adaptation: `intermediate/queue2.sh`, `intermediate/queue4.sh`, `deep_intermediate/queue3.sh`, then `common/register_adapt.py`.
- Rank-gauss: `frozen_rg/run_rg.sh`.

</details>

---

## ⚠️ Caveats

> **Read this before quoting numbers.**
> - All numbers are VAL, not locked TEST. About 60 configs were screened on seed 42, so the best-layer estimate is optimistic. Differences below about 0.02 are not real.
> - Seed noise: head reruns differ by about 0.01, seeds by 0.005 to 0.03. B4 runs have one seed.
> - Pooled Spearman is helped by the protein being in the input. Per-protein ranking (macro) is weaker: per protein, block 10 gets MS2 0.27 / PP7 0.37 / Qb 0.29 vs LightGBM 0.32 / 0.39 / 0.39 (z target).
> - The negative adaptation result means "no gain at the settings tried": one block depth, one lr, one LoRA setting, 1-2 seeds.
> - Other splits used the block-10 recipe picked on B val, without per-split tuning. The original RoPE bug found in earlier extraction (`.bfloat16()` dropping the complex buffer) is fixed here. Zero-shot dG still correlates about 0 with rscore.

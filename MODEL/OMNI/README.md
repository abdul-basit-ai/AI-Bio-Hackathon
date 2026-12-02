# OMNI: OmniBinder-XL (B1 to B4 ladder)

## What we did and why
- OmniBinder-XL is a large pretrained RNA-protein binding model. We asked: does its pretrained knowledge help predict `rscore` for PP7, MS2 and Qb?
- We climbed a ladder. B1: use the original final-layer feature, frozen. B2: use intermediate blocks, frozen. B3/B4: also adapt one or more blocks (full fine-tuning or LoRA).
- Later we added a per-protein rank-gauss target (folders `frozen_rg`, `intermediate_rg`) and a hybrid with the GNN (`hybrid_gnn`).
- Outcome: intermediate blocks beat the original feature (about 0.33 to 0.38 Spearman on split B, VAL). Adapting blocks gave no gain. Everything stays well below the best GNN (0.497 Spearman, 0.413 macro, seed 42, VAL).

## Models we tried
All models use RNA input and protein input. The protein enters as its amino-acid sequence inside the Omni input text (`<protein>AA<EOS><RNA>SEQ<EOS>`, RNA written with T). It is not a protein id. There are no separate per-protein models, except the "per-protein output heads" variant (three output units).

| Name | Folder | Idea | Key setting |
|---|---|---|---|
| B1 frozen | `frozen` | Final ln_f output, MLP head | first token (and first + RNA-mean) |
| B2 frozen intermediate | `frozen_intermediate` | Features from one block | block 10 (best), block 22, concat blocks 4+10, learnable block weights |
| B3 shallow adaptation | `intermediate` | Fine-tune 1 block, cold head | block 12, lr 1e-6, 94.4M trainable; control with lr 0 |
| B4 deep adaptation | `deep_intermediate` | Fine-tune 2 or 4 blocks | blocks 11-12, blocks 9-12, lr 1e-6 |
| B4 LoRA | `lora` | LoRA on 4 blocks | rank 16, alpha 32, blocks 9-12, lr 1e-4 |
| B2 rank-gauss | `frozen_rg` | B2 block 10, new target | per-protein rank-gauss; variants base, hireg, vhireg, phead, phead_hireg |
| B3 rank-gauss | `intermediate_rg` | B3 control with rank-gauss | block 12, lr 1e-6 vs lr 0 |
| Hybrid | `hybrid_gnn` | GNN plus frozen Omni block-10 features | pre / concat / gated; results are in `MODEL/GNN/FINDINGS.md` |

## Results
All numbers are VAL (validation partition), split B. No test data was touched. Source: `FINDINGS.md` in this folder. Spearman = pooled; macro = mean of per-protein Spearman.

| Model | Seeds | Spearman | Macro Spearman |
|---|---|---|---|
| B1 first token | 3 | 0.329 +- 0.007 | 0.268 |
| B1 first + RNA-mean | 3 | 0.320 +- 0.023 | 0.261 |
| B2 block 10, first + protein-mean + RNA-mean | 3 | 0.377 +- 0.005 | 0.312 |
| B2 block 22, same pooling | 3 | 0.373 +- 0.005 | 0.306 |
| B2 concat blocks 4+10 | 3 | 0.376 +- 0.006 | 0.306 |
| B2 learnable weights, blocks 4,8,12,16,20 | 3 | 0.357 +- 0.029 | 0.298 |
| B2 block 10, ensemble of 3 seeds | 3 | 0.392 | 0.322 |
| B3 adapt block 12 (lr 1e-6) | 2 | 0.341 | 0.293 |
| B3 control (lr 0) | 2 | 0.337 | 0.289 |
| B4 adapt blocks 11-12 | 1 | 0.309 | 0.281 |
| B4 adapt blocks 9-12 | 1 | 0.331 | 0.290 |
| B4 LoRA r16, blocks 9-12 (2.75M trainable) | 1 | 0.334 | 0.279 |
| B2 block 10, rank-gauss, low reg | 3 | 0.392 +- 0.009 | 0.323 |
| B2 block 10, rank-gauss, per-protein heads | 3 | 0.392 +- 0.011 | 0.318 |
| B2 block 10, rank-gauss, hireg | 3 | 0.377 | 0.313 |
| B2 block 10, rank-gauss, very strong reg | 3 | 0.380 | 0.316 |
| B3 block 12, rank-gauss (lr 1e-6 vs lr 0, 1 seed) | 1 | 0.363 vs 0.361 | 0.302 vs 0.308 |
| Reference: LightGBM (seed 42) | 1 | 0.332 | 0.368 |
| Reference: best GNN (seed 42) | 1 | 0.497 | 0.413 |

Other splits, rank-gauss block 10, seed 42, VAL, Spearman / macro: A 0.398/0.352, D_PP7 0.378/0.288, D_MS2 0.348/0.333, D_Qb 0.405/0.347, C_PP7 0.379/0.288, C_MS2 0.346/0.342, C_Qb 0.409/0.356, E 0.330/0.249.

So what: intermediate blocks help by about +0.05 Spearman over the original feature, but within-protein ranking (macro) stays below LightGBM and far below the GNN. Adaptation did not help.

## Model by model
Common head (all frozen and cold-head runs): Dropout -> Linear(d,256) -> GELU -> Dropout -> Linear(256,64) -> GELU -> Dropout -> Linear(64,1). Features are standardised with train-row statistics. Optimiser AdamW lr 3e-4, batch 128, up to 60 epochs, patience 10 on val Spearman (B1 config). Loss Huber. The original Omni head and rescaling are bypassed.

**B1 frozen**
- Input: RNA + protein sequence through Omni; final ln_f output, first token (d=3072; 803k head params), optionally + RNA-mean.
- Output: one rscore (standardised).
- Target: train-standardised rscore. Training: common head, nothing in Omni trained.
- Result: 0.329 Spearman (3 seeds, VAL).

**B2 frozen intermediate**
- Input: RNA + protein through Omni; hidden state of one block, pooled as first token + protein-mean + RNA-mean (9216 inputs; 2.38M head params).
- Output and target as B1; low reg (p 0.1, wd 0.01) was the best setting.
- Variants: block 10, block 22, concat 4+10, softmax-weighted blocks 4/8/12/16/20.
- Result: block 10 gives 0.377 (3 seeds, VAL). Differences between layers 4-22 are about head noise; "best layer" is weakly supported.

**B3 shallow adaptation**
- Input: as B2, extraction at block 12. Blocks 1-11 are frozen and read from cache; block 12 (94.4M params, fp32 master weights, bf16 autocast) is recomputed each step.
- Head: cold start, Linear(9216,256) ... same as above. Block lr 1e-6, head lr 3e-4, huber, batch 128, 10-14 epochs, eval every half epoch, patience 4-6 evals.
- Control: same pipeline with block lr 0.
- Result: 0.341 vs control 0.337 (2 seeds, VAL).

**B4 deep adaptation and LoRA**
- Same as B3 but blocks 11-12 (188.8M) or 9-12 (377.5M) trained at lr 1e-6.
- LoRA: rank 16, alpha 32, dropout 0.05, on attention and MLP projections of blocks 9-12; lr 1e-4; 2.75M trainable (plus 2.38M head). Seed 42 only.
- Result: 0.309 / 0.331 / 0.334 (1 seed, VAL).

**Rank-gauss variants (`frozen_rg`, `intermediate_rg`)**
- Same inputs as B2/B3. Target: per-protein rank-gauss fitted on train rows; predictions mapped back through train quantiles. Early stopping on val Spearman of mapped-back predictions.
- Result: +0.015 Spearman, +0.011 macro for block 10 (0.392 / 0.323, 3 seeds, VAL). Stronger reg and per-protein heads did not help.

**Hybrid GNN + Omni (`hybrid_gnn`)**
- Frozen block-10 features added to the GNN (pre, concat, gated), rank-gauss target, Huber loss. Seeds 42/123/2026, split B. Conclusion recorded in `MODEL/GNN/FINDINGS.md`: the pretrained branch does not help over the GNN alone. Numbers not repeated here.

## Files
| Path | What it is |
|---|---|
| `FINDINGS.md` | Full results and interpretation |
| `common/` | Shared code: `omni_lib.py`, `extract_features.py`, `cache_hidden.py`, `head_runner.py`, `adapt_runner.py`, run scripts (`run_official_b.sh`, `run_seeds_b.sh`, `run_splits.sh`), `register*.py` |
| `cache/` | Derived feature cache, about 35 GB (final_ln, block1..24, hid_b4/b8/b11, zero-shot dG). Kept locally. Not read for this README. |
| `frozen`, `frozen_intermediate`, `intermediate`, `deep_intermediate`, `lora`, `frozen_rg`, `intermediate_rg`, `hybrid_gnn` | One folder per experiment: config.yaml, scripts, metrics, val predictions, logs |

Weights: the pretrained `omnibinder-XL.pt` (4.3 GB) was removed locally. `common/omni_lib.py` expects it at `cml_work/work/omni_w/omnibinder-XL.pt`. See `MODEL/WEIGHTS.md`. Run `COMMON/download_weights.sh` for the weights with a public source (ESM-2). OmniBinder-XL itself has no recorded URL: get it from the OmniBinder authors and check its sha256 with `sha256sum -c weights_sha256.txt` from `/`. The cache means the frozen heads can be rerun without the weights; extraction and adaptation need them.

Rerun (Python `cml_work/work/venv_coral/bin/python`): features `common/extract_features.py` (about 5 min) and `common/cache_hidden.py` (about 7 min, 30 GB); frozen runs `common/run_official_b.sh`, `common/run_seeds_b.sh`, `common/run_splits.sh`; adaptation `intermediate/queue2.sh`, `intermediate/queue4.sh`, `deep_intermediate/queue3.sh`, then `common/register_adapt.py`; rank-gauss `frozen_rg/run_rg.sh`.

## Caveats
- All numbers are VAL, not locked TEST. About 60 configs were screened on seed 42, so the best-layer estimate is optimistic. Differences below about 0.02 are not real.
- Seed noise: head reruns differ by about 0.01, seeds by 0.005 to 0.03. B4 runs have one seed.
- Pooled Spearman is helped by the protein being in the input. Per-protein ranking (macro) is weaker: per protein, block 10 gets MS2 0.27 / PP7 0.37 / Qb 0.29 vs LightGBM 0.32 / 0.39 / 0.39 (z target).
- The negative adaptation result means "no gain at the settings tried": one block depth, one lr, one LoRA setting, 1-2 seeds.
- Other splits used the block-10 recipe picked on B val, without per-split tuning. The original RoPE bug found in earlier extraction (`.bfloat16()` dropping the complex buffer) is fixed here. Zero-shot dG still correlates about 0 with rscore.

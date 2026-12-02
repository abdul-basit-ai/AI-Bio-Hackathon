# CORAL family (DNABERT-2 + ESM-2 + cross-attention)

## What we did and why

- CORAL is a pretrained protein-RNA interaction model. We asked: can its learned representation predict `rscore` better than models trained from scratch?
- We tested it as a ladder. A1 uses the final pooled vector. A2 uses intermediate layers. A3 and A4 adapt (fine-tune) parts of it.
- We also tested a per-protein rank-gauss target, and a hybrid of the GNN with frozen CORAL features.
- Outcome: CORAL is weak. The best variant (last 4 RNA blocks adapted) reaches macro Spearman about 0.30 on split B val. This is below the GNN (about 0.44 macro) and LightGBM (0.368 macro).
- Main lesson: only the RNA encoder (DNABERT-2) helps. The protein-RNA cross-attention adds nothing beyond protein identity.
- All numbers here are validation (VAL). No locked TEST evaluation was run for CORAL.

## Models we tried

Input for all: RNA sequence (DNABERT-2 tokens) plus the protein, given as its protein sequence through ESM-2 (the protein identity, one of PP7/MS2/Qb). One shared model for all proteins. Dot-bracket structure is not used.

| Name | Idea | Key setting |
|---|---|---|
| A1 pooler | Frozen CORAL pooled output + MLP head | 1.8M trainable (head) |
| A2 s0 / s1 / s2 | Frozen features from before cross layers (s0), after cross 1 (s1), after cross 2 (s2), + MLP head | RNA mean/CLS/max, protein mean |
| A2 variants | RNA only, protein only, s0+s1, s0+s1+s2 means | s1 RNA+prot and s0+s1 run with 3 seeds |
| A3 | Adapt one cross layer, read after it | 23.1M trainable |
| A4 cross | Adapt both cross layers | 42.0M |
| A4 rna2 / rna2+prot2 | Both cross + last 2 RNA blocks (+ last 2 ESM-2 blocks) | 60.9M / 70.7M |
| A4 LoRA | LoRA r8 on last 4 RNA blocks + cross | 5.1M |
| A4 rna4_only | Adapt last 4 DNABERT-2 blocks only | 42.0M, 3 seeds |
| A4 rna8_only | Last 8 RNA blocks | 79.8M |
| A4 rna4_cross0 (best) | Last 4 RNA blocks + cross layer 1, read after it | 60.9M, 3 seeds |
| Rank-gauss (rg) versions | A2 s1 and A4 rna4_cross0 with per-protein rank-gauss target | folders `*_rg` |
| Hybrid GNN + CORAL | GNN with frozen CORAL s1 features (pre, concat, gated) | `hybrid_gnn/`, split B, 3 seeds |

## Results

All VAL, split B (primary), Spearman pooled / macro per protein. Source: `FINDINGS.md`. Seed 42 unless "3 seeds" (42/123/2026, mean +- std).

| Model | Pooled | Macro |
|---|---|---|
| A1 pooler | 0.188 | 0.170 |
| A2 s0 RNA only | 0.280 | 0.277 |
| A2 s1 RNA only | 0.275 | 0.291 |
| A2 s1 protein only | 0.279 | 0.220 |
| A2 s1 RNA+prot (3 seeds) | 0.317 +- 0.011 | 0.287 +- 0.011 |
| A2 s2 RNA+prot | 0.312 | 0.265 |
| A2 s0+s1 (3 seeds) | 0.321 +- 0.020 | 0.282 +- 0.010 |
| A3 cross layer 1 adapted | 0.313 | 0.256 |
| A3 cross layer 2 adapted | 0.281 | 0.238 |
| A4 both cross layers | 0.287 | 0.195 |
| A4 both cross + last 2 RNA | 0.336 | 0.279 |
| A4 + last 2 ESM-2 | 0.332 | 0.282 |
| A4 LoRA r8 | 0.337 | 0.271 |
| A4 last 4 RNA only (3 seeds) | 0.351 +- 0.012 | 0.299 +- 0.010 |
| A4 last 8 RNA only | 0.329 | 0.276 |
| A4 last 4 RNA + cross 1 (3 seeds) | 0.347 +- 0.004 | 0.299 +- 0.014 |
| A2 s1 RNA+prot, rank-gauss (3 seeds) | 0.346 +- 0.003 | 0.279 +- 0.005 |
| A4 rna4_cross0, rank-gauss (3 seeds) | 0.366 +- 0.009 | 0.306 +- 0.010 |
| Hybrid GNN + CORAL pre-only MLP (3 seeds, mean of README rows) | 0.331 | 0.271 |
| Hybrid concat (3 seeds, mean) | 0.421 | 0.348 |
| Hybrid gated (3 seeds, mean) | 0.417 | 0.348 |

Reference (same split B val, registry): LightGBM 0.332 / 0.368; best GNN about 0.52 / 0.44.

Other splits (A4 rna4_cross0, seed 42, VAL, macro, z target to rank-gauss): A 0.332 to 0.345, D_PP7 0.266 to 0.284, D_MS2 0.312 to 0.318, D_Qb 0.325 to 0.324, C_PP7 0.270 to 0.316, C_MS2 0.316 to 0.324, C_Qb 0.317 to 0.340, E 0.231 to 0.255. Full table in `FINDINGS.md`. No figure PNG exists in this folder.

So what: CORAL stays well below the GNN and tree models. Adapting the RNA encoder gives about +0.03 over frozen heads, which is near seed noise.

## Model by model

**A1 pooler (frozen)**
- Input: RNA + protein, through CORAL, final pooled vector.
- Output: one rscore (standardised).
- Architecture: frozen CORAL (DNABERT-2-117M, 12 blocks, 768d; ESM-2 150M, 30 blocks, 640d projected to 768d; 2 cross-modal layers; BERT pooler; 2-way matching head unused). MLP head: 2 layers, hidden 1024, GELU, dropout 0.6.
- Target: rscore standardised on train (global z).
- Training: Huber, AdamW lr 1e-4, wd 0.1, early stopping on val Spearman.
- Result: 0.188 / 0.170. The pooler discards RNA detail.

**A2 frozen intermediate features**
- Input: RNA + protein; features cached once from stage s0, s1 or s2 (RNA mean, CLS, max; protein mean).
- Architecture: same MLP head (about 4.2M params for RNA+prot).
- Target and training: as A1.
- Result: s1 RNA+prot 0.317 / 0.287 (3 seeds). Protein pool only adds a per-protein offset; macro does not change.

**A3 adapt one cross layer**
- Input: RNA + protein. Cross layer 1 (or 2) trainable, readout after it.
- Training: bf16, batch 64, pretrained lr 2e-5, head lr 3e-4, 12 epochs, patience 4, grad clip 1.
- Result: 0.313 / 0.256. Overfits training neighbourhoods (train Spearman 0.42-0.49 vs val 0.30).

**A4 deep adaptation**
- Input: RNA + protein.
- Variants: both cross layers; plus last 2 RNA (and ESM-2) blocks; LoRA r8 (lr 2e-4); last 4 or 8 RNA blocks, with or without cross layer 1.
- Training: as A3.
- Result: best is last 4 RNA blocks, 0.347 to 0.351 pooled, 0.299 macro (3 seeds). 8 blocks, ESM-2 blocks and LoRA do not improve.

**Rank-gauss follow-up**
- Same models, target is a per-protein rank-gauss fitted on train rows only. Predictions are mapped back through train quantiles (pooled quantiles for an unseen protein, as in C splits).
- Result: pooled +0.02 to +0.03. Macro +0.007 for A4 (inside noise), -0.008 for frozen.

**Hybrid GNN + frozen CORAL s1 features** (`hybrid_gnn/`)
- Input: RNA graph + protein id (cond id at head) + frozen CORAL features (dim 3072).
- Architecture: relational GNN, 4 layers, hidden 128, mean pool, head hidden 256, dropout 0.2. Modes: pre (CORAL features only through MLP), concat, gated.
- Target: per-protein rank-gauss, Huber. lr 0.002, wd 0.01, batch 128, up to 60 epochs, patience 12, select on macro.
- Result: concat and gated about 0.348 macro, below the GNN alone. Conclusion is in `MODEL/GNN/FINDINGS.md`.

## Files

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

## Caveats

- VAL only. Early stopping and reporting use the same val set, so there is a small selection bias.
- Differences below about 0.03 are within seed and epoch noise (seed std 0.004 to 0.02). Only some rows have 3 seeds. Cross-split numbers are seed 42.
- Pooled Spearman is inflated by protein offsets. Use macro. The frozen protein vector helps pooled score mainly through protein identity.
- Early A3/A4 runs had a bug (no gradient to encoder blocks). It was fixed and the affected runs were rerun. Reported numbers are from fixed code.
- No grouped bootstrap CIs were computed. Registry rows for some seed-42 runs differ slightly from `FINDINGS.md` (for example the A4 rna4_cross0 B seed 42 row); the 3-seed means in `FINDINGS.md` are the reference.

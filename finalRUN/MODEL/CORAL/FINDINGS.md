# CORAL findings

All numbers are validation (never test), seed 42 unless stated, split B is primary. Spearman is pooled over the 3 proteins; "macro" is the mean of per-protein Spearman (the fairer measure, since pooled Spearman is inflated by protein offsets). Targets standardised on train, Huber loss, unrestricted output, AdamW, early stopping on val Spearman. Differences below about 0.03 are within epoch-to-epoch and seed noise (seed std 0.004-0.02) and should not be read as real.

## What was run

- Checkpoint: coral-epoch-9 (LoRA merged), DNABERT-2-117M RNA encoder (12 blocks, 768d), ESM-2 t30 150M protein encoder (30 blocks, 640d, projected to 768d), 2 cross-modal layers (separate RNA-to-protein and protein-to-RNA attention, per-modality self-attention and FFN), BERT-style pooler, 2-way matching head. Hidden size 768.
- Stages extracted (frozen, cached once for all rows, no labels involved): s0 = after the encoders and projection (before cross-modal), s1 = after cross layer 1, s2 = after cross layer 2, plus the pooler output. Pooling per stage: RNA mean, [CLS], max; protein mean, [CLS], max.
- Frozen heads: MLP, hidden 1024, dropout 0.6, wd 0.1, lr 1e-4 (chosen from a 5-setting screen on B val; heavier regularisation helped by about 0.03).
- Adaptation: bf16 autocast, batch 64, pretrained LR 2e-5 (LoRA 2e-4), head LR 3e-4, 12 epochs, patience 4, grad-clip 1. Gradient/parameter-change verification at step 5 and at the end is stored in config.yaml (`grad_check`). An early bug where encoder blocks received no gradient (graph cut under no_grad) was caught by this check, fixed, and the affected runs (A4 rna2, rna2+prot2, LoRA) were rerun; the reported numbers are from the fixed code. The A4 cross01 and all A3 runs never touched encoder weights and were unaffected.

## Split B results (val)

| Experiment | Config | Trainable total | Spearman | Macro | Pearson | R2 |
|---|---|---|---|---|---|---|
| A1 pooler | frozen final pooled vector | 1.8M | 0.188 | 0.170 | 0.206 | 0.002 |
| A2 s0 RNA | pre-cross RNA only | 3.4M | 0.280 | 0.277 | 0.293 | 0.051 |
| A2 s0 RNA+prot | pre-cross RNA + protein pool | 4.2M | 0.342 | 0.284 | 0.290 | 0.028 |
| A2 s1 RNA only | after cross 1, RNA stream | 3.4M | 0.275 | 0.291 | 0.331 | 0.066 |
| A2 s1 protein only | after cross 1, protein stream | 3.4M | 0.279 | 0.220 | 0.224 | -0.001 |
| A2 s1 RNA+prot | after cross 1 (3 seeds) | 4.2M | 0.317 +- 0.011 | 0.287 +- 0.011 | 0.332 | 0.064 |
| A2 s2 RNA+prot | after cross 2 | 4.2M | 0.312 | 0.265 | 0.308 | 0.047 |
| A2 s0+s1 | pre-cross and after cross 1 (3 seeds) | 7.3M | 0.321 +- 0.020 | 0.282 +- 0.010 | 0.334 | 0.060 |
| A2 s0+s1+s2 means | multi-stage means | 5.8M | 0.333 | 0.267 | 0.292 | 0.018 |
| A3 cross layer 1 adapted, read after it | 23.1M | 0.313 | 0.256 | 0.273 | 0.041 |
| A3 same, pretrained LR 1e-4 | 23.1M | 0.303 | 0.252 | 0.266 | 0.007 |
| A3 cross layer 2 adapted | 23.1M | 0.281 | 0.238 | 0.318 | 0.017 |
| A4 both cross layers | 42.0M | 0.287 | 0.195 | 0.276 | -0.021 |
| A4 both cross + last 2 RNA blocks | 60.9M | 0.336 | 0.279 | 0.331 | 0.084 |
| A4 + last 2 ESM-2 blocks | 70.7M | 0.332 | 0.282 | 0.331 | 0.076 |
| A4 LoRA r8 (last 4 RNA blocks + cross) | 5.1M | 0.337 | 0.271 | 0.330 | 0.072 |
| A4 last 4 RNA blocks only (3 seeds) | 42.0M | 0.351 +- 0.012 | 0.299 +- 0.010 | 0.372 | 0.108 |
| A4 last 8 RNA blocks only | 79.8M | 0.329 | 0.276 | 0.329 | 0.068 |
| A4 last 4 RNA blocks + cross layer 1 (3 seeds, best) | 60.9M | 0.347 +- 0.004 | 0.299 +- 0.014 | 0.360 | 0.102 |

Trainable total includes the 4.2M head (frozen rows: head only).

Reference points on the same split B val from the shared registry: CLASSICAL lightgbm 0.332 / macro 0.368; best GNN rows about 0.52 / macro 0.44. CORAL does not reach either on macro.

## Cross-split (best adaptation config vs best frozen config, seed 42)

| Split | A2 frozen s1 RNA+prot | A4 last 4 RNA blocks + cross 1 | A1 frozen pooler |
|---|---|---|---|
| B | 0.330 (macro 0.291) | 0.351 (0.314) | 0.188 (0.170) |
| A | 0.317 (0.294) | 0.358 (0.332) | 0.203 (0.205) |
| D_PP7 | 0.265 (0.258) | 0.333 (0.266) | 0.165 (0.149) |
| D_MS2 | 0.300 (0.301) | 0.315 (0.312) | 0.177 (0.185) |
| D_Qb | 0.341 (0.293) | 0.392 (0.325) | 0.225 (0.192) |
| C_PP7 | 0.327 (0.270) | 0.369 (0.270) | 0.175 (0.167) |
| C_MS2 | 0.306 (0.312) | 0.323 (0.316) | 0.192 (0.203) |
| C_Qb | 0.358 (0.302) | 0.368 (0.317) | 0.244 (0.201) |
| E | 0.215 (0.227) | 0.291 (0.231) | 0.153 (0.132) |

## Interpretation

1. The final CORAL representation (A1) is the weakest, about 0.19 pooled / 0.17 macro. The pooler squeezes both streams through a tanh layer trained for binary matching and discards RNA-specific variation. This confirms the earlier 0.24 result and is not a head-capacity problem.
2. Intermediate representations are clearly better (A2): pre-cross DNABERT-2 RNA features alone give macro 0.277, the same as after cross layer 1 (0.291), and slightly better than after cross layer 2 (0.265). The cross-modal layers add essentially nothing measurable for regression; the protein stream alone carries no usable within-protein signal (macro 0.22). The pooled-Spearman gain from adding the protein vector is a per-protein offset (protein identity), not interaction information, visible as macro staying about 0.28-0.29 whether or not protein pooling is included.
3. Shallow cross-layer adaptation (A3) did not help (0.28-0.31 pooled, macro 0.24-0.26) and is below the frozen s1 head; training overfits the training neighbourhoods within a few epochs (train Spearman 0.42-0.49 vs val 0.30). Adapting both cross layers is worse still (macro 0.195). Evidence does not support adapting the cross-modal layers.
4. What helps is adapting the RNA encoder: last 4 DNABERT-2 blocks (with or without cross layer 1) gives 0.35 pooled / 0.30 macro on B, mean over 3 seeds, a gain of about 0.03 over the best frozen head, at the edge of seed noise. Adapting 8 blocks, adapting ESM-2 blocks, or LoRA gives no further gain. The pattern holds on most other splits (A, D_PP7, D_Qb, C_PP7, E show the largest gains; on macro the gain is small on D_MS2, C_MS2, C_PP7, D_PP7).
5. The conclusion is that CORAL's value for this task is as an RNA sequence encoder (DNABERT-2); the protein-conditioned cross-attention stack, trained for protein-RNA interaction classification on natural RNA, carries no extra information for this assay beyond protein identity. All CORAL variants stay below the best k-mer/GNN models on B macro.
6. Hard splits behave as expected: E (distance to WT) is hardest (0.21-0.29); D and C are at or slightly above B because the val neighbourhoods are shared across protocols (see worklog).

## Caveats

- Early stopping uses val Spearman on the same val set used for reporting; the selection bias is small but not zero (the ladder is judged on one val set with checkpoint selection per epoch).
- Single seed except for A2 s1, A2 s0s1, A4 rna4_only and A4 rna4_cross0 (seeds 42/123/2026 on B). Cross-split numbers are seed 42 only.
- Three seed-123/2026 runs initially failed with CUDA OOM because another agent occupied about 15 GB of the shared GPU; they were rerun with a retry wrapper and succeeded.
- No grouped bootstrap CIs computed yet.
- GNN hook: `CoralRegressor` concatenates pooled RNA/protein vectors before the head (`model.py`, `z = torch.cat(parts, -1)`); a pooled GNN vector can be concatenated there.

## Reproduction

Frozen features (once): `python MODEL/CORAL/common/extract_features.py` (cache/frozen_all_rows.npz, 25,063 rows, about 70 s on GPU).
Frozen heads: `python MODEL/CORAL/common/run_frozen.py --exp CORAL_A2_s1_rna_prot --folder frozen_intermediate --spec s1_rna_mean,s1_rna_cls,s1_rna_max,s1_prot_mean --split B --seed 42`.
Adaptation: `python MODEL/CORAL/common/train_adapt.py --exp CORAL_A4_rna4_cross0 --folder deep_intermediate --rna_blocks 4 --cross 0 --n_layers 1 --split B --seed 42`.
Each run's exact command is in its artifacts_manifest.json. All runs archived under s3://interfacehack-a51-905180523122-us-west-2/finalRUN/MODEL/CORAL/<exp_id>/<split>_seed<seed>.

## Per-protein rank-gauss target (follow-up)

Target: per-protein rank-gauss fit on train rows only (quantile of each train protein's sorted rscore, normal ppf), predictions mapped back through the train quantiles (pooled train quantiles for a protein absent from train, as in C_*). Same optimisation otherwise. New experiment folders `frozen_intermediate_rg/` and `deep_intermediate_rg/`; earlier runs untouched. Code: `common/target_rg.py`, `--target rg`.

Split B, 3 seeds (42/123/2026), mean +- std, Spearman (macro):

| Config | global-z target | rank-gauss target |
|---|---|---|
| A2 s1 RNA+protein, frozen | 0.317 +- 0.011 (0.287 +- 0.011) | 0.346 +- 0.003 (0.279 +- 0.005) |
| A4 last 4 RNA blocks + cross 1 | 0.347 +- 0.004 (0.299 +- 0.014) | 0.366 +- 0.009 (0.306 +- 0.010) |

Rank-gauss helps pooled Spearman by about 0.02 to 0.03 for both configs, but macro by only +0.007 for A4 (inside noise) and -0.008 for frozen. The pooled gain is largely from better-calibrated cross-protein offsets after the quantile map-back. A4 is the better config, so it was run on the other splits (seed 42), Spearman (macro), previous z-target in brackets:

| Split | A4 rank-gauss | A4 z |
|---|---|---|
| B | 0.371 (0.317) | 0.351 (0.314) |
| A | 0.393 (0.345) | 0.358 (0.332) |
| D_PP7 | 0.371 (0.284) | 0.333 (0.266) |
| D_MS2 | 0.322 (0.318) | 0.315 (0.312) |
| D_Qb | 0.396 (0.324) | 0.392 (0.325) |
| C_PP7 | 0.401 (0.316) | 0.369 (0.270) |
| C_MS2 | 0.321 (0.324) | 0.323 (0.316) |
| C_Qb | 0.406 (0.340) | 0.368 (0.317) |
| E | 0.324 (0.255) | 0.291 (0.231) |

Rank-gauss is better or equal on nearly every split (largest on C_PP7, E, A). CORAL still sits well below the GNN (0.44 macro on B with rank-gauss) and the tree models, so the conclusion of the main section is unchanged.

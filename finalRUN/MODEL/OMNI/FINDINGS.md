# OmniBinder-XL (OMNI) findings

All numbers are validation only (partition val), split B unless stated. Test partitions were never touched. Target standardised on train; Huber loss; unrestricted output; original binding-energy rescaling bypassed. Seeds 42/123/2026 where stated (mean over seeds).

## Model facts (inspected, not assumed)
- OmniBindER = OmniBioTA encoder (24 blocks, d=3072, 24 heads, RoPE, bidirectional attention, custom mean/std LayerNorm, SwiGLU, 2.28B encoder parameters, checkpoint stored in bf16) + Linear(3072,1) head applied to the first token of ln_f output, then rescaled by stats (-9.717, 2.252).
- Input: `<protein>AA<EOS>` followed by `<RNA>SEQ<EOS>` with sentencepiece BPE tokenizers. RNA must be written with T: U maps to unknown tokens. About 65 tokens per example, 80-90% protein.
- Pitfall found: `model.bfloat16()` casts the complex RoPE buffer `freqs_cis` to real, silently discarding the imaginary part (rotation lost). The prior-work extraction used `.bfloat16()`. Here only parameters are cast, buffers stay complex64. Zero-shot -dG still correlates ~0 with rscore (Spearman -0.03 pooled; +0.08 PP7, +0.03 MS2, +0.06 Qb), so the earlier zero-shot conclusion stands.
- Batched padded forward matches single-sequence forward (dG agrees to bf16 precision).

## Results on split B (val)
| experiment | seeds | Spearman | macro Spearman | Pearson |
|---|---|---|---|---|
| B1 frozen ln_f first token (original representation) | 3 | 0.329 +- 0.007 | 0.268 | 0.312 |
| B1 first + RNA-mean | 3 | 0.320 +- 0.023 | 0.261 | 0.294 |
| B2 block 10 first+protein-mean+RNA-mean (low reg) | 3 | 0.377 +- 0.005 | 0.312 | 0.360 |
| B2 block 22 same pooling | 3 | 0.373 +- 0.005 | 0.306 | 0.357 |
| B2 concat blocks 4+10 | 3 | 0.376 +- 0.006 | 0.306 | 0.345 |
| B2 learnable softmax weights over blocks 4,8,12,16,20 | 3 | 0.357 +- 0.029 | 0.298 | 0.319 |
| B2 ensemble of 3 seeds, block 10 | - | 0.392 | 0.322 | - |
| B3 adapt block 12 (lr 1e-6), extract 12 | 2 | 0.341 | 0.293 | 0.335 |
| B3 control: same pipeline, pretrained lr 0 | 2 | 0.337 | 0.289 | 0.317 |
| B4 adapt blocks 11-12 | 1 | 0.309 | 0.281 | 0.298 |
| B4 adapt blocks 9-12 | 1 | 0.331 | 0.290 | 0.318 |
| B4 LoRA r16 blocks 9-12 (2.75M trainable) | 1 | 0.334 | 0.279 | 0.325 |
| Reference: LightGBM (classical, seed 42) | 1 | 0.332 | 0.368 | 0.522 |
| Reference: best GNN in registry (seed 42) | 1 | 0.497 | 0.413 | - |

Layer screen (single seed, val Spearman, head p=0.3): first-token only is poor in early blocks (block 4 0.22, 6 0.28) and plateaus ~0.31-0.34 from block 8 on; all three poolings concatenated is better everywhere (0.34-0.39 from block 4 on; block 2 0.31); RNA-mean alone ~0.30-0.34. The spread between layers 4-22 (0.34-0.39) is comparable to head noise (nondeterministic reruns differ by ~0.01, seeds by ~0.005-0.03), so the choice of the "best" layer is weakly supported; selecting the max over ~60 screened configs on val is optimistic. Blocks 10, 22 and 4+10 were then confirmed with three seeds (0.37-0.38).

Other splits, seed 42, Spearman / macro Spearman (B2 block 10 all3 | B1 first token): A 0.381/0.344 | 0.297/0.264; D_PP7 0.359/0.275 | 0.283/0.198; D_MS2 0.330/0.326 | 0.293/0.296; D_Qb 0.378/0.323 | 0.342/0.280; C_PP7 0.366/0.274 | 0.325/0.253; C_MS2 0.348/0.343 | 0.278/0.285; C_Qb 0.391/0.331 | 0.349/0.291; E 0.290/0.258 | 0.259/0.221. Adaptation (B3/B4) was run on B only because it gave no gain there.

## Interpretation
1. The original final-layer first-token representation is the weakest usable feature (0.33). Intermediate blocks with masked protein and RNA pooling are better by about +0.05 (block 10: 0.377 vs 0.329; paired grouped-bootstrap vs LightGBM on seed 42: +0.042, 95% CI [0.005, 0.075] on overall Spearman).
2. That advantage is not uniform: per protein Omni block 10 gets MS2 0.27 / PP7 0.37 / Qb 0.29 versus LightGBM 0.32 / 0.39 / 0.39. Omni's higher pooled Spearman comes from better between-protein calibration (the protein is in the input), while within-protein ranking, which is what macro Spearman measures, is worse (0.31 vs 0.37). Within-protein ranking of hairpin variants is the harder and more important quantity.
3. Omni frozen features are far below structure-aware GNNs on B (0.50 best GNN). The pretrained representation carries little sequence-variant-effect signal beyond k-mer features.
4. Adaptation did not help. In a controlled comparison (identical cold-head pipeline, block frozen vs lr 1e-6) block 12 adaptation gives +0.003 and +0.006 (seeds 42, 123), well inside noise. Adapting 2 blocks, 4 blocks or LoRA on 4 blocks was at or below the control (0.31-0.33 vs 0.325-0.349). Earlier recipes with a warm-started head lost 0.02-0.04 against the frozen reference; a head-only control (block lr 0) lost the same amount, so that loss came from continued head training with fresh Adam state, not from the block. Training loss falls with adaptation but val does not: the 94M-parameter block fits noise on 16k rows.
5. Learnable layer weighting did not beat a single good layer and was less stable across seeds.
6. Seed ensembling adds about +0.015 Spearman for block 10 (0.377 mean to 0.392); the single-seed val numbers carry roughly +-0.01 of head noise.

## Verification of adaptation (recorded in each run's metrics.json and run.log)
- Adapted blocks lie at or before the extraction block (asserted in code; extract 12, adapted 9-12).
- First-step gradient check: all trainable full-FT tensors have nonzero gradients and no frozen parameter has a gradient. For LoRA 16/32 tensors have nonzero gradient at step 1 because B is zero-initialised (A receives gradient only after B moves).
- Trainable weights change: 8/8 tensors for one block, 16/16 for two blocks, all LoRA tensors changed. Mean L2 change for block 12 at lr 1e-6 is about 0.07.
- Trainable counts: 1 block 94.4M, 2 blocks 188.8M, 4 blocks 377.5M, LoRA r16 on 4 blocks 2.75M (all plus 2.38M head). Trainable blocks are kept in fp32 master weights under bf16 autocast (the checkpoint is bf16, and bf16 weights silently ignore small updates; this was found and fixed by a smoke test).
- Equivalence of the hidden-state cache: reference val Spearman before adaptation is identical (0.3366) between the full-recompute path and the cached-input path, and a bs128 warm-start run matched step for step (0.2743 at step 63 in both). The tasks said not to cache for B3; caching only the output of frozen blocks upstream of the first adapted block follows the plan's rule (cache only when producing parameters are frozen) and the adapted block plus all later blocks and pooling are recomputed every step. The no-cache runs (OMNI_B3_nocache_*) are kept as the literal version.

## Limitations
- Single val set; ~60 screened configs on seed 42 means the best-layer estimates are optimistically biased. Differences below ~0.02 should not be read as real.
- Adaptation experiments are few (one extraction depth, one learning rate for full FT, one LoRA setting, 1-2 seeds); a wider LR/rank sweep was not run because each run takes 10-30 min under GPU, CPU, RAM and disk contention (the 10 GB per-block hidden caches exceed available page cache). The negative adaptation result is therefore "no gain found at the settings tried".
- Test partitions untouched; D/C/E/A used the B2 block-10 recipe selected on B val without per-split tuning.
- Several runs were killed by host OOM when other agents were running; they are listed in the registry as Failed/Skipped (OMNI_B3_aborted_*, OMNI_B2_aborted_wsum_oom).

## Reproduction
Features: `python common/extract_features.py` (about 5 min), `python common/cache_hidden.py` (7 min, 30 GB). Frozen: `common/run_official_b.sh`, `common/run_seeds_b.sh`, `common/run_splits.sh`. Adaptation: `intermediate/queue2.sh`, `intermediate/queue4.sh`, `deep_intermediate/queue3.sh`, then `common/register_adapt.py`. Python is `cml_work/work/venv_coral/bin/python`. Archives: `s3://interfacehack-a51-905180523122-us-west-2/finalRUN/MODEL/OMNI/<exp_id>/<split>_seed<seed>`.

## Follow-up: per-protein rank-gauss target (requested by coordinator)
Target: per-protein rank-gauss fit on train rows only, predictions mapped back through train quantiles (same transform as GNN `core.py` target rg). Early stopping on val Spearman of the mapped-back predictions. New folders `frozen_rg/`, `intermediate_rg/`; existing runs untouched; exp ids `OMNI_RG_*`.

Split B, block 10, first+protein+RNA pooling, 3 seeds (Spearman / macro Spearman):
| variant | Spearman | macro |
|---|---|---|
| z target, low reg (previous best) | 0.377 | 0.312 |
| rank-gauss, low reg (p 0.1, wd 0.01) | 0.392 +- 0.009 | 0.323 |
| rank-gauss, per-protein output heads | 0.392 +- 0.011 | 0.318 |
| rank-gauss, hireg (0.5, 0.1) | 0.377 | 0.313 |
| rank-gauss, very strong reg (in 0.6, wd 0.3) | 0.380 | 0.316 |
| rank-gauss, per-protein heads + hireg | 0.375 | 0.314 |

- Rank-gauss gives about +0.015 Spearman and +0.011 macro for the frozen head, smaller than the +0.045 macro reported for the GNN; the ordering of Omni against LightGBM/GNN does not change (macro 0.32 against 0.37 classical and about 0.44 GNN with rank-gauss).
- Stronger regularisation and per-protein heads do not help; the differences between variants (<=0.01 macro) are within seed noise. Best variant: rank-gauss low reg.
- B3 control with rank-gauss (one seed): adapting block 12 at lr 1e-6 gives 0.363 / macro 0.302 against 0.361 / 0.308 for lr 0. Again no benefit from adaptation.
- Other splits (rank-gauss, low reg, seed 42; Spearman / macro): A 0.398/0.352, D_PP7 0.378/0.288, D_MS2 0.348/0.333, D_Qb 0.405/0.347, C_PP7 0.379/0.288, C_MS2 0.346/0.342, C_Qb 0.409/0.356, E 0.330/0.249. These are higher than the z-target numbers on A, D, C (about +0.01 to +0.02) and E (+0.04 Spearman, -0.01 macro).

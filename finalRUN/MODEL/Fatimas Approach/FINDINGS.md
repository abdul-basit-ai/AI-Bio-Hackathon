# M3 RNA-protein model on frozen embeddings: findings

All numbers are validation partitions only (test never read). Target: per-protein rank-gauss on train rows (same recipe as MODEL/GNN/core.py 'rg'; unseen protein: pooled train quantiles), Huber loss, AdamW, early stopping on val macro Spearman, metrics from MODEL/COMMON/metrics.py on the original scale. Seeds are exact: 42, 123, 2026 for split B screening; seed 42 only for A, E, C_*, D_*.

## Bottom line
- The faithful M3 (Omni block-8 RNA tokens + ESM-2 residues + structure embedding + bio features + bidirectional cross-attention) reaches B validation macro Spearman 0.347 +- 0.010 (3 seeds), pooled 0.419. This is clearly below the locked GNN (0.458 +- 0.003), rank-gauss CNN (0.39-0.41) and ExtraTrees (about 0.40), and about on par with or slightly above the frozen Omni block-10 head (0.32).
- Cross-attention and the protein branch do not help: removing cross-attention gives 0.338 +- 0.006, removing the protein branch entirely 0.343 +- 0.004, replacing it by a protein-id embedding 0.343 +- 0.007. All within about one seed sd of the full model. With 3 proteins the RNA-protein interaction cannot be learned from the protein side.
- In the unseen-protein proxy the protein branch hurts: 0.271 (ESM-2 + cross-attention), 0.286 (Omni protein tokens), 0.298 (no protein branch) versus 0.350 for the protein-agnostic GNN.
- Biological/table features matter most (removing them: 0.315, -0.03). The structure embedding does not help (removing it: 0.349).
- Intermediate Omni embeddings plus cross-attention do not beat the references. Conclusion: negative result for this architecture in this data regime.

## Implementation choices (the diagram is conceptual, every choice below is mine)
- RNA sequence embedding: Omni block-N hidden states (3072-d, float16) of the RNA tokens, read from MODEL/OMNI/cache/hid_b{4,8,11}.npy. OmniBinder tokenises RNA with sentencepiece BPE, not per nucleotide (about 5-8 content tokens per 18-27 nt). I stored the content tokens (without the <RNA> and EOS tokens) per row (cache/omni_rna_b*.npy, 25063 x 8 x 3072) and a nucleotide-to-token map (verified: token pieces reconstruct every sequence exactly, 0 mismatches). Each nucleotide receives the state of the BPE token covering it, so nucleotides of one token share the same 3072-d vector; this is how "per nucleotide" is realised. Because the encoder is bidirectional and the input held protein tokens followed by RNA, these RNA states already contain protein-context information from the row's own protein.
- RNA structure embedding: no RNA-structure language-model embedding is cached. Stand-in: learned embeddings (32-d each) of the dot-bracket symbol, the nucleotide identity, plus a fixed sinusoidal position encoding, concatenated with the Omni state (3072 + 96) before projection. The "no structure" ablation removes all three of these (structure, nucleotide identity, position).
- RNA projection: LayerNorm, Linear to 128, GELU, dropout 0.1, independent weights from the protein projection.
- Protein embedding: ESM-2 650M (facebook/esm2_t33_650M_UR50D, last hidden layer, special tokens removed, 1280-d, only 3 sequences, cache/esm2.npz). Variant: Omni protein tokens from the same hidden-state files. Because those states depend on the row (bidirectional, RNA follows), they were averaged over all rows of each protein (label-free) giving one 57/58 x 3072 tensor per protein. This loses RNA-specific contextualisation of the protein tokens.
- Protein projection: LayerNorm, Linear to 128, GELU, dropout, plus sinusoidal position encoding (128-d).
- Cross-attention: one layer, 4 heads, both directions computed from the projected inputs of the same layer (RNA queries protein, protein queries RNA), each with residual connection, dropout 0.1 and post-LayerNorm, no feed-forward block; key padding masks. Layers=2 was tried once with dropout 0.3 (0.329) and not pursued.
- Attention pooling: Linear(128,1) score, masked softmax, weighted sum, separately per branch. Concatenation 128+128 = 256.
- Bio features (all table-derived, no rscore): mfe, GC fraction, 12 struct_desc values from COMMON/features.py (include length and paired fraction, stem/loop descriptors), three WT edit distances, own-WT edit distance (17 features), standardised with train-row statistics. Feature MLP: Linear(17,64)-GELU-dropout-Linear(64,64)-GELU. Protein length and protein ESM-PCA features were deliberately not used: with 2-3 proteins a constant per-protein scalar is an identity code.
- Head: Linear(320,128)-GELU-dropout 0.2-Linear(128,1). Trainable parameters 758k for the full model (frozen embeddings not counted).
- Optimisation: AdamW lr 5e-4, weight decay 0.01, OneCycle schedule, batch 128, up to 40 epochs, patience 8, gradient clipping 1.0, bf16 autocast, Huber delta 1.0. A small tuning pass on B val seed 42 (dropout 0, 0.2, 0.3; lr 2e-4, 1e-3; wd 0.1; batch 32; 2 layers; rows named tune_* in results/results.csv, 0.32-0.35) found nothing better than the default (0.346), so the default was kept. This tuning used B val, so absolute B numbers are very mildly optimistic; the effect is small and the conclusions are negative anyway.
- Training peaks very early (best epoch usually 3-5 of the run): the 3072-d frozen inputs overfit quickly.

## Split B screening (val, 3 seeds each, mean +- sd of macro Spearman; other metrics are seed means)
| config | macro Spearman | pooled Spearman | Pearson | R2 | MAE | RMSE | trainable params | s/run |
|---|---|---|---|---|---|---|---|---|
| M3 faithful, block 8, ESM-2 | 0.347 +- 0.010 | 0.419 | 0.360 | 0.030 | 10.14 | 21.83 | 758243 | 46 |
| M3 block 4 | 0.324 +- 0.008 | 0.401 | 0.297 | 0.021 | 9.81 | 21.93 | 758243 | 44 |
| M3 block 11 | 0.350 +- 0.012 | 0.415 | 0.315 | 0.024 | 9.78 | 21.89 | 758243 | 41 |
| block 8, Omni protein tokens | 0.340 +- 0.004 | 0.413 | 0.365 | 0.074 | 9.82 | 21.33 | 991203 | 38 |
| no cross-attention | 0.338 +- 0.006 | 0.409 | 0.312 | 0.030 | 9.67 | 21.83 | 625635 | 30 |
| no bio features | 0.315 +- 0.018 | 0.389 | 0.314 | 0.019 | 9.95 | 21.95 | 744675 | 36 |
| no structure embedding | 0.349 +- 0.009 | 0.422 | 0.336 | 0.045 | 9.73 | 21.66 | 745763 | 36 |
| no bio, no structure | 0.324 +- 0.012 | 0.402 | 0.347 | 0.058 | 9.88 | 21.51 | 732195 | 35 |
| no protein branch (RNA + bio only) | 0.343 +- 0.004 | 0.414 | 0.316 | 0.029 | 9.68 | 21.84 | 458978 | 21 |
| no protein branch + protein-id embedding | 0.343 +- 0.007 | 0.407 | 0.314 | 0.009 | 10.01 | 22.07 | 459362 | 24 |

References (validation, split B, from the lead): locked GNN sage_big_rg_scal 0.458 +- 0.003; rank-gauss CNN about 0.39-0.41; ExtraTrees rank-gauss about 0.40; frozen Omni block-10 head about 0.32. Chart: figures/summary_B_val.png (validation, split B). R2 is near 0 and rmse about 21.8 for all M3 variants: calibration of the original-scale prediction through train quantiles is poor even where ranking is moderate; Pearson varies a lot between seeds (0.24-0.42).

Interpretation. Differences among block 8, block 11, no-structure, no-cross, no-protein and Omni-protein are all within 1-2 seed sd; only block 4 (-0.02) and removal of bio features (-0.03) look real. The best nominal configuration is block 11 (0.350) and was used for the other splits and the proxy, although it is not distinguishable from block 8. Per-protein val Spearman (block 11, seed mean): PP7 0.396, MS2 0.332, Qb 0.321.

## Other protocols (block 11, ESM-2, seed 42 only, val)
C_* and D_* validation partitions contain only the two training proteins, so these measure new-RNA generalisation, not unseen-protein transfer.

| split | macro Spearman | pooled Spearman | Pearson | R2 | MAE | RMSE |
|---|---|---|---|---|---|---|
| A | 0.365 | 0.406 | 0.421 | 0.144 | 9.93 | 20.98 |
| E | 0.281 | 0.342 | 0.246 | -0.005 | 8.65 | 18.74 |
| C_PP7 | 0.350 | 0.415 | 0.313 | 0.017 | 10.08 | 23.09 |
| C_MS2 | 0.373 | 0.385 | 0.380 | 0.075 | 12.07 | 25.24 |
| C_Qb | 0.360 | 0.424 | 0.320 | 0.057 | 6.97 | 15.08 |
| D_PP7 | 0.334 | 0.411 | 0.333 | 0.042 | 10.14 | 22.80 |
| D_MS2 | 0.375 | 0.392 | 0.389 | 0.052 | 12.31 | 25.54 |
| D_Qb | 0.363 | 0.424 | 0.345 | 0.047 | 7.18 | 15.16 |

For comparison the GNN rank-gauss on other folds (GNN/FINDINGS.md, seed 42) gives A 0.478, E 0.352, D_PP7 0.413, D_MS2 0.455, D_Qb 0.445: M3 is 0.07-0.12 lower everywhere. Single seed on these splits, no uncertainty estimate.

## Unseen-protein proxy on split B (val; train on two proteins' B train rows, evaluate on the third protein's B val rows)
Checkpoint selected on the seen proteins' B val rows only. Block 11, 3 seeds (42, 123, 2026). Held-out protein Spearman, mean over seeds; "mean" is the mean over the 3 proteins (sd over seeds of that mean in brackets).

| model | held-out PP7 | held-out MS2 | held-out Qb | mean |
|---|---|---|---|---|
| M3 ESM-2 + cross-attention | 0.269 | 0.290 | 0.255 | 0.271 (0.006) |
| M3 Omni protein tokens | 0.289 | 0.290 | 0.278 | 0.286 (0.006) |
| M3 without protein branch (protein-id free) | 0.299 | 0.304 | 0.289 | 0.298 (0.012) |
| reference: protein-agnostic GNN + scalars, GNN/FINDINGS.md | 0.332 | 0.331 | 0.388 | 0.350 |

Chart: figures/proxy_unseen_protein_B_val.png. Per-seed values are in results/results.csv and results/proxy_summary.csv. Protein embeddings of ESM-2 do not transfer: on an unseen protein the model has to extrapolate from two protein points, and the extra branch adds noise, exactly like the Omni-token variants in GNN/FINDINGS.md. The protein-id-free M3 is itself 0.05 below the agnostic GNN, so even the RNA side (Omni states plus bio features) is the weaker representation; note the Omni RNA states carry the held-out protein as context, which did not help.

## Does intermediate-layer Omni embeddings plus cross-attention help?
No. Against its own ablations, cross-attention adds about +0.01 (not significant) on B and is negative in the unseen-protein proxy. Against the references M3 is 0.11 below the GNN and 0.05 below CNN/ExtraTrees; it only matches the frozen Omni head family (0.32-0.35), as expected since it uses the same frozen Omni features. Layer trend: block 4 < block 8 ~ block 11, consistent with OMNI/FINDINGS.md.

## Limitations
- Single small architecture family with light tuning on B val (7 settings); dropout/lr/capacity sweeps beyond that, or token-level instead of nucleotide-level expansion, were not explored. Larger regularisation did not help.
- Omni RNA states are BPE-token level, repeated per nucleotide; ESM-2 only for three proteins. The structure embedding is a learned stand-in, not a structure LM.
- Omni protein-token variant uses row-averaged states (compact stand-in for per-row protein states, which would need about 9 GB per block).
- Seeds 123/2026 only for B and the proxy; A, E, C, D single seed. R2 and RMSE are poor throughout.
- Proxy uses only B validation neighbourhoods and is not the official C/D test; C/D validation holds only seen proteins.
- Test partitions untouched; archived runs do not include test predictions.

## Files
results/results.csv (all runs incl. tune_*), results/all_runs_table.csv, results/all_runs_markdown.md (every run with all metrics), results/proxy_summary.csv, results/<tag>.json (args, learning curve), results/preds/*.npz (val predictions), figures/*.png, logs/.

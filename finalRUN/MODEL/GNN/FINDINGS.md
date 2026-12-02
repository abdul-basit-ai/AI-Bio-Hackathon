# GNN findings (validation only; test partitions never touched)

Selection metric is val macro (per-protein mean) Spearman; pooled Spearman is also reported. Seeds 42, 123, 2026 where noted, otherwise seed 42 only. All sd are across seeds on a single fixed val set, so differences below about 0.01 macro should be treated as noise.

## Split B (primary)

Overall ranking is flat: every GNN, pooling and conditioning variant lands between 0.33 and 0.41 macro Spearman. The best configuration is a relation-aware GNN with base-pair edges and the protein-identity embedding concatenated after pooling (`protein_conditioned/rel_bbbp_id_head`): macro 0.400 +- 0.012, pooled 0.465 +- 0.028 (3 seeds); the 3-seed prediction ensemble gives macro 0.412, pooled 0.480. A wider/deeper version (hidden 128, 4 layers) gives macro 0.398 +- 0.006 single, 0.4225 as a 3-seed ensemble (pooled 0.489), so capacity adds little.

### Mandatory ablation: backbone-only versus backbone+base-pair (3 seeds, paired by seed, macro Spearman)

- Protein-agnostic (conditioning=none): bbbp - bb = +0.001. No benefit.
- Six architectures with protein id at node and head (`id/both`): mean paired gain +0.003 (gcn +0.003, sage +0.008, gat +0.010, gin +0.004, rel +0.003, gine -0.000), sign inconsistent across seeds. No credible benefit.
- Protein id after pooling (`id/head`): +0.016, +0.019, +0.018 (3/3 seeds), mean +0.018 macro, +0.025 pooled. Big variant: +0.043, +0.022, +0.020.
- Own-WT-distance scalar at node level (`dist/node`): +0.026 mean (3/3 seeds positive).
Interpretation: base-pair edges help only when the model also knows which protein it is predicting for, which is plausible because the protein-specific preference acts on the structure (stem/loop geometry), but the effect is small (about 0.02 Spearman, same order as the seed sd) and is not seen in protein-agnostic or generic-conditioning models. Treat it as suggestive, not established. The structure-as-node-feature variant (paired/unpaired flag, backbone-only edges) reached 0.388 macro at seed 42, equal to the base-pair-edge model with the same flag, so the structural signal can also enter through node features (single seed).
- No-edge ablation (nucleotide+position DeepSets, `backbone_only/rel_noedges_mean`): 0.333 macro versus 0.384 for backbone edges (seed 42). Local context matters more than base-pair edges.

### Architectures (id/both, seed-avg of 3, macro bb / bbbp)
gcn 0.370/0.373, sage 0.374/0.381, gat 0.372/0.382, gin 0.370/0.373, rel 0.384/0.387, gine 0.373/0.373. Relation-aware message passing is marginally best but all are within noise.

### Pooling (rel, seed 42): mean 0.394 (bbbp), sum 0.392, max 0.373, meanmax 0.364, attention 0.373. Mean/sum are safest; attention and max overfit (train Spearman 0.55 vs val 0.37).

### Protein conditioning (rel bbbp, seed 42 unless stated)
none 0.380 (3 seeds), id/head 0.400 (3 seeds), id/node 0.396, id/both 0.394, per-protein output head 0.407, own-WT-distance node 0.394 (3 seeds) but head-only 0.364, AA-composition projection (3 values of a 20-d vector, equivalent to an id embedding with three fixed points) 0.385-0.397, id+dist 0.382-0.405. Protein identity gives about +0.02 macro and +0.08 pooled Spearman (pooled gain is mostly the protein offset).

## Other splits (seed 42, macro Spearman, val only)

| split | rel bbbp id/head | rel bb id/head | rel bbbp none | rel bbbp dist/node |
|---|---|---|---|---|
| A | 0.429 | 0.408 | 0.396 | 0.395 |
| E | 0.316 | 0.347 | 0.319 | 0.319 |

C and D (unseen-protein protocols), macro on val, bbbp none / bbbp dist-node / bbbp id-head: C_PP7 0.383/0.378/0.393, C_MS2 0.409/0.404/0.425, C_Qb 0.380/0.420/0.418, D_PP7 0.378/0.348/0.377, D_MS2 0.406/0.380/0.435, D_Qb 0.372/0.407/0.388. Bb-only versions are in `protein_conditioned/README.md`.

Important caveat on C and D: the validation partition of C_X and D_X contains only the two proteins seen in training (it reuses the B-val RNA neighbourhoods); the held-out protein appears only in test. So val Spearman on C/D measures new-RNA generalisation for seen proteins and says nothing about transfer to the unseen protein. The only conditioning that can in principle represent an unseen protein here is the protein-agnostic graph plus the label-free own-WT edit-distance scalar (columns edit_dist_*), and the AA-composition projection, but with only two training proteins neither can be validated for transfer. Id embeddings are not usable for the held-out protein at test time; they are reported for completeness only. A leave-protein-out evaluation of these choices needs the test fold and was not done.

Split E: val sits at WT-distance 9, outside the training range (<=8); the id/head model degrades from 0.43 (A) to 0.32 macro, and adding the distance scalar does not help.

## Takeaways
1. GNN macro Spearman 0.38-0.41 on B is on par with the one-hot CNN and classical baselines (about 0.37-0.40); the data ceiling appears to be input-limited rather than architecture-limited.
2. Base-pair edges give a small, conditioning-dependent gain (+0.02) and no gain without protein information.
3. Seed ensembling is the most reliable improvement (+0.01-0.025 macro).

## Target transforms (per-protein rank-gauss), split B, 3 seeds, val only

Target is transformed per protein using train rows only (rank-gauss: train empirical quantile then normal inverse CDF; `pz`: per-protein z-score). Predictions are mapped back to the rscore scale through the train quantiles (monotone per protein, so per-protein Spearman is unchanged by the mapping). Model: `rel_bbbp_id_head_big` (hidden 128, 4 layers). Runs are in new folders `protein_conditioned/rel_bbbp_id_head_big_<variant>`; the earlier z-target runs are untouched.

| variant (all Huber unless noted) | macro Spearman | pooled Spearman | rmse |
|---|---|---|---|
| global z (baseline) | 0.3975 +- 0.0062 | 0.467 | 19.26 |
| per-protein z (`pz`) | 0.3978 +- 0.0159 | 0.441 | 19.29 |
| rank-gauss + Huber (`rankgauss`) | 0.4427 +- 0.0057 | 0.5215 | 19.79 |
| rank-gauss + MSE (`rg_mse`) | 0.4391 +- 0.0039 | 0.510 | 19.83 |
| rank-gauss + Huber + pairwise ranking loss (`rg_rank`) | 0.4417 +- 0.0040 | 0.520 | 20.44 |
| global z + Huber + pairwise ranking loss (`z_rank`) | 0.4302 +- 0.0033 | 0.462 | 19.45 |

Paired by seed, rank-gauss minus z: +0.044, +0.057, +0.034 macro (3/3 positive, mean +0.045). The 3-seed ensemble of rank-gauss models reaches macro 0.452, pooled 0.532 (per protein MS2 0.410, PP7 0.500, Qb 0.445). The pairwise ranking loss alone (on the z target) gives +0.033, but adds nothing on top of rank-gauss; Huber and MSE are equivalent on rank-gauss targets. Per-protein z alone does nothing for the GNN. Rank-gauss therefore helps mainly by taming the heavy negative tail (rscore down to -249) that dominates the z-scored loss. The back-transform makes rmse slightly worse (the quantile map is conservative), which does not matter for the rank-based metric.

Best variant (rank-gauss + Huber) on other folds, seed 42, macro Spearman, z-target baseline in brackets (same big model): A 0.478 (0.434), E 0.352 (0.339), D_PP7 0.413 (0.375), D_MS2 0.455 (0.428), D_Qb 0.445 (0.406). Gains are +0.013 to +0.044 everywhere. As before, D/C val contains only seen proteins, so D numbers do not measure unseen-protein transfer; the protein-id embedding is not usable for the held-out protein at test time, and an agnostic/distance-conditioned rank-gauss variant was not run. Single-seed on A/E/D.

## Rank-gauss GNN across folds, 3 seeds (42, 123, 2026), val only

Model `protein_conditioned/rel_bbbp_id_head_big_rankgauss` (per-protein rank-gauss target from train rows, Huber). Mean +- sd across seeds; macro / pooled Spearman.

| split | macro | pooled |
|---|---|---|
| A | 0.4748 +- 0.0026 | 0.5189 +- 0.0058 |
| B | 0.4427 +- 0.0057 | 0.5215 +- 0.0061 |
| E | 0.3530 +- 0.0109 | 0.4292 +- 0.0096 |
| D_PP7 | 0.4176 +- 0.0044 | 0.5071 +- 0.0023 |
| D_MS2 | 0.4556 +- 0.0143 | 0.4704 +- 0.0153 |
| D_Qb | 0.4449 +- 0.0078 | 0.4917 +- 0.0090 |
| C_PP7 | 0.4245 +- 0.0032 | 0.5155 +- 0.0066 |
| C_MS2 | 0.4722 +- 0.0099 | 0.4941 +- 0.0114 |
| C_Qb | 0.4621 +- 0.0043 | 0.5060 +- 0.0059 |

Caveat unchanged: C and D validation contains only the two proteins seen in training, so these numbers measure new-RNA generalisation for seen proteins, not unseen-protein transfer. The protein-id embedding cannot represent the held-out protein at test time; no unseen-protein-capable variant was evaluated with rank-gauss targets.

## Hybrid GNN + frozen pretrained features, split B, 3 seeds, rank-gauss + Huber

Frozen features, standardised on train rows only, dropout 0.3, trainable linear projection to 128. Branches: GNN pooled vector (same big rel-bbbp config, 128-d) and projected pretrained vector; protein-id embedding at the head in all variants. Same optimiser, epochs and seeds. Runs: `MODEL/OMNI/hybrid_gnn/<run>` (Omni block 10, first-token/protein-mean/RNA-mean concatenated, 9216-d) and `MODEL/CORAL/hybrid_gnn/<run>` (best frozen CORAL feature set from the A2 screen: s1 RNA mean+cls+max and protein mean, 3072-d).

| model | macro Spearman | pooled Spearman | 3-seed ensemble macro |
|---|---|---|---|
| GNN only | 0.4427 +- 0.0057 | 0.5215 | 0.4517 |
| Omni block10 only (MLP) | 0.3133 +- 0.0118 | 0.363 | 0.335 |
| Omni + GNN concat | 0.4047 +- 0.0114 | 0.481 | 0.420 |
| Omni + GNN gated | 0.4095 +- 0.0114 | 0.491 | 0.4315 |
| CORAL s1 only (MLP) | 0.2706 +- 0.0105 | 0.331 | 0.292 |
| CORAL + GNN concat | 0.3476 +- 0.0127 | 0.421 | 0.365 |
| CORAL + GNN gated | 0.3476 +- 0.0133 | 0.417 | - |

Result: negative. In every seed the hybrid is worse than the GNN alone (paired deficit Omni concat -0.032 to -0.046, Omni gated -0.021 to -0.041, CORAL concat about -0.09). The frozen pretrained branch adds no usable signal and its high-dimensional projection overfits the 16k training rows (it also memorises protein-level and sequence-family identity). Gating reduces but does not remove the damage. Stronger regularisation of the pretrained branch was not tried, so the conclusion is limited to this configuration: nothing in these features beats the structure-aware GNN under identical training.

## Ideas to improve the GNN on B, 3 seeds, rank-gauss + Huber (macro Spearman)

| variant | macro | pooled | paired gain vs `big_rankgauss` | 3-seed ensemble macro |
|---|---|---|---|---|
| baseline `big_rankgauss` | 0.4427 +- 0.0057 | 0.5215 | - | 0.4517 |
| + per-row scalars at head (mfe, edit distance to PP7/MS2/Qb WT, own-WT distance; standardised on train) `rg_scal` | 0.4511 +- 0.0017 | 0.5245 | +0.009, +0.003, +0.014 | 0.4649 (pooled 0.544) |
| wider/deeper with more dropout (hidden 192, 5 layers, dropout 0.3) `wide_rg` | 0.4391 +- 0.0130 | 0.5203 | -0.012, -0.014, +0.015 | 0.4512 |
| SWA (average of weights over the last 50% of 40 epochs) `rg_swa` | 0.4366 +- 0.0068 | 0.5123 | -0.011, -0.013, +0.005 | 0.443 |

Scalars give a small, sign-consistent gain (+0.008 mean, within about 1.5 baseline sd, 3/3 seeds positive); treat as suggestive. Wider/deeper and SWA do not help. The best single-recipe result on B is the scalar-augmented rank-gauss GNN, with its 3-seed ensemble at macro 0.465 / pooled 0.544.

## Leave-one-protein-out proxy on split B (not the official C/D test)

Protocol: train only on the B train rows of two proteins, evaluate on the B val rows of the third (held-out) protein; label `Bproxy_<protein>` in the registry. The checkpoint (epoch) is selected on the B val rows of the two seen proteins only, never on the held-out protein. Target: per-protein rank-gauss from the seen proteins' train rows, Huber; predictions for the held-out protein stay on the normal-score scale (Spearman only; rmse is not meaningful). Seeds 42, 123, 2026; Spearman on the held-out protein val rows (n about 1,120-1,195), mean +- sd. The in-protein upper bound (`Binprot_<protein>`) trains the same agnostic model on that protein's own B train rows (about one third of the data, so it is a same-model reference rather than a ceiling for larger models). Caveat: this proxy only reuses B's validation neighbourhoods; it is not the official C/D test, and the test partitions were not touched.

| model | held-out PP7 | held-out MS2 | held-out Qb | mean |
|---|---|---|---|---|
| (a) agnostic GNN + row scalars (own-WT distance, mfe, three WT distances), no protein id | 0.332 +- 0.022 | 0.331 +- 0.013 | 0.388 +- 0.010 | 0.350 |
| (b) agnostic + AA-composition projection | 0.315 +- 0.035 | 0.319 +- 0.014 | 0.386 +- 0.020 | 0.340 |
| (c) agnostic + Omni block10 protein-mean token (3072-d, frozen, linear projection) | 0.330 +- 0.009 | 0.355 +- 0.010 | 0.157 +- 0.209 | 0.281 |
| (d) agnostic + Omni block10 PCA-16 (train-fit, all three tokens) | 0.343 +- 0.009 | 0.301 +- 0.011 | 0.359 +- 0.023 | 0.334 |
| in-protein reference (a) trained on the protein's own train rows | 0.484 +- 0.007 | 0.401 +- 0.004 | 0.423 +- 0.009 | 0.436 |
| ExtraTrees descriptors, no protein id (reference from the lead) | 0.28-0.34 across proteins | | | |

Findings:
- A protein-agnostic structure-aware GNN with label-free row scalars transfers to an unseen protein at 0.33-0.39 Spearman, within or slightly above the ExtraTrees descriptor range, and retains about 80% of the in-protein reference on average (PP7 only 69%, MS2 83%, Qb 92%).
- None of the protein-conditioning additions helps. AA-composition (b) is equal to or slightly below (a) within seed noise; with only two training proteins a 20-d composition vector is two points and cannot be learned as a conditioning signal.
- Outside protein knowledge from Omni does not enable transfer here. The protein-mean token (c) is better for MS2 (+0.024, about 2 sd) but collapses on Qb with high variance (seeds 0.009, 0.396, 0.067 for Qb: two of three seeds are near zero) because the features for the unseen protein lie outside the training distribution and the linear projection extrapolates arbitrarily; PCA-16 (d) is mixed (+0.011 PP7, -0.030 MS2, -0.029 Qb). Neither beats (a) on average.
- Differences between (a), (b) and (d) are mostly within 1-2 seed sd and should not be interpreted as real. The protein-level ranking (Qb easiest, PP7/MS2 hardest) is consistent across models.

## Diversity ensemble and top-binder experiments (split B, val only)

Recipe for all members: big GNN (hidden 128, 4 layers), per-protein rank-gauss + Huber, row scalars (mfe, three WT distances, own-WT distance) at the head, protein-id embedding; CNN member is the sequence+structure CNN with id and scalars. Three seeds each; folders `ensemble_diversity/*` and `top_tail/*`.

### (1) Single members (macro Spearman, 3 seeds) and ensembles

rel 0.4511 +- 0.0017, GINE 0.4386 +- 0.0046, GAT 0.4516 +- 0.0131, SAGE 0.4581 +- 0.0029, CNN 0.3968 +- 0.0085.

| ensemble (3 seeds per member, mean of predictions) | macro | 95% cluster-bootstrap CI (cluster_id, 1000 resamples) |
|---|---|---|
| rel only (3 seeds) | 0.4649 | 0.426-0.500 |
| SAGE only (3 seeds) | 0.4670 | 0.429-0.502 |
| GAT only (3 seeds) | 0.4688 | - |
| 5 architectures incl. CNN (15 models), raw mean | 0.4642 | 0.427-0.500 |
| same, per-protein rank-average | 0.4682 | 0.432-0.503 |
| 4 GNNs (12 models), raw mean | 0.4696 | 0.433-0.504 |

Paired cluster-bootstrap differences: 5-arch rank-average minus SAGE-3-seed +0.001 (CI -0.008 to +0.011); 5-arch raw minus rel-3-seed -0.001 (-0.011 to +0.010); 4-GNN minus rel-3-seed +0.005 (-0.005 to +0.014). Conclusion: architecture diversity gives no measurable gain over a 3-seed ensemble of a single architecture; all ensembles sit at about 0.465-0.470 macro with overlapping CIs (the CI half-width of about 0.035 reflects the small number of independent neighbourhood clusters). The CNN is a weaker member and does not add value.

### (2) Top-binder weakness (macro-averaged per protein; recall of the true top 10% in the predicted top 10%; Spearman within the true top 10%)

| variant (3 seeds) | full-range macro Spearman | top-10% recall | within-top Spearman |
|---|---|---|---|
| baseline rel + scalars | 0.4511 +- 0.0017 | 0.267 | 0.033 |
| upper-tail weighted loss, weight 1 + max(rank-gauss target, 0) | 0.4326 +- 0.0057 | 0.292 | 0.087 |
| auxiliary top-20% classification head (BCE weight 0.5) | 0.4481 +- 0.0032 | 0.257 | 0.035 |
| two-stage, gate 30% (stage 2 trained on the top 30% rows only), stage-2 ordering inside the gate | 0.4496 +- 0.0016 | 0.295 | 0.042 |
| two-stage, gate 20% | 0.4506 +- 0.0013 | 0.297 | 0.035 |
| 3-seed ensemble rel + scalars (reference) | 0.4649 | 0.280 | 0.038 |

The stage-2 model alone, when applied to the rows that truly are in the top 30%, reaches within-top Spearman 0.30, so ranking among binders is learnable if the top rows are known; but when it is gated by stage 1 the gain disappears because stage 1 only recalls about 27-30% of the true top 10%. The tail-weighted loss is the only variant that improves within-top ordering (0.033 to 0.087) and recall (+0.025) but it costs 0.019 macro Spearman. The auxiliary head does nothing. Gate size and mix were scanned on val only (gate 0.2-0.4, mix 0/0.5); the differences are within seed noise. No variant fixes the top-binder weakness without hurting the full-range metric.

### (3) Locked recipe
Best single recipe by B val macro: SAGE + rank-gauss + scalars (0.4581). Written to `MODEL/GNN/LOCKED_CONFIG.md`; run on all 9 splits x 3 seeds (val only, test untouched); per-split results are in that file. Compared with the earlier rel rank-gauss model without scalars, the locked recipe differs by -0.001 (A) to +0.018 (E, C_PP7) macro, positive on 8 of 9 splits (B +0.015, D_PP7 +0.005, D_MS2 +0.011, D_Qb +0.006, C_MS2 +0.015, C_Qb +0.006). C/D remain seen-protein validation only.

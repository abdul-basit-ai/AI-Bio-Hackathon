# Final findings and interpretability (validation only, split B unless stated)

All numbers come from validation partitions (training rows for target statistics and probe fitting). No test label or test prediction was read. Importance is not causality. Code, tables and figures: `final/` (README there lists commands). Figures (PNG and SVG, 200 dpi) in `final/figures/`.

## Q-A. Why per-protein rank-gauss helps

Matched pair (same architecture `rel_bbbp_id_head_big`, Huber, seeds 42/123/2026, split B, only the target differs): global z `protein_conditioned/rel_bbbp_id_head_big` against per-protein rank-gauss `..._rankgauss`; per-protein z `..._pz` is the scale-only control. Tables: `final/results/qa_*.csv`. Figure: `fig_a_rscore_distributions_rankgauss`.

Demonstrated:
- Heavy negative tail (training rows, n=16,148): skew -4.4 (PP7), -2.2 (MS2), -2.3 (Qb); excess kurtosis 25.0, 9.6, 5.4. Rows below -50: 4.3% PP7, 0.7% MS2, 13.9% Qb, 6.1% overall (val: 4.4/0.6/12.7%). These rows hold 78% (PP7), 20% (MS2), 77% (Qb) of the within-protein variance and 77% of the squared deviation under the global-z target. Under rank-gauss the same rows hold 20/5/38% (21% overall) by construction (skew -0.01, excess kurtosis -0.03).
- Trained global-z models: rows below -50 (5.7% of val rows) contribute 69 +- 2% of squared error in z units; under rank-gauss models 11 +- 1% in rank-gauss units (mapped back approximately). The Huber gradient share (delta 1) is smaller: 14% for a constant predictor on train, about 19% for the trained global-z models, 10% and 7% under rank-gauss. So the tail dominates squared error strongly, but Huber already limits its gradient to about 2 to 3 times its row share.
- Gain is not scale equalisation: per-protein z (same per-protein scale, tail kept) gives 0.3978 +- 0.0159 against global z 0.3975 +- 0.0062; rank-gauss gives 0.4427 +- 0.0057 (paired +0.044, +0.057, +0.034; mean +0.045, 3/3 positive). Huber versus MSE on rank-gauss is equal (0.4391). A pairwise ranking loss on the z target gives +0.033. For trees (CLASSICAL_ML/target_transform) per-protein z 0.379 (LightGBM) / 0.377 (ExtraTrees), clipping the lowest 2% 0.385 / 0.380, rank-gauss 0.397 / 0.404: tail clipping explains only part of the gain. The shape of the target (monotone, non-linear) matters, not only the scale or the extreme rows.
- Within-protein ranking gain by true-value range (per protein, mean over proteins; 3 seeds; rg minus z): AUROC for the true top 10% against the rest 0.585 to 0.648 (+0.062, 3/3 seeds); Spearman inside the true top 10% -0.080 to +0.015 (+0.095, 3/3); bottom 10% +0.012 (2/3); 10-50% +0.002 (1/3); 50-90% +0.021 (2/3). Gains are concentrated at the upper end of the within-protein distribution. AUROC for identifying rows below -50 is slightly lower with rank-gauss (0.807 to 0.782, 0/3 seeds higher). Per-protein Spearman on the 3-seed mean prediction: PP7 0.437 to 0.500, MS2 0.389 to 0.410, Qb 0.441 to 0.445 (largest gain on PP7).
- Uncertainty (paired cluster bootstrap over cluster_id, 1000 resamples, 3-seed mean predictions): macro Spearman +0.029 (95% CI 0.012 to 0.046), pooled Spearman +0.043 (0.025 to 0.062). The ensemble gap is smaller than the single-seed gap (+0.045) because averaging seeds helps the z model more.

Original-scale errors (honest): rank-gauss does not improve linear-scale error. Single-seed means: RMSE 19.26 to 19.79 (+0.53, worse in 3/3 seeds; bootstrap on mean predictions +0.32, CI -0.06 to +0.70), R2 0.245 to 0.203 (worse 3/3; macro R2 0.207 to 0.161), macro Pearson 0.471 to 0.465 (+-0.006, no change), pooled Pearson -0.015. MAE improves on average (9.36 to 9.15; bootstrap -0.22, CI -0.42 to -0.03) but in only 1 of 3 seeds. Both models predict the rows below -50 far too high (mean prediction minus truth +58 for z, +56 for rank-gauss); the tail contributes 69% (z) and 65% (rank-gauss) of squared error on val. The back-transform maps predictions inside the training quantile range, which compresses the tail. Better ranking therefore does not translate into better original-scale error here.

Not claimed: noise removal (no measure of measurement noise was altered or estimated by the transform), a causal mechanism, or that the tail is the only reason. Hypothesis: with rank-gauss the squared-error loss weights every rank equally, aligning the objective with within-protein Spearman. Not isolated by any experiment.

## Q-B. Why the GNN works

Independently retrained, matched pairs (registry; macro Spearman, split B val; `final/results/qb_independent_ablation_pairs.csv`; figure `fig_c_structural_ablation`):

| comparison | config | pairs | paired change (mean +- sd; seeds positive) |
|---|---|---|---|
| no edges to backbone edges | rel, id at node and head, z | 1 seed | +0.068 (0.333 to 0.401, same seed 42) |
| backbone to +base-pair | six architectures, id at node and head | 3 seeds each | +0.003 to +0.010 and -0.000 (rel +0.003, sage +0.008, gat +0.010, gcn +0.003, gin +0.004, gine -0.000); 1/3 to 3/3 positive; mean over the six +0.0045 |
| backbone to +base-pair | rel, id at head | 3 | +0.018 +- 0.002 (3/3) |
| backbone to +base-pair | rel big, id at head | 3 | +0.028 +- 0.013 (3/3) |
| backbone to +base-pair | rel, no protein info | 3 | +0.001 +- 0.010 (1/3) |
| backbone to +base-pair | rel, own-WT distance at node | 3 | +0.026 +- 0.010 (3/3) |
| no protein info to protein id at head | rel with base-pair edges | 3 | +0.020 +- 0.016 (3/3) |
| no protein info to protein id at head | rel backbone only | 3 | +0.004 +- 0.012 (2/3) |
| add row scalars (mfe, WT distances) | rel big, rank-gauss | 3 | +0.009 +- 0.006 (3/3) |

Demonstrated: local backbone context matters (the only no-edge control, one seed, is 0.068 below the same-seed backbone model; the three-seed mean of the backbone model is 0.384, so the gap is 0.051 against that mean). Base-pair edges give 0 to +0.03 when retrained, only reliably when the model also receives protein identity at the head or own-WT distance; the interaction (base-pair gain +0.018 to +0.028 with id at head, +0.001 without) is suggestive, at the level of 1 to 2 seed sd, not established. Protein identity helps only with base-pair edges (+0.020) in these runs. Row scalars add a small, sign-consistent +0.009. No retraining without pair edges was done for the rank-gauss locked recipe; the retrained pairs are all z-target models.

Inference-time masking is a different quantity (reliance, not necessity): on the rank-gauss `rg_rank` models zeroing pair edges gives 0.210 (from 0.442), backbone edges 0.321, all edges 0.134 (3 seeds; verified against `results/gnn_ablation.json`). The same networks retrained without pair edges lose at most about 0.03, so the information is largely recoverable from sequence and backbone context.

Nucleotide and region sensitivity (existing results re-checked against `results/gnn_region_nt_sensitivity.csv`): single-nucleotide masking changes the output most at the 5' overhang (0.15 to 0.17), then stem without bulge, hairpin loop and 3' overhang (0.11 to 0.14), outer stem (0.09 to 0.10), inner stem (0.08), bulge or internal loop lowest (0.07 to 0.08). This ordering depends on the measure: when whole regions are masked and divided by region length (`gnn_region_sensitivity.csv`, abs_delta_per_nt) the single bulge nucleotide is second highest (0.070 to 0.076, after the 5' overhang 0.076 to 0.099). Tree and GNN agree at region level (rank correlation 0.75 to 0.79) and weakly per position.

Distance to the nearest training sequence (new; Levenshtein with rapidfuzz, nearest among all training sequences; locked recipe `sage_big_rg_scal`, 3-seed mean prediction; figure `fig_b_performance_vs_train_distance`; table `qb_performance_by_nn_distance.csv`). Split B guarantees at least 3 edits, so only 3 to 7 edits are observed (3: 1195 rows, 4: 1902, 5: 310, 6 or more: 100). Macro Spearman (95% cluster-bootstrap CI): 3 edits 0.532 (0.472 to 0.586), 4 edits 0.430 (0.383 to 0.475), 5 edits 0.404 (0.256 to 0.524), 6+ edits 0.393 (0.215 to 0.552); whole set 0.467. By mean distance to the five nearest training sequences (terciles): near 0.519 (0.469 to 0.565), mid 0.423 (0.348 to 0.490), far 0.404 (0.330 to 0.469). Performance decreases with distance; the near-versus-rest gap exceeds the CIs, the decline between 4, 5 and 6+ does not. Distance is confounded with length (20.9 to 24.5 nt) and mfe (-6.0 to -8.9), and Qb drops most (0.53 to 0.20) while MS2 is non-monotone, so this is a correlation within one split, not a causal distance effect. The v1 split cannot probe larger distances.

## Q-C. Why external information did not help

Evidence table: `final/results/qc_evidence_table.csv` and `qc_explanations_demonstrated_vs_hypothesis.csv`; figure `fig_d_external_information_evidence`. Macro Spearman, B val.

| item | result | status |
|---|---|---|
| CORAL final pooler / frozen intermediate (s1) / adapted last 4 RNA blocks | 0.170 (1 seed) / 0.287 +- 0.011 / 0.299 +- 0.014 (3 seeds); with rank-gauss 0.279 / 0.306; GNN 0.443 | demonstrated |
| CORAL adaptation gain over frozen | +0.012 +- 0.011 (3/3), seed-sd level | demonstrated, tested settings only |
| Omni final first token / block 10 frozen / block 10 rank-gauss | 0.268 / 0.312 / 0.323 (3 seeds) | demonstrated |
| Omni block 12 adaptation versus lr-0 control | +0.004 +- 0.009 (2 seeds); rank-gauss -0.005 (1 seed); LoRA -0.033 (1 seed) | demonstrated, few settings |
| GNN + Omni concat / gated; GNN + CORAL concat / gated | 0.405 / 0.410; 0.348 / 0.348 against GNN 0.443; negative in every seed (-0.038, -0.033, -0.095, -0.095) | demonstrated |
| Omni PCA-16 or 64 added to trees | -0.004 to -0.017 (1 seed) | demonstrated |
| External MS2 affinity feature (Buenrostro 2014, 129,248 variants) | 0.409 against 0.409 (3 seeds, trees avg-rank); seed 42 0.404 against 0.4085 | demonstrated |
| ViennaRNA features | +0.005 (0.414 against 0.409; 2/3 seeds positive) | small, not significant |
| Cross-family blend | mean of families 0.424, ridge stack 0.437 against GNN 0.456 | demonstrated |

New diagnostic (linear probe, `qc_probe_offset_vs_within.csv`; PCA-128 train-fit, ridge with grouped CV on train, evaluated on val; GNN pooled vector from the locked recipe, 3 seeds): protein identity is decodable from Omni block-10 features (accuracy 1.00; 54% of feature variance for the 9216-d set, 7% for the RNA-mean token alone) but not from the GNN pooled vector (0.34 against chance 0.33), which is protein independent by construction. Within-protein macro Spearman of the ridge probe: Omni RNA-mean 0.28, Omni 9216-d 0.28, one-hot sequence 0.33, GNN pooled 0.36, 0.39, 0.38. Removing the per-protein feature mean (the offset) leaves these unchanged (Omni 0.284 to 0.269). So, linearly, frozen Omni features carry less within-protein information than the raw sequence and do not gain it when the protein offset is removed. The earlier statement that Omni's pooled Spearman advantage over LightGBM comes from between-protein calibration is not reproduced by this probe (pooled 0.16 below macro 0.28); it was based on MLP heads and stays an interpretation.

External-data audit (verified): 95.8% of labels at the detection floor (13.12 kT); 3.4% of MS2 rows (293 of 8,526) are exact matches (PP7 310 and Qb 279 rows also match); val has 29 exact and 98 within-2 MS2 rows, test 28 and 61 (counts only); 21% of MS2 train and val rows are 19 nt and 78% are 8 or more edits from the wild type. New check on identical sequences (train+val rows only): external -dG against our rscore on exact-match rows, Spearman MS2 -0.04 (95% CI -0.17 to +0.10, n=234), PP7 -0.08 (n=248), Qb +0.01 (n=220). Within the near-WT window (Hamming 6 or less) the earlier audit shows MS2 0.30 (n=74), but the correlation is -0.08 over all windowed rows. Binding affinity and rscore therefore do not agree on the same sequences in this sample.

Demonstrated explanations: weak original representations, no reliable adaptation gain at the tested settings, harm when frozen features are added to the GNN, less within-protein linear information than raw sequence, strong protein-offset content in Omni, low overlap and censoring of the external library, disagreement of external -dG with rscore on identical sequences. Hypotheses (not isolated): overfitting of the 3,072 to 9,216-d projection on 16k rows (stronger regularisation not tried), binding-versus-cellular assay mismatch as the cause of the disagreement, short RNAs and distribution differences, pooling losing information (unpooled features not tested), between-protein calibration versus within-protein ranking. Scope: these conclusions concern the frozen and adapted CORAL and OmniBinder variants, one MS2 affinity library and ViennaRNA features, as tested; they do not show that external information is useless in general (not run: fine-tuning on affinity, larger LoRA sweeps, affinity data for PP7 or Qb).

## Q-D. Biology (descriptive, no causal claims)

- Shared recognition axis: SHAP importance profiles correlate 0.97 to 0.99 across proteins, nucleotide preference maps are near-identical, the protein-agnostic pooled GNN vector has PC1 correlating 0.36 to 0.37 with within-protein rscore percentile in all three proteins, and a descriptor model trained on one protein transfers to another at Spearman 0.28 to 0.34 (against 0.34 to 0.46 within protein). The protein-agnostic GNN trained on two proteins reaches 0.33 (PP7), 0.33 (MS2), 0.39 (Qb) on the third (about 80% of the in-protein reference; Bproxy, B val, not the official C/D protocols).
- Protein-specific responsiveness: protein identity acts mostly as an offset (permutation drop 0.02 to 0.06), plus a small specific refinement (id at head adds about +0.02 macro with base-pair edges); the models do not recover protein-specific loop or bulge rules.
- Folding energy and stable folds: mfe is the top descriptor (lower, more stable mfe gives higher predicted rscore; raw Spearman -0.35, -0.27, -0.23 for PP7, MS2, Qb) but models fail on the most stable folds (mfe below -10, Spearman about 0 to 0.2). 97.7% of val rows have a dot-bracket fold seen in training (macro 0.469 there; 80 unseen-fold rows macro 0.393, too few to conclude), so fold-level generalisation was not tested.
- Strong binders: recall of the true top 10% within the predicted top 10%: 0.38 PP7, 0.18 MS2, 0.18 Qb (chance 0.10); Spearman inside the top 10% 0.14, 0.00, -0.17; loss changes (tail weighting, auxiliary head, two-stage) did not fix this.
- Protein-dependent reliability: replicate agreement differs by protein (MS2 0.86, PP7 0.67, Qb 0.42 from 55 duplicated pairs; indicative only, not an upper bound). Model skill is highest for Qb and PP7 and lowest for MS2 under rank-gauss (0.445, 0.500, 0.410, 3-seed mean prediction); where replicate agreement is lowest (Qb) the model nearly matches it.
- Generalisation versus distance: see Q-B; performance falls from about 0.53 (3 edits) to about 0.40 (5 or more edits), correlated with longer and more stable designs.

## Verification of earlier claims (against files)

Verified: rank-gauss paired gains (+0.044, +0.057, +0.034); 6% of rows below -50; hybrid negative results; adaptation null results; edge-ablation numbers (0.210, 0.321, 0.134); region and strong-binder numbers (spot-checked); TL audit counts; ViennaRNA +0.005 with 2 of 3 seeds.

Could not be verified or contradicted by files:
1. `GNN/FINDINGS.md` states "0.333 versus 0.384 for backbone edges (seed 42)". 0.384 is the 3-seed mean of `backbone_only/rel_mean`; the seed-42 value is 0.401 (gap 0.068, not 0.051). The no-edge model is a single seed.
2. `RESULTS/scientific_findings.md` item 3 gives blend values 0.410 (mean) and 0.417 (ridge stack); the registry and `ENSEMBLE/results/blend_B.json` give 0.424 and 0.437 (still below the GNN, 0.456). The quoted stack weights were not found in the file.
3. Item 4: the tree baselines 0.368 and 0.384 are untransformed descriptor models; within `target_transform/results_B.json` the per-protein z baselines are 0.379 and 0.377, so the rank-gauss gains for trees are +0.018 (LightGBM) and +0.027 (ExtraTrees), not +0.029 and +0.020; the per-protein standardisation arm is the file's `z`.
4. Item 10: "0.404 with the feature vs 0.4085 data-only" is seed 42; the three-seed means are identical (0.409 and 0.409).
5. `INTERPRETABILITY/FINDINGS.md` says roughly 96% of val folds occur in training; `fold_novelty_B.json` gives 97.7%.
6. Item 5/GNN text "mean paired gain +0.003" for six architectures: arithmetic mean of the listed per-architecture gains is +0.0045 (per-architecture values match).
7. `INTERPRETABILITY/FINDINGS.md` "Omni pooled advantage is calibration": not reproduced by the linear probe above.
8. The "heavy tail dominates the z loss" account is only partly supported: it dominates squared error (77%), but Huber gradient share is 14 to 19%, and per-protein z (tail kept) gives no gain while clipping gives only a small one.

## S3

`s3://interfacehack-a51-905180523122-us-west-2/finalRUN/MODEL/INTERPRETABILITY/final/` (archived with MODEL/COMMON/s3util.py archive; status recorded in the report).

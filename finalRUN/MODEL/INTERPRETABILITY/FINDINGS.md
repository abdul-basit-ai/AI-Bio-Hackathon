# Interpretability findings (split B validation, n=3507: PP7 1193, MS2 1195, Qb 1119; test closed)

Importance is not causality. All attributions describe what the fitted models use on this library of designed hairpins, not what the protein recognises. The RNAs are designed variants of three wild-type hairpins, so position, length, design class and fold are strongly confounded.

## 1. Descriptor trees (LightGBM macro 0.397, ExtraTrees 0.404, rank-gauss per protein, train-only fit)

Permutation drop in within-protein Spearman when a feature group is shuffled (5 reps; figure trees_group_permutation.png):

| group | LGBM PP7 / MS2 / Qb | ExtraTrees PP7 / MS2 / Qb |
|---|---|---|
| position-wise nucleotides | .069 / .110 / .095 | .166 / .143 / .171 |
| k-mer composition | .080 / .080 / .091 | .063 / .027 / .048 |
| structure descriptors | .030 / .044 / .027 | .012 / .022 / .018 |
| mfe | .052 / .068 / .038 | .036 / .038 / .032 |
| WT distances | .012 / -.005 / .010 | -.003 / -.005 / .006 |
| protein identity | .042 / .022 / .035 | .064 / .027 / .053 |
| GC content | ~0 | ~0 |

- Sequence content (position nucleotides plus k-mers) carries most of the signal; mfe is the single most important feature (LightGBM mean |SHAP| 0.12-0.13 versus 0.077 for the next, structure length). Lower (more stable) mfe raises the prediction (SHAP-vs-value Spearman -0.93 in all three proteins); raw Spearman of mfe with rscore on val is -0.35 PP7, -0.27 MS2, -0.23 Qb. Length is also positively related to rscore (0.28, 0.21, 0.16), so mfe and length partly stand in for each other.
- WT-distance features are close to useless once sequence is present (|drop| at most 0.012).
- SHAP shares are almost identical across proteins (group shares within 0.01-0.02; rank correlation of per-feature mean |SHAP| between proteins 0.97-0.99). The shared descriptor model does not learn protein-specific mechanisms; protein identity enters mostly as an offset (drop 0.02-0.06). Nucleotide preference maps (nucleotide_preference_maps.png) are likewise near-identical for PP7, MS2 and Qb.
- Position map: LightGBM puts most weight on position 1 (5' end A/U), then positions 17, 9, 12; ExtraTrees block permutation peaks at positions 12, 6, 1, 17. Because positions are indexed from the 5' end of hairpins of 14-27 nt, these indices mix different structural roles across designs.
- ExtraTrees SHAP was dropped (a first attempt was starved for hours on shared CPUs); ExtraTrees importances are permutation based only.

## 2. Errors and complementarity (rank-scale residuals, within-protein percentiles; GNN = 3-seed mean of rg_rank)

Macro Spearman here: GNN ensemble 0.456, CNN 0.403, ExtraTrees 0.384, CORAL 0.314, Omni 0.310.
- Distance to wild type (err_wt_distance.png): no monotone degradation. GNN Spearman by own-WT-distance bin is 0.38-0.51 for PP7 throughout; MS2 is best at 7-8 edits (0.58) and falls to 0.27 at 13+; Qb is poor close to WT (0.13-0.22 at 3-8 edits, bins n=28-142) and best at 11-12 (0.60). Do not read this as "far is harder".
- mfe (err_mfe.png): skill is highest for mid-to-weak folds (mfe -5 to -3: GNN 0.59 PP7, 0.56 MS2, 0.68 Qb) and collapses for the most stable folds (mfe below -10: 0.10, 0.22, -0.01), where nearly all variants share a stable fold and the model cannot separate them.
- Length (err_length.png): 19 nt hairpins are ranked well (0.51-0.59); 20-22 nt are poor (0.21-0.29) and 23-24 nt near zero (n about 38).
- Design class (err_design_class.png): within-class Spearman is highest for cross-protein "pre_combs" classes that contain many non-binders (for example ms2_pre_combs on PP7 0.57, on Qb 0.53) and lowest for the protein's own near-wild-type stem variants (qb_pre_Stem_notGC on Qb 0.01, qb_NOTpre_Stem_NOTchange on Qb -0.07), i.e. the models separate binders from non-binders but not fine variation among plausible binders.
- Strong binders (top 10% per protein, err_strong_weak.png): recall of the top 10% in the model's top 10% is GNN 0.38 PP7, 0.18 MS2, 0.18 Qb (chance 0.10); ExtraTrees 0.25, 0.09, 0.07. Within the strong set the GNN has Spearman 0.14, 0.00, -0.17 (no ranking among the best), while within the weak set it is 0.45-0.49. The heavy negative tail (rscore below -50: 4.4% PP7, 0.6% MS2, 12.7% Qb) is predicted too high by all models (mean rank error +0.13 to +0.28).
- Complementarity (err_residual_corr.png): residual correlations are 0.62-0.79 (GNN-ExtraTrees 0.79, GNN-CNN 0.75, Omni/CORAL with others 0.62-0.69). The oracle best-of-5 mean absolute rank error is 0.102 versus 0.229 for the GNN, but taking the minimum of five noisy predictors flatters any set; each model is the oracle's pick 18-22% of the time, which is what near-random choice would give. The honest utility check is the existing ensemble (a rank-mean of GNN, CNN and ExtraTrees gives macro 0.449, below the GNN ensemble 0.456), so there is no exploitable complementarity.

## 3. GNN inference-time attribution (3 seeds of rel_bbbp_id_head_big_rg_rank, ensemble 0.457)

- Edge ablation, no retraining (gnn_edge_ablation.png), macro Spearman, per-seed mean: baseline 0.442; pair edges zeroed 0.210 (ensemble 0.231); backbone edges zeroed 0.321 (ensemble 0.340); all edges zeroed 0.134 (ensemble 0.200). The trained model depends heavily on its edges, and on pair edges more than on backbone edges. This contradicts a naive reading of the earlier retrained comparison (pair edges add only about +0.02 when the model is retrained without them): the information is largely recoverable from sequence and backbone context when the model is trained without pairs, whereas removing them from a model trained with them is a distribution shift. Inference-time ablation measures reliance, not necessity.
- Single base-pair removal (gnn_single_pair_ablation.png): all stem pairs matter about equally (mean |output change| 0.06-0.14), with a slight peak near the 5' partner positions 5, 8-10.
- Nucleotide masking by position (position_importance_tree_vs_gnn.png): sensitivity is flat, 0.04-0.17 rank-gauss units with the largest at positions 1, 2, 9, 12, 13, 15 and lowest at the 3' end; masks are largest for the 5' end in all three proteins (positions 1-2).
- Region masking (gnn_region_masking.png, region_importance_tree_vs_gnn.png), per-nucleotide |change|: 5' overhang 0.15-0.17 > stem without bulge and hairpin loop 0.11-0.14 > 3' overhang 0.12-0.14 > outer stem 0.09-0.10 > inner stem 0.08 > bulge/internal loop 0.07-0.08. Across the seven regions the rank correlation with LightGBM per-nucleotide |SHAP| is 0.75 (PP7), 0.75 (MS2), 0.79 (Qb), so trees and GNN agree that terminal overhang nucleotides and (when present) loop and unbulged stems matter more per nucleotide than the bulge. Per-position correlation is weaker: LightGBM vs GNN 0.47, 0.49, 0.32 (PP7, MS2, Qb); ExtraTrees vs GNN 0.72, 0.20, -0.23. These per-position agreements are modest and inconsistent across proteins.
- The terminal overhang effect probably reflects design library artefacts (designed flank/length variation) rather than a recognition determinant; 5' and 3' overhang exist in only about 80 of about 1190 rows per protein (the rest are fully paired from position 1).
- Substitution scan (nucleotide_preference_maps.png, bottom row): setting position 1 to U or C raises predictions and A lowers them in all proteins; U at position 15 raises and U at 17, 21 lowers. Maps are almost the same for the three proteins.

## 4. Embeddings (embedding_gnn.png, seed 42)

- The pooled graph vector is protein independent by construction (protein id is concatenated after pooling): the 10 nearest neighbours share a protein for 0.338 of cases versus 0.334 expected by chance. PC1 (34% variance) correlates with within-protein rscore percentile at 0.36, 0.37, 0.37 for PP7, MS2, Qb, so the network learns one shared "RNA quality" axis common to the three proteins; a kNN-mean of neighbour percentiles correlates at 0.46 with own percentile.
- The head hidden layer separates the three proteins completely (kNN same-protein 0.9999), and within each protein rscore percentile varies smoothly along a gradient (PC1 correlation 0.39-0.42).
- This agrees with the tree result: the three proteins are scored by largely shared RNA features plus a protein-specific offset and a smaller specific refinement. It is consistent with the cross-protein transfer result in scientific_findings.md (item 11).

## 5. Relation to MS2, PP7, Qb recognition biology (cautious)

Recalled, not derived from the data: the MS2 operator hairpin has a bulged A in the stem and loop adenines that make base-specific contacts with coat protein, PP7 has a larger loop with the recognition concentrated in the loop and the adjacent stem, and Qb recognises a hairpin with a short loop. The models do not recover protein-specific loop or bulge rules: the bulge/internal loop region has the lowest per-nucleotide sensitivity in both tree and GNN, nucleotide preference maps are near-identical across proteins, and WT-distance features carry no weight. Likely reasons: (i) most variants are 8+ mutations from the wild type and the wild-type hairpin and its single contacts are mutated away in most designs; (ii) positions are 5'-indexed, so loop and bulge locations shift with length and structure; (iii) roughly 96% of val folds also occur in training, so the models learn fold-level and composition-level regularities. The most defensible biological reading is that stability (mfe, length), the 5' terminus composition and loop/stem sequence composition are shared correlates of binding signal for the three phage coat proteins in this assay, with the largest per-protein difference being how much of the PP7 top end can be recovered (recall 0.38 versus 0.18).

## Five most important insights
1. One shared RNA scoring axis explains most of what every model learns: SHAP importance profiles correlate 0.97-0.99 across proteins, the protein-agnostic pooled embedding has PC1 correlation 0.36-0.37 with rscore percentile in all three proteins, and nucleotide preference maps are near-identical. Protein identity is mostly an offset.
2. mfe is the strongest descriptor (more stable folds score higher, SHAP-value correlation -0.93), followed by structure length and position-1 composition; sequence content (position nucleotides plus k-mers) carries more than structure descriptors and WT distance.
3. Models rank mid-stability and 19-nt hairpins well but fail on the most stable folds (mfe below -10, Spearman about 0) and cannot rank among top binders (within-strong Spearman 0.14, 0.00, -0.17; recall of top 10% is 0.18 for MS2 and Qb versus 0.38 for PP7).
4. Family errors are shared (residual correlation 0.62-0.79) and rank-averaging gives no gain; the oracle best-of-5 is a misleading ceiling.
5. The GNN relies heavily on its edges at inference (macro 0.44 to 0.21 without pair edges, 0.32 without backbone edges) but retraining without pair edges costs only about 0.02, so reliance is not evidence of unique information; tree and GNN agree at region level (rank corr 0.75-0.79) and only weakly at position level.

## Limitations
Single validation fold of 3507 rows; bins as small as n=28; SHAP and permutation are model-based, correlated features share credit; ExtraTrees SHAP omitted; UMAP not available (t-SNE used); inference-time edge zeroing is out of distribution; the GNN attribution uses rank-gauss model-output units, not rscore units.

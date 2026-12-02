# INTERPRETABILITY

## What we did and why
We asked what the models use and why the final recipe works. We looked at tree models, errors, the GNN (masking, edge removal), embeddings, and four "why" questions (Q-A to Q-D).
All analyses use validation rows of split B only. Test labels and test predictions are never read. Training rows are used only for target statistics and probe fitting.
Importance is not causality. The RNAs are designed variants of three wild-type hairpins, so position, length, fold and design class are confounded.
Narrative files: `FINAL_FINDINGS.md` (newest, Q-A to Q-D) and `FINDINGS.md` (first round: trees, errors, GNN attribution, embeddings).

## Analyses and findings
All numbers are VALIDATION, split B, macro per-protein Spearman unless stated.

| id | analysis (script) | findings | numbers |
|---|---|---|---|
| 1 | Tree feature importance, permutation and SHAP (`scripts/a1_trees.py`) | mfe is the top descriptor; lower mfe gives higher prediction. SHAP profiles are almost the same across proteins. Protein identity acts mostly as an offset | raw Spearman with mfe -0.35 PP7, -0.27 MS2, -0.23 Qb; SHAP rank correlation 0.97 to 0.99; permutation drop 0.02 to 0.06 |
| 2 | Error analysis and model complementarity (`scripts/a2_errors.py`) | Top binders are found only weakly. Skill collapses for stable folds | recall of true top 10% in predicted top 10% (chance 0.10): 0.38 PP7, 0.18 MS2, 0.18 Qb; Spearman about 0 to 0.2 when mfe is below -10 |
| 3 | GNN masking, substitution scan, edge ablation (`scripts/a3_gnn.py`) | The GNN relies on edges at inference (reliance, not necessity). Masking is largest at the 5' overhang and lowest at a bulge or internal loop | baseline 0.442; pair edges zeroed 0.210; backbone zeroed 0.321; all zeroed 0.134 (3 seeds); region masking 0.15 to 0.17 vs 0.07 to 0.08 |
| 4 | Embeddings, PCA and t-SNE (`scripts/a4_embed.py`) | Pooled GNN vector is protein independent; PC1 tracks within-protein rscore percentile | PC1 corr 0.36 to 0.37 |
| 5 | Tree vs GNN comparison figures (`scripts/a5_figs.py`) | Agree at region level, weakly per position | 0.75 to 0.79 region |
| 6 | Fold novelty (`fold_novelty/run.py`) | Most val folds were seen in training | 97.7% of val rows |
| Q-A | Why per-protein rank-gauss helps (`final/scripts/qa_ranktransform.py`) | Gain is not just scale equalisation. Per-protein z gives no gain. No gain in original-scale error | z 0.3975, per-protein z 0.3978, rank-gauss 0.4427 (3 seeds each); paired cluster-bootstrap macro +0.029 (95% CI 0.012 to 0.046); RMSE 19.26 to 19.79 (worse in 3/3 seeds) |
| Q-B | Why the GNN works: ablation pairs, distance to training (`final/scripts/qb_*.py`) | Base-pair edges add little when retrained (no-edge control is one seed). Performance falls with edit distance to nearest training sequence | +0 to +0.03 retrained; +0.068 no-edge to backbone (seed 42); 3 edits 0.532, 4: 0.430, 5: 0.404, 6+: 0.393; all 0.467 |
| Q-C | Why external information did not help: probe, evidence table (`final/scripts/qc_*.py`) | No helpful variant found. Hybrids with the GNN are negative | GNN 0.443 vs CORAL 0.287 to 0.299, Omni 0.312 to 0.323; external MS2 affinity feature 0.409 vs 0.409 (3 seeds); external -dG vs rscore: MS2 -0.04 (n=234), PP7 -0.08, Qb +0.01 |
| Q-D | Biology, descriptive only (summarised in `FINAL_FINDINGS.md`) | Not a numeric analysis | none |

So what: the GNN uses structure (edges, stems, overhangs), rank-gauss helps ranking but not absolute error, and skill drops for sequences far from training.

![Which descriptor groups carry the signal for LightGBM and ExtraTrees (permutation, validation B)](figures/trees_group_permutation.png)

Figure 1: permutation drop per descriptor group for the tree models (analysis 1). Position-wise nucleotides matter most; protein identity is small.

![GNN macro Spearman when edges are zeroed at inference](figures/gnn_edge_ablation.png)

Figure 2: GNN with edges zeroed at inference, 3 seeds (analysis 3). Baseline 0.442 falls to 0.134 with no edges.

![GNN sensitivity to masking whole structural regions](figures/gnn_region_masking.png)

Figure 3: masking whole structural regions (analysis 3). Stems and overhangs change the output most; bulges and internal loops least.

![Rank-gauss target distributions and weight of extreme rows](final/figures/fig_a_rscore_distributions_rankgauss.png)

Figure 4: rscore before and after per-protein rank-gauss, and the weight of the 6% extreme rows (Q-A). Training rows, with validation GNN residual shares.

![Performance versus distance to the training set](final/figures/fig_b_performance_vs_train_distance.png)

Figure 5: validation Spearman falls with edit distance to the nearest training sequence (Q-B). Distance is confounded with length and mfe.

## Method step by step
1. Trees. Input: train and val of B. Refit LightGBM and ExtraTrees (per-protein rank-gauss target, seed 42). Output: permutation drop per feature group (5 repeats) and LightGBM SHAP. ExtraTrees SHAP was dropped.
2. Errors. Input: saved val predictions of GNN (3-seed mean), CNN, ExtraTrees, CORAL, Omni. Output: Spearman by WT distance, mfe, length, design class, strong vs weak rows, residual correlations.
3. GNN attribution. Input: checkpoints of `rel_bbbp_id_head_big_rg_rank`, 3 seeds. Mask one nucleotide, one region or one base pair, or zero a whole edge type, and measure the output change. Substitution scan sets one position to each base. No retraining.
4. Embeddings. PCA to 10 components, then t-SNE (UMAP not installed). Check nearest-neighbour protein share and PC1 against rscore percentile.
5. Q-A. Matched pairs (same architecture, only the target differs), 3 seeds. Loss share of rows below -50, paired seed differences, cluster bootstrap over cluster_id (1000 resamples).
6. Q-B. Retrained ablation pairs from the registry. Levenshtein distance (rapidfuzz) of each val sequence to the nearest training sequence, then Spearman per bin with cluster-bootstrap CI.
7. Q-C. Evidence table from registry and earlier results. Linear probe: PCA-128 fit on train, ridge with grouped CV on train, evaluated on val.

## Files and rerun
Python: `/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python`.
| file | use |
|---|---|
| `scripts/` | Run from `scripts/` in order 1, 3, 4, 2, then 5. Step 1 takes about 10 min. Step 3 needs GPU (under 1 GB). |
| `results/`, `figures/` | outputs of steps 1 to 5 |
| `final/README.md` | exact commands for Q-A to Q-C (run from `final/` with `OMP_NUM_THREADS=2`) |
| `final/results/qa_*.csv`, `qb_*.csv`, `qc_*` | tables behind Q-A to Q-C |
| `final/figures/fig_a` to `fig_d` (PNG, SVG) | figures for Q-A to Q-C |
| `fold_novelty/fold_novelty_B.json` | 97.7% of val rows have a dot-bracket fold seen in training |
Inputs: predictions and checkpoints of the GNN, CNN, ExtraTrees, Omni and CORAL runs (paths in the earlier steps of this folder's scripts).
Checkpoint check: per-seed macro Spearman recomputed from `best.pt` matches the stored value to 4 decimals (0.4447, 0.4433, 0.4372).

## Caveats
- One validation fold (3,507 rows). Some bins are small (n as low as 28).
- Correlation only. Correlated features share SHAP credit.
- Inference-time edge zeroing is out of distribution. Retraining without pair edges costs at most about 0.03.
- 97.7% of val folds appear in training (80 unseen-fold rows, macro 0.393), so fold-level generalisation was not tested.
- `FINAL_FINDINGS.md` lists earlier claims that could not be verified (for example GNN/FINDINGS.md 0.384 vs seed-42 0.401, and the Omni "calibration" explanation, not reproduced by the probe). Where `FINDINGS.md` and `FINAL_FINDINGS.md` differ, use `FINAL_FINDINGS.md`.

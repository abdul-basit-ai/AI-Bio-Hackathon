# Versions

| label | exp_id | run directory | what it is |
|---|---|---|---|
| sage_big_rg_scal (v1) | `GNN_ensemble_diversity_sage_big_rg_scal` | `MODEL/GNN/ensemble_diversity/sage_big_rg_scal/` (untouched) | locked baseline, 5 row scalars |
| agnostic_rg_unseen_pooled (v1) | `GNN_protein_agnostic_cd_agnostic_rg_unseen_pooled` | `MODEL/GNN/protein_agnostic_cd/agnostic_rg_unseen_pooled/` (untouched) | locked protein-agnostic baseline for C and D, 5 row scalars |
| GNN_prior (v2-prior), id-embedding form | `GNN_PRIOR_gnn_prior_sage_big_rg_scal_prior` | `runs/sage_big_rg_scal_prior/` | v1 recipe plus 11 template features: 16 row scalars. Splits A, B, E. |
| GNN_prior (v2-prior), protein-agnostic form | `GNN_PRIOR_gnn_prior_agnostic_rg_unseen_pooled_prior` | `runs/agnostic_rg_unseen_pooled_prior/` | v1 agnostic recipe (no protein-id embedding, target rg_unseen_pooled) plus the same 11 features. Splits C_* and D_*. |

Registry family: `GNN_PRIOR`. exp_ids end in `_prior`.

## Rules fixed before looking at any result
- Features: the 11 label-free `tmpl_*` columns (tmpl_base_id_w, tmpl_bb_kept_w, tmpl_n_sub_base, tmpl_n_del_base, tmpl_strong_kept, tmpl_strong_lost, tmpl_n_insert, tmpl_n_changed_span, tmpl_pair_state_w, tmpl_transversion_w, tmpl_len_diff), all of them, no selection, no tuning.
- Placement: concatenated to the 5 existing row scalars (mfe, three WT edit distances, own-WT distance) at the head, after pooling and the protein-id embedding (id form); 16 row scalars.
- Standardisation: global z-score over the TRAIN rows of the split (all proteins pooled, per column, mean and std with +1e-6), the same line of code that standardises the 5 scalars (`core.fit_one`). Applied to val and test rows with those train statistics. Not per protein. For C and D the statistics come from the two training proteins only.
- The head first linear layer is created exactly as in v1 (same random draw) and 11 input columns are appended, so v1 and v2-prior differ only by 11 x 256 = 2816 extra weights.
- Everything else as `LOCKED_CONFIG.md` of the baseline: dense GraphSAGE (id form), hidden 128, 4 residual blocks, dropout 0.2, mean pooling, per-protein rank-gauss target from train rows, Huber delta 1, AdamW lr 2e-3 wd 1e-2, batch 128, OneCycle, 60 epochs, patience 12 on validation macro Spearman, grad clip 1, seeds 42, 123, 2026. The agnostic form mirrors the baseline `agnostic_rg_unseen_pooled`, which uses the `rel` layer (not sage) with no protein-id embedding.
- Feature source: `data/template_features_aligned.csv` is our own recomputation of the third-party script on our full 25,063-row table (script sha256 9038f686e1c86e54931ee9dbfa12fea0ea80eaa2e0ee1937ff2ae7a957740d1f, run with `python -I` on a copy in a separate directory). It equals the friend's CSV on all 25,062 rows (max abs diff 0) and also supplies the one row the friend CSV lacks (row_id 17065, variant ms2_LitGreenleaf_95_d1_1 / apt_aaab661d0c measured against PP7).
- Test partitions: not read during training or validation. Test evaluation happens once, after `MODEL/RESULTS/final_evaluation_manifest_gnn_prior_addendum.json` is locked.

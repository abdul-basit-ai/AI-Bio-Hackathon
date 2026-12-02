# FINAL_EVALUATION (Priority 2): locked held-out test evaluation

Authorised by the user after the audit (`MODEL/RESULTS/leakage_audit.md`, PASS WITH LIMITATIONS). Manifest locked before any test prediction: `MODEL/RESULTS/final_evaluation_manifest.json` (version 1, never amended; contains the sha256 of the 9 split manifests, `sequence_table.csv`, `split_config.json`, all checkpoints, hyperparameters, seeds, ensemble members and weights, and the hash of the evaluation code at lock time; `make_ensembles.py`, `compute_metrics.py`, `ablations.py`, `register_final.py` were written after the lock and touch no model).

## Outputs
- `predictions/<model>/<split>_seed<seed>_{test,val}.csv` (row_id, protein, y_true, y_pred on the rscore scale, sequence_id, cluster_id); ensembles use seed token `ens`.
- `prediction_index.json` (test), `prediction_index_val.json` (val), `prediction_index_full.json` (with split/seed/partition).
- `run_log.jsonl` (one line per run: source, params, rerun val macro Spearman, registry val value), `retrained_checkpoints/` and `retrained_checkpoints_sha256.json` (checkpoints produced by retraining), `logs/`.
- `MODEL/RESULTS/`: `final_test_metrics.csv` (long: per model, split, fold, seed / mean_sd_over_seeds / ensemble, test and val), `final_model_comparison.csv`, `final_model_comparison_wide_{test,val}_{macro_spearman,rmse}.csv`, `per_protein_results.csv`, `ablation_results.csv`, `final_seed_reconciliation.csv`.

## How each model was obtained
- Saved checkpoint reused (inference only, statistics from train rows of the same split; val predictions reproduce the registry exactly): sage/gat/gine/rel big_rg_scal, rel_bbbp_id_head_big (z) and _rankgauss on the seeds that exist, backbone_only / backbone_basepair rel_mean on B, cnn_ss_separate_rankgauss and cnn_ss_agnostic where present, GNN+Omni and GNN+CORAL hybrids (selected variant per val: gated for both), protein-agnostic GNNs for C/D.
- Retrained on partition train with early stopping on val, same recipe and seed: ridge, ExtraTrees (per-protein rank-gauss for A,B,E; global z with held-out one-hot zeroed for C,D), CORAL A4 rna4_cross0_rg, OmniBinder frozen block-10 heads (z; rank-gauss for A,B,E only), matched external-affinity pair (B, seeds 42/123/7, strict overlap removal, learner chosen per seed by val macro Spearman, all learner-specific outputs also saved), and GNN/CNN instances missing a checkpoint (A and E seeds for the structure and target pairs, extra seeds of cnn_ss_agnostic).
- Ensembles: equal-weight mean of rscore-scale member predictions (no fitted weights). `gnn_ensemble_4arch_x3seed` (sage, gat, gine, rel; seeds 42/123/2026; B only); `gnn_sage_3seed_ensemble` (A, B, E). The 4-architecture ensemble is not available for A and E because only the sage recipe has checkpoints there.
- C and D use only protein-agnostic models (ridge, trees with global z, CNN agnostic, CORAL with pooled-quantile fallback, Omni z heads, protein-agnostic GNN pooled and global). No id-embedding or per-protein-head model was applied to C or D. Held-out protein contributes nothing to any statistic.
- Not run: id-embedding GNN/CNN, hybrids, external-affinity pair, OMNI_RG on C/D (invalid); 4-arch ensemble on A and E; CORAL on A,E,C,D has seed 42 only (cost); external-affinity pair on A,C,D,E (strict removal run for B only).

## Retraining check
Every retrained or reloaded model with a registry entry reproduced its registry val macro Spearman within 0.005 (none above the 0.02 flag; ridge, TL, Omni, CORAL, CNN, GNN reproduce to 4 decimals). New instances without a registry entry (extra seeds, A/E ablations, ExtraTrees rank-gauss on A,E) are in `run_log.jsonl` without comparison.

## Seed reconciliation
`MODEL/RESULTS/final_seed_reconciliation.csv`. 3 seeds (42,123,2026) on all of A,B,E: ExtraTrees rank-gauss, CNN separate rank-gauss, backbone-only, backbone+base-pair, rel big z, rel big rank-gauss, sage_big_rg_scal, Omni z/rg. 3 seeds on B only: gat, gine, rel_big_rg_scal, hybrids, CORAL (B only 3 seeds), TL pair (seeds 42,123,7). 3 seeds on every C and D fold: protein-agnostic GNN pooled, agnostic CNN, agnostic trees, Omni z. Single seed: ridge (deterministic), global-transform GNN control (seed 42), CORAL on A,E,C,D.

## Limitations to quote with the numbers
M1: every test set shares rows with train or val rows of other protocols, recipe and ensemble selection used B validation, and B test equals the union of the D test folds. M4: 80-81% of C test RNAs are present in training (against another protein); D is the stricter test. M3: MAE, RMSE, R2 for C/D are calibration-dependent. m4: ensemble members chosen on B val. C/D validation partitions contain only seen proteins and are not comparable with C/D test. For C/D the macro Spearman equals the Spearman within the held-out protein.

## Reproduce
```
cd MODEL/FINAL_EVALUATION/code
PY=/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python
$PY build_manifest.py    # only once, before test access
$PY run_gnn_family.py --model all ; $PY run_omni.py ; $PY run_classical.py --model all ; $PY run_tl.py
for sd in 42 123 2026; do $PY run_coral.py --split B --seed $sd; done
for s in A E C_PP7 C_MS2 C_Qb D_PP7 D_MS2 D_Qb; do $PY run_coral.py --split $s --seed 42; done
$PY make_ensembles.py ; $PY compute_metrics.py ; $PY ablations.py ; $PY register_final.py
```
Deviations: CPU threads pinned to one core per stream; none of the model recipes changed.

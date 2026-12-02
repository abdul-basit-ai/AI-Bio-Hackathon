# Leakage and rigor audit (Priority 1)

Independent audit before any test access. No test label was read, used or computed on. Test rows were touched only by `row_id` and sequence (partition membership, counts, edit distances). Runnable evidence: `MODEL/FINAL_EVALUATION/audit/` (README there lists each script and output). Date of audit: 2026-12-02.

## 1. Verdict

**PASS WITH LIMITATIONS** for proceeding to the final test evaluation, on three conditions:

1. For protocols C and D the existing protein-id GNN checkpoints (`sage_big_rg_scal`, `rel_bbbp_id_head_big_rankgauss`, and every `cond=id/idhead`, per-protein-head or `dist`-conditioned model) MUST NOT be evaluated on the held-out protein. Use only the protein-agnostic models listed in section 6 (critical issue C1, corrected here by new models).
2. Absolute-error metrics (MAE, RMSE, R2) are only meaningful for a model whose output is mapped back to the rscore scale; the registry values for rank-gauss tree/transfer runs and for unseen-protein predictions are not on that scale (issues M2, M3). Rank metrics are unaffected.
3. The limitations in section 4 (cross-protocol exposure, selection on shared validation sets, C protocol RNA overlap) must be stated alongside the test numbers.

No leakage of test labels into training, scaling, quantile fitting, early stopping or checkpoint selection was found. Splits are unchanged (hashes match, `validate.py` 166/166).

## 2. Check results

| # | check | result | evidence |
|---|---|---|---|
| 1a | raw files and 9 manifests match sha256 in `split_config.json` | PASS | `check1/check1_stdout.txt` |
| 1b | `code/splitting/validate.py` (run on a copy, because it writes into its output folder) | PASS, 166/166, output identical to stored `stats/validation_checks.csv` | `check1/validate_stdout.txt`, `check1/validation_checks_rerun.csv` |
| 1c | identical sequences, replicate groups and sequence-protein pairs never straddle partitions (A, B, D, E: all partitions; C: train/val, since C test intentionally shares RNAs with train) | PASS | `check1/check1_results.csv` |
| 1d | B: exact Levenshtein (rapidfuzz, cross-checked by an independent pure-python DP on the 200 closest pairs) min distance val-train 3, test-train 3, val-test 3; no <=1-edit cluster split; 1,974 buffer rows excluded | PASS | `check1/B_min_edit.json` |
| 1e | held-out protein absent from C/D train and val; C/D test = held-out protein only | PASS | `check1/check1_stdout.txt` |
| 1f | excluded rows never in any training path: every training script obtains rows only through `COMMON/data.train_val` (returns `train` and `val` partitions); 631 registry prediction files all cover exactly the val rows of their split (Bproxy: held-protein B-val rows), none in test, train or excluded | PASS | `check1/prediction_row_membership.csv` (0 deviations) |
| 2 | cross-protocol contamination quantified | PASS WITH LIMITATIONS (see section 4) | `check2/` |
| 3a | train-only fitting: GNN row-scalar standardisation (`scal[tr]`), WT-distance stats, rank-gauss/z stats, hybrid feature standardisation and PCA (train rows), CORAL/OMNI head feature standardisation (`X[tr]`), trees `StandardScaler().fit(X[tr])`; ENSEMBLE blend fits weights on val only | PASS (code read; no learned preprocessing touches val/test rows) | section 3 |
| 3b | early stopping and checkpoint selection on val only (GNN macro Spearman, CORAL/OMNI heads pooled val Spearman); none on test | PASS | `core.py::fit_one`, `head_lib.py`, `head_runner.py`, `adapt_runner.py` |
| 3c | no run loads a checkpoint trained on another split: `torch.load` of trained weights occurs only in `GNN/export.py`, `INTERPRETABILITY` (B runs on B) and the new `predict_rows.py`; 463 run dirs have `config.yaml` split and seed equal to directory name | PASS | `check3/` |
| 3d | no target-derived input: mfe, edit_dist_* and own-WT distance are deterministic functions of the RNA sequence (and of which protein the row is); edit_dist equals Levenshtein to a single wild-type per protein; identical across the proteins of the same sequence | PASS | `check5/scalar_provenance.json` |
| 4 | rank-gauss: per-protein quantiles from TRAIN rows only; round trip; monotone; metrics on original scale | PASS for familiar proteins; FAIL for proteins with no train rows in `core.py` (identity map) and OMNI (zeros) | `check4/` |
| 5 | unseen-protein C/D handling of existing id GNN runs | FAIL (critical, corrected by new models) | section 5 |
| 6 | external MS2 affinity data removal | PASS for B only; not run, hence not valid, for A, C, D, E | `check6/` |
| 7 | replicate agreement recomputed | PASS with caveats (section 7) | `check7/` |
| 8 | three-seed claims | PASS for the locked recipe (3 seeds x 9 splits, files on disk); most other models have 3 seeds on B only, seed 42 elsewhere | `check8/` |

## 3. Training code audit (details)

- GNN (`MODEL/GNN/core.py`): `split_ids` returns `D.train_val(split)`. `fit_one` standardises the five row scalars with `sc[tr]` mean/std, own-WT distance with `T["dist"][tr]`, builds the target with `make_target(T, tr, mode)` (stats from train rows) and selects the epoch by val macro Spearman (patience 12). Hybrid features: mean/std from `T["feat"][tr]`, PCA from the first 8,000 train rows. `Bproxy_/Binprot_` splits train on B-train rows of the seen proteins and select on the B-val rows of the seen proteins only. Note `make_target` also transforms non-train rows with train quantiles (never used for fitting); the new agnostic code does not even do that.
- DL/CNN: same `core.run` path. Per-protein models (`per_protein=True`) train one model per protein and therefore cannot predict an unseen protein.
- Classical (`run_classical.py`, `target_transform/run.py`, `TRANSFER_LEARNING/run.py`): `StandardScaler().fit(X[tr])`, z or per-protein rank-gauss from train rows. For C/D `build_features(held_out=...)` zeroes the held-out protein's one-hot (no protein identity), so tree models are protein-agnostic apart from the own-WT distance column.
- CORAL (`head_lib.py`, `train_adapt.py`) and OMNI (`head_runner.py`, `adapt_runner.py`): standardisation from `X[tr]`, early stopping on val Spearman, pretrained weights loaded from the external CORAL/OmniBinder files only (`omnibinder-XL.pt`, `coral-epoch-9`), frozen features cached for all rows without labels. Whether the external pretraining corpora overlap with this assay cannot be audited from the repository (stated limitation).
- ENSEMBLE (`blend.py`): picks the best experiment per family on val, ridge-stacks with grouped CV on val. Weights are therefore val-fitted; for test they must be frozen from val. It also z-scores predictions per protein using the evaluated set's own predictions (label-free but transductive).
- `TRANSFER_LEARNING/audit/diag_affinity_vs_rscore.py` reads `load_split("B")` but only evaluates the `train` and `val` partitions.

## 4. Severity-ranked issues

### Critical

**C1. Existing C/D protein-id GNN checkpoints cannot be used for a held-out-protein test (corrected).**
`sage_big_rg_scal` and `rel_bbbp_id_head_big_rankgauss` use `nn.Embedding(3,16)` for the protein id. In C_X and D_X the held-out id never occurs in training or validation batches, so its row receives no gradient and keeps its random initialisation (norms in `check5/existing_checkpoint_embedding_norms.csv`: the held-out row has the untrained norm, identical to 6 digits in two independent experiments for D_PP7: 4.607577). Predicting it would be an untrained input, not protein generalisation. In addition `core.make_target` builds quantile statistics only for proteins with train rows and its inverse leaves predictions for other proteins unchanged (identity), so held-out-protein predictions would be in gaussian units, not rscore units (`check4`). The held-out labels are not leaked (no held-out statistics are computed), but the claim "transfer to an unseen protein" would be false. The validation numbers of these models on C/D measure new-RNA generalisation for the two seen proteins only.
Correction: new protein-agnostic GNNs (no protein id) with row scalars, trained on train rows of the two development proteins only, early stopped on val only, with a back-mapping that needs nothing from the held-out protein (section 5-6).

### Major

**M1. Cross-protocol exposure and selection on shared validation sets (cannot be fixed without changing splits; document).** Recipe, ensemble members and hyperparameters were selected on B val (and early stopping uses the same val data it is reported on, so the reported val numbers are optimistic). B-val rows (14.0% of rows) are test rows of other protocols: 12.3% of A test, 10.8% of E test and 14.0% of every C test fold; B-test rows are val rows of A (13.6%) and E (10.5%). Details in the matrix below. Consequences: (a) no test set is label-independent of development: every test set shares 97-100% of its rows with train rows of at least one other protocol, so any design decision that was influenced by a model trained under another protocol was made with some knowledge of these labels; (b) the C and D recipes were selected with all three proteins' labels visible on B (including the held-out protein's B-train and B-val rows), so the unseen-protein protocols test models whose architecture and hyperparameters were not blind to the held-out protein (the weights are); (c) B test (3,434 rows) equals the union of the three D test folds. The cleanest evidence of unseen-protein generalisation during development is the Bproxy study (held-out protein from B val only).
**M2. Rank-gauss tree and transfer runs report MAE, RMSE and R2 on the wrong scale.** `TRANSFER_LEARNING/run.py` and `CLASSICAL_ML/target_transform/run.py` call `metrics.full(y[va], p)` with `p` in gaussian units. Their registry `val_mae/val_rmse/val_r2` are invalid; Spearman and macro Spearman are valid. Final evaluation must map back via train quantiles before any absolute-error metric.
**M3. Absolute scale of an unseen protein is not identifiable from training data.** Whatever the back-mapping, MAE, RMSE and R2 for a held-out protein depend on how closely its rscore distribution resembles the training proteins (PP7, MS2 and Qb differ strongly: SD 21, 10 and 33). Report rank metrics as primary; label absolute-error metrics for C/D as calibration-dependent. On the B proxy, R2 of the held-out protein was -0.09 (PP7), -0.17 (MS2), -0.16 (Qb) with the identity map and 0.07, -0.88, 0.00 with the pooled-quantile map (seed 42): the absolute scale of an unseen protein is not recoverable and R2 should not be interpreted.
**M4. C protocol is not a clean unseen-protein test.** 80-81% of C test rows share their exact RNA with training rows measured against another protein, and a shared RNA scoring axis exists across proteins (SHAP rank correlation 0.97-0.99). C therefore measures protein transfer for known RNAs; D (new protein and new neighbourhood) is the stricter test.

### Moderate

**m1.** OMNI `make_rg` returns zeros for a protein with no train rows (`check4`); the `OMNI_RG_*` runs are invalid for unseen-protein back-mapping. CORAL `fit_rg` falls back to pooled train quantiles (valid).
**m2.** Classical models, frozen CORAL/OMNI heads and most CNN runs saved no model file (only val predictions): test predictions need retraining of the same recipe on the same train rows (cheap), and the retrained val score must be recorded and compared with the registry value (small run-to-run differences are expected; seed noise 0.003-0.01).
**m3.** The research report's three-seed statements hold for the locked recipe only. Section 8.
**m4.** Ensemble results (0.470) pick members and the 4-architecture combination on val; the 3-seed mean ensembles per architecture are fixed in advance (no weights), so they are the cleaner ensemble claim.
**m5.** C/D own-WT distance extrapolation: for a held-out protein the scalar `own` equals its table column, a pattern never seen in training (in training `own` always equals the MS2/Qb or PP7/Qb or PP7/MS2 column). The scalar is sequence-derived and carries no label, but the model has to extrapolate (documented, not leakage).

### Minor

**n1.** External MS2 affinity: strict removal (<=2 edits to any val or test RNA, 4,108 of 129,248 sequences) was run for B only; at whole-sequence and 19-nt window level 0 val/test sequences remain within 2 edits or contain an external 19-mer (`check6`). Valid for B val and B test; not run for A, C, D, E.
**n2.** Replicate agreement: see section 7.
**n3.** `INTERPRETABILITY` and `export.py` pooled vectors need `scal_n` set with the split's train statistics (as `gnn_lib.setup(tr)` does) when run on any other split.

## 5. Cross-protocol contamination (check 2)

Fraction of each protocol's TEST rows (row) that are TRAIN rows in the other protocol (column), then VAL rows. `check2/` has the row counts, the sequence-level matrices and the long table.

Test rows that are TRAIN rows elsewhere

| test of \ other: train | A | B | C_PP7 | C_MS2 | C_Qb | D_PP7 | D_MS2 | D_Qb | E |
|---|---|---|---|---|---|---|---|---|---|
| A | - | 0.648 | 0.558 | 0.559 | 0.575 | 0.424 | 0.429 | 0.443 | 0.779 |
| B | 0.705 | - | 0.662 | 0.658 | 0.679 | 0.000 | 0.000 | 0.000 | 0.644 |
| C_PP7 | 0.700 | 0.645 | - | 0.827 | 0.827 | 0.000 | 0.645 | 0.645 | 0.775 |
| C_MS2 | 0.700 | 0.644 | 0.828 | - | 0.828 | 0.644 | 0.000 | 0.644 | 0.773 |
| C_Qb | 0.700 | 0.644 | 0.828 | 0.828 | - | 0.644 | 0.644 | 0.000 | 0.770 |
| D_PP7 | 0.711 | 0.000 | 0.000 | 1.000 | 1.000 | - | 0.000 | 0.000 | 0.651 |
| D_MS2 | 0.702 | 0.000 | 1.000 | 0.000 | 1.000 | 0.000 | - | 0.000 | 0.640 |
| D_Qb | 0.701 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | - | 0.641 |
| E | 0.703 | 0.660 | 0.594 | 0.587 | 0.604 | 0.438 | 0.436 | 0.448 | - |

Test rows that are VAL rows elsewhere (used for early stopping and model selection)

| test of \ other: val | A | B | C_PP7 | C_MS2 | C_Qb | D_PP7 | D_MS2 | D_Qb | E |
|---|---|---|---|---|---|---|---|---|---|
| A | - | 0.123 | 0.081 | 0.080 | 0.085 | 0.081 | 0.080 | 0.085 | 0.063 |
| B | 0.136 | - | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.105 |
| C_PP7 | 0.150 | 0.140 | - | 0.140 | 0.140 | 0.000 | 0.140 | 0.140 | 0.067 |
| C_MS2 | 0.150 | 0.140 | 0.140 | - | 0.140 | 0.140 | 0.000 | 0.140 | 0.066 |
| C_Qb | 0.149 | 0.140 | 0.140 | 0.140 | - | 0.140 | 0.140 | 0.000 | 0.066 |
| D_PP7 | 0.138 | 0.000 | 0.000 | 0.000 | 0.000 | - | 0.000 | 0.000 | 0.106 |
| D_MS2 | 0.136 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | - | 0.000 | 0.103 |
| D_Qb | 0.133 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | - | 0.106 |
| E | 0.149 | 0.107 | 0.071 | 0.072 | 0.072 | 0.071 | 0.072 | 0.072 | - |

Reading: a row that is test in protocol P and train in Q is only a problem if a model, hyperparameter or design trained or chosen under Q is then evaluated on P test. Each final model is trained on its own protocol's train rows, so the weights are clean. The influence is through design choices (section 4, M1). Test sets exposed to development through other protocols' validation-based selection: A test (12.3% of rows through B val, 6.3% through E val), E test (10.8% through B val, 14.9% through A val), C test folds (14.0% through B val, 15.0% through A val, 6.6% through E val), B test (13.6% through A val, 10.5% through E val), D test folds (13.3-13.8% through A val, 10.3-10.6% through E val; none through B val). A model locked on B val is trained on B-train rows, which are 64.8% of A test rows, 66.0% of E test rows and 64.5% of every C test fold, but this is only a concern if that B model were applied to A, C or E test, which the plan forbids.

## 6. Unseen-protein handling for C and D (critical check 5)

What the existing runs do: see C1. Row scalars (mfe, three WT distances, own-WT distance) are legitimate sequence-derived inputs (check 3d); for an unseen protein `own` equals its own table column (m5).

Smallest correct set for C and D: the protein-agnostic GNN (no protein id, no protein-specific head) with the five row scalars, and a target transformation fitted on training rows of the two development proteins only. Inputs contain nothing from the held-out protein: `agnostic_cd.guard` asserts that the held-out protein has no row in train or val and that no train or val row is in the test partition; scalar and distance standardisation use train rows; the rank-gauss statistics use train rows only, and for any protein without train rows the inverse uses the pooled quantiles of the train rows of the two development proteins. Invariance test (`check5/heldout_label_invariance.json`): replacing all labels of the held-out protein by random numbers (x500) changes validation predictions by no more than the GPU re-run noise floor (max abs difference 1e-4 to 3e-2 rscore units, same as two runs with identical labels).

Two recipes were trained on all six folds, seed 42 (the primary also with seeds 123 and 2026, so 3 seeds on every fold), early stopping on val macro Spearman, no test access, architecture `rel` bb+bp, hidden 128, 4 layers, dropout 0.2, head 256, Huber, AdamW 2e-3, OneCycle, 60 epochs, patience 12 (the validated Bproxy `agnostic_scal` configuration):

- `agnostic_rg_unseen_pooled` (PRIMARY): per-protein rank-gauss on the two training proteins; any protein without train rows is mapped back through the pooled train quantiles.
- `agnostic_rg_global` (control): one pooled rank-gauss over all train rows (a fully global transform).

Validation macro Spearman (C/D val contain the two seen proteins only: this is new-RNA generalisation, not unseen-protein transfer):

| model | C_PP7 | C_MS2 | C_Qb | D_PP7 | D_MS2 | D_Qb |
|---|---|---|---|---|---|---|
| agnostic_rg_unseen_pooled (PRIMARY) | 0.407 (3 seed, sd 0.007) | 0.459 (3 seed, sd 0.003) | 0.449 (3 seed, sd 0.013) | 0.401 (3 seed, sd 0.007) | 0.451 (3 seed, sd 0.009) | 0.426 (3 seed, sd 0.009) |
| agnostic_rg_global (control) | 0.405 (1 seed, sd n/a) | 0.457 (1 seed, sd n/a) | 0.448 (1 seed, sd n/a) | 0.367 (1 seed, sd n/a) | 0.454 (1 seed, sd n/a) | 0.435 (1 seed, sd n/a) |
| existing rel_bbbp_none_head (z target, no scalars) | 0.383 (1 seed, sd n/a) | 0.409 (1 seed, sd n/a) | 0.380 (1 seed, sd n/a) | 0.378 (1 seed, sd n/a) | 0.406 (1 seed, sd n/a) | 0.372 (1 seed, sd n/a) |
| existing sage_big_rg_scal (id embedding, NOT valid for held-out protein) | 0.443 (3 seed, sd 0.009) | 0.487 (3 seed, sd 0.007) | 0.468 (3 seed, sd 0.007) | 0.422 (3 seed, sd 0.011) | 0.467 (3 seed, sd 0.005) | 0.451 (3 seed, sd 0.007) |

Unseen-protein proxy on development data (train on two proteins' B-train rows, score the third protein's B-val rows; never test, never C/D test):

| model | held-out PP7 | held-out MS2 | held-out Qb | mean |
|---|---|---|---|---|
| existing agnostic_scal (rel, identity inverse; 3 seeds) | 0.332 (3) | 0.331 (3) | 0.388 (3) | 0.350 |
| agnostic_rg_unseen_pooled | 0.354 (1) | 0.333 (1) | 0.384 (1) | 0.357 |
| agnostic_rg_global | 0.360 (1) | 0.295 (1) | 0.362 (1) | 0.339 |

The proxy mean of about 0.35 is the honest development estimate of unseen-protein transfer (about 80% of the in-protein reference); validation on C/D val is higher because its proteins are seen.

Recipe to reproduce (one fold, one seed; the evaluation agent reuses checkpoints at the paths below and does not retrain unless a file is missing):

```
cd /home/ec2-user/SageMaker/finalRUN
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python MODEL/GNN/protein_agnostic_cd/agnostic_cd.py --name agnostic_rg_unseen_pooled --split C_PP7 --seed 42 --force
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python MODEL/GNN/protein_agnostic_cd/predict_rows.py --name agnostic_rg_unseen_pooled --split C_PP7 --seed 42 --partition val --out /tmp/p.csv
```

`predict_rows.py --partition test` writes `row_id, protein, y_pred` (rscore scale) and `y_pred_gauss_space`; it needs no labels and reproduces the saved val predictions exactly (max abs difference 0.0 on C_PP7 val). Primary rank metrics for C/D must be reported within the held-out protein.

## 7. Replicate analysis (check 7)

55 (sequence, protein) groups with at least 2 measurements, 155 measurements, 24 distinct sequences; `replicate_group` identifies exactly the same 55 groups. 46 groups have 2 measurements, 9 have 6 to 8 (PP7 19 groups, MS2 20, Qb 16). The earlier figure 0.66 is the Spearman of the first two measurements per group. Other defensible methods differ: all pairs (symmetrised) 0.79 (weights the 9 large groups heavily), each measurement vs the mean of the others 0.64. Per protein (first two / all pairs / vs mean of others): PP7 0.67 / 0.69 / 0.54, MS2 0.86 / 0.55 / 0.72, Qb 0.42 / 0.49 / 0.36. Bootstrap 95% CIs over groups (2,000 draws) are wide: overall first-two 0.43-0.83; Qb -0.21 to 0.90; MS2 0.57-0.99 (first-two) but -0.01 to 0.82 (all pairs). Not a strict upper bound: the 24 sequences are a small non-random subset (wild types, literature variants and controls, `design_class` pp7_wt, ms2_wt, qb_wt, Control, *Lit*), range and noise differ from the test distribution, pooled values mix proteins, the number of repeats per group varies, and a model can also be limited by systematic effects rather than noise.

## 8. Seeds (check 8)

Locked recipe `GNN_ensemble_diversity_sage_big_rg_scal`: seeds 42, 123 and 2026 exist on all nine splits (A, B, C_*, D_*, E), `metrics.json`, `best.pt` and `predictions_val.csv` present for all 27 runs; B macro 0.4581 +- 0.0029 (sd with ddof 1: 0.00285) reproduced; per-split means in `LOCKED_CONFIG.md` reproduced. `rel_bbbp_id_head_big_rankgauss` also has 3 seeds on 9 splits. All other models have 3 seeds on B only (some on Bproxy), seed 42 only on A, C, D, E; OMNI_B3_* have 2 seeds. Table: `check8/seeds_per_model_split.csv`, `check8/n_seeds_matrix.csv`. Recomputed ensembles from stored B val predictions: SAGE 3-seed 0.467, GAT 0.469, GINE 0.455, rel 0.465, 4-architecture x 3-seed mean 0.4696 (report: 0.470, verified). Seed variation is not finite-test-set uncertainty and must be reported separately.

## 9. Models suitable per protocol

A, B, E (all three proteins in train: id embedding valid):
- locked `GNN/ensemble_diversity/sage_big_rg_scal/<split>_seed{42,123,2026}/best.pt` (27 checkpoints, 9 splits); B ensemble members additionally `GNN/ensemble_diversity/{gat,gine}_big_rg_scal` and `GNN/protein_conditioned/rel_bbbp_id_head_big_rg_scal` (B only, 3 seeds).
- backbone-only/backbone+base-pair ablations on B: `GNN/backbone_only/*`, `GNN/backbone_basepair/*` (3 seeds, B). On A and E only seed 42 for the rel family: `protein_conditioned/*`.
- GNN without rank-gauss: `protein_conditioned/rel_bbbp_id_head_big` (z target; B 3 seeds, A, E and D_* seed 42), matched to `rel_bbbp_id_head_big_rankgauss` (3 seeds, 9 splits).
- CNN: `DEEP_LEARNING/*` (best.pt exists for 53 of 84 run dirs), classical `CLASSICAL_ML` (no stored models, retrain), CORAL/OMNI (heads only, no stored models except `hybrid_gnn` on B, retrain), GNN+Omni/CORAL hybrids: B only (`OMNI/hybrid_gnn`, `CORAL/hybrid_gnn`, 3 seeds).

C and D (held-out protein): use only protein-agnostic models.
- `MODEL/GNN/protein_agnostic_cd/agnostic_rg_unseen_pooled/<split>_seed<seed>/best.pt` (PRIMARY, splits C_PP7, C_MS2, C_Qb, D_PP7, D_MS2, D_Qb).
- `MODEL/GNN/protein_agnostic_cd/agnostic_rg_global/<split>_seed42/best.pt` (global-transform control).
- existing protein-agnostic, z-target, no scalars (seed 42): `GNN/protein_conditioned/rel_bbbp_none_head/<split>_seed42` and `rel_bb_none_head`; `DEEP_LEARNING/cnn_ss/cnn_ss_agnostic` (no checkpoint in some runs; check).
- classical trees with global z target (`CLASSICAL_ML/*`, held-out one-hot zeroed) are valid after retraining; tree models on rank-gauss targets must be mapped back with pooled train quantiles.
- CORAL (z target, or rank-gauss with pooled fallback) and OMNI with z target (`OMNI_B1`, `OMNI_B2_b10_first-prot-rna`) can represent the protein through its sequence features, but they see only two protein vectors in training; OMNI rank-gauss runs (`OMNI_RG_*`) are invalid for an unseen protein (m1). Interpret any positive result with the Bproxy caution (Omni protein tokens collapsed on Qb).
- NOT valid on C/D test: every model with protein-id embedding or per-protein heads: `sage_big_rg_scal`, `rel_bbbp_id_head*`, `cnn_ss_id`, `cnn_ss_separate*`, `tf_*_id`, GNN+Omni/CORAL hybrids (id embedding), and TRANSFER_LEARNING runs (B only).
- External-affinity matched comparison: valid only on B (strict removal run for B).

## 10. Required corrections and rules for the evaluation agent

1. Never apply an id-embedding or per-protein-head model to C/D test; use section 9.
2. Map every prediction back to the rscore scale with train-only statistics before computing MAE, RMSE, R2; for unseen proteins state that the scale is calibration-dependent.
3. Freeze ensemble members and weights from val before test (no refit), and state that ensemble member selection used val.
4. Recompute and record the val score of any retrained model (classical, CORAL/OMNI heads, CNN without best.pt) and compare to the registry value.
5. Use the split's own train rows for `scal_n` and target statistics when exporting vectors or predictions (`predict_rows.py` does).
6. State in every table whether it is single seed, mean +- sd over seeds, ensemble, validation or test; do not claim three seeds where the registry has one.
7. Report the limitations of section 4 (M1, M4, m4, m5) next to the C/D and ensemble results.

## 11. Reproduction

```
cd /home/ec2-user/SageMaker/finalRUN/MODEL/FINAL_EVALUATION/audit
PY=/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python
for s in check1_split_integrity check2_contamination check3_run_dir_consistency check4_rank_gauss check5a_scalar_provenance check5b_existing_cd_checkpoints check5c_leak_invariance check5d_compile_agnostic check6_external_overlap check7_replicates check8_seeds check8b_ensemble_recompute; do $PY $s.py; done
```

S3: `s3://interfacehack-a51-905180523122-us-west-2/finalRUN/MODEL/FINAL_EVALUATION/audit/` (audit) and `.../GNN/protein_agnostic_cd/` (new models). Registry exp ids: `GNN_protein_agnostic_cd_agnostic_rg_unseen_pooled`, `GNN_protein_agnostic_cd_agnostic_rg_global`.

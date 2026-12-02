# Leakage and rigor audit (Priority 1)

All scripts run with `/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python`, from any directory, at most 2 CPU threads. No test labels are read: test rows are touched only by `row_id` and sequence (membership counts, edit distances). Nothing in `rawdata/` or `Splitdata/` is modified (`validate.py` was run on a copy in `/tmp/a51_copy`, because it writes `stats/validation_checks.csv` into its output folder).

| script | check | outputs |
|---|---|---|
| `check1_split_integrity.py` (+ `code/splitting/validate.py` on a copy) | 1 manifests, hashes, per-protocol guarantees, exact Levenshtein for B, prediction files cover exactly val rows | `check1/` |
| `check2_contamination.py` | 2 cross-protocol exposure matrices (rows and sequences) | `check2/` |
| `check4_rank_gauss.py` | 4 rank-gauss synthetic and real-data tests, metric recomputation | `check4/` |
| `check5a_scalar_provenance.py` | 5 row scalars (mfe, WT distances, own-WT distance) are sequence-derived, not target-derived | `check5/scalar_provenance.json` |
| `check5b_existing_cd_checkpoints.py` | 5 untrained protein-id embedding of the held-out protein in existing C/D checkpoints | `check5/existing_*` |
| `check5c_leak_invariance.py` | 5 protein-agnostic C/D training is invariant to the held-out protein labels (scrambled labels give predictions within the GPU noise floor) | `check5/heldout_label_invariance.json` |
| `check5d_compile_agnostic.py` | 5 validation metrics of the new protein-agnostic C/D runs | `check5/agnostic_cd_*.csv` |
| `check6_external_overlap.py` | 6 external MS2 affinity library vs val/test sequences | `check6/` |
| `check7_replicates.py` | 7 replicate agreement, three group-handling methods, bootstrap CI over groups | `check7/` |
| `check8_seeds.py` | 8 seeds per experiment and split from the registry and disk | `check8/` |

New models (protein-agnostic GNN for C and D): code and checkpoints in `MODEL/GNN/protein_agnostic_cd/` (`agnostic_cd.py` trains, `predict_rows.py` predicts rows of a partition with train-only statistics). Verdict and corrections: `MODEL/RESULTS/leakage_audit.md`.

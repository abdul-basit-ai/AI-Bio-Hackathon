# GNN_templatefeat

Twin experiment: the locked GNN `sage_big_rg_scal (v1)` against `sage_big_rg_scal_tmpl (v2)`, which adds 11 label-free crystal-template features (collaborator's `friend_features/`) to the 5 row scalars before the head. Validation only; test partitions untouched. See `VERSION.md` for versions and pre-set decisions and `FINDINGS.md` for results.

Files
- `tmpl_gnn.py` runner (imports `MODEL/GNN/core.py`, `models_gnn.py`, `configs.py`, `protein_agnostic_cd/agnostic_cd.py`; nothing in `MODEL/GNN` is edited). `RNAGNNT` appends 11 columns to the head input.
- `template_features_aligned.csv` features aligned to `rawdata/interactions.csv` row order (25,063 rows; row 17065 recomputed, others identical to the collaborator's csv).
- `analyze.py` paired grouped bootstrap (`MODEL/STATISTICAL_ANALYSIS/paired_bootstrap.py`, cluster_id, 2000 resamples), writes `results/`. `check_repro.py` compares v1 twin runs with the original runs.
- `runs/<name>/<split>_seed<seed>/` checkpoints (`best.pt`), predictions, metrics, logs.
- `friend_features/` untrusted third-party extraction, never executed in place.

Reproduce (from `/home/ec2-user/SageMaker/finalRUN`, PY=/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python, seeds S="42 123 2026 7 11")

```
$PY MODEL/GNN_templatefeat/tmpl_gnn.py --kind id  --ver v1 v2 shuf --split B --seed $S
$PY MODEL/GNN_templatefeat/tmpl_gnn.py --kind agn --ver v1 v2 shuf --split Bproxy_PP7 Bproxy_MS2 Bproxy_Qb --seed $S
$PY MODEL/GNN_templatefeat/tmpl_gnn.py --kind id  --ver v1 v2 --split A E --seed $S
$PY MODEL/GNN_templatefeat/tmpl_gnn.py --kind agncd --ver v1 v2 --split D_PP7 D_MS2 D_Qb C_PP7 C_MS2 C_Qb --seed $S
$PY MODEL/GNN_templatefeat/check_repro.py
$PY MODEL/GNN_templatefeat/analyze.py
```

Feature table rebuild (copy of the collaborator's script in a separate directory, isolated interpreter, gemmi and rapidfuzz installed in /tmp/site):

```
mkdir /tmp/tmpl_copy; cp -r friend_features/share_template_features/{make_template_features.py,wild_types.csv,crystal} /tmp/tmpl_copy/
python -I runner.py table.csv out.csv     # runner inserts /tmp/site in sys.path and runpy-runs the copy; table has variant_id, aptamer_id, protein, aptamer_rna, structure
```

Prepared for a later final test run (NOT run; needs the user's explicit approval, the test partitions were never read here). Step 1, train v2 (and v1 twin) on the test-protocol train partitions with the same code and seeds, which only touches train and validation rows:

```
$PY MODEL/GNN_templatefeat/tmpl_gnn.py --kind id --ver v1 v2 --split <split> --seed 42 123 2026 7 11
$PY MODEL/GNN_templatefeat/tmpl_gnn.py --kind agncd --ver v1 v2 --split <C_X or D_X> --seed 42 123 2026 7 11
```

Step 2, scoring the test partition from `runs/<name>/<split>_seed<seed>/best.pt` needs a prediction script for the v2 head (train-row scalar and target statistics are recomputed from the train partition, as `MODEL/GNN/protein_agnostic_cd/predict_rows.py` does for v1); it has not been written because it would have to open the test partition, and the final evaluation procedure refuses unless `MODEL/RESULTS/final_evaluation_manifest.json` is locked.

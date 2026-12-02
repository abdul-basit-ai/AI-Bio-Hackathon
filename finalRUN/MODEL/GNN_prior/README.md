# GNN_prior (v2-prior)

`sage_big_rg_scal (v1)` plus 11 label-free crystal-template features in the row-scalar block. See `VERSION.md` for the decisions fixed before any result and `FINDINGS.md` for results. The baseline folder `MODEL/GNN` is untouched.

Layout: `core.py models_gnn.py models_hybrid.py configs.py sweep.py export.py protein_agnostic_cd/{agnostic_cd.py,predict_rows.py}` (copies of the baseline code with the changes described in FINDINGS), `data/template_features_aligned.csv`, `runs/` (checkpoints, validation predictions, logs), `predictions/` (test predictions), `results/`, `predict_split.py`, `compute_metrics.py`, `compare_v1.py`, `make_addendum.py`.

## Reproduce
```
cd /home/ec2-user/SageMaker/finalRUN
PY=/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
$PY MODEL/GNN_prior/sweep.py --name sage_big_rg_scal_prior --split A B E --seed 42 123 2026
$PY MODEL/GNN_prior/protein_agnostic_cd/agnostic_cd.py --split C_PP7 C_MS2 C_Qb D_PP7 D_MS2 D_Qb --seed 42 123 2026
$PY MODEL/GNN_prior/predict_split.py --partition val
$PY MODEL/GNN_prior/make_addendum.py
$PY MODEL/GNN_prior/predict_split.py --partition test
$PY MODEL/GNN_prior/compute_metrics.py
$PY MODEL/GNN_prior/compare_v1.py cluster_id
$PY MODEL/GNN_prior/compare_v1.py sequence_id
```
`predict_split.py --partition test` refuses unless `MODEL/RESULTS/final_evaluation_manifest_gnn_prior_addendum.json` has `"locked": true`. `data/template_features_aligned.csv` is regenerated from the third-party `make_template_features.py` (sha256 9038f686...) run with `python -I` on a copy in a separate directory over `rawdata/interactions.csv` (columns variant_id, aptamer_id, protein, aptamer_rna, structure).

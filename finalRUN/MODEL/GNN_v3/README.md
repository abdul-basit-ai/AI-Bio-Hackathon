# GNN_v3

Five single-change twins of the locked GNN on split B validation. Result and decision rule in FINDINGS.md (null result).

Python: `/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python`, from `/home/ec2-user/SageMaker/finalRUN`. Use `OMP_NUM_THREADS=1`.

```
PY=/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python
$PY MODEL/GNN_v3/features_v3.py
$PY MODEL/GNN_v3/run_v3.py --version v1 v3a_roles v3b_softpairs v3c_wtstruct v3d_typededges v3e_flank --split B --seed 42 123 2026
$PY MODEL/GNN_v3/analysis_v3.py b
```
Files: `features_v3.py` (feature cache), `model_v3.py` (model), `run_v3.py` (twin configs, hooks into `MODEL/GNN/core.py` without modifying it), `analysis_v3.py` (paired comparison with `MODEL/STATISTICAL_ANALYSIS/paired_bootstrap.py`), `predict_partition_v3.py` (inference on a partition), `results/` (tables, `bundle_members.json`), `logs/`.

If a bundle is ever built (members listed in `results/bundle_members.json`): `run_v3.py --version v3x_bundle --split A B E D_PP7 D_MS2 D_Qb C_PP7 C_MS2 C_Qb Bproxy_PP7 Bproxy_MS2 Bproxy_Qb`, then `analysis_v3.py all` (all protocols plus unseen-protein stand-in against `agnostic_rg_unseen_pooled` and `protein_holdout_proxy/agnostic_scal`).

## Test evaluation recipe (NOT run; needs explicit user authorisation)
`predict_partition_v3.py` refuses the test partition unless `MODEL/RESULTS/final_evaluation_manifest.json` has `"locked": true` (it does not create or modify that file) AND `GNN_V3_TEST_AUTHORISED=yes` is set. Per version, split and seed:
```
GNN_V3_TEST_AUTHORISED=yes $PY MODEL/GNN_v3/predict_partition_v3.py --version <version> --split <split> --seed <seed> --partition test --out MODEL/GNN_v3/test_predictions/<version>/<split>_seed<seed>_test.csv
```
then score with `MODEL/FINAL_EVALUATION/code/compute_metrics.py` conventions and `paired_bootstrap.py --partition test`. Since no version beat v1 on validation, a test run of any v3 version is not recommended.

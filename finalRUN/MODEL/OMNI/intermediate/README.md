# B3 shallow adaptation of one block with matched frozen control

See ../FINDINGS.md for results and interpretation, config.yaml for settings, scripts/ for the code copies used, results/ (or the subfolders) for per-split metrics.json, predictions_val.csv, training_log.csv and artifacts_manifest.json, and screening.csv / screen/ for exploratory runs.

Reproduce: run the shell scripts in scripts/ with /home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python after running common/extract_features.py (and common/cache_hidden.py for adaptation).

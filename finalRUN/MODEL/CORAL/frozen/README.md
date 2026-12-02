# frozen

A1: frozen CORAL pooler output (pre classification head) plus regression MLP.

Scripts: common/extract_features.py (one-off frozen feature cache), head_lib.py, run_frozen.py (shared across experiments). Per-run folders: results/<exp_id>/<split>_seed<seed>/ each with README.md, config.yaml, metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json (with the exact reproduction command and S3 URI).

See ../FINDINGS.md for results and interpretation.

# frozen_intermediate

A2: frozen intermediate representations (before cross-modal, after cross layer 1, after cross layer 2), separate RNA and protein pooling, fusion variants, regression MLP.

Scripts: common/extract_features.py, head_lib.py, run_frozen.py (shared across experiments). Per-run folders: results/<exp_id>/<split>_seed<seed>/ each with README.md, config.yaml, metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json (with the exact reproduction command and S3 URI).

See ../FINDINGS.md for results and interpretation.

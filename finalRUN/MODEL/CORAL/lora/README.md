# lora

A4 LoRA variant: rank-8 LoRA on last DNABERT-2 blocks and cross-modal layers.

Scripts: common/model.py, train_adapt.py (shared across experiments). Per-run folders: results/<exp_id>/<split>_seed<seed>/ each with README.md, config.yaml, metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json (with the exact reproduction command and S3 URI).

See ../FINDINGS.md for results and interpretation.

# deep_intermediate

A4: deeper adaptation (both cross layers, last RNA encoder blocks, last protein encoder blocks).

Scripts: common/model.py, train_adapt.py (shared across experiments). Per-run folders: results/<exp_id>/<split>_seed<seed>/ each with README.md, config.yaml, metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json (with the exact reproduction command and S3 URI).

See ../FINDINGS.md for results and interpretation.

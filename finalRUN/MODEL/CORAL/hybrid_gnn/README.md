# Hybrid GNN + frozen CORAL features (split B, seeds 42/123/2026)

Runs: pre (pretrained-only MLP), concat, gated; each in its own folder with config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh, checkpoint. Features are frozen and standardised on train rows only; target is per-protein rank-gauss with Huber loss. Code: MODEL/GNN/models_hybrid.py, core.py, configs.py. Reproduce: /home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python MODEL/GNN/sweep.py --name <run> --seed 42 --force

Result summary and conclusion (the pretrained branch does not help over the GNN alone) are in MODEL/GNN/FINDINGS.md.

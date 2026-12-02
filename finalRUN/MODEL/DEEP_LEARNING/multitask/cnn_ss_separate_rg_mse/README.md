# multitask/cnn_ss_separate_rg_mse

Shared encoder with per-protein heads (multihead) versus fully separate per-protein models.

Model config:

```
cond: none
struct: true
type: cnn
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "mse", "delta": 1.0, "select": "macro", "target": "rg"}; per_protein=True

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| B | 42 | 0.4451 | 0.3773 | 0.3612 | 22.9328 | 304131.0 | 35.9 |
| B | 123 | 0.4533 | 0.3871 | 0.354 | 21.7639 | 304131.0 | 38.4 |
| B | 2026 | 0.4572 | 0.3895 | 0.4456 | 23.2794 | 304131.0 | 39.4 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name cnn_ss_separate_rg_mse --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

# multitask/cnn_ss_separate_rankgauss

Shared encoder with per-protein heads (multihead) versus fully separate per-protein models.

Model config:

```
cond: none
struct: true
type: cnn
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro", "target": "rg"}; per_protein=True

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| A | 42 | 0.4478 | 0.4104 | 0.3856 | 21.5378 | 304131.0 | 46.4 |
| B | 42 | 0.4494 | 0.3878 | 0.4122 | 21.9136 | 304131.0 | 42.4 |
| B | 123 | 0.4537 | 0.3907 | 0.429 | 22.0463 | 304131.0 | 41.6 |
| B | 2026 | 0.4659 | 0.3981 | 0.4323 | 22.0138 | 304131.0 | 30.0 |
| D_MS2 | 42 | 0.4142 | 0.406 | 0.4185 | 26.2956 | 202754.0 | 35.6 |
| D_PP7 | 42 | 0.4636 | 0.371 | 0.4036 | 23.1771 | 202754.0 | 31.9 |
| D_Qb | 42 | 0.4561 | 0.4126 | 0.3975 | 16.7114 | 202754.0 | 31.8 |
| E | 42 | 0.3877 | 0.3257 | 0.3226 | 19.9282 | 304131.0 | 63.4 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name cnn_ss_separate_rankgauss --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

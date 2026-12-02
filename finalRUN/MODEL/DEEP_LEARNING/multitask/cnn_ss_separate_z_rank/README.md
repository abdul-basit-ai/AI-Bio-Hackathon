# multitask/cnn_ss_separate_z_rank

Shared encoder with per-protein heads (multihead) versus fully separate per-protein models.

Model config:

```
cond: none
struct: true
type: cnn
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro", "target": "z", "rank_weight": 1.0}; per_protein=True

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| B | 42 | 0.3991 | 0.4034 | 0.456 | 20.9098 | 304131.0 | 50.0 |
| B | 123 | 0.3305 | 0.3945 | 0.4713 | 19.737 | 304131.0 | 38.7 |
| B | 2026 | 0.4131 | 0.3816 | 0.4853 | 20.1946 | 304131.0 | 45.3 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name cnn_ss_separate_z_rank --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

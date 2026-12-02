# multitask/cnn_ss_separate_rg_rank

Shared encoder with per-protein heads (multihead) versus fully separate per-protein models.

Model config:

```
cond: none
struct: true
type: cnn
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro", "target": "rg", "rank_weight": 1.0}; per_protein=True

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| B | 42 | 0.4425 | 0.3908 | 0.3016 | 22.1116 | 304131.0 | 39.5 |
| B | 123 | 0.4504 | 0.3927 | 0.3754 | 21.7422 | 304131.0 | 41.9 |
| B | 2026 | 0.4551 | 0.3817 | 0.3455 | 22.0392 | 304131.0 | 40.0 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name cnn_ss_separate_rg_rank --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

# multitask/cnn_onehot_separate

Shared encoder with per-protein heads (multihead) versus fully separate per-protein models.

Model config:

```
cond: none
struct: false
type: cnn
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro"}; per_protein=True

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| B | 42 | 0.359 | 0.3411 | 0.4233 | 20.6391 | 301251.0 | 55.9 |
| B | 123 | 0.4212 | 0.3536 | 0.3661 | 21.3257 | 301251.0 | 76.5 |
| B | 2026 | 0.3149 | 0.3398 | 0.4368 | 21.103 | 301251.0 | 92.5 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name cnn_onehot_separate --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

# multitask/cnn_ss_multihead

Shared encoder with per-protein heads (multihead) versus fully separate per-protein models.

Model config:

```
cond: idhead
struct: true
type: cnn
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro"}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| B | 42 | 0.3738 | 0.3704 | 0.4653 | 19.9431 | 101635.0 | 40.9 |
| B | 123 | 0.4516 | 0.3811 | 0.4594 | 20.052 | 101635.0 | 28.4 |
| B | 2026 | 0.3805 | 0.3889 | 0.4911 | 19.6659 | 101635.0 | 25.7 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name cnn_ss_multihead --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

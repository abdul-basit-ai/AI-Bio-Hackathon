# multitask/cnn_ss_separate_pz

Shared encoder with per-protein heads (multihead) versus fully separate per-protein models.

Model config:

```
cond: none
struct: true
type: cnn
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro", "target": "pz"}; per_protein=True

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| B | 42 | 0.4075 | 0.373 | 0.452 | 20.1129 | 304131.0 | 30.5 |
| B | 123 | 0.3749 | 0.3804 | 0.4532 | 19.9504 | 304131.0 | 40.0 |
| B | 2026 | 0.4601 | 0.3823 | 0.45 | 20.0896 | 304131.0 | 34.4 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name cnn_ss_separate_pz --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

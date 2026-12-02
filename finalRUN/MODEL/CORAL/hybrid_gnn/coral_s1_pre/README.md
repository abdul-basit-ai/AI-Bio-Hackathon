# hybrid_coral/coral_s1_pre



Model config:

```
arch: rel
cond: id
cond_where: head
dropout: 0.2
edges: bbbp
feat_dim: 3072
head_hidden: 256
hidden: 128
hybrid: pre
layers: 4
pool: mean
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro", "target": "rg"}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| B | 42 | 0.3172 | 0.2684 | 0.1653 | 22.986 | 430769.0 | 15.9 |
| B | 123 | 0.353 | 0.2821 | 0.2377 | 22.4571 | 430769.0 | 18.2 |
| B | 2026 | 0.3225 | 0.2614 | 0.2368 | 22.3769 | 430769.0 | 19.0 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name coral_s1_pre --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

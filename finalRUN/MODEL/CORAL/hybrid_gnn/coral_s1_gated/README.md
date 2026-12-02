# hybrid_coral/coral_s1_gated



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
hybrid: gated
layers: 4
pool: mean
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro", "target": "rg"}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| B | 42 | 0.4005 | 0.3508 | 0.2587 | 22.4908 | 704842.0 | 55.2 |
| B | 123 | 0.4369 | 0.359 | 0.4402 | 21.5708 | 704842.0 | 56.4 |
| B | 2026 | 0.413 | 0.333 | 0.316 | 21.8463 | 704842.0 | 56.3 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name coral_s1_gated --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

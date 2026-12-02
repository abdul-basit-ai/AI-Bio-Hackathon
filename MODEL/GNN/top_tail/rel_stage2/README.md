# top_tail/rel_stage2



Model config:

```
arch: rel
cond: id
cond_where: head
dropout: 0.2
edges: bbbp
head_hidden: 256
hidden: 128
layers: 4
pool: mean
scalars: true
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro", "target": "rg", "train_top": 0.3, "select_top": 0.3}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| B | 42 | 0.1236 | -0.0276 | -0.1624 | 25.2621 | 246729.0 | 14.5 |
| B | 123 | 0.0684 | -0.1206 | -0.1802 | 25.0147 | 246729.0 | 14.6 |
| B | 2026 | 0.0689 | -0.1298 | -0.2113 | 25.1608 | 246729.0 | 10.4 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name rel_stage2 --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

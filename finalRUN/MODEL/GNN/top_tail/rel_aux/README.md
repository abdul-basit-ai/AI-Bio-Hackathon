# top_tail/rel_aux



Model config:

```
arch: rel
aux: true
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

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro", "target": "rg", "aux_weight": 0.5}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| B | 42 | 0.5284 | 0.4475 | 0.5478 | 19.3542 | 246986.0 | 64.7 |
| B | 123 | 0.5318 | 0.4452 | 0.5154 | 19.3573 | 246986.0 | 44.1 |
| B | 2026 | 0.5297 | 0.4515 | 0.5001 | 19.8036 | 246986.0 | 40.5 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name rel_aux --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

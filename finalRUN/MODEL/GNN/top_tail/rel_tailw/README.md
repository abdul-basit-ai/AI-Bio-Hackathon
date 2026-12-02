# top_tail/rel_tailw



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

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro", "target": "rg", "tail_weight": 1.0}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| B | 42 | 0.504 | 0.426 | 0.4772 | 20.1965 | 246729.0 | 103.9 |
| B | 123 | 0.5106 | 0.4357 | 0.4489 | 20.5476 | 246729.0 | 114.1 |
| B | 2026 | 0.5009 | 0.4362 | 0.4492 | 20.5732 | 246729.0 | 81.1 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name rel_tailw --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

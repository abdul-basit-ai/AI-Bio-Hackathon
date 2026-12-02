# hybrid_coral/coral_s1_concat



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
hybrid: concat
layers: 4
pool: mean
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro", "target": "rg"}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| B | 42 | 0.4156 | 0.3416 | 0.3413 | 21.5017 | 688202.0 | 75.7 |
| B | 123 | 0.4335 | 0.3622 | 0.4124 | 22.8099 | 688202.0 | 11513.8 |
| B | 2026 | 0.4138 | 0.3389 | 0.3439 | 21.5121 | 688202.0 | 81.2 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name coral_s1_concat --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

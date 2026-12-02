# ensemble_diversity/gat_big_rg_scal



Model config:

```
arch: gat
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

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro", "target": "rg"}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| B | 42 | 0.5244 | 0.4451 | 0.4943 | 19.7066 | 116169.0 | 86.2 |
| B | 123 | 0.5451 | 0.4667 | 0.5281 | 19.3429 | 116169.0 | 68.4 |
| B | 2026 | 0.527 | 0.4429 | 0.4799 | 19.8405 | 116169.0 | 65.4 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name gat_big_rg_scal --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

# ensemble_diversity/gine_big_rg_scal



Model config:

```
arch: gine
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
| B | 42 | 0.5283 | 0.4409 | 0.4917 | 20.0539 | 182733.0 | 97.3 |
| B | 123 | 0.5228 | 0.4415 | 0.4916 | 19.8549 | 182733.0 | 113.7 |
| B | 2026 | 0.5287 | 0.4333 | 0.5424 | 18.8397 | 182733.0 | 76.9 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name gine_big_rg_scal --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

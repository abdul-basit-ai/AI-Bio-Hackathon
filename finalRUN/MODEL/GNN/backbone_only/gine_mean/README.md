# backbone_only/gine_mean

RNA graph with backbone edges only (base-pair adjacency zeroed; identical features, identical parameter count to backbone_basepair).

Model config:

```
arch: gine
cond: id
cond_where: both
edges: bb
pool: mean
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro"}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| B | 42 | 0.4706 | 0.3816 | 0.4953 | 19.4387 | 40300.0 | 123.4 |
| B | 123 | 0.4207 | 0.3656 | 0.4904 | 19.7484 | 40300.0 | 79.0 |
| B | 2026 | 0.4519 | 0.3716 | 0.4577 | 19.9385 | 40300.0 | 131.8 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name gine_mean --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

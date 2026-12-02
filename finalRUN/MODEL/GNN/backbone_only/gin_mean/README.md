# backbone_only/gin_mean

RNA graph with backbone edges only (base-pair adjacency zeroed; identical features, identical parameter count to backbone_basepair).

Model config:

```
arch: gin
cond: id
cond_where: both
edges: bb
pool: mean
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro"}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| B | 42 | 0.4392 | 0.3761 | 0.5032 | 19.3567 | 39916.0 | 112.2 |
| B | 123 | 0.4529 | 0.3759 | 0.4838 | 19.587 | 39916.0 | 122.7 |
| B | 2026 | 0.4148 | 0.3573 | 0.4679 | 19.6728 | 39916.0 | 71.8 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name gin_mean --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

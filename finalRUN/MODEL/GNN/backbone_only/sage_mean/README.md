# backbone_only/sage_mean

RNA graph with backbone edges only (base-pair adjacency zeroed; identical features, identical parameter count to backbone_basepair).

Model config:

```
arch: sage
cond: id
cond_where: both
edges: bb
pool: mean
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro"}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| B | 42 | 0.4282 | 0.3735 | 0.4987 | 19.4088 | 39721.0 | 47.8 |
| B | 123 | 0.4061 | 0.3633 | 0.4959 | 19.3667 | 39721.0 | 80.2 |
| B | 2026 | 0.4385 | 0.3843 | 0.5145 | 19.0587 | 39721.0 | 88.0 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name sage_mean --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

# backbone_only/gcn_mean

RNA graph with backbone edges only (base-pair adjacency zeroed; identical features, identical parameter count to backbone_basepair).

Model config:

```
arch: gcn
cond: id
cond_where: both
edges: bb
pool: mean
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro"}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| B | 42 | 0.459 | 0.3894 | 0.4959 | 19.3664 | 27433.0 | 116.0 |
| B | 123 | 0.3951 | 0.3634 | 0.4955 | 19.3775 | 27433.0 | 69.4 |
| B | 2026 | 0.4106 | 0.3582 | 0.4765 | 19.5353 | 27433.0 | 64.8 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name gcn_mean --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

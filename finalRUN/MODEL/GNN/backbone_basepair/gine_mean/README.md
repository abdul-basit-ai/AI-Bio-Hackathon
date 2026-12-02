# backbone_basepair/gine_mean

RNA graph with backbone plus base-pair edges parsed from the supplied dot-bracket structure.

Model config:

```
arch: gine
cond: id
cond_where: both
edges: bbbp
pool: mean
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro"}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| B | 42 | 0.4461 | 0.3742 | 0.4477 | 20.1778 | 40300.0 | 129.0 |
| B | 123 | 0.4387 | 0.3835 | 0.4905 | 19.4493 | 40300.0 | 105.1 |
| B | 2026 | 0.425 | 0.3605 | 0.4536 | 20.0969 | 40300.0 | 54.3 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name gine_mean --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

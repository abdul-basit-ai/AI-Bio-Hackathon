# backbone_basepair/gin_mean

RNA graph with backbone plus base-pair edges parsed from the supplied dot-bracket structure.

Model config:

```
arch: gin
cond: id
cond_where: both
edges: bbbp
pool: mean
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro"}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| B | 42 | 0.4217 | 0.3713 | 0.4633 | 19.7786 | 39916.0 | 73.8 |
| B | 123 | 0.4303 | 0.3727 | 0.4616 | 19.9937 | 39916.0 | 87.0 |
| B | 2026 | 0.4153 | 0.3761 | 0.4862 | 19.4096 | 39916.0 | 77.8 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name gin_mean --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

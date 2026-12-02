# backbone_basepair/rel_mean

RNA graph with backbone plus base-pair edges parsed from the supplied dot-bracket structure.

Model config:

```
arch: rel
cond: id
cond_where: both
edges: bbbp
pool: mean
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro"}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| B | 42 | 0.4745 | 0.3938 | 0.4973 | 19.569 | 52009.0 | 59.6 |
| B | 123 | 0.4236 | 0.3785 | 0.5163 | 19.0264 | 52009.0 | 68.4 |
| B | 2026 | 0.46 | 0.3891 | 0.4751 | 19.5653 | 52009.0 | 78.5 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name rel_mean --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

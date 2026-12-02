# backbone_basepair/sage_mean

RNA graph with backbone plus base-pair edges parsed from the supplied dot-bracket structure.

Model config:

```
arch: sage
cond: id
cond_where: both
edges: bbbp
pool: mean
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro"}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| B | 42 | 0.4429 | 0.3868 | 0.5014 | 19.2655 | 39721.0 | 46.5 |
| B | 123 | 0.4082 | 0.3812 | 0.5163 | 19.0805 | 39721.0 | 76.6 |
| B | 2026 | 0.4217 | 0.376 | 0.4856 | 19.4644 | 39721.0 | 98.6 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name sage_mean --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

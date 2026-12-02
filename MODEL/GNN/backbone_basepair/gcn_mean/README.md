# backbone_basepair/gcn_mean

RNA graph with backbone plus base-pair edges parsed from the supplied dot-bracket structure.

Model config:

```
arch: gcn
cond: id
cond_where: both
edges: bbbp
pool: mean
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro"}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| B | 42 | 0.4267 | 0.3769 | 0.5057 | 19.2147 | 27433.0 | 99.7 |
| B | 123 | 0.4216 | 0.3618 | 0.4636 | 20.0637 | 27433.0 | 64.2 |
| B | 2026 | 0.449 | 0.3798 | 0.4855 | 19.5634 | 27433.0 | 79.1 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name gcn_mean --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

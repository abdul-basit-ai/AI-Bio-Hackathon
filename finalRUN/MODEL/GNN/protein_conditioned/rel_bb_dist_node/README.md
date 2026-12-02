# protein_conditioned/rel_bb_dist_node

Backbone+base-pair (and backbone-only counterparts) relational GNN with different protein conditioning schemes.

Model config:

```
arch: rel
cond: dist
cond_where: node
edges: bb
pool: mean
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro"}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| A | 42 | 0.3888 | 0.3884 | 0.4703 | 20.1137 | 48953.0 | 139.4 |
| B | 42 | 0.3789 | 0.3661 | 0.4452 | 19.8998 | 48953.0 | 70.3 |
| B | 123 | 0.3727 | 0.3711 | 0.4372 | 20.1293 | 48953.0 | 50.3 |
| B | 2026 | 0.3682 | 0.3664 | 0.4311 | 20.4516 | 48953.0 | 54.4 |
| C_MS2 | 42 | 0.413 | 0.3973 | 0.5132 | 22.7369 | 48953.0 | 91.5 |
| C_PP7 | 42 | 0.3743 | 0.3648 | 0.4861 | 20.377 | 48953.0 | 52.2 |
| C_Qb | 42 | 0.4313 | 0.4141 | 0.4578 | 13.9992 | 48953.0 | 110.3 |
| D_MS2 | 42 | 0.3995 | 0.3903 | 0.4629 | 24.0993 | 48953.0 | 38.5 |
| D_PP7 | 42 | 0.3566 | 0.3503 | 0.4253 | 21.0887 | 48953.0 | 26.5 |
| D_Qb | 42 | 0.4117 | 0.4019 | 0.3851 | 14.8708 | 48953.0 | 95.4 |
| E | 42 | 0.3347 | 0.3243 | 0.3591 | 17.7454 | 48953.0 | 130.7 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name rel_bb_dist_node --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

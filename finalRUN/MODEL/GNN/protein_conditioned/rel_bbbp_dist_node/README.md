# protein_conditioned/rel_bbbp_dist_node

Backbone+base-pair (and backbone-only counterparts) relational GNN with different protein conditioning schemes.

Model config:

```
arch: rel
cond: dist
cond_where: node
edges: bbbp
pool: mean
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro"}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| A | 42 | 0.39 | 0.395 | 0.477 | 20.4352 | 48953.0 | 66.8 |
| B | 42 | 0.4336 | 0.4042 | 0.4804 | 19.7843 | 48953.0 | 145.7 |
| B | 123 | 0.4098 | 0.3901 | 0.4625 | 19.9189 | 48953.0 | 139.3 |
| B | 2026 | 0.4022 | 0.3881 | 0.4645 | 19.9274 | 48953.0 | 99.3 |
| C_MS2 | 42 | 0.4082 | 0.4036 | 0.4674 | 23.5615 | 48953.0 | 59.2 |
| C_PP7 | 42 | 0.3902 | 0.3775 | 0.478 | 20.5284 | 48953.0 | 60.2 |
| C_Qb | 42 | 0.4358 | 0.4198 | 0.4686 | 14.2781 | 48953.0 | 126.2 |
| D_MS2 | 42 | 0.3865 | 0.3802 | 0.4536 | 23.6602 | 48953.0 | 40.4 |
| D_PP7 | 42 | 0.3499 | 0.3481 | 0.4153 | 21.2805 | 48953.0 | 26.5 |
| D_Qb | 42 | 0.4212 | 0.4069 | 0.3954 | 15.3324 | 48953.0 | 102.3 |
| E | 42 | 0.324 | 0.3186 | 0.3712 | 17.668 | 48953.0 | 98.6 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name rel_bbbp_dist_node --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

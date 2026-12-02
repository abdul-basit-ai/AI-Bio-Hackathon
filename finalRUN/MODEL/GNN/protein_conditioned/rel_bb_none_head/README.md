# protein_conditioned/rel_bb_none_head

Backbone+base-pair (and backbone-only counterparts) relational GNN with different protein conditioning schemes.

Model config:

```
arch: rel
cond: none
cond_where: head
edges: bb
pool: mean
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro"}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| A | 42 | 0.3755 | 0.3862 | 0.4211 | 20.8908 | 48889.0 | 104.9 |
| B | 42 | 0.3837 | 0.3807 | 0.43 | 20.2968 | 48889.0 | 99.7 |
| B | 123 | 0.3787 | 0.376 | 0.429 | 20.141 | 48889.0 | 93.1 |
| B | 2026 | 0.381 | 0.3794 | 0.4032 | 20.7411 | 48889.0 | 54.0 |
| C_MS2 | 42 | 0.3989 | 0.3917 | 0.4539 | 23.743 | 48889.0 | 94.5 |
| C_PP7 | 42 | 0.3906 | 0.3781 | 0.4153 | 21.6851 | 48889.0 | 54.4 |
| C_Qb | 42 | 0.3717 | 0.3824 | 0.438 | 14.0134 | 48889.0 | 81.1 |
| D_MS2 | 42 | 0.3971 | 0.3908 | 0.4538 | 23.7139 | 48889.0 | 91.9 |
| D_PP7 | 42 | 0.3733 | 0.364 | 0.4037 | 21.5028 | 48889.0 | 42.9 |
| D_Qb | 42 | 0.3589 | 0.3696 | 0.406 | 14.2509 | 48889.0 | 49.5 |
| E | 42 | 0.3429 | 0.347 | 0.3886 | 17.2561 | 48889.0 | 104.3 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name rel_bb_none_head --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

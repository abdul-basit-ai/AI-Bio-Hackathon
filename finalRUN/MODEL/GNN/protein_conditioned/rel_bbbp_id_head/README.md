# protein_conditioned/rel_bbbp_id_head

Backbone+base-pair (and backbone-only counterparts) relational GNN with different protein conditioning schemes.

Model config:

```
arch: rel
cond: id
cond_where: head
edges: bbbp
pool: mean
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro"}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| A | 42 | 0.4725 | 0.4292 | 0.4919 | 19.9412 | 50985.0 | 133.9 |
| B | 42 | 0.497 | 0.4133 | 0.4915 | 19.6421 | 50985.0 | 127.8 |
| B | 123 | 0.4426 | 0.3889 | 0.4942 | 19.4864 | 50985.0 | 103.5 |
| B | 2026 | 0.4566 | 0.3986 | 0.5117 | 19.3135 | 50985.0 | 145.1 |
| C_MS2 | 42 | 0.4498 | 0.4248 | 0.5303 | 22.4332 | 50985.0 | 68.0 |
| C_PP7 | 42 | 0.4908 | 0.3931 | 0.5064 | 20.2487 | 50985.0 | 84.5 |
| C_Qb | 42 | 0.4758 | 0.4176 | 0.4436 | 14.2584 | 50985.0 | 98.9 |
| D_MS2 | 42 | 0.4522 | 0.4348 | 0.4824 | 23.4116 | 50985.0 | 98.3 |
| D_PP7 | 42 | 0.4642 | 0.3768 | 0.4743 | 20.5964 | 50985.0 | 70.6 |
| D_Qb | 42 | 0.4536 | 0.3884 | 0.4171 | 15.0894 | 50985.0 | 85.4 |
| E | 42 | 0.3987 | 0.3163 | 0.4398 | 17.2871 | 50985.0 | 156.5 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name rel_bbbp_id_head --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

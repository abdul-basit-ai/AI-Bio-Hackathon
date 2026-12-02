# protein_conditioned/rel_bb_id_head

Backbone+base-pair (and backbone-only counterparts) relational GNN with different protein conditioning schemes.

Model config:

```
arch: rel
cond: id
cond_where: head
edges: bb
pool: mean
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro"}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| A | 42 | 0.4478 | 0.4075 | 0.4954 | 19.8941 | 50985.0 | 136.1 |
| B | 42 | 0.465 | 0.3972 | 0.5045 | 19.3644 | 50985.0 | 138.3 |
| B | 123 | 0.4218 | 0.3696 | 0.5124 | 19.5058 | 50985.0 | 95.2 |
| B | 2026 | 0.4336 | 0.3805 | 0.5007 | 19.2863 | 50985.0 | 69.4 |
| C_MS2 | 42 | 0.4454 | 0.4249 | 0.5243 | 22.5248 | 50985.0 | 152.8 |
| C_PP7 | 42 | 0.4746 | 0.3913 | 0.5314 | 19.8434 | 50985.0 | 158.7 |
| C_Qb | 42 | 0.4395 | 0.3941 | 0.4581 | 14.0697 | 50985.0 | 143.5 |
| D_MS2 | 42 | 0.415 | 0.4055 | 0.5004 | 22.9754 | 50985.0 | 74.0 |
| D_PP7 | 42 | 0.4623 | 0.377 | 0.487 | 20.4855 | 50985.0 | 108.4 |
| D_Qb | 42 | 0.3947 | 0.3654 | 0.4485 | 13.9613 | 50985.0 | 58.3 |
| E | 42 | 0.4093 | 0.3467 | 0.419 | 17.4385 | 50985.0 | 127.0 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name rel_bb_id_head --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

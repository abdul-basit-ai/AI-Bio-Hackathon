# protein_conditioned/rel_bbbp_none_head

Backbone+base-pair (and backbone-only counterparts) relational GNN with different protein conditioning schemes.

Model config:

```
arch: rel
cond: none
cond_where: head
edges: bbbp
pool: mean
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro"}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| A | 42 | 0.3852 | 0.3958 | 0.4185 | 21.2346 | 48889.0 | 95.3 |
| B | 42 | 0.3767 | 0.3753 | 0.4104 | 20.3329 | 48889.0 | 84.7 |
| B | 123 | 0.3718 | 0.3723 | 0.4214 | 20.161 | 48889.0 | 56.9 |
| B | 2026 | 0.3932 | 0.392 | 0.4271 | 20.1902 | 48889.0 | 128.3 |
| C_MS2 | 42 | 0.4119 | 0.4091 | 0.4584 | 23.6664 | 48889.0 | 91.3 |
| C_PP7 | 42 | 0.3907 | 0.3829 | 0.4242 | 21.5328 | 48889.0 | 48.4 |
| C_Qb | 42 | 0.3685 | 0.3795 | 0.4568 | 13.9957 | 48889.0 | 61.6 |
| D_MS2 | 42 | 0.4121 | 0.4062 | 0.4416 | 23.7888 | 48889.0 | 62.6 |
| D_PP7 | 42 | 0.3875 | 0.3783 | 0.4278 | 21.1097 | 48889.0 | 70.1 |
| D_Qb | 42 | 0.3584 | 0.3717 | 0.3964 | 14.5639 | 48889.0 | 45.8 |
| E | 42 | 0.3136 | 0.3186 | 0.3502 | 17.6858 | 48889.0 | 144.4 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name rel_bbbp_none_head --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

# protein_holdout_proxy/aacomp_scal



Model config:

```
arch: rel
cond: aa
cond_where: head
dropout: 0.2
edges: bbbp
head_hidden: 256
hidden: 128
layers: 4
pool: mean
scalars: true
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro", "target": "rg"}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| Bproxy_MS2 | 42 | 0.3293 | 0.3293 | 0.4141 | 10.2674 | 247017.0 | 151.1 |
| Bproxy_MS2 | 123 | 0.3235 | 0.3235 | 0.4269 | 10.2884 | 247017.0 | 141.4 |
| Bproxy_MS2 | 2026 | 0.3031 | 0.3031 | 0.3685 | 10.2785 | 247017.0 | 100.2 |
| Bproxy_PP7 | 42 | 0.3475 | 0.3475 | 0.3576 | 20.5998 | 247017.0 | 84.8 |
| Bproxy_PP7 | 123 | 0.3176 | 0.3176 | 0.3153 | 20.6606 | 247017.0 | 133.5 |
| Bproxy_PP7 | 2026 | 0.2783 | 0.2783 | 0.2626 | 20.6561 | 247017.0 | 168.7 |
| Bproxy_Qb | 42 | 0.3851 | 0.3851 | 0.5018 | 33.7803 | 247017.0 | 93.4 |
| Bproxy_Qb | 123 | 0.4061 | 0.4061 | 0.4901 | 33.8091 | 247017.0 | 105.8 |
| Bproxy_Qb | 2026 | 0.3653 | 0.3653 | 0.4738 | 33.8043 | 247017.0 | 102.8 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name aacomp_scal --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

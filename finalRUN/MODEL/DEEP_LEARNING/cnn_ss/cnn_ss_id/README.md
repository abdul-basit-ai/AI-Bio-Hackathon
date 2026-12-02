# cnn_ss/cnn_ss_id

Sequence+structure (dot-bracket one-hot channels) residual CNN.

Model config:

```
cond: id
struct: true
type: cnn
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro"}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| A | 42 | 0.4442 | 0.406 | 0.4497 | 21.4677 | 103473.0 | 86.0 |
| B | 42 | 0.4358 | 0.3899 | 0.4739 | 19.7449 | 103473.0 | 57.3 |
| B | 123 | 0.4337 | 0.3737 | 0.4767 | 19.6942 | 103473.0 | 56.7 |
| B | 2026 | 0.4404 | 0.3782 | 0.4234 | 20.8563 | 103473.0 | 34.4 |
| C_MS2 | 42 | 0.3972 | 0.4048 | 0.5183 | 22.5344 | 103473.0 | 47.3 |
| C_PP7 | 42 | 0.4357 | 0.379 | 0.5061 | 20.1587 | 103473.0 | 52.1 |
| C_Qb | 42 | 0.4153 | 0.3877 | 0.4849 | 13.6231 | 103473.0 | 43.7 |
| D_MS2 | 42 | 0.3853 | 0.381 | 0.4436 | 23.7 | 103473.0 | 37.8 |
| D_PP7 | 42 | 0.4573 | 0.3839 | 0.4731 | 21.2173 | 103473.0 | 51.5 |
| D_Qb | 42 | 0.3999 | 0.3619 | 0.4283 | 14.0366 | 103473.0 | 31.6 |
| E | 42 | 0.3252 | 0.3046 | 0.4449 | 16.9301 | 103473.0 | 49.3 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name cnn_ss_id --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

# cnn_ss/cnn_ss_dist

Sequence+structure (dot-bracket one-hot channels) residual CNN.

Model config:

```
cond: dist
struct: true
type: cnn
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro"}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| A | 42 | 0.3738 | 0.3796 | 0.4196 | 21.0093 | 101505.0 | 56.0 |
| B | 42 | 0.3726 | 0.3699 | 0.432 | 20.1153 | 101505.0 | 67.8 |
| C_MS2 | 42 | 0.3797 | 0.3766 | 0.4571 | 23.5536 | 101505.0 | 30.9 |
| C_PP7 | 42 | 0.3633 | 0.3632 | 0.4298 | 21.1774 | 101505.0 | 34.9 |
| C_Qb | 42 | 0.351 | 0.3599 | 0.4436 | 14.0699 | 101505.0 | 35.4 |
| D_MS2 | 42 | 0.3683 | 0.3655 | 0.4172 | 24.0933 | 101505.0 | 21.7 |
| D_PP7 | 42 | 0.3794 | 0.3638 | 0.443 | 21.001 | 101505.0 | 37.3 |
| D_Qb | 42 | 0.358 | 0.3666 | 0.4271 | 14.0823 | 101505.0 | 27.2 |
| E | 42 | 0.3035 | 0.3123 | 0.3582 | 17.6118 | 101505.0 | 63.8 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name cnn_ss_dist --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

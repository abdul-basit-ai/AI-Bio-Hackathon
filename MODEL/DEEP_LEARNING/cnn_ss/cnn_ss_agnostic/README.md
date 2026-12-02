# cnn_ss/cnn_ss_agnostic

Sequence+structure (dot-bracket one-hot channels) residual CNN.

Model config:

```
cond: none
struct: true
type: cnn
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro"}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| A | 42 | 0.3747 | 0.379 | 0.3787 | 21.1311 | 101377.0 | 72.4 |
| B | 42 | 0.3674 | 0.3677 | 0.3794 | 20.7815 | 101377.0 | 25.4 |
| B | 123 | 0.3715 | 0.3684 | 0.4037 | 20.5073 | 101377.0 | 48.5 |
| B | 2026 | 0.364 | 0.3626 | 0.3828 | 20.8974 | 101377.0 | 54.6 |
| C_MS2 | 42 | 0.3748 | 0.369 | 0.4359 | 23.7996 | 101377.0 | 47.5 |
| C_PP7 | 42 | 0.3805 | 0.3743 | 0.398 | 21.4609 | 101377.0 | 44.5 |
| C_Qb | 42 | 0.3485 | 0.3604 | 0.4485 | 13.9441 | 101377.0 | 46.6 |
| D_MS2 | 42 | 0.3791 | 0.3723 | 0.4306 | 24.024 | 101377.0 | 38.1 |
| D_PP7 | 42 | 0.368 | 0.3638 | 0.3832 | 21.6409 | 101377.0 | 28.9 |
| D_Qb | 42 | 0.3519 | 0.3635 | 0.3974 | 14.6161 | 101377.0 | 24.0 |
| E | 42 | 0.3369 | 0.335 | 0.3125 | 18.0458 | 101377.0 | 111.0 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name cnn_ss_agnostic --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

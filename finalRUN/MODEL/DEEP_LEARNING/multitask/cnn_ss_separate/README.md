# multitask/cnn_ss_separate

Shared encoder with per-protein heads (multihead) versus fully separate per-protein models.

Model config:

```
cond: none
struct: true
type: cnn
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro"}; per_protein=True

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| A | 42 | 0.4144 | 0.4122 | 0.4418 | 20.6541 | 304131.0 | 61.9 |
| B | 42 | 0.4139 | 0.3779 | 0.4339 | 20.7489 | 304131.0 | 40.6 |
| B | 123 | 0.3662 | 0.3848 | 0.4215 | 20.4718 | 304131.0 | 30.6 |
| B | 2026 | 0.3971 | 0.3827 | 0.4876 | 19.8471 | 304131.0 | 26.8 |
| D_MS2 | 42 | 0.3993 | 0.4042 | 0.4123 | 24.6718 | 202754.0 | 29.2 |
| D_PP7 | 42 | 0.4281 | 0.3684 | 0.4462 | 21.2918 | 202754.0 | 20.8 |
| D_Qb | 42 | 0.4253 | 0.3838 | 0.4118 | 15.2966 | 202754.0 | 31.6 |
| E | 42 | 0.3351 | 0.3221 | 0.3353 | 17.8455 | 304131.0 | 49.6 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name cnn_ss_separate --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

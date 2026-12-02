# cnn_ss/cnn_ss_idhead

Sequence+structure (dot-bracket one-hot channels) residual CNN.

Model config:

```
cond: idhead
struct: true
type: cnn
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro"}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| B | 42 | 0.3828 | 0.3809 | 0.4821 | 20.2468 | 101635.0 | 28.4 |
| B | 123 | 0.4532 | 0.3799 | 0.4373 | 20.4993 | 101635.0 | 45.6 |
| B | 2026 | 0.3678 | 0.3785 | 0.4887 | 19.3941 | 101635.0 | 77.5 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name cnn_ss_idhead --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

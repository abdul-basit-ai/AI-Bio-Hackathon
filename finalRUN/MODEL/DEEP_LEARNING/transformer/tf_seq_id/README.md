# transformer/tf_seq_id

Small pre-norm Transformer encoder.

Model config:

```
cond: id
struct: false
type: transformer
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro"}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| A | 42 | 0.4463 | 0.3998 | 0.4598 | 20.3694 | 79537.0 | 136.5 |
| B | 42 | 0.4375 | 0.3716 | 0.4703 | 19.9859 | 79537.0 | 96.3 |
| B | 123 | 0.3996 | 0.3698 | 0.4604 | 20.0046 | 79537.0 | 159.2 |
| B | 2026 | 0.3677 | 0.3614 | 0.4971 | 19.5142 | 79537.0 | 67.6 |
| E | 42 | 0.3515 | 0.2959 | 0.3789 | 17.4772 | 79537.0 | 87.2 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name tf_seq_id --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

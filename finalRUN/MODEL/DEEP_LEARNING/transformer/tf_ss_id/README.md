# transformer/tf_ss_id

Small pre-norm Transformer encoder.

Model config:

```
cond: id
struct: true
type: transformer
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro"}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| B | 42 | 0.4275 | 0.3702 | 0.4639 | 19.9907 | 79729.0 | 55.7 |
| B | 123 | 0.4444 | 0.3801 | 0.4786 | 19.9421 | 79729.0 | 118.7 |
| B | 2026 | 0.4145 | 0.3787 | 0.5074 | 19.531 | 79729.0 | 73.8 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name tf_ss_id --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

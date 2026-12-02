# ensemble_diversity/cnn_ss_id_rg_scal



Model config:

```
cond: id
scalars: true
struct: true
type: cnn
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro", "target": "rg"}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| B | 42 | 0.4755 | 0.4 | 0.4019 | 20.9756 | 104113.0 | 14.6 |
| B | 123 | 0.4861 | 0.4033 | 0.3882 | 21.839 | 104113.0 | 14.5 |
| B | 2026 | 0.4597 | 0.3871 | 0.3775 | 21.6624 | 104113.0 | 15.0 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name cnn_ss_id_rg_scal --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

# hybrid_omni/omni_b10_pre



Model config:

```
arch: rel
cond: id
cond_where: head
dropout: 0.2
edges: bbbp
feat_dim: 9216
head_hidden: 256
hidden: 128
hybrid: pre
layers: 4
pool: mean
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro", "target": "rg"}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| B | 42 | 0.3467 | 0.3074 | 0.1416 | 23.1086 | 1217201.0 | 55.3 |
| B | 123 | 0.3565 | 0.3056 | 0.1486 | 22.8 | 1217201.0 | 24.8 |
| B | 2026 | 0.3842 | 0.3269 | 0.3238 | 21.7032 | 1217201.0 | 55.3 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name omni_b10_pre --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

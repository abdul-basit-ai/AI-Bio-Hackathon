# hybrid_omni/omni_b10_concat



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
hybrid: concat
layers: 4
pool: mean
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro", "target": "rg"}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| B | 42 | 0.4733 | 0.395 | 0.4557 | 20.5993 | 1474634.0 | 73.9 |
| B | 123 | 0.4997 | 0.4172 | 0.4472 | 20.7891 | 1474634.0 | 148.1 |
| B | 2026 | 0.4706 | 0.4018 | 0.4262 | 20.6728 | 1474634.0 | 80.9 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name omni_b10_concat --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

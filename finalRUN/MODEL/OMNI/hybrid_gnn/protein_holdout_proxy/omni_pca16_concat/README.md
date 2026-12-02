# hybrid_omni_proxy/omni_pca16_concat



Model config:

```
arch: rel
cond: none
cond_where: head
dropout: 0.2
edges: bbbp
feat_dim: 9216
head_hidden: 256
hidden: 128
hybrid: concat
layers: 4
pca: 16
pool: mean
scalars: true
use_id: false
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro", "target": "rg"}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| Bproxy_MS2 | 42 | 0.3133 | 0.3133 | 0.4237 | 10.3233 | 294218.0 | 111.0 |
| Bproxy_MS2 | 123 | 0.2925 | 0.2925 | 0.4182 | 10.2785 | 294218.0 | 87.7 |
| Bproxy_MS2 | 2026 | 0.2959 | 0.2959 | 0.3871 | 10.3188 | 294218.0 | 108.0 |
| Bproxy_PP7 | 42 | 0.3519 | 0.3519 | 0.4355 | 20.64 | 294218.0 | 58.7 |
| Bproxy_PP7 | 123 | 0.3433 | 0.3433 | 0.4318 | 20.6313 | 294218.0 | 81.6 |
| Bproxy_PP7 | 2026 | 0.3337 | 0.3337 | 0.434 | 20.643 | 294218.0 | 106.9 |
| Bproxy_Qb | 42 | 0.3523 | 0.3523 | 0.4865 | 33.7892 | 294218.0 | 97.4 |
| Bproxy_Qb | 123 | 0.385 | 0.385 | 0.4611 | 33.8942 | 294218.0 | 41.5 |
| Bproxy_Qb | 2026 | 0.3409 | 0.3409 | 0.4616 | 33.8417 | 294218.0 | 72.5 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name omni_pca16_concat --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

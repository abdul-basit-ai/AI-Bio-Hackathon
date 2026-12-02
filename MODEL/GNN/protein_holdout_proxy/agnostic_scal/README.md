# protein_holdout_proxy/agnostic_scal



Model config:

```
arch: rel
cond: none
cond_where: head
dropout: 0.2
edges: bbbp
head_hidden: 256
hidden: 128
layers: 4
pool: mean
scalars: true
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro", "target": "rg"}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| Binprot_MS2 | 42 | 0.4037 | 0.4037 | 0.4481 | 8.5789 | 242585.0 | 43.0 |
| Binprot_MS2 | 123 | 0.403 | 0.403 | 0.4364 | 8.7029 | 242585.0 | 40.9 |
| Binprot_MS2 | 2026 | 0.3964 | 0.3964 | 0.408 | 9.1763 | 242585.0 | 31.4 |
| Binprot_PP7 | 42 | 0.4896 | 0.4896 | 0.463 | 18.1839 | 242585.0 | 46.0 |
| Binprot_PP7 | 123 | 0.4764 | 0.4764 | 0.4424 | 18.2728 | 242585.0 | 48.5 |
| Binprot_PP7 | 2026 | 0.486 | 0.486 | 0.4498 | 18.0625 | 242585.0 | 36.7 |
| Binprot_Qb | 42 | 0.4226 | 0.4226 | 0.4197 | 29.8862 | 242585.0 | 47.2 |
| Binprot_Qb | 123 | 0.4329 | 0.4329 | 0.4519 | 29.1941 | 242585.0 | 37.8 |
| Binprot_Qb | 2026 | 0.4148 | 0.4148 | 0.4481 | 29.4667 | 242585.0 | 16.7 |
| Bproxy_MS2 | 42 | 0.3332 | 0.3332 | 0.406 | 10.2848 | 242585.0 | 98.9 |
| Bproxy_MS2 | 123 | 0.3428 | 0.3428 | 0.4168 | 10.2672 | 242585.0 | 89.8 |
| Bproxy_MS2 | 2026 | 0.3164 | 0.3164 | 0.4068 | 10.306 | 242585.0 | 73.9 |
| Bproxy_PP7 | 42 | 0.3539 | 0.3539 | 0.3732 | 20.5936 | 242585.0 | 85.9 |
| Bproxy_PP7 | 123 | 0.3339 | 0.3339 | 0.3731 | 20.6291 | 242585.0 | 97.4 |
| Bproxy_PP7 | 2026 | 0.3093 | 0.3093 | 0.2958 | 20.6351 | 242585.0 | 83.5 |
| Bproxy_Qb | 42 | 0.3821 | 0.3821 | 0.4819 | 33.8414 | 242585.0 | 84.3 |
| Bproxy_Qb | 123 | 0.3992 | 0.3992 | 0.4897 | 33.8729 | 242585.0 | 67.2 |
| Bproxy_Qb | 2026 | 0.383 | 0.383 | 0.5025 | 33.7148 | 242585.0 | 88.1 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name agnostic_scal --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

# hybrid_omni_proxy/omni_prot_concat



Model config:

```
arch: rel
cond: none
cond_where: head
dropout: 0.2
edges: bbbp
feat_dim: 3072
head_hidden: 256
hidden: 128
hybrid: concat
layers: 4
pool: mean
scalars: true
use_id: false
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro", "target": "rg"}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| Bproxy_MS2 | 42 | 0.3439 | 0.3439 | 0.3925 | 10.4885 | 685386.0 | 106.1 |
| Bproxy_MS2 | 123 | 0.3631 | 0.3631 | 0.409 | 10.456 | 685386.0 | 110.5 |
| Bproxy_MS2 | 2026 | 0.3585 | 0.3585 | 0.4126 | 10.251 | 685386.0 | 113.5 |
| Bproxy_PP7 | 42 | 0.3341 | 0.3341 | 0.374 | 20.3428 | 685386.0 | 69.7 |
| Bproxy_PP7 | 123 | 0.3369 | 0.3369 | 0.3708 | 20.2037 | 685386.0 | 67.6 |
| Bproxy_PP7 | 2026 | 0.3195 | 0.3195 | 0.3641 | 20.2743 | 685386.0 | 67.9 |
| Bproxy_Qb | 42 | 0.0092 | 0.0092 | -0.0162 | 35.5039 | 685386.0 | 107.9 |
| Bproxy_Qb | 123 | 0.3964 | 0.3964 | 0.4555 | 34.1229 | 685386.0 | 63.8 |
| Bproxy_Qb | 2026 | 0.0666 | 0.0666 | 0.0487 | 35.3951 | 685386.0 | 125.4 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name omni_prot_concat --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

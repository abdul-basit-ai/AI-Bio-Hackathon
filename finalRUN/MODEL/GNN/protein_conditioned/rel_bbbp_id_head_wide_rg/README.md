# protein_conditioned/rel_bbbp_id_head_wide_rg

Backbone+base-pair (and backbone-only counterparts) relational GNN with different protein conditioning schemes.

Model config:

```
arch: rel
cond: id
cond_where: head
dropout: 0.3
edges: bbbp
head_hidden: 256
hidden: 192
layers: 5
pool: mean
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro", "target": "rg"}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| B | 42 | 0.5103 | 0.4286 | 0.4897 | 19.8975 | 630505.0 | 166.7 |
| B | 123 | 0.5143 | 0.4352 | 0.4887 | 19.7882 | 630505.0 | 148.1 |
| B | 2026 | 0.5362 | 0.4536 | 0.5037 | 19.5187 | 630505.0 | 132.8 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name rel_bbbp_id_head_wide_rg --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

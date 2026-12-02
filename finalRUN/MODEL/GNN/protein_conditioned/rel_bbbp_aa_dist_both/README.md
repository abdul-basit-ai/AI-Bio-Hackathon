# protein_conditioned/rel_bbbp_aa_dist_both

Backbone+base-pair (and backbone-only counterparts) relational GNN with different protein conditioning schemes.

Model config:

```
arch: rel
cond: aa+dist
cond_where: both
edges: bbbp
pool: mean
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro"}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| B | 42 | 0.4761 | 0.403 | 0.5087 | 19.4637 | 52489.0 | 92.3 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name rel_bbbp_aa_dist_both --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

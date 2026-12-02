# protein_conditioned/rel_bbbp_id_head_big

Backbone+base-pair (and backbone-only counterparts) relational GNN with different protein conditioning schemes.

Model config:

```
arch: rel
cond: id
cond_where: head
dropout: 0.2
edges: bbbp
head_hidden: 256
hidden: 128
layers: 4
pool: mean
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro"}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| A | 42 | 0.4765 | 0.434 | 0.5157 | 19.5777 | 245449.0 | 131.6 |
| B | 42 | 0.4652 | 0.3963 | 0.4943 | 19.4566 | 245449.0 | 172.1 |
| B | 123 | 0.4426 | 0.392 | 0.5306 | 18.9555 | 245449.0 | 84.8 |
| B | 2026 | 0.4931 | 0.4043 | 0.5026 | 19.3826 | 245449.0 | 193.6 |
| D_MS2 | 42 | 0.4431 | 0.4283 | 0.4818 | 23.3508 | 245449.0 | 58.6 |
| D_PP7 | 42 | 0.4838 | 0.3748 | 0.477 | 20.7512 | 245449.0 | 68.3 |
| D_Qb | 42 | 0.4462 | 0.4057 | 0.4082 | 14.9394 | 245449.0 | 70.2 |
| E | 42 | 0.3924 | 0.3392 | 0.4204 | 17.225 | 245449.0 | 92.0 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name rel_bbbp_id_head_big --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

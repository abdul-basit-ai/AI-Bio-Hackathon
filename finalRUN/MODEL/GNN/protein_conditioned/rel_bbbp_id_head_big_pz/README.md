# protein_conditioned/rel_bbbp_id_head_big_pz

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

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro", "target": "pz"}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| B | 42 | 0.3624 | 0.3795 | 0.5194 | 18.9929 | 245449.0 | 60.1 |
| B | 123 | 0.4721 | 0.4083 | 0.5192 | 19.2594 | 245449.0 | 141.3 |
| B | 2026 | 0.4893 | 0.4055 | 0.4965 | 19.6322 | 245449.0 | 125.4 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name rel_bbbp_id_head_big_pz --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

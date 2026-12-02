# protein_conditioned/rel_bbbp_id_head_big_rg_swa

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

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 40, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro", "target": "rg", "swa": 0.5}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| B | 42 | 0.5032 | 0.4299 | 0.4926 | 19.7467 | 245449.0 | 85.7 |
| B | 123 | 0.5162 | 0.4364 | 0.5162 | 19.3428 | 245449.0 | 118.2 |
| B | 2026 | 0.5175 | 0.4434 | 0.4878 | 19.814 | 245449.0 | 11609.2 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name rel_bbbp_id_head_big_rg_swa --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

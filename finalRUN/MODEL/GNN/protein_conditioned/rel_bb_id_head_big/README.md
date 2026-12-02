# protein_conditioned/rel_bb_id_head_big

Backbone+base-pair (and backbone-only counterparts) relational GNN with different protein conditioning schemes.

Model config:

```
arch: rel
cond: id
cond_where: head
dropout: 0.2
edges: bb
head_hidden: 256
hidden: 128
layers: 4
pool: mean
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro"}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| B | 42 | 0.4041 | 0.3538 | 0.4816 | 19.8793 | 245449.0 | 90.3 |
| B | 123 | 0.4218 | 0.3698 | 0.4941 | 19.535 | 245449.0 | 117.8 |
| B | 2026 | 0.4584 | 0.3847 | 0.5292 | 18.9335 | 245449.0 | 187.8 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name rel_bb_id_head_big --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

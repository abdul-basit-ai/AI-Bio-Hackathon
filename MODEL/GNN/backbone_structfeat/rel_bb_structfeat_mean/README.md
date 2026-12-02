# backbone_structfeat/rel_bb_structfeat_mean

Backbone edges (or backbone+base-pair) with an additional per-node paired/unpaired structure feature. Not capacity-matched to the main ablation; used to test whether the structure information can enter as a node feature instead of as edges.

Model config:

```
arch: rel
cond: id
cond_where: both
edges: bb
pool: mean
struct_feat: true
```

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro"}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| B | 42 | 0.4609 | 0.3879 | 0.499 | 19.4837 | 52281.0 | 84.1 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name rel_bb_structfeat_mean --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

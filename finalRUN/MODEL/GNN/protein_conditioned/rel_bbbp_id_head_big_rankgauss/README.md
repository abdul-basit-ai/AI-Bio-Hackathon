# protein_conditioned/rel_bbbp_id_head_big_rankgauss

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

Training: {"lr": 0.002, "wd": 0.01, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro", "target": "rg"}; per_protein=False

| split | seed | val spearman (pooled) | val macro spearman | val pearson | val rmse | params | train s |
|---|---|---|---|---|---|---|---|
| A | 42 | 0.5237 | 0.4778 | 0.5301 | 19.6232 | 245449.0 | 144.4 |
| A | 123 | 0.5125 | 0.4731 | 0.5082 | 19.9694 | 245449.0 | 165.1 |
| A | 2026 | 0.5206 | 0.4736 | 0.5332 | 20.0372 | 245449.0 | 153.3 |
| B | 42 | 0.515 | 0.4406 | 0.4925 | 19.6685 | 245449.0 | 94.1 |
| B | 123 | 0.5225 | 0.4491 | 0.4904 | 19.7327 | 245449.0 | 99.2 |
| B | 2026 | 0.5271 | 0.4383 | 0.4984 | 19.9721 | 245449.0 | 103.3 |
| C_MS2 | 42 | 0.4811 | 0.4608 | 0.4949 | 23.7084 | 245449.0 | 80.8 |
| C_MS2 | 123 | 0.4987 | 0.4767 | 0.5063 | 23.2798 | 245449.0 | 73.1 |
| C_MS2 | 2026 | 0.5024 | 0.479 | 0.5315 | 23.1779 | 245449.0 | 86.5 |
| C_PP7 | 42 | 0.5217 | 0.4232 | 0.5318 | 20.0673 | 245449.0 | 116.8 |
| C_PP7 | 123 | 0.5163 | 0.4281 | 0.5012 | 20.5284 | 245449.0 | 103.2 |
| C_PP7 | 2026 | 0.5085 | 0.4222 | 0.4827 | 20.8581 | 245449.0 | 64.5 |
| C_Qb | 42 | 0.5056 | 0.4613 | 0.4735 | 14.1488 | 245449.0 | 130.7 |
| C_Qb | 123 | 0.5121 | 0.4667 | 0.4887 | 13.8932 | 245449.0 | 138.5 |
| C_Qb | 2026 | 0.5004 | 0.4582 | 0.4696 | 13.9952 | 245449.0 | 98.8 |
| D_MS2 | 42 | 0.4763 | 0.4551 | 0.5103 | 23.1586 | 245449.0 | 74.8 |
| D_MS2 | 123 | 0.4819 | 0.4701 | 0.4813 | 23.8468 | 245449.0 | 46.4 |
| D_MS2 | 2026 | 0.453 | 0.4415 | 0.4699 | 24.001 | 245449.0 | 51.3 |
| D_PP7 | 42 | 0.5064 | 0.4131 | 0.5039 | 20.7702 | 245449.0 | 70.4 |
| D_PP7 | 123 | 0.5097 | 0.4178 | 0.527 | 20.8273 | 245449.0 | 88.1 |
| D_PP7 | 2026 | 0.5052 | 0.4219 | 0.4715 | 21.0512 | 245449.0 | 68.2 |
| D_Qb | 42 | 0.4932 | 0.4454 | 0.4486 | 14.3777 | 245449.0 | 73.4 |
| D_Qb | 123 | 0.4999 | 0.4524 | 0.4651 | 13.9198 | 245449.0 | 106.1 |
| D_Qb | 2026 | 0.4821 | 0.4369 | 0.4562 | 14.3631 | 245449.0 | 11556.5 |
| E | 42 | 0.4384 | 0.3523 | 0.4114 | 18.4453 | 245449.0 | 114.4 |
| E | 123 | 0.43 | 0.3642 | 0.3427 | 18.399 | 245449.0 | 176.7 |
| E | 2026 | 0.4192 | 0.3424 | 0.4029 | 17.5283 | 245449.0 | 130.2 |

Reproduce (per split and seed):

```
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python /home/ec2-user/SageMaker/finalRUN/MODEL/GNN/sweep.py --name rel_bbbp_id_head_big_rankgauss --split B --seed 42 --force
```

Each `<split>_seed<seed>/` folder contains config.yaml, results/metrics.json, predictions_val.csv, training_log.csv, artifacts_manifest.json, repro.sh and the checkpoint.

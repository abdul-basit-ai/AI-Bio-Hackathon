# Locked GNN configuration (selected on split B validation only)

Selected recipe: `ensemble_diversity/sage_big_rg_scal`, the best single-architecture recipe by B val macro Spearman (0.4581 +- 0.0029, 3 seeds; next best gat 0.4516, rel 0.4511, gine 0.4386, per the ensemble_diversity comparison in FINDINGS.md). The difference between the top three single recipes is within seed noise, so this lock is a selection by point estimate, not a significant win.

Architecture: dense GraphSAGE (self + mean of neighbours) on the RNA graph, nodes = nucleotides (learned nucleotide + position embeddings), backbone edges plus base-pair edges from the supplied dot-bracket structure; hidden 128, 4 residual blocks with LayerNorm and GELU, dropout 0.2, mean pooling; head MLP 256 with the 16-d protein-id embedding and 5 row scalars (mfe, edit distance to the PP7, MS2 and Qb wild types, own-WT distance; standardised on train rows only) concatenated after pooling. 
Target: per-protein rank-gauss from train rows only, Huber (delta 1), predictions mapped back to the rscore scale through train quantiles. AdamW lr 2e-3, weight decay 1e-2, batch 128, OneCycle, 60 epochs max, patience 12 on val macro Spearman, gradient clip 1.0. Seeds 42, 123, 2026.

Protein handling: id embedding (familiar proteins). For C and D the held-out protein is absent from training and from validation, so the validation numbers below measure new-RNA generalisation for seen proteins only; an unseen-protein deployment should use the protein-agnostic variant (`protein_holdout_proxy/agnostic_scal`, mean held-out Spearman 0.350 in the Bproxy study).

Reproduction (one split, one seed; repeat for all splits B A E D_PP7 D_MS2 D_Qb C_PP7 C_MS2 C_Qb and seeds 42 123 2026):

```
cd /home/ec2-user/SageMaker/finalRUN
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python MODEL/GNN/sweep.py --name sage_big_rg_scal --split B --seed 42 --force
```

The exact configuration is defined in `MODEL/GNN/configs.py` (`GS` with `arch=sage`, `RG` target). Run outputs: `MODEL/GNN/ensemble_diversity/sage_big_rg_scal/<split>_seed<seed>/`, S3 under `finalRUN/MODEL/GNN/ensemble_diversity/sage_big_rg_scal/`.

Validation results (mean +- sd over seeds 42/123/2026; macro / pooled Spearman):

| split | macro | pooled |
|---|---|---|
| B | 0.4581 +- 0.0029 | 0.5358 +- 0.0056 |
| A | 0.4734 +- 0.0044 | 0.5308 +- 0.0039 |
| E | 0.3711 +- 0.0051 | 0.4531 +- 0.0014 |
| D_PP7 | 0.4221 +- 0.0107 | 0.5142 +- 0.0080 |
| D_MS2 | 0.4667 +- 0.0049 | 0.4901 +- 0.0050 |
| D_Qb | 0.4508 +- 0.0071 | 0.5004 +- 0.0057 |
| C_PP7 | 0.4427 +- 0.0089 | 0.5325 +- 0.0119 |
| C_MS2 | 0.4869 +- 0.0068 | 0.5112 +- 0.0046 |
| C_Qb | 0.4679 +- 0.0071 | 0.5125 +- 0.0029 |

Test partitions were not touched. These are validation numbers and are not final test performance.


Note (2026-12-02): this recipe was later evaluated once on test under `MODEL/RESULTS/final_evaluation_manifest.json`; the test numbers are in `MODEL/RESULTS/FINAL_RESEARCH_REPORT.md`. Numbers above are validation only.

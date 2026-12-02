# RNA graph neural networks (family GNN)

## What we did and why

- We wanted to know if a model that sees the RNA as a graph (nucleotides as nodes, chain edges and base-pair edges from the dot-bracket) beats sequence-only models.
- We built a ladder: backbone only, then base-pair edges, then protein conditioning, then a rank-gauss target, then row scalars, then ensembles.
- We also tested protein-agnostic models for unseen proteins (splits C and D), and hybrids with frozen Omni / CORAL features.
- Headline: the plain GNNs sit at 0.33 to 0.41 macro Spearman (VAL, split B). The rank-gauss target gave the largest gain (about +0.045). The locked model `sage_big_rg_scal` reaches 0.458 VAL and 0.397 TEST macro Spearman on B (3 seeds).
- Frozen pretrained features hurt. Top-binder fixes did not work.

Metric everywhere: macro Spearman (mean of the per-protein Spearman). VAL = validation, TEST = locked test. Seeds 42, 123, 2026 unless stated. Differences below about 0.01 are seed noise.

## Models we tried and results

Split B, macro Spearman. VAL = validation, TEST = locked test. "n/a" = not run or not recorded here. Source: `FINDINGS.md`, `LOCKED_CONFIG.md`, `GNN_ARCHITECTURE_DETAILED.md`.

| group / name | idea and key setting | seeds | VAL B | TEST B |
|---|---|---|---|---|
| `backbone_only/*` (six archs: gcn, sage, gat, gin, rel, gine) | chain edges only, mean pool, id embedding at node+head | 3 | 0.370 to 0.384 (rel best) | n/a |
| `backbone_only/rel_noedges_mean` | no edges at all (control) | 1 | 0.333 | n/a |
| `backbone_basepair/*` | chain plus base-pair edges, same six archs | 3 | 0.373 to 0.387 (rel best) | n/a |
| `protein_conditioned/rel_bbbp_none_*` | rel, no protein info | 3 | 0.380 | n/a |
| `rel_bbbp_id_head` | rel, protein id at head | 3 | 0.400 +- 0.012 (ens 0.412) | n/a |
| `..._big` | hidden 128, 4 layers, head 256, dropout 0.2, z target | 3 | 0.3975 +- 0.0062 | n/a |
| `..._big_pz` | per-protein z target | 3 | 0.3978 +- 0.0159 | n/a |
| `..._big_rankgauss` | rank-gauss + Huber | 3 | 0.4427 +- 0.0057 (ens 0.452) | n/a |
| `..._big_rg_mse` | rank-gauss + MSE | 3 | 0.4391 +- 0.0039 | n/a |
| `..._big_rg_rank` | rank-gauss + pairwise rank loss | 3 | 0.4417 +- 0.0040 | n/a |
| `..._big_rg_scal` (rel) | rank-gauss + 5 row scalars | 3 | 0.4511 +- 0.0017 (ens 0.4649) | n/a |
| `..._wide_rg` / `_rg_swa` | wider (192, 5 layers, dropout 0.3) / weight averaging | 3 | 0.4391 / 0.4366 | n/a |
| `ensemble_diversity/{gine,gat,sage}_big_rg_scal` | same recipe, other layer types | 3 each | 0.4386 / 0.4516 / 0.4581 | n/a |
| **`sage_big_rg_scal` (LOCKED)** | GraphSAGE, rank-gauss, 5 scalars | 3 | **0.4581 +- 0.0029** | **0.397 +- 0.012** (seed mean pred 0.407, CI 0.367 to 0.448) |
| locked, 3-seed ensemble | mean of 3 seeds | 3 | 0.4670 (CI 0.429 to 0.502) | n/a |
| 4 GNNs ensemble (12 models) | 4 archs x 3 seeds | 3 each | 0.4696 | 0.418 (CI 0.378 to 0.458) |
| `MODEL/OMNI/hybrid_gnn` | GNN + frozen Omni vector, concat / gated | 3 | 0.4047 / 0.4095 (GNN alone 0.4427) | n/a |
| `MODEL/CORAL/hybrid_gnn` | GNN + frozen CORAL vector, concat / gated | 3 | 0.3476 / 0.3476 | n/a |
| `top_tail/rel_tailw` | tail-weighted loss (top-binder fix) | 3 | 0.4326 (top-10% recall 0.292 vs 0.267) | n/a |

Pooling variants (`rel_sum`, `rel_max`, `rel_meanmax`, `rel_attn`; seed 42) and `backbone_structfeat/*` are in `FINDINGS.md`. `top_tail/{rel_aux,rel_stage2}` gave no fix.

Notes:
- Protein input: the ladder and locked model use a protein-id embedding (one model for all three proteins). Agnostic models and the `none` conditioning use no protein input.
- Pooled Spearman (VAL) for the locked model: 0.5358 +- 0.0056.
- Locked recipe TEST on other splits (single-seed means): A 0.441, E 0.392. VAL on other splits (macro): A 0.4734, E 0.3711, D_PP7 0.4221, D_MS2 0.4667, D_Qb 0.4508, C_PP7 0.4427, C_MS2 0.4869, C_Qb 0.4679. C and D VAL only contain the two seen proteins, so they do not measure unseen-protein transfer.
- Unseen protein: leave-one-protein-out proxy on B (VAL, mean of PP7/MS2/Qb): agnostic + scalars 0.350 (0.332 / 0.331 / 0.388); + AA composition 0.340; + Omni protein-mean token 0.281 (Qb collapses); + Omni PCA-16 0.334; in-protein reference 0.436. Protein-agnostic C/D model (`agnostic_rg_unseen_pooled`) on TEST: C 0.361, D 0.323.
- So what: structure helps little; the target transform helps most; ensembling adds a bit; the VAL to TEST gap on B is about 0.06.

![Model comparison on the locked TEST partitions](../RESULTS/figures/fig03_model_comparison_test.png)

Figure: locked GNN and the GNN ensemble against other model families on TEST (A, B, E, and C/D).

![Per-protein rank-gauss target transform](architecture_figures/gnn_target_transform.png)

Figure: the rank-gauss target, the step that gave the largest gain (about +0.045 VAL).

![Locked GraphSAGE architecture](architecture_figures/gnn_architecture_detailed.png)

Figure: data flow of the locked `sage_big_rg_scal` model with tensor shapes.

![Message passing worked example](architecture_figures/gnn_message_passing_example.png)

Figure: message passing on one worked RNA example.

## Model by model

**Ladder: backbone only / backbone+base-pair**
- Input: RNA graph (nucleotide + position embeddings; chain edges, plus base-pair edges from dot-bracket). Protein: id embedding at node and head (`id/both`). Output: one score per RNA-protein row.
- Architecture (defaults in `models_gnn.py`): hidden 64, 3 layers, dropout 0.1, residual blocks with LayerNorm, mean pool, head 128.
- Target: global z-score of rscore. Training: Huber (delta 1), AdamW lr 2e-3, wd 1e-2, batch 128, OneCycle, 60 epochs, patience 12 on val macro Spearman.
- Result: 0.37 to 0.39 macro, base-pair edges add about +0.003 on average; no-edge control 0.333.

**Protein-conditioned (rel bbbp)**
- Same graph; protein enters as none, id embedding, own-WT distance, or amino-acid composition, at node, head or both.
- Best: id at head, 0.400 +- 0.012. Protein id gives about +0.02 macro and +0.08 pooled. Base-pair edges help (+0.018) only when protein id is at the head.
- Big version: hidden 128, 4 layers, head 256, dropout 0.2: 0.398 single, 0.4225 as 3-seed ensemble.

**Rank-gauss target (`big_rankgauss`)**
- Per-protein rank-gauss from train rows only, mapped back through train quantiles. Huber.
- Result: 0.4427 +- 0.0057, +0.045 over z (3/3 seeds). Per-protein z alone gives nothing; ranking loss adds nothing on top.

**Scalars (`rg_scal`)**
- Adds 5 standardised row scalars at the head. Result 0.4511 +- 0.0017 (+0.008, 3/3 seeds).

**Locked `sage_big_rg_scal`**
- Input: RNA graph (chain + base-pair edges); protein id embedding (3 x 16) after pooling; 5 scalars (mfe, edit distance to PP7/MS2/Qb WT, own-WT distance).
- Architecture: nucleotide emb 64 + position emb 8, linear to 128; 4 residual GraphSAGE blocks (self + mean of neighbours, LayerNorm, GELU, dropout 0.2); mean pool; head input 128+16+5 = 149, MLP 256, 1 output. 181,193 parameters.
- Target: per-protein rank-gauss (train rows only), Huber delta 1. Training: AdamW lr 2e-3, wd 1e-2, batch 128, OneCycle (10% warm-up), at most 60 epochs, patience 12, clip 1.0. About 35 s per run.
- Result: VAL B 0.4581 +- 0.0029; TEST B 0.397 +- 0.012.

**Ensemble diversity**
- Same recipe with gine, gat, sage, rel (and a CNN member). Single 0.4386 to 0.4581. Ensembles 0.464 to 0.470 with overlapping CIs: architecture diversity does not beat a 3-seed ensemble of one architecture.

**Top-tail experiments**
- Tail-weighted loss, aux top-20% classifier, two-stage gate. Only tail weighting improves within-top ordering (0.033 to 0.087) and costs 0.019 macro. No fix found.

**Protein holdout proxy (B)**
- Train on two proteins, test on the third (VAL rows). Agnostic GNN + scalars, no protein id: mean 0.350. Omni / AA-composition conditioning did not help.

**Protein-agnostic C/D (`agnostic_rg_unseen_pooled`)**
- Input: RNA graph + 5 scalars; no protein input. Architecture: `rel` layers (not SAGE), hidden 128, 4 layers, 242,585 parameters, head input 133.
- Target: per-protein rank-gauss for training proteins, pooled quantiles for the unseen one. Same training setup. TEST macro C 0.361, D 0.323. Control `agnostic_rg_global` uses one pooled rank-gauss.

**Hybrids with Omni / CORAL (frozen features)**
- Frozen vector (Omni block 10, 9,216-d; CORAL s1, 3,072-d), standardised, dropout 0.3, linear projection to 128, concat or gated with the GNN vector; id at head. Worse than the GNN alone in every seed (CORAL TEST B -0.067).

## Files

| path | what it does |
|---|---|
| `FINDINGS.md` | all VAL findings of the family |
| `LOCKED_CONFIG.md` | locked recipe and per-split VAL table |
| `GNN_ARCHITECTURE_DETAILED.md` | full description, parameter table, errata |
| `core.py`, `models_gnn.py`, `models_hybrid.py` | data, trainer, layers, hybrid models |
| `configs.py`, `sweep.py` | all configs and the runner |
| `analysis.py`, `report.py`, `summarize.py`, `topanalysis.py`, `export.py` | paired comparisons, tables, pooled-vector export |
| `backbone_only/`, `backbone_basepair/`, `backbone_structfeat/`, `protein_conditioned/`, `ensemble_diversity/`, `top_tail/`, `protein_holdout_proxy/`, `protein_agnostic_cd/` | run folders (`<run>/<split>_seed<seed>/`) |
| `architecture_figures/` | figures and `verify_model.py` |

Rerun the locked model (one split, one seed; needs a GPU):

```
cd /home/ec2-user/SageMaker/finalRUN
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python MODEL/GNN/sweep.py --name sage_big_rg_scal --split B --seed 42 --force
```

Agnostic C/D: `python MODEL/GNN/protein_agnostic_cd/agnostic_cd.py --name agnostic_rg_unseen_pooled --split C_PP7 --seed 42`.

## Caveats

- The recipe was chosen on B VAL by point estimate. The top three architectures are within seed noise. The VAL to TEST gap on B is -0.060.
- Base-pair edges and protein id are small, interacting effects (about 1 to 2 seed sd). Treat as suggestive.
- C and D VAL contain only seen proteins. The id model cannot score an unseen protein. The agnostic model transfers modestly and has R2 below zero on half of the folds.
- Many ladder results are single seed (pooling, no-edge, A/E/D checks), so they are noisy.
- Rank-gauss helps ranking, not calibration (RMSE not better). Top-binder ranking stays weak. No fold-novel test was done (97.7% of VAL folds occur in training).

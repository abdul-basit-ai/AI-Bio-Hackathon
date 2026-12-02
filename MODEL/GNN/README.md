<div align="center">

# 🕸️ RNA graph neural networks (GNN)
### The main model family: it reads the RNA as a graph

![locked](https://img.shields.io/badge/locked-sage__big__rg__scal-blue)
![val](https://img.shields.io/badge/VAL%20B-0.458-green)
![test](https://img.shields.io/badge/TEST%20B-0.397-green)
![seeds](https://img.shields.io/badge/seeds-42%20%7C%20123%20%7C%202026-orange)

</div>

> The main model. It reads the RNA as a graph and is the best family: locked `sage_big_rg_scal` reaches 0.458 VAL and 0.397 TEST macro Spearman on split B.

⬅️ [Main README](../../README.md) · [MODEL overview](../README.md)

<p align="center">
  <img src="../RESULTS/figures/fig03_model_comparison_test.png" width="760" alt="Locked GNN and GNN ensemble against other model families on TEST">
</p>
<p align="center"><sub>Locked GNN and the GNN ensemble against other model families on TEST (A, B, E, and C/D).</sub></p>

---

## 🎯 At a glance

| | |
|---|---|
| **Question** | Does a model that sees the RNA as a graph beat sequence-only models? |
| **What we did** | Built a ladder: backbone only, base-pair edges, protein conditioning, rank-gauss target, row scalars, ensembles. Also tested protein-agnostic models (splits C, D) and hybrids with frozen Omni / CORAL features. |
| **Best result** | `sage_big_rg_scal` (locked): 0.4581 +- 0.0029 VAL, 0.397 +- 0.012 TEST, macro Spearman, split B, 3 seeds. 4-GNN ensemble (12 models): 0.4696 VAL, 0.418 TEST. |
| **Verdict** | Structure helps little. The target transform helps most (about +0.045). Frozen pretrained features hurt. Top-binder fixes did not work. |
| **Protein input** | Protein-id embedding (one model for all three proteins). Agnostic models and the `none` conditioning use no protein input. |

Metric everywhere: macro Spearman (mean of per-protein Spearman). VAL = validation, TEST = locked test. Seeds 42, 123, 2026 unless stated. Differences below about 0.01 are seed noise.

---

## 🧪 Models we tried

Ranked by VAL macro Spearman on split B. Values are seed means (+- sd where given), except the ensemble row; "ens" = ensemble of the seeds. TEST B is shown where it was run and is not used for the ranking.

| rank | model | what it is | VAL B | TEST B |
|:---:|---|---|:---:|:---:|
| 🥇 | **4-GNN ensemble (12 models)** | 4 archs x 3 seeds | **0.4696** | 0.418 |
| 🥈 | **Locked `sage_big_rg_scal`** | GraphSAGE, rank-gauss, 5 scalars | 0.4581 | 0.397 |
| 🥉 | Rank-gauss + 5 row scalars | adds scalars at the head | 0.4511 +- 0.0017 (ens 0.4649) | – |
|  | Rank-gauss target | per-protein rank-gauss + Huber, the largest gain | 0.4427 +- 0.0057 (ens 0.452) | – |
|  | Top-tail loss | tail-weighted loss for top binders; no real fix | 0.4326 | – |
|  | Hybrid with frozen Omni / CORAL | GNN + frozen vector, worse than GNN alone | 0.4047 / 0.4095 Omni, 0.3476 CORAL | – |
|  | Protein id at head (rel) | protein id embedding at the head | 0.400 +- 0.012 (ens 0.412) | – |
|  | Big (hidden 128, 4 layers) | bigger net, z target | 0.3975 +- 0.0062 | – |
|  | Backbone + base-pair edges | adds base-pair edges, same 6 archs | 0.373 to 0.387 | – |
|  | Backbone only (6 archs) | chain edges only, mean pool | 0.370 to 0.384 (rel best) | – |
|  | No-edge control | no edges at all | 0.333 (1 seed) | – |

Ensemble diversity: the same recipe with gine / gat / sage gives `0.4386 / 0.4516 / 0.4581` (VAL, B).

<details>
<summary><b>📊 Full results table (all numbers, seeds, splits)</b></summary>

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

- Pooled Spearman (VAL) for the locked model: 0.5358 +- 0.0056.
- Locked recipe TEST on other splits (single-seed means): A 0.441, E 0.392.
- VAL on other splits (macro): A 0.4734, E 0.3711, D_PP7 0.4221, D_MS2 0.4667, D_Qb 0.4508, C_PP7 0.4427, C_MS2 0.4869, C_Qb 0.4679. C and D VAL only contain the two seen proteins, so they do not measure unseen-protein transfer.
- Unseen protein: leave-one-protein-out proxy on B (VAL, mean of PP7/MS2/Qb): agnostic + scalars 0.350 (0.332 / 0.331 / 0.388); + AA composition 0.340; + Omni protein-mean token 0.281 (Qb collapses); + Omni PCA-16 0.334; in-protein reference 0.436.
- Protein-agnostic C/D model (`agnostic_rg_unseen_pooled`) on TEST: C 0.361, D 0.323.
- So what: structure helps little; the target transform helps most; ensembling adds a bit; the VAL to TEST gap on B is about 0.06.

</details>

---

## 🧩 How each model works

### Ladder: backbone only / backbone + base-pair
- **Input:** RNA graph (nucleotide + position embeddings; chain edges, plus base-pair edges from dot-bracket). Protein: id embedding at node and head (`id/both`).
- **Output:** one score per RNA-protein row.
- **Architecture** (defaults in `models_gnn.py`): hidden 64, 3 layers, dropout 0.1, residual blocks with LayerNorm, mean pool, head 128.
- **Training:** global z-score of rscore, Huber (delta 1), AdamW lr 2e-3, wd 1e-2, batch 128, OneCycle, 60 epochs, patience 12 on val macro Spearman.
- **Result:** 0.37 to 0.39 macro. Base-pair edges add about +0.003 on average. No-edge control 0.333.

### Protein-conditioned (rel bbbp)
- **Input:** same graph; protein enters as none, id embedding, own-WT distance, or amino-acid composition, at node, head or both.
- **Result:** best is id at head, 0.400 +- 0.012. Protein id gives about +0.02 macro and +0.08 pooled.
- Base-pair edges help (+0.018) only when protein id is at the head.
- Big version (hidden 128, 4 layers, head 256, dropout 0.2): 0.398 single, 0.4225 as 3-seed ensemble.

### Rank-gauss target (`big_rankgauss`) and scalars (`rg_scal`)
- **Target:** per-protein rank-gauss from train rows only, mapped back through train quantiles. Huber.
- **Result:** 0.4427 +- 0.0057, +0.045 over z (3/3 seeds). Per-protein z alone gives nothing; ranking loss adds nothing on top.
- **Scalars:** 5 standardised row scalars at the head give 0.4511 +- 0.0017 (+0.008, 3/3 seeds).

### Locked `sage_big_rg_scal`
- **Input:** RNA graph (chain + base-pair edges); protein id embedding (3 x 16) after pooling; 5 scalars (mfe, edit distance to PP7/MS2/Qb WT, own-WT distance).
- **Architecture:** nucleotide emb 64 + position emb 8, linear to 128; 4 residual GraphSAGE blocks (self + mean of neighbours, LayerNorm, GELU, dropout 0.2); mean pool; head input 128+16+5 = 149, MLP 256, 1 output. 181,193 parameters.
- **Training:** per-protein rank-gauss (train rows only), Huber delta 1. AdamW lr 2e-3, wd 1e-2, batch 128, OneCycle (10% warm-up), at most 60 epochs, patience 12, clip 1.0. About 35 s per run.
- **Result:** VAL B 0.4581 +- 0.0029; TEST B 0.397 +- 0.012.

<p align="center">
  <img src="architecture_figures/gnn_architecture_detailed.png" width="760" alt="Locked GraphSAGE architecture">
  <br><sub>Data flow of the locked <em>sage_big_rg_scal</em> model with tensor shapes.</sub>
</p>

<p align="center">
  <img src="architecture_figures/gnn_message_passing_example.png" width="700" alt="Message passing worked example">
  <br><sub>Message passing on one worked RNA example.</sub>
</p>

<p align="center">
  <img src="architecture_figures/gnn_target_transform.png" width="700" alt="Per-protein rank-gauss target transform">
  <br><sub>The rank-gauss target, the step that gave the largest gain (about +0.045 VAL).</sub>
</p>

### Ensemble diversity
- Same recipe with gine, gat, sage, rel (and a CNN member). Single 0.4386 to 0.4581.
- Ensembles 0.464 to 0.470 with overlapping CIs: architecture diversity does not beat a 3-seed ensemble of one architecture.

### Top-tail experiments
- Tail-weighted loss, aux top-20% classifier, two-stage gate.
- Only tail weighting improves within-top ordering (0.033 to 0.087) and costs 0.019 macro. No fix found.

### Protein holdout proxy (B)
- Train on two proteins, test on the third (VAL rows). Agnostic GNN + scalars, no protein id: mean 0.350.
- Omni / AA-composition conditioning did not help.

### Protein-agnostic C/D (`agnostic_rg_unseen_pooled`)
- **Input:** RNA graph + 5 scalars; no protein input.
- **Architecture:** `rel` layers (not SAGE), hidden 128, 4 layers, 242,585 parameters, head input 133.
- **Training:** per-protein rank-gauss for training proteins, pooled quantiles for the unseen one. Same setup as above.
- **Result:** TEST macro C 0.361, D 0.323. Control `agnostic_rg_global` uses one pooled rank-gauss.

### Hybrids with Omni / CORAL (frozen features)
- **Input:** frozen vector (Omni block 10, 9,216-d; CORAL s1, 3,072-d), standardised, dropout 0.3, linear projection to 128, concat or gated with the GNN vector; id at head.
- **Result:** worse than the GNN alone in every seed (CORAL TEST B -0.067).

---

## 📁 Files and how to rerun

<details>
<summary><b>Show files and commands</b></summary>

| path | what it does |
|---|---|
| [`FINDINGS.md`](FINDINGS.md) | all VAL findings of the family |
| [`LOCKED_CONFIG.md`](LOCKED_CONFIG.md) | locked recipe and per-split VAL table |
| [`GNN_ARCHITECTURE_DETAILED.md`](GNN_ARCHITECTURE_DETAILED.md) | full description, parameter table, errata |
| [`core.py`](core.py), [`models_gnn.py`](models_gnn.py), [`models_hybrid.py`](models_hybrid.py) | data, trainer, layers, hybrid models |
| [`configs.py`](configs.py), [`sweep.py`](sweep.py) | all configs and the runner |
| [`analysis.py`](analysis.py), [`report.py`](report.py), [`summarize.py`](summarize.py), [`topanalysis.py`](topanalysis.py), [`export.py`](export.py) | paired comparisons, tables, pooled-vector export |
| [`backbone_only/`](backbone_only/), [`backbone_basepair/`](backbone_basepair/), [`backbone_structfeat/`](backbone_structfeat/), [`protein_conditioned/`](protein_conditioned/), [`ensemble_diversity/`](ensemble_diversity/), [`top_tail/`](top_tail/), [`protein_holdout_proxy/`](protein_holdout_proxy/), [`protein_agnostic_cd/`](protein_agnostic_cd/) | run folders (`<run>/<split>_seed<seed>/`) |
| [`architecture_figures/`](architecture_figures/) | figures and `verify_model.py` |

Rerun the locked model (one split, one seed; needs a GPU):

```bash
cd /home/ec2-user/SageMaker/finalRUN
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python MODEL/GNN/sweep.py --name sage_big_rg_scal --split B --seed 42 --force
```

Agnostic C/D: `python MODEL/GNN/protein_agnostic_cd/agnostic_cd.py --name agnostic_rg_unseen_pooled --split C_PP7 --seed 42`.

</details>

---

## ⚠️ Caveats

> **Read this before quoting numbers.**
> - The recipe was chosen on B VAL by point estimate. The top three architectures are within seed noise. The VAL to TEST gap on B is -0.060.
> - Base-pair edges and protein id are small, interacting effects (about 1 to 2 seed sd). Treat as suggestive.
> - C and D VAL contain only seen proteins. The id model cannot score an unseen protein. The agnostic model transfers modestly and has R2 below zero on half of the folds.
> - Many ladder results are single seed (pooling, no-edge, A/E/D checks), so they are noisy.
> - Rank-gauss helps ranking, not calibration (RMSE not better). Top-binder ranking stays weak. No fold-novel test was done (97.7% of VAL folds occur in training).

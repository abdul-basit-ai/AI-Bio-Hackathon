<div align="center">

# 🔬 GNN v3: richer structure inputs
### Single-change twins of the locked GNN, tested on validation only

![result](https://img.shields.io/badge/result-null-lightgrey)
![best](https://img.shields.io/badge/VAL%20B%20best-v3e__flank%200.4600-blue)
![test](https://img.shields.io/badge/TEST-never%20read-lightgrey)
![seeds](https://img.shields.io/badge/seeds-42%20%7C%20123%20%7C%202026-orange)

</div>

> Tested five single-change twins of the locked GNN. None beat it, so v1 stays locked.

⬅️ [Main README](../../README.md) · [MODEL overview](../README.md)

<p align="center">
  <img src="figures/readme_figure.png" width="760" alt="GNN_v3 VAL macro Spearman for v1 and the five twins, split B">
</p>
<p align="center"><sub>VAL macro Spearman (3-seed mean, split B) for v1 (grey) and the five v3 twins.</sub></p>

---

## 🎯 At a glance

| | |
|---|---|
| **Question** | Can richer structure and context inputs improve the locked GNN (`sage_big_rg_scal`, v1)? |
| **What we did** | Built five twins of v1, each with ONE change; trained on split B validation, 3 seeds. Rule fixed before training: a version enters a bundle only if its seed-averaged macro Spearman gain over v1 is above +0.005 and positive in at least 2 of 3 seeds. |
| **Best result** | v3e_flank 0.4600 +- 0.0022 vs v1 0.4581 +- 0.0028 macro Spearman (VAL, B, 3 seeds). Not significant. |
| **Verdict** | Null. No version qualified, no bundle was trained, v1 stays locked. Test was never read. |
| **Protein input** | Id embedding at the head (one model for all three proteins). RNA: sequence and dot-bracket graph. |

---

## 🧪 Models we tried

VAL only, split B, 3 seeds (42, 123, 2026), 3507 rows, 1312 clusters. Diff = version minus v1. Ranked by macro Spearman.

| rank | version | change | macro Spearman (VAL, B) | diff |
|:---:|---|---|:---:|:---:|
| 🥇 | **v3e_flank** | suffix and site-length embeddings at the head | **0.4600** | +0.0019, not supported |
| 🥈 | v1 (reproduced) | locked recipe in this code path | 0.4581 | |
| 🥉 | v3c_wtstruct | structure difference to the protein's WT site | 0.4558 | -0.0023 |
|  | v3a_roles | structural role features per node | 0.4529 | -0.0052 |
|  | v3d_typededges | typed edges (GC, AU, GU, other pair, stack) | 0.4508 | -0.0073 |
|  | v3b_softpairs | soft base-pair probabilities | 0.4504 | -0.0077 |
|  | v3x_bundle | combination of qualifying versions | not built | |

So what: all differences are within seed noise. The four structure additions are slightly negative. No evidence to replace v1.

<details>
<summary><b>📊 Full results table (all numbers, seeds, splits)</b></summary>

All use RNA input (sequence and dot-bracket graph) and the protein-id embedding at the head (one model for all three proteins). VAL only, split B, 3 seeds (42, 123, 2026), 3507 rows, 1312 clusters. Diff = version minus v1. Source: `FINDINGS.md`, `results/b_selection_paired.csv`. Ens diff = 3-seed mean predictions, 95% paired cluster bootstrap.

| name | idea | key setting | macro Spearman (mean +- sd) | seed-avg diff | ens diff [95% CI] | qualifies | verdict |
|---|---|---|---|---|---|---|---|
| v1 (reproduced) | locked recipe in this code path | 181,193 params | 0.4581 +- 0.0028 | | | | |
| v3a_roles | structural role features per node | +9 node inputs: role one-hot (stem, hairpin loop, bulge, internal/multi loop, 5' and 3' overhang), distance to hairpin apex, position features; 182,345 params | 0.4529 +- 0.0110 | -0.0052 | -0.0050 [-0.0173, +0.0075] | no | not supported |
| v3b_softpairs | soft base-pair probabilities | ViennaRNA 2.7.2 pair probabilities; unpaired probability as node input; extra relation weighted by probability (>0.05); 246,857 params | 0.4504 +- 0.0136 | -0.0077 | -0.0053 [-0.0169, +0.0074] | no | not supported |
| v3c_wtstruct | structure difference to the protein's WT site | 5 extra row scalars (pair count diff, longest stem diff, loop size diff, shared pairs after alignment, aligned edit distance); 182,473 params | 0.4558 +- 0.0079 | -0.0023 | -0.0017 [-0.0137, +0.0097] | no | not supported |
| v3d_typededges | typed edges | 5 extra relations (GC, AU, GU, other pair, stack) with learned per-relation gating; 249,289 params | 0.4508 +- 0.0144 | -0.0073 | -0.0045 [-0.0159, +0.0073] | no | not supported |
| v3e_flank | flank context | 4-d embeddings of suffix (T / CT / none) and site-length bucket at the head; 183,273 params | 0.4600 +- 0.0022 | +0.0019 | +0.0079 [-0.0030, +0.0198] | no | not supported |
| v3x_bundle | combination of qualifying versions | not built | | | | | |

v1 reproduction: 0.4580 / 0.4610 / 0.4553, same as the registry runs (max diff 0.0001).

</details>

---

## 🧩 How each model works

### Shared base (all versions, `VERSION.md`)
- **Input:** RNA sequence and dot-bracket graph; 5 row scalars.
- **Protein:** id embedding at the head.
- **Architecture:** dense GraphSAGE, 4 residual blocks, hidden 128, mean pooling.
- **Training:** per-protein rank-gauss target, Huber loss, AdamW lr 2e-3, 60 epochs, patience 12.
- **Not run:** for the agnostic and unseen-protein protocols the base would be the agnostic recipe (`rel` layers, no protein id).

### v3a_roles
- **Change:** node input +9 (role one-hot, distance to apex/27, position from 3' end/27, position/(length-1)).
- **Result:** 0.4529.

### v3b_softpairs
- **Change:** partition-function pair probabilities as node input and as weighted extra relation in every layer; MFE edges kept.
- **Result:** 0.4504.

### v3c_wtstruct
- **Change:** 5 extra row scalars vs WT site of the row's protein (from RBPs.csv), standardised on train rows.
- **Result:** 0.4558.

### v3d_typededges
- **Change:** 5 typed relations with per-relation gating vectors and one shared projection per layer; v1 aggregation kept.
- **Result:** 0.4508.

### v3e_flank
- **Change:** suffix and length-bucket embeddings (5 buckets: <=18, 19-20, 21-24, 25, >=26; 8188 rows have no suffix).
- **Result:** 0.4600.

---

## 📁 Files and how to rerun

<details>
<summary><b>Show files and commands</b></summary>

| file or folder | what it does |
|---|---|
| [`features_v3.py`](features_v3.py) | builds feature cache `cache/features_v3.npz` |
| [`model_v3.py`](model_v3.py) | the model with the five switchable changes |
| [`run_v3.py`](run_v3.py) | twin configs; hooks into `MODEL/GNN/core.py` without changing it |
| [`analysis_v3.py`](analysis_v3.py) | paired comparison using `MODEL/STATISTICAL_ANALYSIS/paired_bootstrap.py` |
| [`predict_partition_v3.py`](predict_partition_v3.py) | inference on a partition (test refused unless manifest is locked and `GNN_V3_TEST_AUTHORISED=yes`) |
| [`results/`](results/), [`runs/`](runs/), [`logs/`](logs/) | tables and `bundle_members.json` (empty); checkpoints; logs |
| [`FINDINGS.md`](FINDINGS.md), [`VERSION.md`](VERSION.md) | pre-registration and results; version table |

Rerun (from `/home/ec2-user/SageMaker/finalRUN`, `OMP_NUM_THREADS=1`):

```bash
PY=/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python
$PY MODEL/GNN_v3/features_v3.py
$PY MODEL/GNN_v3/run_v3.py --version v1 v3a_roles v3b_softpairs v3c_wtstruct v3d_typededges v3e_flank --split B --seed 42 123 2026
$PY MODEL/GNN_v3/analysis_v3.py b
```

A bundle, if ever built: `run_v3.py --version v3x_bundle --split A B E D_PP7 D_MS2 D_Qb C_PP7 C_MS2 C_Qb Bproxy_PP7 Bproxy_MS2 Bproxy_Qb`, then `analysis_v3.py all`. A test run is not recommended and needs explicit authorisation.

</details>

---

## ⚠️ Caveats

> **Read this before quoting numbers.**
> - B validation only, 3 seeds. Seed sd is 0.003 to 0.014, so effects below about 0.01 cannot be resolved. Five variants were tried (multiplicity).
> - Each idea was tried once with one implementation choice. A null result means these implementations did not help, not that the information is useless.
> - Selection rule ambiguity: under the other reading (difference of 3-seed mean predictions), v3e would read +0.0079 and qualify. Its CI includes zero and its Pearson and R2 are worse than v1, so no real gain either way. Nothing was re-interpreted after seeing results.
> - v3b and v3d add about 65-68k parameters (+36 to 38 percent). v3c uses the protein the row was measured with (label-free).
> - Test partitions were not read; no test predictions exist.

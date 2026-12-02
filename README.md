<div align="center">

# 🧬 Predicting RNA–Protein Binding
### A51 Hackathon · Protein–RNA track · PP7 / MS2 / Qβ coat proteins

![data](https://img.shields.io/badge/data-25%2C063%20measurements-blue)
![rna](https://img.shields.io/badge/RNA%20hairpins-9%2C850-blue)
![splits](https://img.shields.io/badge/leakage--audited%20splits-5-green)
![seeds](https://img.shields.io/badge/seeds-42%20%7C%20123%20%7C%202026-orange)
![best](https://img.shields.io/badge/best%20model-GNN__prior-purple)

</div>

> **Problem.** Given an RNA hairpin (sequence + secondary structure) and a phage coat protein (PP7, MS2 or Qβ), predict how strongly they bind (`rscore`), and test whether **outside information** (pretrained foundation models, external affinity data, folding software) beats models trained on the hackathon data alone.
>
> **Answer.** A **structure-aware graph neural network** trained on the hackathon data wins. Pretrained foundation models and external data did **not** reliably help.

<p align="center">
  <img src="MODEL/PRESENTATION/deck_v2/figures/final.png" width="100%" alt="All model families on the locked test set">
</p>
<p align="center"><sub><b>Left:</b> every model family on the locked held-out test set (split B, macro per-protein Spearman, 95% CI). <b>Right:</b> how each GNN design step adds performance (split B validation).</sub></p>

---

## 🔀 Data splits

Naive random splits leak: 97% of rows share their RNA with another row. We built **five leakage-audited protocols** from the raw data (seed 42, frozen as `v1`). Each test partition was opened **once**, in a locked final evaluation.

<p align="center">
  <img src="MODEL/PRESENTATION/deck_v2/figures/split_schematic.png" width="90%" alt="Split protocols A to E">
</p>

| split | question it answers | test size |
|:---:|---|---|
| **A** | new RNA sites | 3,771 rows |
| **B** ⭐ primary | new sequence neighbourhoods (≥3 edits from train, with buffer) | 3,434 rows |
| **C** | unseen protein (leave one protein out) | 7,995–8,542 rows per fold |
| **D** | unseen protein **and** unseen neighbourhood | 1,101–1,174 rows per fold |
| **E** | far from the wild-type site | 4,038 rows |

Details: [`Splitdata/`](Splitdata/) · [`Splitdata/SPLIT_AND_LEAKAGE_GUIDE.md`](Splitdata/SPLIT_AND_LEAKAGE_GUIDE.md) · code: [`code/splitting/`](code/splitting/)

---

## 🏆 Results

All numbers are on the **locked held-out test sets**, macro per-protein Spearman (higher is better). Every model was trained with **three seeds (42, 123, 2026)**, and the score is the test score of the **3-seed averaged prediction**, unless marked † (single seed 42). C and D are scored within the held-out protein. 95% cluster-bootstrap CIs are about ±0.04 on B (full CIs in [`MODEL/RESULTS/statistical_model_ci_test.csv`](MODEL/RESULTS/statistical_model_ci_test.csv)).

### 🥇 Graph Neural Networks (best family)

Each RNA becomes a graph: one node per nucleotide, with **backbone edges** and **base-pair edges** from the dot-bracket structure, then GraphSAGE message passing (4 residual blocks, hidden 128). The protein identity and row scalars (MFE, wild-type edit distances) join after pooling, and the target is a **per-protein rank-gauss** transform (181k parameters).

| rank | version | what it is | **B** | A | E | C | D |
|:---:|---|---|:---:|:---:|:---:|:---:|:---:|
| 🥇 | **GNN_prior** (v2) | v1 + 11 wild-type template prior features at the head | **0.423** | 0.446 | 0.405 | **0.383** | **0.330** |
| 🥈 | **GNN naive** (v1, locked) | `sage_big_rg_scal`; protein-agnostic form for C/D | 0.407 | **0.449** | **0.415** | 0.361 | 0.323 |
|  | ↳ GNN ensemble | 4 architectures (SAGE, GAT, GINE, relational) × 3 seeds | 0.418 | – | – | – | – |
| 🥉 | **GNN_v3** | 5 one-change twins of v1 (structural roles, soft base-pair probabilities, WT-structure difference, typed edges, flank context) | validation only: no twin beat v1, so none went to test | | | | |

- **GNN_prior** improves on held-out proteins (supported on C_MS2 and C_Qb) and is suggestive on B (+0.016, CI 0.001 to 0.032). It is a post-hoc addendum, run after the v1 test numbers were known.
- **Why the GNN wins:** on validation, base-pair edges add +0.016 and the rank-gauss target adds +0.043 (right panel of the figure). Removing pair edges from a trained model at inference drops validation macro Spearman from 0.44 to 0.21.
- **Weights included:** [`MODEL/GNN/ensemble_diversity/sage_big_rg_scal/`](MODEL/GNN/ensemble_diversity/sage_big_rg_scal/), [`MODEL/GNN/protein_agnostic_cd/agnostic_rg_unseen_pooled/`](MODEL/GNN/protein_agnostic_cd/agnostic_rg_unseen_pooled/) and [`MODEL/GNN_prior/runs/`](MODEL/GNN_prior/runs/). All other weights: [`MODEL/WEIGHTS.md`](MODEL/WEIGHTS.md).
- Architecture deep-dive: [`MODEL/GNN/GNN_ARCHITECTURE_DETAILED.md`](MODEL/GNN/GNN_ARCHITECTURE_DETAILED.md) · [`MODEL/GNN_prior/`](MODEL/GNN_prior/) · [`MODEL/GNN_v3/`](MODEL/GNN_v3/)

### 🌲 Classical Machine Learning

**Tried:** Ridge, Elastic Net, Random Forest, ExtraTrees, LightGBM, XGBoost, CatBoost, SVR. Also tried with z / clipped-z / rank-gauss targets and with OmniBinder PCA features. Features: one-hot, k-mers, structure descriptors, MFE, wild-type distances, protein id.

| model | B | A | E |
|---|:---:|:---:|:---:|
| **ExtraTrees, rank-gauss** (best) | **0.377** | **0.420** | **0.352** |
| Ridge, assay-only descriptors (baseline) † | 0.343 | 0.338 | 0.291 |

→ [`MODEL/CLASSICAL_ML/`](MODEL/CLASSICAL_ML/)

### 🧠 Deep Learning

**Tried:** one-hot CNN (with and without protein id), sequence + structure residual CNN (protein id, multi-head, one model per protein), Transformer, BiGRU, multitask, and ranking losses.

| model | B | A | E |
|---|:---:|:---:|:---:|
| **Seq+structure CNN, per-protein models, rank-gauss** (best) | **0.344** | **0.394** | **0.353** |

→ [`MODEL/DEEP_LEARNING/`](MODEL/DEEP_LEARNING/)

### 🌍 Transfer Learning (outside data and folding software)

**Tried:** ViennaRNA folding features (ensemble energy, pair probabilities), an external MS2 affinity model as a feature, and a cross-protein transfer matrix.

| model | B |
|---|:---:|
| Trees + external MS2 affinity | 0.381 |
| Trees, data only | 0.376 |

The external affinity adds +0.005, which is **not supported** by the bootstrap. → [`MODEL/TRANSFER_LEARNING/`](MODEL/TRANSFER_LEARNING/)

### 🤖 Foundation Models (pretrained)

**Tried:** **CORAL** (DNABERT-2 RNA encoder + ESM-2 protein encoder + cross layers), as frozen heads, partly adapted blocks and LoRA. **OmniBinder-XL**, as frozen intermediate blocks, block adaptation and LoRA. **GNN hybrids**, a GNN plus frozen CORAL or Omni features.

| model | B | A | E |
|---|:---:|:---:|:---:|
| OmniBinder-XL, frozen block 10, rank-gauss | 0.297 | 0.337 | 0.285 |
| CORAL, last 4 RNA blocks adapted + cross layer 1 | 0.288 | 0.315 † | 0.251 † |
| GNN + frozen Omni features (gated) | 0.403 | – | – |
| GNN + frozen CORAL features (gated) | 0.349 | – | – |

Both foundation models sit **below the tree models**, and adding their features to the GNN does not beat the plain GNN (0.407). → [`MODEL/CORAL/`](MODEL/CORAL/) · [`MODEL/OMNI/`](MODEL/OMNI/)

### 🧩 Ensembles

Blending the best model of every family scored *lower* than the GNN alone on validation (0.424 vs 0.456): the weak families pull the blend down. The best test ensemble is GNN-only (4 architectures × 3 seeds, **0.418** on B). → [`MODEL/ENSEMBLE/`](MODEL/ENSEMBLE/)

---

## 💡 Key findings

1. **Structure matters.** A graph over the RNA's base pairs beats sequence CNNs by about 0.06 and trees by about 0.03 on B (both supported).
2. **Target handling matters.** A per-protein rank-gauss target improves ranking (+0.024 on B, supported).
3. **Outside information did not reliably help.** Foundation models, external affinity data and folding features gave no supported gain. A wild-type template prior helps only on held-out proteins.
4. **Validation overstates test.** The locked GNN scored 0.458 on validation and 0.397 on test (single-seed mean), which is why the test sets were opened only once.

Limitations: [`MODEL/RESULTS/limitations.md`](MODEL/RESULTS/limitations.md). For example, B does not test novel RNA folds, and R² is negative on several held-out-protein folds.

---

## 📁 Repository

| folder | content |
|---|---|
| [`rawdata/`](rawdata/) | the original hackathon data (`interactions.csv`, `RBPs.csv`) |
| [`Splitdata/`](Splitdata/) | our frozen train / val / test splits A–E and the leakage guide |
| [`code/splitting/`](code/splitting/) | code that builds, audits and validates the splits |
| [`MODEL/`](MODEL/) | every model family, final evaluation, statistics, interpretability, presentation |
| [`MODEL/RESULTS/`](MODEL/RESULTS/) | reports, final tables and figures ([start here](MODEL/RESULTS/START_HERE.md)) |
| [`docs/`](docs/) | problem statement, judging criteria, dataset description |

📖 **Read more:** [Executive summary](MODEL/RESULTS/EXECUTIVE_SUMMARY.md) · [Full research report](MODEL/RESULTS/FINAL_RESEARCH_REPORT.md) · [Model family comparison](MODEL/RESULTS/model_family_comparison.md)

## ⚙️ Reproduce

```bash
# verify the frozen splits
python code/splitting/validate.py

# train the locked GNN on split B (repeat for seeds 42, 123, 2026)
python MODEL/GNN/sweep.py --name sage_big_rg_scal --split B --seed 42 --force

# protein-agnostic GNN for held-out proteins (C and D)
python MODEL/GNN/protein_agnostic_cd/agnostic_cd.py --name agnostic_rg_unseen_pooled --split C_PP7 --seed 42 --force
```

Package versions are pinned in [`code/splitting/requirements.lock.txt`](code/splitting/requirements.lock.txt). The locked evaluation (`MODEL/RESULTS/final_evaluation_manifest.json`) must not be rebuilt; its full command list is in [`MODEL/FINAL_EVALUATION/README.md`](MODEL/FINAL_EVALUATION/README.md) and section 20 of the research report.

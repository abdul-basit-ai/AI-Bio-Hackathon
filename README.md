<div align="center">

# 🧬 Predicting RNA–Protein Binding
### A51 Hackathon · Protein–RNA track · PP7 / MS2 / Qβ coat proteins

![data](https://img.shields.io/badge/data-25%2C063%20measurements-blue)
![rna](https://img.shields.io/badge/RNA%20hairpins-9%2C850-blue)
![splits](https://img.shields.io/badge/leakage--audited%20splits-5-green)
![seeds](https://img.shields.io/badge/seeds-42%20%7C%20123%20%7C%202026-orange)
![best](https://img.shields.io/badge/best%20model-GNN__prior-purple)
![license](https://img.shields.io/badge/code-MIT-lightgrey)
![data license](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey)

</div>

<p align="center">
  <a href="https://youtu.be/UTiiLsoFF9Q">
    <img src="https://img.youtube.com/vi/UTiiLsoFF9Q/maxresdefault.jpg" width="72%" alt="Video story of the project on YouTube">
  </a>
  <br>
  <a href="https://youtu.be/UTiiLsoFF9Q"><img src="https://img.shields.io/badge/%E2%96%B6%20Watch-the%20video%20story%20of%20the%20project-FF0000?style=for-the-badge&logo=youtube&logoColor=white" alt="Watch on YouTube"></a>
</p>

> **Problem.** Given an RNA hairpin (sequence + secondary structure) and a phage coat protein (PP7, MS2 or Qβ), predict how strongly they bind (`rscore`), and test whether **outside information** (pretrained foundation models, external affinity data, folding software) beats models trained on the hackathon data alone.
>
> **Answer.** A **structure-aware graph neural network** trained on the hackathon data wins. Pretrained foundation models and external data did **not** reliably help.
>
> The graph captures which RNA bases pair in the folded hairpin. Including those connections improved validation ranking by 0.016 Spearman.  
> On held-out RNA sequence neighbourhoods, the graph model ranked binding strength better than ExtraTrees (0.407 vs 0.377 Spearman). [See the results](MODEL/RESULTS/model_family_comparison.md).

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
| **B** | new sequence neighbourhoods (≥3 edits from train, with buffer) | 3,434 rows |
| **C** | unseen protein (leave one protein out) | 7,995–8,542 rows per fold |
| **D** | unseen protein **and** unseen neighbourhood | 1,101–1,174 rows per fold |
| **E** | far from the wild-type site | 4,038 rows |

Details: [`Splitdata/`](Splitdata/) · [`Splitdata/SPLIT_AND_LEAKAGE_GUIDE.md`](Splitdata/SPLIT_AND_LEAKAGE_GUIDE.md) · code: [`code/splitting/`](code/splitting/)

---

## 🏆 Results

All numbers are on the **locked held-out test sets**, macro per-protein Spearman (higher is better). Every model was trained with **three seeds (42, 123, 2026)**, and the score is the test score of the **3-seed averaged prediction**, unless marked † (single seed 42). C and D are scored within the held-out protein. 95% cluster-bootstrap CIs are about ±0.04 on B (full CIs in [`MODEL/RESULTS/statistical_model_ci_test.csv`](MODEL/RESULTS/statistical_model_ci_test.csv)).

### 🔎 Deep dive by architecture type

Every model family has its own README with the full list of models tried, all results (validation and test), how each model works, and how to rerun it.

| architecture type | detailed README and results |
|---|---|
| 🕸️ Graph neural networks: GNN naive (v1) · GNN_prior (v2) · GNN_v3 | [`MODEL/GNN/`](MODEL/GNN/) · [`MODEL/GNN_prior/`](MODEL/GNN_prior/) · [`MODEL/GNN_v3/`](MODEL/GNN_v3/) |
| 🤖 Foundation models: CORAL · OmniBinder-XL | [`MODEL/CORAL/`](MODEL/CORAL/) · [`MODEL/OMNI/`](MODEL/OMNI/) |
| 🌍 Transfer learning (outside data, folding software) | [`MODEL/TRANSFER_LEARNING/`](MODEL/TRANSFER_LEARNING/) |
| 🌲 Classical machine learning | [`MODEL/CLASSICAL_ML/`](MODEL/CLASSICAL_ML/) |
| 🧠 Deep learning (CNN, Transformer, BiGRU) | [`MODEL/DEEP_LEARNING/`](MODEL/DEEP_LEARNING/) |
| 🧩 Ensembles | [`MODEL/ENSEMBLE/`](MODEL/ENSEMBLE/) |
| 🔍 Interpretability | [`MODEL/INTERPRETABILITY/`](MODEL/INTERPRETABILITY/) |
| 🔒 Final evaluation · 📊 Statistics | [`MODEL/FINAL_EVALUATION/`](MODEL/FINAL_EVALUATION/) · [`MODEL/STATISTICAL_ANALYSIS/`](MODEL/STATISTICAL_ANALYSIS/) |

All families at a glance: [`MODEL/README.md`](MODEL/README.md).

### 🥇 Graph Neural Networks (best family)

Each RNA becomes a graph: one node per nucleotide, with **backbone edges** and **base-pair edges** from the dot-bracket structure, then GraphSAGE message passing (4 residual blocks, hidden 128). The protein identity and row scalars (MFE, wild-type edit distances) join after pooling, and the target is a **per-protein rank-gauss** transform (181k parameters).

| rank | version | what it is | **B** | A | E | C | D |
|:---:|---|---|:---:|:---:|:---:|:---:|:---:|
| 🥇 | **GNN_prior** (v2) | v1 + 11 wild-type template prior features at the head | **0.423** | 0.446 | 0.405 | **0.383** | **0.330** |
| 🥈 | **GNN naive** (v1, locked) | `sage_big_rg_scal`; protein-agnostic form for C/D | 0.407 | **0.449** | **0.415** | 0.361 | 0.323 |

#### 🏗️ GNN architecture

<p align="center">
  <a href="MODEL/PRESENTATION/video/out/pp7_gnn_template_15s.mp4">
    <img src="MODEL/PRESENTATION/video/out/pp7_gnn_template_15s_preview.gif" width="85%" alt="Animation: PP7 crystal template turned into the RNA graph used by the GNN">
  </a>
</p>
<p align="center"><sub>🎞️ <b>From crystal to graph (15 s).</b> PP7 bound to its RNA hairpin (crystal 2QUX), nucleotides coloured by protein contacts. The hairpin becomes a graph (nucleotide nodes, backbone and base-pair edges, plus the protein-contact footprint), and message passing pools it into one RNA vector. <a href="MODEL/PRESENTATION/video/out/pp7_gnn_template_15s.mp4">Full-quality MP4</a></sub></p>

<p align="center">
  <img src="MODEL/PRESENTATION/video/out/fig7_gnn_template_pipeline.png" width="100%" alt="GNN_prior architecture pipeline">
</p>
<p align="center"><sub>🧭 <b>GNN_prior, end to end.</b> <b>Top:</b> RNA sequence + fold → graph → GraphSAGE × 4 blocks → mean pool (128). <b>Middle, orange (our addition):</b> the protein footprint from the crystal structures (PP7 2QUX, MS2 1ZDI, Qβ 4L8H) is compared between variant and wild type and summarised into 11 template features. <b>Bottom:</b> protein-id embedding (16) and 5 global numbers. All are concatenated (160) → MLP head (256 hidden) → rank-gauss prediction, mapped back to rscore and averaged over 3 seeds.</sub></p>

<p align="center">
  <img src="MODEL/PRESENTATION/video/out/fig_gnn_baseline_pipeline.jpeg" width="100%" alt="Baseline GNN (naive v1) architecture pipeline">
</p>
<p align="center"><sub>🧱 <b>Baseline GNN (naive v1, locked <code>sage_big_rg_scal</code>), for comparison.</b> The same pipeline without the orange crystal-footprint branch: RNA graph → GraphSAGE × 4 blocks → mean pool (128), plus the protein-id embedding (16) and 5 global numbers, concatenated (149) → MLP head (256 hidden) → rank-gauss prediction, mapped back to rscore and averaged over 3 seeds.</sub></p>

GNN_prior and the baseline differ **only** in the 11 template features at the head (149 → 160 inputs). Everything else, including the graph encoder, training recipe and seeds, is identical. So the gap between them (0.423 vs 0.407 on B) measures what the crystal-structure prior adds.

- **GNN_prior** improves on held-out proteins (supported on C_MS2 and C_Qb) and is suggestive on B (+0.016, CI 0.001 to 0.032). It is a post-hoc addendum, run after the v1 test numbers were known.
- **Why the GNN wins:** on validation, base-pair edges add +0.016 and the rank-gauss target adds +0.043 (right panel of the first figure).
- **Weights included:** [`MODEL/GNN/ensemble_diversity/sage_big_rg_scal/`](MODEL/GNN/ensemble_diversity/sage_big_rg_scal/), [`MODEL/GNN/protein_agnostic_cd/agnostic_rg_unseen_pooled/`](MODEL/GNN/protein_agnostic_cd/agnostic_rg_unseen_pooled/) and [`MODEL/GNN_prior/runs/`](MODEL/GNN_prior/runs/). All other weights: [`MODEL/WEIGHTS.md`](MODEL/WEIGHTS.md).
- Architecture deep-dive: [`MODEL/GNN/GNN_ARCHITECTURE_DETAILED.md`](MODEL/GNN/GNN_ARCHITECTURE_DETAILED.md)

#### 🔍 What the GNN looks at (interpretability)

<p align="center">
  <img src="MODEL/RESULTS/figures/fig12_interpretability.png" width="100%" alt="GNN interpretability: region importance, position importance, error vs distance to training">
</p>

<sub>Split B **validation** only (test labels never read); importance is not causality.</sub>

- **(a) Regions:** masking a single nucleotide changes the prediction most in the **5' overhang and the stems**, and least in bulges and internal loops.
- **(b) Positions:** importance varies along the hairpin, with protein-specific peaks (PP7 peaks near position 13).
- **(c) Distance to training:** accuracy falls as test RNAs get further from the training set, from **0.532 at 3 edits to 0.393 at 6+ edits**.
- **Edges matter:** zeroing the base-pair edges of a trained GNN at inference drops validation macro Spearman from **0.442 to 0.210** (backbone edges: 0.321). The model relies on the RNA structure.

More analyses (SHAP for trees, error analysis, linear probes): [`MODEL/INTERPRETABILITY/`](MODEL/INTERPRETABILITY/)

### 🤖 Foundation Models (pretrained)

**Tried:** **CORAL** (DNABERT-2 RNA encoder + ESM-2 protein encoder + cross layers), as frozen heads, partly adapted blocks and LoRA. **OmniBinder-XL**, as frozen intermediate blocks, block adaptation and LoRA. **GNN hybrids**, a GNN plus frozen CORAL or Omni features.

| model | B | A | E |
|---|:---:|:---:|:---:|
| OmniBinder-XL, frozen block 10, rank-gauss | 0.297 | 0.337 | 0.285 |
| CORAL, last 4 RNA blocks adapted + cross layer 1 | 0.288 | 0.315 † | 0.251 † |
| GNN + frozen Omni features (gated) | 0.403 | – | – |
| GNN + frozen CORAL features (gated) | 0.349 | – | – |

Both foundation models sit **below the tree models**, and adding their features to the GNN does not beat the plain GNN (0.407). → [`MODEL/CORAL/`](MODEL/CORAL/) · [`MODEL/OMNI/`](MODEL/OMNI/)

### 🌍 Transfer Learning (outside data and folding software)

**Tried:** ViennaRNA folding features (ensemble energy, pair probabilities), an external MS2 affinity model as a feature, and a cross-protein transfer matrix.

| model | B |
|---|:---:|
| Trees + external MS2 affinity | 0.381 |
| Trees, data only | 0.376 |

The external affinity adds +0.005, which is **not supported** by the bootstrap. → [`MODEL/TRANSFER_LEARNING/`](MODEL/TRANSFER_LEARNING/)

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

---

## 📜 License

| what | license |
|---|---|
| Our code and trained GNN weights | [MIT](LICENSE) |
| Hackathon dataset (`rawdata/`) and the splits derived from it (`Splitdata/`) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), from Katz et al., *Nature Communications* 12:1576 (2021) |
| Third-party data, structures, software and pretrained models | see [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) |

**Pretrained models we used** (weights not included in this repo):

| model | license |
|---|---|
| ESM-2 (150M, 650M) | MIT |
| DNABERT-2 117M | Apache-2.0 |
| CORAL | Apache-2.0 |
| OmniBinder-XL | ⚠️ not documented; check with the authors |
| ViennaRNA (folding software) | ViennaRNA license (free use with credit, no resale) |

Full details, sources and library licenses: [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).

If you use the data, please cite: Katz, N. *et al.* Overcoming the design, build, test bottleneck for synthesis of nonrepetitive protein-RNA cassettes. *Nature Communications* **12**, 1576 (2021).

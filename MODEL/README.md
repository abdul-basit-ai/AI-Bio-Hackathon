<div align="center">

# 🧠 MODEL
### Every architecture, experiment and evaluation, and how to reproduce them

![families](https://img.shields.io/badge/model%20families-6-blue)
![best](https://img.shields.io/badge/best-GNN__prior%20TEST%20B%200.423-purple)
![seeds](https://img.shields.io/badge/seeds-42%20%7C%20123%20%7C%202026-orange)
![weights](https://img.shields.io/badge/weights-GNN%20naive%20%2B%20GNN__prior-green)

</div>

> All model architectures implemented for this project, each with its code, configs, run outputs and findings. Trained weights are included only for the GNN naive and GNN_prior models; see [`WEIGHTS.md`](WEIGHTS.md) for the others.

⬅️ [Main README](../README.md) · 📖 [Start here](RESULTS/START_HERE.md) · 📄 [Final research report](RESULTS/FINAL_RESEARCH_REPORT.md)

---

## 🏆 Model families

Held-out **TEST**, split B, macro per-protein Spearman, 3-seed averaged prediction (seeds 42, 123, 2026), except † (seed 42 only).

| rank | family | best model | TEST B | folder |
|:---:|---|---|:---:|---|
| 🥇 | **Graph neural networks** | GNN_prior (v1 + 11 template priors) | **0.423** | [`GNN_prior/`](GNN_prior/) |
| 🥈 | Graph neural networks | GNN naive v1, locked `sage_big_rg_scal` | 0.407 | [`GNN/`](GNN/) |
| 🥉 | Transfer learning | trees + external MS2 affinity | 0.381 | [`TRANSFER_LEARNING/`](TRANSFER_LEARNING/) |
| 4 | Classical ML | ExtraTrees, rank-gauss | 0.377 | [`CLASSICAL_ML/`](CLASSICAL_ML/) |
| 5 | Deep learning | sequence+structure CNN, per-protein, rank-gauss | 0.344 | [`DEEP_LEARNING/`](DEEP_LEARNING/) |
| 6 | Foundation model | OmniBinder-XL, frozen block 10 | 0.297 | [`OMNI/`](OMNI/) |
| 7 | Foundation model | CORAL, last 4 RNA blocks + cross layer 1 | 0.288 | [`CORAL/`](CORAL/) |
| – | GNN variants | GNN_v3 (5 one-change twins of v1) | validation only, no gain | [`GNN_v3/`](GNN_v3/) |
| – | Ensembles | 4 GNN architectures × 3 seeds | 0.418 | [`ENSEMBLE/`](ENSEMBLE/) |

The transfer-learning gain over its data-only twin (0.376) is +0.005 and not supported by the bootstrap. Baseline: Ridge, assay-only descriptors, 0.343 †.

---

## 🗂️ Folder map

| folder | content |
|---|---|
| 🧰 [`COMMON/`](COMMON/) | shared utilities: `data.py` (table and train/val access through the frozen manifests), `features.py`, `metrics.py` (macro per-protein Spearman, pooled Spearman, Pearson, R2, MAE, RMSE), `registry.py`, `s3util.py` |
| 🌲 [`CLASSICAL_ML/`](CLASSICAL_ML/) | ridge, elastic net, random forest, ExtraTrees, LightGBM, XGBoost, CatBoost, SVR; `target_transform/` (per-protein z and rank-gauss); `omni_plus_features/` |
| 🧠 [`DEEP_LEARNING/`](DEEP_LEARNING/) | CNN, sequence+structure CNN (`cnn_ss`, id, separate-head and agnostic variants), Transformer, BiGRU, multitask |
| 🕸️ [`GNN/`](GNN/) | nucleotide-graph networks (`core.py`, `models_gnn.py`, `configs.py`, `sweep.py`); `backbone_only/`, `backbone_basepair/`, `protein_conditioned/`, `ensemble_diversity/` (locked recipe `sage_big_rg_scal`), `protein_holdout_proxy/`, `protein_agnostic_cd/` (protein-agnostic models for C and D); `LOCKED_CONFIG.md`, `FINDINGS.md` |
| 🥇 [`GNN_prior/`](GNN_prior/) | v1 recipe plus 11 label-free template features (post-hoc addendum) |
| 🧪 [`GNN_v3/`](GNN_v3/) | five one-change twins of v1 with richer structure inputs (validation only) |
| 🤖 [`CORAL/`](CORAL/) | pretrained CORAL ladder A1 to A4 (final pooler, frozen intermediate, adapted last RNA blocks), rank-gauss follow-ups, GNN hybrids |
| 🤖 [`OMNI/`](OMNI/) | OmniBinder-XL ladder B1 to B4 (final token, intermediate blocks, block adaptation, LoRA), rank-gauss follow-up, GNN hybrids |
| 🌍 [`TRANSFER_LEARNING/`](TRANSFER_LEARNING/) | external MS2 affinity feature, ViennaRNA features, protein-transfer matrix, audits |
| 🧩 [`ENSEMBLE/`](ENSEMBLE/) | validation blends of model families |
| 🔍 [`INTERPRETABILITY/`](INTERPRETABILITY/) | SHAP, masking, error analysis, linear probes, distance analysis, fold novelty; `FINAL_FINDINGS.md` and `final/` |
| 🔒 [`FINAL_EVALUATION/`](FINAL_EVALUATION/) | audit scripts and outputs (`audit/`), locked evaluation code (`code/`), test predictions (`predictions/`), retrained checkpoints, run log |
| 📊 [`STATISTICAL_ANALYSIS/`](STATISTICAL_ANALYSIS/) | paired grouped bootstrap, replicate reliability, test analysis |
| 🎤 [`PRESENTATION/`](PRESENTATION/) | outline, slides, speaker notes, jury Q&A, figures |
| 📄 [`RESULTS/`](RESULTS/) | registry, final tables, reports, manifests (see [`FINAL_RESEARCH_REPORT.md`](RESULTS/FINAL_RESEARCH_REPORT.md)) |
| 📁 [`Handoff/`](Handoff/) | handoff notes (`master.md`) and figures |

---

## 🧩 Architectures

| family | how it works |
|---|---|
| 🌲 **Classical** | Features: one-hot sequence, k-mer 1 to 3 frequencies, 12 structure descriptors, GC, mfe, three wild-type edit distances, own-wild-type distance, protein one-hot. Targets: z-scored, or per-protein rank-gauss fitted on training rows and mapped back through training quantiles. |
| 🧠 **CNN** | Sequence one-hot plus dot-bracket ids through a 1D CNN; protein id, separate per-protein heads, or protein-agnostic. |
| 🕸️ **GNN** | Node = nucleotide (learned letter and position embeddings); backbone edges and base-pair edges from the supplied dot-bracket; GCN, GraphSAGE, GAT, GIN, GINE or relation-aware message passing with residual blocks and LayerNorm; mean pooling; head MLP; protein id (16-d embedding) and five row scalars (mfe, three wild-type distances, own-wild-type distance) concatenated after pooling. |
| 🤖 **CORAL** | DNABERT-2 RNA encoder, ESM-2 protein encoder, cross-modal layers; heads on frozen or partly adapted features (best: last 4 RNA blocks plus cross layer 1). |
| 🤖 **OmniBinder-XL** | Frozen intermediate hidden states (block 10: first token, protein mean, RNA mean) with a small head; adaptation variants and LoRA. |
| 🔗 **Hybrids** | GNN pooled vector plus frozen CORAL or Omni features (concat or gated); evaluated on B only. |
| 🧩 **Ensembles** | Equal-weight means of member predictions (3 seeds; 4 architectures x 3 seeds on B). |

<details>
<summary><b>🔒 Locked GNN recipe <code>sage_big_rg_scal</code></b></summary>

| setting | value |
|---|---|
| hidden / blocks / dropout / head | 128 / 4 / 0.2 / 256 |
| loss / optimiser / schedule | Huber / AdamW 2e-3 / OneCycle |
| epochs / patience | 60 / 12 |
| target | per-protein rank-gauss |
| parameters | 181,193 |
| protein-agnostic variant for C and D | no protein identity, 242,585 parameters |

Full detail: [`GNN/LOCKED_CONFIG.md`](GNN/LOCKED_CONFIG.md) · [`GNN/GNN_ARCHITECTURE_DETAILED.md`](GNN/GNN_ARCHITECTURE_DETAILED.md)

</details>

---

## ⚙️ Reproduce

Python environment for everything below: `PY=/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python`, repository root `/home/ec2-user/SageMaker/finalRUN`. Configuration names are in each family's `configs.py` or `README.md`; every run folder holds `config.yaml`, `repro.sh`, metrics and predictions.

**One experiment run**
```bash
cd /home/ec2-user/SageMaker/finalRUN
$PY MODEL/GNN/sweep.py --name sage_big_rg_scal --split B --seed 42 --force
```
Locked GNN on all nine splits: repeat for `B A E D_PP7 D_MS2 D_Qb C_PP7 C_MS2 C_Qb` and seeds `42 123 2026`.

**Protein-agnostic GNN for C and D**
```bash
$PY MODEL/GNN/protein_agnostic_cd/agnostic_cd.py --name agnostic_rg_unseen_pooled --split C_PP7 --seed 42 --force
$PY MODEL/GNN/protein_agnostic_cd/predict_rows.py --name agnostic_rg_unseen_pooled --split C_PP7 --seed 42 --partition val --out /tmp/p.csv
```

**Locked final evaluation and statistics:** see [`FINAL_EVALUATION/README.md`](FINAL_EVALUATION/README.md) and [`STATISTICAL_ANALYSIS/README.md`](STATISTICAL_ANALYSIS/README.md); the exact command lists are in section 20 of [`RESULTS/FINAL_RESEARCH_REPORT.md`](RESULTS/FINAL_RESEARCH_REPORT.md). Audit scripts: [`FINAL_EVALUATION/audit/`](FINAL_EVALUATION/audit/) (README lists each script).

> ⚠️ The evaluation manifest (`MODEL/RESULTS/final_evaluation_manifest.json`) is **locked and must not be rebuilt**.

---

## 📏 Rules observed in this repository

> - No code comments.
> - Splits never modified (frozen in [`Splitdata/v1/`](../Splitdata/v1/), guide: [`Splitdata/SPLIT_AND_LEAKAGE_GUIDE.md`](../Splitdata/SPLIT_AND_LEAKAGE_GUIDE.md)).
> - Test partitions used only by the locked evaluation.
> - Every experiment archived to `s3://interfacehack-a51-905180523122-us-west-2/finalRUN/MODEL/` and recorded in [`RESULTS/experiment_registry.csv`](RESULTS/experiment_registry.csv).

**Authoritative results:** [`RESULTS/FINAL_RESEARCH_REPORT.md`](RESULTS/FINAL_RESEARCH_REPORT.md) (test-verified) · [`RESULTS/EXECUTIVE_SUMMARY.md`](RESULTS/EXECUTIVE_SUMMARY.md) · [`RESULTS/limitations.md`](RESULTS/limitations.md)

# MODEL: architectures, experiments and how to reproduce them

All model architectures implemented for this project, each with its code, configs, run outputs and findings: classical ML (ridge, random forest, gradient boosting, SVR), deep learning (CNN, sequence+structure CNN, Transformer, BiGRU, multitask), graph neural networks (GNN naive v1, GNN_prior, GNN_v3), pretrained CORAL and OmniBinder-XL, transfer learning, ensembles, interpretability, final evaluation and statistics. Trained weights are included only for the GNN naive and GNN_prior models; see `WEIGHTS.md` for the others.

Authoritative results: `MODEL/RESULTS/FINAL_RESEARCH_REPORT.md` (test-verified), `MODEL/RESULTS/EXECUTIVE_SUMMARY.md`, `MODEL/RESULTS/limitations.md`. Splits: `Splitdata/v1/` (frozen), guide: `Splitdata/SPLIT_AND_LEAKAGE_GUIDE.md`. Python environment for everything below: `PY=/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python`, repository root `/home/ec2-user/SageMaker/finalRUN`.

## Folder map

| folder | content |
|---|---|
| `COMMON/` | shared utilities: `data.py` (table and train/val access through the frozen manifests), `features.py`, `metrics.py` (macro per-protein Spearman, pooled Spearman, Pearson, R2, MAE, RMSE), `registry.py`, `s3util.py` |
| `CLASSICAL_ML/` | ridge, elastic net, random forest, ExtraTrees, LightGBM, XGBoost, CatBoost, SVR; `target_transform/` (per-protein z and rank-gauss); `omni_plus_features/` |
| `DEEP_LEARNING/` | CNN, sequence+structure CNN (`cnn_ss`, id, separate-head and agnostic variants), Transformer, BiGRU, multitask |
| `GNN/` | nucleotide-graph networks (`core.py`, `models_gnn.py`, `configs.py`, `sweep.py`); `backbone_only/`, `backbone_basepair/`, `protein_conditioned/`, `ensemble_diversity/` (locked recipe `sage_big_rg_scal`), `protein_holdout_proxy/`, `protein_agnostic_cd/` (protein-agnostic models for C and D); `LOCKED_CONFIG.md`, `FINDINGS.md` |
| `CORAL/` | pretrained CORAL ladder A1 to A4 (final pooler, frozen intermediate, adapted last RNA blocks), rank-gauss follow-ups, GNN hybrids |
| `OMNI/` | OmniBinder-XL ladder B1 to B4 (final token, intermediate blocks, block adaptation, LoRA), rank-gauss follow-up, GNN hybrids |
| `TRANSFER_LEARNING/` | external MS2 affinity feature, ViennaRNA features, protein-transfer matrix, audits |
| `ENSEMBLE/` | validation blends of model families |
| `INTERPRETABILITY/` | SHAP, masking, error analysis, linear probes, distance analysis, fold novelty; `FINAL_FINDINGS.md` and `final/` |
| `FINAL_EVALUATION/` | audit scripts and outputs (`audit/`), locked evaluation code (`code/`), test predictions (`predictions/`), retrained checkpoints, run log |
| `STATISTICAL_ANALYSIS/` | paired grouped bootstrap, replicate reliability, test analysis |
| `PRESENTATION/` | outline, slides, speaker notes, jury Q&A, figures |
| `RESULTS/` | registry, final tables, reports, manifests (see `FINAL_RESEARCH_REPORT.md`) |

## Architectures

- Classical: features are one-hot sequence, k-mer 1 to 3 frequencies, 12 structure descriptors, GC, mfe, three wild-type edit distances, own-wild-type distance, protein one-hot. Targets: z-scored, or per-protein rank-gauss fitted on training rows and mapped back through training quantiles.
- CNN: sequence one-hot plus dot-bracket ids through a 1D CNN; protein id, separate per-protein heads, or protein-agnostic.
- GNN: node = nucleotide (learned letter and position embeddings); backbone edges and base-pair edges from the supplied dot-bracket; GCN, GraphSAGE, GAT, GIN, GINE or relation-aware message passing with residual blocks and LayerNorm; mean pooling; head MLP; protein id (16-d embedding) and five row scalars (mfe, three wild-type distances, own-wild-type distance) concatenated after pooling. Locked recipe `sage_big_rg_scal`: hidden 128, 4 blocks, dropout 0.2, head 256, Huber, AdamW 2e-3, OneCycle, 60 epochs, patience 12, per-protein rank-gauss target, 181,193 parameters. Protein-agnostic variant for C and D: no protein identity, 242,585 parameters.
- CORAL: DNABERT-2 RNA encoder, ESM-2 protein encoder, cross-modal layers; heads on frozen or partly adapted features (best: last 4 RNA blocks plus cross layer 1).
- OmniBinder-XL: frozen intermediate hidden states (block 10: first token, protein mean, RNA mean) with a small head; adaptation variants and LoRA.
- Hybrids: GNN pooled vector plus frozen CORAL or Omni features (concat or gated); evaluated on B only.
- Ensembles: equal-weight means of member predictions (3 seeds; 4 architectures x 3 seeds on B).

## Reproduce

One experiment run (configuration names are in each family's `configs.py` or `README.md`; every run folder holds `config.yaml`, `repro.sh`, metrics and predictions):
```
cd /home/ec2-user/SageMaker/finalRUN
$PY MODEL/GNN/sweep.py --name sage_big_rg_scal --split B --seed 42 --force
```
Locked GNN on all nine splits: repeat for `B A E D_PP7 D_MS2 D_Qb C_PP7 C_MS2 C_Qb` and seeds `42 123 2026`.

Protein-agnostic GNN for C and D:
```
$PY MODEL/GNN/protein_agnostic_cd/agnostic_cd.py --name agnostic_rg_unseen_pooled --split C_PP7 --seed 42 --force
$PY MODEL/GNN/protein_agnostic_cd/predict_rows.py --name agnostic_rg_unseen_pooled --split C_PP7 --seed 42 --partition val --out /tmp/p.csv
```

Locked final evaluation and statistics: see `MODEL/FINAL_EVALUATION/README.md` and `MODEL/STATISTICAL_ANALYSIS/README.md`; the exact command lists are in section 20 of `MODEL/RESULTS/FINAL_RESEARCH_REPORT.md`. The evaluation manifest (`MODEL/RESULTS/final_evaluation_manifest.json`) is locked and must not be rebuilt.

Audit scripts: `MODEL/FINAL_EVALUATION/audit/` (README lists each script).

Rules observed in this repository: no code comments, splits never modified, test partitions used only by the locked evaluation, every experiment archived to `s3://interfacehack-a51-905180523122-us-west-2/finalRUN/MODEL/` and recorded in `MODEL/RESULTS/experiment_registry.csv`.

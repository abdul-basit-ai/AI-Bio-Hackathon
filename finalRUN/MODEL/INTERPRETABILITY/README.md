# INTERPRETABILITY

Validation rows of split B only (frozen manifest via MODEL/COMMON/data.py). Test and excluded rows are never read.
Python: /home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python. Run from `scripts/`.

| step | command | outputs |
|---|---|---|
| 1 trees: permutation + SHAP | `python a1_trees.py` (about 10 min on a quiet machine) | results/tree_importance.json, results/shap_values.npz |
| 2 error analysis, model complementarity | `python a2_errors.py` | results/err_*.csv, results/error_summary.json, figures/err_*.png |
| 3 GNN masking, substitution, edge ablation (GPU, under 1 GB) | `python a3_gnn.py` | results/gnn_*.csv/json/npz |
| 4 embeddings (PCA, t-SNE) | `python a4_embed.py` | results/embedding_summary.json, figures/embedding_gnn.png |
| 5 tree vs GNN figures | `python a5_figs.py` | figures/trees_*.png, position_*, region_*, nucleotide_*, gnn_* |

Order: 1, 3, 4, 2 (independent), then 5.
Inputs: saved predictions and checkpoints under MODEL/GNN/protein_conditioned/rel_bbbp_id_head_big_rg_rank/B_seed{42,123,2026}, MODEL/DEEP_LEARNING/multitask/cnn_ss_separate_z_rank, MODEL/CLASSICAL_ML/extra_trees, MODEL/OMNI/frozen_intermediate/b10_all3, MODEL/CORAL/deep_intermediate/results/CORAL_A4_rna4_cross0.
The tree models are refit here (LightGBM and ExtraTrees, same hyperparameters as CLASSICAL_ML/target_transform/run.py, per-protein rank-gauss targets fit on train rows, seed 42).
Checkpoint reproduction check: per-seed macro Spearman recomputed from best.pt equals the stored value to 4 decimals (0.4447, 0.4433, 0.4372).
UMAP is not installed in the venv, so t-SNE (after PCA to 10 components) is used.

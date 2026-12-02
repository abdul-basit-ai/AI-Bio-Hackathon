# Protein-agnostic GNN for the held-out-protein protocols (C and D)

Created by the audit (critical issue C1 in `MODEL/RESULTS/leakage_audit.md`). The protein-id GNNs cannot represent an unseen protein.

- Input: nucleotide graph (backbone and base-pair edges, `rel` layers, hidden 128, 4 layers, dropout 0.2, mean pooling), five row scalars (mfe, three WT distances, own-WT distance) standardised on train rows. No protein identity.
- `agnostic_rg_unseen_pooled` (primary): per-protein rank-gauss on the training proteins, pooled train quantiles for any protein without train rows.
- `agnostic_rg_global` (control): one pooled rank-gauss over all train rows.
- Training uses only train rows, early stopping on val macro Spearman, no test access. Guard in `agnostic_cd.py` asserts that the held-out protein is absent from train and val and that no train or val row is a test row.
- Train: `python MODEL/GNN/protein_agnostic_cd/agnostic_cd.py --name agnostic_rg_unseen_pooled --split C_PP7 --seed 42`.
- Predict a partition with train-only statistics: `python MODEL/GNN/protein_agnostic_cd/predict_rows.py --name agnostic_rg_unseen_pooled --split C_PP7 --seed 42 --partition val|test --out file.csv`.
- Outputs per run: `<name>/<split>_seed<seed>/{best.pt,config.yaml,results/metrics.json,predictions_val.csv,training_log.csv,repro.sh}`.

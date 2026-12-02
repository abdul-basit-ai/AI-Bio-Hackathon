# Protein hold-out proxy with frozen Omni features

Runs omni_prot_concat (block10 protein-mean token) and omni_pca16_concat (train-fit PCA-16 of block10) on Bproxy_PP7, Bproxy_MS2, Bproxy_Qb with seeds 42, 123, 2026. Training uses only the B train rows of the two seen proteins; checkpoint selection uses B val rows of the seen proteins; evaluation is on the held-out protein's B val rows. Not the official C/D test. Results and interpretation: MODEL/GNN/FINDINGS.md.

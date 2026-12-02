# Model family comparison on the held-out TEST sets

All numbers are macro per-protein Spearman on the locked test partitions unless stated. "Single-seed mean" is the mean over seeds 42, 123, 2026. "3-seed ensemble" averages the three seeds' predictions.

## 1. Seen proteins (A: new RNA sites, B: neighbourhood split, primary, E: far from wild type)

| Model | A | B | E |
|---|---|---|---|
| Sequence+structure CNN (cnn_ss, separate heads, rank-gauss) | 0.375 | 0.315 | 0.328 |
| GNN baseline `sage_big_rg_scal`, single-seed mean | 0.441 | 0.397 | 0.392 |
| GNN baseline, 3-seed ensemble | 0.449 | 0.407 | 0.415 |
| GNN_prior (baseline + 11 template priors), single-seed mean | 0.434 | 0.407 | 0.389 |
| GNN_prior, 3-seed ensemble | 0.446 | 0.423 | 0.405 |
| GNN + frozen OmniBinder features (gated) | – | 0.377 | – |
| GNN + frozen CORAL features (gated) | – | 0.324 | – |

Other metrics on B test (single-seed mean, except where noted):

| Model | Pooled Spearman | R2 | RMSE |
|---|---|---|---|
| CNN cnn_ss | 0.379 | 0.061 | 21.83 |
| GNN baseline | 0.487 | 0.181 | 20.38 |
| GNN baseline, 3-seed ensemble | 0.503 | 0.218 | 19.91 |
| GNN_prior | 0.495 | 0.180 | 20.39 |
| GNN_prior, 3-seed ensemble | 0.512 | 0.203 | 20.11 |
| GNN + Omni features | 0.453 | 0.157 | 20.68 |
| GNN + CORAL features | 0.382 | 0.051 | 21.94 |

## 2. Held-out protein (C: unseen protein, familiar RNAs; D: unseen protein and new RNAs), 3-seed ensemble

| Model | C_PP7 | C_MS2 | C_Qb | C mean | D_PP7 | D_MS2 | D_Qb | D mean |
|---|---|---|---|---|---|---|---|---|
| GNN baseline (protein-agnostic form) | 0.384 | 0.342 | 0.393 | 0.361 | 0.281 | 0.380 | 0.348 | 0.323 |
| GNN_prior | 0.392 | 0.358 | 0.432 | 0.383 | 0.290 | 0.372 | 0.363 | 0.330 |

## 3. Reading the table

- GNN beats the sequence+structure CNN by about 0.07 to 0.09 macro Spearman on B and A.
- GNN_prior versus the baseline: the paired bootstrap supports a gain only on C_MS2 and C_Qb. B is suggestive (+0.016, CI 0.001 to 0.032, one seed negative). A, E and D are not supported. GNN_prior was run after the baseline test numbers were known, so it is a post-hoc addendum.
- Pretrained features did not help: GNN + Omni (0.377) and GNN + CORAL (0.324) are below the plain GNN (0.397) on B test. These add frozen pretrained features through a gate. They do not replace the learned nucleotide embedding, and a GNN with the learned embedding swapped for a pretrained one was not run as a separate model.
- The hybrids were tested on B only. The CNN has no C/D rows in this table.
- Sources: `final_test_metrics.csv`, `MODEL/GNN_prior/results/test_metrics.csv`, `MODEL/GNN_prior/FINDINGS.md`.

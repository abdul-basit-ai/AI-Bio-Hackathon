### Macro-average Spearman with rscore (mean over PP7, MS2, Q$\beta$; 95% group-bootstrap CI)

| model | random (leaky ref.) | A new neighbourhoods | B new design classes | C new protein | D new protein + neighbourhoods |
|---|---|---|---|---|---|
| distance to wild type | 0.002 [-0.01, 0.01] | 0.002 [-0.02, 0.03] | 0.002 [-0.03, 0.03] | 0.002 [-0.01, 0.01] | 0.002 [-0.03, 0.03] |
| k-mer boosting | 0.390 [0.38, 0.40] | 0.287 [0.26, 0.30] | 0.247 [0.22, 0.26] | 0.340 [0.33, 0.35] | 0.261 [0.23, 0.29] |
| k-mer boosting + crystal template | 0.396 [0.38, 0.41] | 0.302 [0.27, 0.32] | 0.253 [0.22, 0.27] | 0.357 [0.35, 0.37] | 0.278 [0.25, 0.30] |
| Katz-style CNN | 0.404 [0.39, 0.42] | 0.313 [0.27, 0.33] | 0.267 [0.23, 0.29] | 0.352 [0.34, 0.36] | 0.288 [0.25, 0.32] |
| Katz-style CNN + crystal template | 0.400 [0.39, 0.41] | 0.307 [0.27, 0.33] | 0.278 [0.23, 0.30] | 0.373 [0.36, 0.38] | 0.292 [0.25, 0.32] |
| Katz-style CNN, mean of 4 seeds | - | 0.352 [0.31, 0.37] | 0.308 [0.26, 0.33] | 0.371 [0.36, 0.38] | 0.322 [0.28, 0.35] |
| Katz-style CNN + crystal template, 4 seeds | - | 0.350 [0.31, 0.37] | 0.309 [0.26, 0.34] | 0.401 [0.39, 0.41] | 0.336 [0.29, 0.36] |
| ensemble: 4-seed CNN + boosting (data only) | - | 0.363 [0.32, 0.38] | 0.324 [0.28, 0.35] | 0.369 [0.36, 0.38] | 0.321 [0.28, 0.35] |
| ensemble: 4-seed CNN + boosting + crystal template | - | 0.368 [0.33, 0.39] | 0.327 [0.28, 0.35] | 0.400 [0.39, 0.41] | 0.342 [0.30, 0.37] |
| k-mer boosting + frozen contact model | 0.385 [0.37, 0.40] | 0.290 [0.27, 0.30] | 0.245 [0.22, 0.26] | 0.325 [0.31, 0.34] | 0.261 [0.23, 0.29] |
| fine-tuned pretrained contact model | - | 0.275 [0.21, 0.31] | 0.246 [0.20, 0.27] | 0.313 [0.30, 0.32] | - |
| same net from scratch | - | 0.236 [0.19, 0.27] | 0.241 [0.20, 0.26] | 0.311 [0.30, 0.32] | - |

(fine-tuning rows use only the first of the 3 shuffles for regime A, so they are compared with their own twins in `metrics_finetune.csv`)

### Per protein, best model (4-seed ensemble + crystal template): Spearman and AUROC for binder vs non-binder

| regime | PP7 Spearman | MS2 Spearman | Q$\beta$ Spearman | PP7 AUROC | MS2 AUROC | Q$\beta$ AUROC |
|---|---|---|---|---|---|---|
| A new neighbourhoods | 0.405 [0.34, 0.44] | 0.328 [0.28, 0.37] | 0.371 [0.31, 0.41] | 0.671 [0.64, 0.69] | 0.555 [0.52, 0.60] | 0.573 [0.55, 0.59] |
| B new design classes | 0.381 [0.29, 0.44] | 0.280 [0.23, 0.32] | 0.322 [0.23, 0.37] | 0.676 [0.63, 0.71] | 0.521 [0.50, 0.54] | 0.544 [0.51, 0.57] |
| C new protein | 0.430 [0.41, 0.45] | 0.349 [0.33, 0.37] | 0.421 [0.40, 0.44] | 0.637 [0.62, 0.65] | 0.418 [0.40, 0.44] | 0.584 [0.57, 0.60] |
| D new protein + neighbourhoods | 0.384 [0.30, 0.44] | 0.304 [0.24, 0.37] | 0.336 [0.27, 0.39] | 0.633 [0.60, 0.66] | 0.435 [0.41, 0.46] | 0.553 [0.53, 0.58] |

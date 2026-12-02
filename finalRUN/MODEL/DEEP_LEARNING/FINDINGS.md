# Deep-learning baselines findings (validation only)

Split B, 3 seeds unless stated (macro Spearman, pooled Spearman):
- cnn_ss with protein id: 0.381 +- 0.008, 0.437 +- 0.003 (3-seed ensemble 0.402, 0.464).
- cnn_ss separate per-protein models: 0.382 +- 0.004, 0.392; ensemble 0.407, 0.422.
- cnn_ss shared encoder with per-protein heads (multi-task): 0.380 +- 0.009, 0.402.
- Transformer with structure + id: 0.376 +- 0.005; sequence only + id 0.368 +- 0.005 (ensemble 0.384).
- cnn_ss protein-agnostic: 0.366 +- 0.003 (pooled 0.368); own-WT-distance scalar only 0.370 (1 seed).
- One-hot CNN, no structure: 0.349 (id), 0.336 (agnostic), 0.345 +- 0.008 (separate models). BiGRU+structure 0.338. Non-residual CNN 0.350 (1 seed each).

Conclusions: (1) the dot-bracket structure input adds about +0.03 macro over sequence-only CNNs; (2) joint training with per-protein heads is not better than separate per-protein models (0.380 vs 0.382, difference within noise), so there is no measurable cross-protein transfer benefit from multi-task learning on B; (3) protein identity raises pooled Spearman mostly via the protein offset (0.368 to 0.437) and macro by about 0.015; (4) the best from-scratch models (0.38) are slightly below the best GNN (0.40) and about level with the classical baseline; a 3-seed ensemble reaches about 0.40-0.41.

Other splits (seed 42, macro Spearman): A: separate 0.412, cnn_ss id 0.406, transformer 0.400, agnostic 0.379. E: agnostic 0.335, separate 0.322, id 0.305, transformer 0.296 (id-conditioned models degrade under WT-distance shift). C and D (val has only seen proteins, so no unseen-protein measurement; see GNN/FINDINGS.md): cnn_ss agnostic 0.348-0.374 macro (e.g. D_PP7 0.364, C_PP7 0.374), dist 0.363-0.377, id 0.362-0.405.

## Target transforms (per-protein rank-gauss), split B, 3 seeds, val only

Separate per-protein sequence+structure CNNs (`multitask/cnn_ss_separate_<variant>`), per-protein transformed targets from train rows only, predictions mapped back through train quantiles.

| variant | macro Spearman | pooled Spearman |
|---|---|---|
| global z + Huber (baseline) | 0.3818 +- 0.0035 | 0.392 |
| per-protein z (`pz`) | 0.3786 +- 0.0049 | 0.414 |
| rank-gauss + Huber (`rankgauss`) | 0.3922 +- 0.0053 | 0.456 |
| rank-gauss + MSE | 0.3846 +- 0.0065 | 0.452 |
| rank-gauss + Huber + pairwise ranking | 0.3884 +- 0.0059 | 0.449 |
| z + Huber + pairwise ranking | 0.3932 +- 0.0110 | 0.381 |

Rank-gauss gain over z, paired by seed: +0.010, +0.006, +0.015 macro (3/3 positive but small, about 2 sd). Pooled Spearman improves more (+0.064), partly because the quantile back-map changes cross-protein calibration. The 3-seed ensemble reaches macro 0.419, pooled 0.480. Huber versus MSE: Huber is slightly better. Ranking loss gives no consistent gain.

Other folds (seed 42, macro, z baseline in brackets): A 0.410 (0.412), E 0.326 (0.322), D_PP7 0.371 (0.368), D_MS2 0.406 (0.404), D_Qb 0.413 (0.384). So for the CNN the gain on B is modest and mostly absent elsewhere in macro terms, while pooled Spearman improves everywhere (+0.03 to +0.05). Conclusion: rank-gauss helps the GNN clearly (+0.045 macro) and the CNN marginally.

See MODEL/GNN/FINDINGS.md for the later hybrid (GNN + frozen Omni/CORAL features), scalar-feature, wide and SWA experiments, which concern GNN models only.

# GNN_v3 versions

Registry family `GNN_V3` (exp_id `GNN_V3_GNN_v3_<name>`), checkpoints `runs/<version>/<split>_seed<seed>/best.pt`. Every version is the locked v1 recipe (sage_big_rg_scal: dense GraphSAGE, 4 residual blocks, hidden 128, mean pool, protein-id embedding at head, 5 row scalars, per-protein rank-gauss, Huber, AdamW 2e-3, 60 epochs, patience 12) with ONE change. For the protein-agnostic and stand-in protocols the base is the existing agnostic recipe (rel layers, no protein id), the same as the v1 comparison runs.

| name | run dir | change | params (B) |
|---|---|---|---|
| sage_big_rg_scal (v1) | runs/v1 | baseline reproduced in this code path | 181,193 |
| v3a_roles | runs/v3a_roles | node input + 9: role one-hot (stem, hairpin loop, bulge, internal/multi loop, 5' overhang, 3' overhang), distance to nearest hairpin apex / 27, position from 3' end / 27, position / (length-1) | 182,345 |
| v3b_softpairs | runs/v3b_softpairs | ViennaRNA 2.7.2 partition-function pair probabilities: per-position unpaired probability as node input, extra relation with weights = probability (> 0.05) in every layer, MFE edges kept | 246,857 |
| v3c_wtstruct | runs/v3c_wtstruct | 5 extra row scalars vs the WT site of the row's protein (RBPs.csv): base-pair count diff, longest-stem diff, hairpin-loop size diff, pairs shared with WT after global (unit-cost) alignment, aligned edit distance; standardised on train rows | 182,473 |
| v3d_typededges | runs/v3d_typededges | 5 extra relations (GC, AU, GU, other pair, stack = i-(i+1), j-(j-1), i-(j-1), j-(i+1) for stacked pairs) with learned per-relation gating vectors and one shared projection per layer; v1 neighbour aggregation kept | 249,289 |
| v3e_flank | runs/v3e_flank | embeddings (4-d each) of suffix (T / CT / none) and site-length bucket concatenated at the head | 183,273 |
| v3x_bundle | runs/v3x_bundle | not built (no version met the pre-registered rule) | |

Features are cached in `cache/features_v3.npz` (`features_v3.py`); all derive from sequence, dot-bracket, protein name or RBPs.csv.

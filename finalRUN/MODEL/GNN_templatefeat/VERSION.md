# Versions

| label | exp_id suffix | run directory | what it is |
|---|---|---|---|
| sage_big_rg_scal (v1) | `_v1twin` | `runs/sage_big_rg_scal_v1twin/` | the locked GNN recipe retrained inside this folder's code path, 5 row scalars, same seeds. Reference for the pair. The original (untouched) runs live in `MODEL/GNN/ensemble_diversity/sage_big_rg_scal/`. |
| sage_big_rg_scal_tmpl (v2) | `_tmplv2` | `runs/sage_big_rg_scal_tmplv2/` | identical architecture, target, optimiser, schedule, early stopping and seeds, plus the 11 `tmpl_*` template features appended to the 5 row scalars before the head (16 row scalars). |
| shuffled control | `_shuf_tmplv2` | `runs/sage_big_rg_scal_shuf_tmplv2/` | v2 with the 11 features permuted across rows within each protein (fixed permutation seed 20240611), same input width as v2. |

Protein-agnostic variants (no protein-id embedding): `agnostic_scal_{v1twin,tmplv2,shuf_tmplv2}` for the B unseen-protein stand-in (split labels `Bproxy_<protein>`, target per-protein rank-gauss on the two training proteins, as in `MODEL/GNN/protein_holdout_proxy/agnostic_scal`), and `agnostic_cd_{v1twin,tmplv2}` for the C and D folds (target `rg_unseen_pooled`, as in `MODEL/GNN/protein_agnostic_cd/agnostic_rg_unseen_pooled`).

How to tell them apart: the directory/exp_id suffix (`_v1twin` vs `_tmplv2`), `config.yaml` keys `version` (v1, v2, shuf), `feature_mode` (none, tmpl, shuf) and `model.tmpl` (present and true only for v2 and the control), and the parameter count (v2 adds 11 x 256 head weights = 2816 parameters). Registry family is `GNN_TEMPLATE`; exp_id is `GNN_TEMPLATE_templatefeat_<name>`.

Decisions fixed before looking at validation results:
- all 11 features, no selection, no tuning, no per-protein models;
- standardisation: global z-score over TRAIN rows of the split (the same rule and the same code line that standardises the 5 row scalars, `core.fit_one`); per-protein standardisation not used;
- v2 head first layer is initialised as the v1 layer (same random draw) with 11 extra input columns appended; everything else is the v1 code;
- primary metric macro Spearman on validation; seeds 42, 123, 2026, 7, 11 (a run is about 40 s);
- verdict per setting from the seed-averaged prediction ensemble, paired grouped bootstrap on cluster_id (2000 resamples, identical draws): `supported` only if the 95% CI of the macro Spearman difference excludes zero and every seed difference has the same sign as the pooled difference; `suggestive` if the CI excludes zero but seeds disagree; otherwise `not supported`;
- test partitions are not read; no test labels or test predictions are used anywhere.

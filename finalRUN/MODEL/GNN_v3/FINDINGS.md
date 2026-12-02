# GNN_v3 findings

## Pre-registration (written before any v3 training run)

Baseline: `sage_big_rg_scal (v1)`, the locked recipe. Five single-change twins: `v3a_roles`, `v3b_softpairs`, `v3c_wtstruct`, `v3d_typededges`, `v3e_flank`. Each is trained once on split B with seeds 42, 123, 2026 and compared with the existing v1 B predictions (after a reproduction check of v1 in this code path, tolerance 0.005 macro Spearman).

Selection rule (fixed now, no tuning afterwards): the bundle `v3x_bundle` contains every single version whose seed-averaged macro-Spearman difference to v1 on B validation is greater than +0.005 AND is positive in at least 2 of the 3 seeds. Seed-averaged difference = mean over seeds of the per-seed paired difference (seed-matched). If no version qualifies the result is reported as null and work stops. If a bundle exists it is trained once (seeds 42/123/2026) on B and then evaluated on all nine protocols plus the unseen-protein stand-in and a 3-seed ensemble comparison. If exactly one version qualifies, the bundle is that version.

Verdict labels (paired cluster bootstrap, 2000 resamples, `MODEL/STATISTICAL_ANALYSIS/paired_bootstrap.py`, unmodified): supported = CI of the seed-averaged-prediction difference excludes zero and all 3 seeds agree in sign; suggestive = CI excludes zero but seeds disagree; not supported otherwise.

Label-free inputs only (sequence, dot-bracket, protein name, RBPs.csv). No design_class, replicate_group, or template features. Test partitions are never read.

## Result: null. No version qualified, no bundle was trained, work stopped as pre-registered.

### v1 reproduction (own code path, `run_v3.py --version v1`, split B)
Macro Spearman per seed 42/123/2026: 0.4580 / 0.4610 / 0.4553 (mean 0.4581 +- 0.0028) against the existing registry runs 0.4580 / 0.4610 / 0.4553 (0.4581 +- 0.0029). Max difference 0.0001, well inside the 0.005 tolerance. Paired comparisons below use the existing v1 predictions.

### Per-version results on split B validation (3 seeds, 3507 rows, 1312 clusters, 2000 cluster-bootstrap resamples)
Diff = version minus v1. Seed-avg diff = mean over seeds of the seed-matched difference (the pre-registered quantity). Ens CI = 95% paired cluster bootstrap CI of the difference between 3-seed mean predictions. Verdict uses the ensemble CI and seed agreement.

| model | params | macro Spearman | pooled Spearman | per-seed diff (42 / 123 / 2026) | seed-avg diff | ens diff [95% CI] | qualifies | verdict |
|---|---|---|---|---|---|---|---|---|
| sage_big_rg_scal (v1) | 181,193 | 0.4581 +- 0.0028 | 0.5358 +- 0.0056 | | | | | |
| v3a_roles | 182,345 | 0.4529 +- 0.0110 | 0.5332 +- 0.0070 | -0.0178 / -0.0017 / +0.0039 | -0.0052 | -0.0050 [-0.0173, +0.0075] | no | not supported |
| v3b_softpairs | 246,857 | 0.4504 +- 0.0136 | 0.5311 +- 0.0093 | -0.0219 / +0.0022 / -0.0035 | -0.0077 | -0.0053 [-0.0169, +0.0074] | no | not supported |
| v3c_wtstruct | 182,473 | 0.4558 +- 0.0079 | 0.5359 +- 0.0106 | -0.0079 / +0.0039 / -0.0028 | -0.0023 | -0.0017 [-0.0137, +0.0097] | no | not supported |
| v3d_typededges | 249,289 | 0.4508 +- 0.0144 | 0.5314 +- 0.0080 | -0.0238 / -0.0020 / +0.0040 | -0.0073 | -0.0045 [-0.0159, +0.0073] | no | not supported |
| v3e_flank | 183,273 | 0.4600 +- 0.0022 | 0.5400 +- 0.0108 | +0.0045 / -0.0020 / +0.0031 | +0.0019 | +0.0079 [-0.0030, +0.0198] | no | not supported |

Other pooled metrics (mean over seeds; v1: Pearson 0.509, R2 0.226, MAE 8.83, RMSE 19.49): v3a 0.514 / 0.235 / 8.84 / 19.39; v3b 0.510 / 0.230 / 8.88 / 19.46; v3c 0.509 / 0.228 / 8.80 / 19.48; v3d 0.521 / 0.245 / 8.77 / 19.27; v3e 0.503 / 0.208 / 8.87 / 19.72. Every paired CI of these differences includes zero (full tables in `results/b_selection_paired.csv`, per-seed values in `results/b_selection_points.csv`).

Reading: all five differences are within seed noise (per-seed sd of the diff 0.003 to 0.015). The four structural additions (roles, soft pairs, WT-structure scalars, typed edges) are point-estimate negative on seed average. `v3e_flank` is the only positive one (+0.0019 seed-average, positive in 2 of 3 seeds) and misses the +0.005 threshold.

Selection-rule ambiguity to flag: the rule was written as the seed-averaged difference, defined above as the mean of per-seed differences, and that is what was applied. Under the alternative reading (difference of the 3-seed mean predictions) `v3e_flank` would read +0.0079 and positive in 2 of 3 seeds, which would have qualified. Its CI is [-0.0030, +0.0198], seeds disagree in sign, and its Pearson (-0.016) and R2 (-0.022) are worse than v1 (R2 CI [-0.044, +0.0003]), so even then there is no evidence of a real gain. Per the instruction not to tune or re-interpret after seeing results, no bundle was trained. A one-version bundle of v3e could be run (about 35 min) if the user wants that reading.

### Not run (because the rule was not met)
Bundle on A, E, D, C protocols, unseen-protein stand-in, bundle 3-seed ensemble comparison. The code for them exists (`analysis_v3.py all`, `run_v3.py --version v3x_bundle`; the `bundle_members.json` produced by the selection step is empty, so the bundle cannot be built by accident).

### Limitations
- Each version was tried once with one implementation choice (e.g. soft-pair threshold 0.05 and raw-probability weights, typed-edge gating by per-relation vectors); a null result here means these particular implementations did not help, not that the information is useless.
- B validation only, 3 seeds; seed sd of single models is 0.003 to 0.014 so effects below about 0.01 are not resolvable. Five variants were tried (multiplicity), so a single positive one would have needed caution; none was positive enough.
- v3b and v3d add about 65-68k parameters (+36 to 38%); v3a, v3c and v3e add under 2k.
- v3c uses the protein the row was measured with (label-free input, from RBPs.csv).
- v3e encodes suffix as T / CT / none (8188 rows have no suffix value) and site length in 5 buckets (<=18, 19-20, 21-24, 25, >=26).
- Test partitions were not read; no test predictions exist from this work.

### Verdict
`v3x` does not exist; v1 (`sage_big_rg_scal`) stays locked. None of the five label-free additions gives a detectable gain on B, and the structure-based ones are, if anything, slightly worse. Nothing here supports replacing v1.

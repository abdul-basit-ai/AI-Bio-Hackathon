# TRANSFER_LEARNING findings

## Data found
Buenrostro et al., Nat Biotechnol 2014 (doi 10.1038/nbt.2880) supplementary tables are public on the Nature page (static-content.springer.com .../41587_2014_BFnbt2880_MOESM429_ESM.xlsx = Table S2). Table S2: 129,248 MS2 hairpin variants (19 nt, -15..+3 indexing, WT ACAUGAGGAUCACCCAUGU) with -dG (kT), -ddG, error, clusters. Table S3 (3,029 variants, kinetics) is a subset and was not used. Raw reads are SRA SRX495154 (not needed). Converted to data/ms2_ext.csv by prep_ext.py. Note: about 96% of variants sit at the detection floor (-dG 13.12 kT), so the affinity labels are heavily censored; the affinity model reaches only CV Spearman 0.26-0.29.

## Domain overlap audit (audit/overlap_audit.json, audit/row_overlap.csv)
The external library is a local mutational landscape around the MS2 WT hairpin (all 19 nt). Only 293 of 8,526 MS2 rows (3.4%) are exact matches, 896 (10.5%) are within Levenshtein 2; PP7/Qb rows also hit it at similar rates (310, 279 exact). Most of our MS2 hairpins are Hamming >=8 from WT; only ~23% are 19 nt long.
Split B: val has 29 exact / 98 within-2 MS2 rows (94 / 315 over all proteins); test 28 / 61 MS2 (78 / 182 all). Leakage control: for each split the ext sequences within Levenshtein <=2 of any val or test RNA were removed (4,108 of 129,248 for B; mode "exact" removes only 71), the affinity model is trained on the rest with 5-fold OOF predictions for in-library train RNAs, and ext labels of held-out RNAs are never used. Residual asymmetry: train RNAs near WT get predictions from a model that saw their neighbours, val/test RNAs do not.
Standalone check (audit/affinity_vs_rscore.json): predicted affinity vs rscore on B val MS2 windowed rows has Spearman 0.30 for window Hamming<=6 (n=74), 0.12 for <=9, -0.08 over all windowed rows. It is informative only in the narrow near-WT regime; far from WT it is noise. It also correlates positively with PP7/Qb rscore near WT (0.37/0.24, small n), so it behaves like a generic "hairpin similar to MS2 WT" signal, not an MS2-specific affinity.

## Approaches (split B, seed 42; val macro Spearman, avg-rank of LightGBM + ExtraTrees, rank-gauss per protein)
| exp | features | LGBM | ET | avg |
|---|---|---|---|---|
| B0_baseline | current recipe | 0.3968 | 0.4039 | 0.4085 |
| V1_vienna | + ViennaRNA (MFE, ensemble energy, gap, diversity, P(MFE), per-position unpaired and max pair prob) | 0.4061 | 0.4106 | 0.4164 |
| X1_ext_affinity | + affinity model prediction (best 19-nt window, window Hamming/pos, OOF flag) | 0.3892 | 0.4021 | 0.4042 |
| X2_vienna_ext | both | 0.4034 | 0.4072 | 0.4134 |
| X3_ext_exactonly | X1 with only exact held-out matches removed | 0.3906 | 0.4060 | 0.4075 |

Three seeds (42, 7, 123; folders *_s7, *_s123), avg-rank macro: baseline 0.4085/0.4087/0.4101 (mean 0.409); Vienna 0.4164/0.4160/0.4092 (mean 0.414); ext affinity 0.4042/0.4149/0.4082 (mean 0.409).

## Conclusions
- External MS2 affinity data was found and is legitimate, but as a feature it gives no gain on B (mean 0.409 vs 0.409; within seed noise of about 0.005-0.01). Reasons: library covers a tiny neighbourhood of WT, censored labels, low overlap with our hairpins, and one protein only.
- ViennaRNA sequence-only features give a small, consistent-in-sign gain on B (+0.005 mean macro, 2 of 3 seeds clearly, third seed -0.001). Treat as marginal, not proven; no significance test run.
- Not done: pretrain-then-finetune CNN/GNN on the affinity data. Given the near-zero value of the feature and the domain mismatch (rscore far from WT), it was judged unlikely to help; this is an untested judgement, not a result. Also only split B was run (A, C, D, E not run).
- Affinity and rscore were never merged or treated as interchangeable; affinity enters only as a derived input feature.

## Reproduce
`python MODEL/TRANSFER_LEARNING/prep_ext.py 429_ESM.xlsx data/ms2_ext.csv; python vienna_feats.py data/ms2_ext.csv seq data/vienna_ext.csv; python vienna_feats.py rawdata/interactions.csv aptamer_rna data/vienna_ours.csv; python audit/audit_overlap.py; python run.py --exp X1_ext_affinity --split B --feats ext --mode strict`
Every exp folder has README.md, config.yaml, results/metrics.json, predictions_val.csv, artifacts_manifest.json; archived to S3 under TRANSFER_LEARNING/<exp>/B_seed<seed> and verified; registry family TRANSFER_LEARNING.

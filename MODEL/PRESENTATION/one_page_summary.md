# One-page summary for the team

**Question.** Can outside information (pretrained RNA-protein models, external MS2 affinity, thermodynamics) improve assay-specific rscore prediction for PP7, MS2 and Qb hairpins? Metric: macro per-protein Spearman. Audit: PASS WITH LIMITATIONS.

**Best model.** Locked GNN (sage_big_rg_scal; nucleotide graph with backbone and base-pair edges, protein id and 5 scalars after pooling, per-protein rank-gauss target). TEST split B (primary, n=3,434 rows): 0.397 +- 0.012 over 3 seeds, 0.407 [0.367, 0.448] for the 3-seed mean prediction; 4-architecture x 3-seed ensemble 0.418 [0.378, 0.458]. Baselines on B: ExtraTrees 0.377, CNN 0.344, ridge 0.343, OmniBinder 0.297, CORAL 0.288. Best on A (0.449) and E (0.415) too; paired CIs against ExtraTrees, CNN and ridge exclude zero.

**Test below validation.** B gap -0.060 [-0.100, -0.019], A -0.034 [-0.072, +0.004]; E +0.025 [-0.011, +0.059] but E has no buffer (about 31% of test sequences within 2 edits of train).

**Findings.**
- Rank-gauss helps ranking (A +0.019, B +0.024, E not supported) but not absolute error (RMSE and R2 no better; E worse).
- Base-pair edges: small and configuration dependent (A +0.020, B +0.002, E +0.047).
- Ensembles help modestly (+0.010 to +0.021).
- External information: no reliable improvement (GNN+CORAL -0.067, GNN+Omni -0.012 ns, external affinity +0.005 ns, ViennaRNA +0.005 VAL).
- Unseen proteins (C/D): protein-agnostic GNN 0.28 to 0.39 per fold (fold means 0.36 and 0.32); advantage over trees established only on C_Qb.
- Biology (VAL, correlational): one shared stability-linked scoring axis; errors rise with distance from training.

**Limitations.** Novel RNA folds not independently evaluated (96.31% of B test folds seen in training); three proteins; validation reused for selection; replicate agreement method dependent (0.47 to 0.79 across four methods) and not an upper bound; no comparison with Katz et al. is claimed.

**Where.** Figures: MODEL/PRESENTATION/figures (FIGURE_INDEX.md); talk: slide_content.md, speaker_notes.md, jury_questions_and_answers.md. S3: s3://interfacehack-a51-905180523122-us-west-2/finalRUN/MODEL/PRESENTATION/.

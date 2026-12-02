# Speaker notes (about 1 minute per slide)

Say "validation" every time a validation number is spoken; every other model number is test.

1. The assay is a cell experiment: a bound coat protein hides the ribosome site and the reporter dims. rscore is repression, not affinity.
2. We took "does outside information help" literally: every outside source against a matched data-only control on identical splits. A well-supported negative is a result.
3. Two traps: 97% of rows share an RNA, so row splits leak; and the label has a heavy negative tail. 96% of test folds are also seen in training, so we test new sequences, not new shapes. Replicate agreement depends on the method (0.465 to 0.786 across four methods, wide CIs, 9 large groups dominate the all-pairs value), so it is an indicator, not a ceiling.
4. Generalisation regimes first, then splits. B is primary. A shows how much an easy split flatters; E is far from wild type but has no buffer (about 31% of its test sequences are within 2 edits of train). C and D hold a protein out and their validation has only development proteins. Frozen manifests, 166 checks, independent audit: PASS WITH LIMITATIONS. Test opened once, after the lock.
5. Families: trees, CNN, GNN, two pretrained RNA-protein models, MS2 affinity, thermodynamic features. Same target handling across families.
6. Left to right: nucleotides, backbone and base-pair edges, graph layers, pool, then protein and scalars after pooling. Validation 0.458 over three seeds; the top three recipes were within noise, so the lock is a point choice.
7. Biggest lever was the target. Per-protein rank-gauss improves ranking on A and B (paired gain +0.019 and +0.024) but not on E, and RMSE and R2 do not improve; it does not denoise. Base-pair edges: +0.020 on A, +0.002 on B (no gain), +0.047 on E, so small and configuration dependent; edge zeroing at inference shows reliance, not necessity.
8. Test B: locked GNN 0.407 for the three-seed mean prediction (single recipe 0.397), ensemble 0.418; ExtraTrees 0.377, CNN 0.344, ridge 0.343. Paired CIs exclude zero against these. Test is below validation (B gap -0.060, CI excludes zero), as expected from selection on validation. Ensembles help modestly.
9. A 0.449, B 0.407, E 0.415, but E is partly near-duplicate extrapolation, so do not read its rise as clean generalisation. C and D use a protein-agnostic model: 0.28 to 0.39 per fold, fold means 0.36 and 0.32. Its advantage over trees is established only for one fold (C_Qb). Modest transfer, three proteins.
10. Demonstrated first: the library is near wild type, mostly at the floor, 3.4% overlap. Hybrids with CORAL features hurt (-0.067); Omni and external affinity are indistinguishable from zero. Hypotheses are labelled. Conclusion is limited to what we tested.
11. Insight: shared axis, stability, failures on stable folds and top binders; error grows with distance from training. Correlational and validation. Limits: no novel-fold test, three proteins, validation reuse, test below validation.
12. Three takeaways: assay-aware targets and graph structure help ranking; tested outside information did not add; a shared stability-linked axis is the biological finding. Offer the falsifiable next step.

Backup facts: B partitions (rows) 16,148 / 3,507 / 3,434 / 1,974 excluded; test n for B 3,434 rows, 1,354 RNAs; seeds 42, 123, 2026; ensemble weights equal; hyperparameters in MODEL/GNN/LOCKED_CONFIG.md; in C, 2 clusters straddle train and validation (exactly 3 edits apart).

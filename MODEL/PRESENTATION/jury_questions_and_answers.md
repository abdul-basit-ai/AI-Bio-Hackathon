# Likely jury questions and evidence-based answers

TEST = locked final evaluation (MODEL/RESULTS/final_test_metrics.csv, statistical_model_ci_test.csv, statistical_uncertainty.csv, val_test_gap.csv); validation numbers are tagged VAL. Audit verdict: PASS WITH LIMITATIONS. Paths relative to /home/ec2-user/SageMaker/finalRUN.

## Leakage and rigour

**Q1. How do you know there is no leakage?**
Splits are by exact sequence (A), by at least 3-edit separated neighbourhoods with boundary sequences removed (B), by protein (C), both (D), and by distance to wild type (E). Manifests are frozen and hash-pinned (Splitdata/v1/split_config.json); 166 checks pass. The independent audit (MODEL/RESULTS/leakage_audit.md) is PASS WITH LIMITATIONS: no test label entered training, scaling, quantile fitting or checkpoint selection; limitations are cross-protocol exposure, selection on shared validation sets and RNA overlap in C (80% of C test RNAs occur in training for another protein; D is the stricter test). In the C folds 2 clusters straddle train and validation (exactly 3 edits apart).

**Q2. Did you tune on the test set?**
No. Models, transform, hyperparameters and ensemble members were locked in final_evaluation_manifest.json before test access; nothing changed afterwards, including after test was below validation.

**Q3. Why did test drop versus validation?**
The locked recipe and the ensemble were chosen on split B validation, so validation is optimistic by selection. TEST vs VAL for the locked GNN (3-seed mean prediction): A 0.449 vs 0.483 (gap -0.034, CI -0.072 to +0.004), B 0.407 vs 0.467 (-0.060, CI -0.100 to -0.019), E 0.415 vs 0.390 (+0.025, CI -0.011 to +0.059). The B gap excludes zero; seeds, partitions and clusters also differ, and test is a different sample. The headline is the test number. The ranking of models is unchanged.

**Q4. Is selecting the ensemble on B validation a problem?**
It makes the 4-architecture ensemble estimate on B somewhat optimistic: members and architectures were chosen on B validation, and its B validation-to-test gap is -0.052 (CI -0.091 to -0.012). It is an equal-weight mean, so no weights were fitted. Its gain is modest: +0.021 over a single seed (supported), +0.011 over the 3-seed ensemble (CI +0.001 to +0.021, suggestive, BH q 0.051). It was evaluated on B only. We therefore treat the 3-seed locked GNN as the main model and the ensemble as a secondary result.

**Q5. Are the improvements statistically supported?**
Paired cluster bootstrap (2,000 draws, identical resamples for both models). Verdict labels and BH q (70 primary tests): locked GNN vs ExtraTrees A supported (+0.029, q 0.012), B supported (+0.030 [+0.004, +0.055], q 0.048), E supported (+0.063, q 0.002); vs CNN supported on A, B, E (q 0.002); rank-gauss A supported (+0.019, q 0.050), B supported (+0.024, q 0.060), E not supported (q 0.244); base-pair edges A supported (q 0.031), B not supported (+0.002, q 0.860), E supported (q 0.002); ensembles 4-architecture vs single seed supported. Several labels sit at q around 0.05, so we call them modest. Seed variation is reported separately.

**Q6. Noise ceiling for the label?**
Repeats exist for 55 (sequence, protein) groups, 155 measurements from 24 sequences. Agreement depends on the method (95% bootstrap CI over groups): first two measurements 0.664 [0.42, 0.83], random single pair 0.465 [0.19, 0.70], all within-group pairs in both orders 0.786 [0.44, 0.85], group-mean leave-one-out 0.636 [0.34, 0.79]; per protein CIs are wider and several include zero. The 9 groups with 6 to 8 measurements dominate the all-pairs figure, and only 2 groups are in B test. An indicative reliability measure, not an upper bound. The 0.757 in the project docs is a clipped Pearson.

**Q7. Why do some models have one seed?**
Compute. The locked recipe, the ablation pairs and the agnostic C/D models have 3 seeds (42, 123, 2026); CORAL on A, C, D, E and ridge are seed 42 only (hollow markers in fig03 and fig09). final_seed_reconciliation.csv lists the seeds used.

## Negative result and scope

**Q8. Did outside information really not help?**
Not in what we tested: GNN + CORAL features -0.067 [-0.099, -0.034] on TEST B; GNN + Omni -0.012 [-0.031, +0.006] (not supported); external MS2 affinity vs data-only +0.005 [-0.001, +0.011] (not supported, q 0.172); frozen and adapted Omni and CORAL far below the GNN (B test 0.297 and 0.288 vs 0.407); ViennaRNA +0.005 (VAL, not significant). Scope: frozen and adapted CORAL and OmniBinder, one MS2 library, ViennaRNA; untested: fine-tuning on affinity, larger LoRA sweeps, affinity data for PP7 or Qb.

**Q9. Why not fully fine-tune the large models?**
Time-limited. We tested adaptation of 1, 2, 4 blocks and LoRA against a matched lr-0 control (no gain), intermediate layers, regularisation. The claim that Omni's pooled advantage is between-protein calibration is an interpretation not reproduced by our linear probe.

**Q10. Why does the external affinity data not bridge assays?**
Demonstrated: library 19 nt, median 4 edits from wild type vs 12 in our MS2 rows, 95.8% at the detection floor, 3.4% exact overlap; on identical sequences external -dG and rscore do not correlate (MS2 -0.04, 95% CI -0.17 to +0.10, n=234). Hypothesis, not shown: binding vs cellular repression mismatch.

## Generalisation

**Q11. Why is the C/D result modest?**
Protein-agnostic GNN TEST per fold: C 0.384 (PP7), 0.342 (MS2), 0.393 (Qb); D 0.281, 0.380, 0.348; fold means over seeds C 0.361, D 0.323. The model never sees the held-out protein and the three proteins differ in dynamic range and reliability; absolute-error metrics are not meaningful across proteins (calibration), and ranking is about 0.32 to 0.36 against 0.41 within a seen protein on B. Only three proteins (MS2 and Qb homologous), so each fold is a case study. Its advantage over agnostic ExtraTrees is established only on C_Qb (+0.029, q 0.009), suggestive on C_MS2, not established elsewhere (D_PP7 -0.037). Pooled-quantile back-mapping beat a global transform on most folds (suggestive).

**Q12. Why not use protein-id embeddings on C and D?**
An embedding for the held-out protein is never trained (its rows are absent from train and validation), so a locked GNN with a protein id would answer a different question and the audit forbids it (condition 1). C/D use the protein-agnostic variant. In C/D validation the id model would be scored on development proteins only, which is seen-protein performance (e.g. C validation 0.44 for the agnostic GNN) and is not comparable with test.

**Q13. What about novel folds?**
Not independently evaluated: 97.76% of B validation and 96.31% of B test sequences share an exact dot-bracket with a training sequence (388 distinct structures in the whole library). B tests new sequence neighbourhoods, not new shapes. The 80 validation rows with unseen folds are too few to conclude.

**Q14. E rose from validation to test; is that generalisation?**
Not cleanly. E has no buffer: 30.9% of test and 32.6% of validation sequences lie within 2 edits of train, validation is small (672 sequences) and families are unbalanced in test. The +0.025 gap CI includes zero. We label E as partly near-duplicate extrapolation.

## Method choices

**Q15. Do base-pair edges matter?**
Small and configuration dependent. TEST backbone+base-pair minus backbone-only: A +0.020, B +0.002 (not supported), E +0.047. VAL retrained pairs: -0.000 to +0.028, larger with protein id at head or own-WT distance. Inference-time zeroing (0.442 to 0.210) measures reliance, not necessity. The no-edge control (0.333 vs 0.401) is one seed, VAL.

**Q16. Is rank-gauss valid?**
Per-protein quantiles from train rows only, mapped back through train quantiles; metrics on the original scale. It improves ranking on A and B (+0.019, +0.024) and not significantly on E; it does not improve absolute error (RMSE on E +0.37 worse, R2 -0.031) and does not denoise. Per-protein z alone gives no gain, so it is not scale equalisation.

**Q17. Can this be compared with Katz et al.?**
No. Their reported correlation used different splits, evaluation and metrics, so we claim no comparability and no state-of-the-art. Our primary benchmark is a sequence-neighbourhood split with macro per-protein Spearman.

**Q18. Why did cross-family ensembles not help?**
Residuals correlate 0.62 to 0.79 across families; the best blend on B validation (ridge stack 0.437) stays below the GNN ensemble.

## Insight

**Q19. What did you learn about recognition biology?**
Correlational (VAL, designed library): one shared scoring axis across PP7, MS2 and Qb (SHAP profiles correlate 0.97 to 0.99); stability (mfe) is the strongest descriptor; sequence content beats structure descriptors; the 5' overhang is the most sensitive region; protein identity acts mostly as an offset. Errors grow with distance to the nearest training sequence (0.532 at 3 edits to 0.393 at 6+, wide CIs, confounded with length and mfe). Failures: most stable folds and top binders. No causal claim.

**Q20. Can this design binders?**
Not demonstrated. Ranking among strong binders is poor (recall of true top 10% 0.38, 0.18, 0.18 for PP7, MS2, Qb); any proposed hairpin needs experimental validation with a stated falsification test.

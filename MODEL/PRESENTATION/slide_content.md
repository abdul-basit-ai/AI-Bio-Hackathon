# Slide content

Rules: TEST = locked final evaluation (MODEL/RESULTS). VAL = validation (tag every validation number). CIs are 95% paired or single-model cluster bootstraps (2,000 draws). Audit verdict: PASS WITH LIMITATIONS. Do not compare with Katz et al.: different splits, protocol and metrics. No state-of-the-art claim.

## 1. Biological problem
- Phage coat proteins (PP7, MS2, Qb) each bind one hairpin and repress replicase translation.
- Screen: hairpin after an mCherry start codon; bound protein blocks translation; fluorescence drops.
- rscore is a cellular repression score from a dose-response, not a dissociation constant. Figure: fig01.

## 2. Central question
- Can information from outside the assay improve function prediction for this assay?
- Tested: pretrained RNA-protein models, external in-vitro MS2 affinity, thermodynamic features, graph structure; each outside source against a matched data-only control on the same split.

## 3. Dataset and challenges (fig05, fig10)
- 25,063 measurements, 9,850 RNAs (14 to 27 nt), 3 proteins; 97% of rows share an RNA with another row, so row splits would leak.
- rscore range -249 to 43; about 6% of rows below -50 hold 77% of the squared deviation under the global-z target (train, split B). Rank-gauss gives skew -0.01.
- Folds are shared: 97.76% of B validation and 96.31% of B test sequences have an exact dot-bracket string present in training (new sequences, not new shapes).
- Replicates: 55 (sequence, protein) groups, 155 measurements, 24 sequences; agreement depends on the method (first two measurements 0.664, random single pair 0.465, all within-group pairs both orders 0.786, group-mean leave-one-out 0.636; CIs wide, see fig10). The 9 groups of 6 to 8 measurements dominate the all-pairs figure. Indicative, not an upper bound.

## 4. Leakage-controlled evaluation (fig02)
- Five frozen protocols: A RNA site, B sequence neighbourhood (primary, at least 3 edits from other partitions), C leave one protein out, D dual cold, E distance from wild type.
- 166 split checks; hash-pinned manifests; independent audit: PASS WITH LIMITATIONS (conditions: protein-id models never evaluated on held-out proteins; absolute-error metrics only for rscore-scale outputs; cross-protocol exposure and shared validation selection stated).
- Selection on validation only; test opened once after final_evaluation_manifest.json was locked; nothing changed afterwards.
- E has no buffer: 30.9% of test and 32.6% of validation sequences are within 2 edits of train (partly near-duplicate extrapolation). C/D validation holds development proteins only.

## 5. Approaches
- Data-only: assay-only ridge, ExtraTrees and LightGBM, CNN, graph neural networks (sage, gat, gine, rel).
- Outside information: OmniBinder and CORAL (frozen and adapted), GNN hybrids, Buenrostro MS2 affinity (129,248 variants), ViennaRNA features.

## 6. Strongest model: GNN (fig04)
- Nucleotides as nodes; backbone and base-pair edges from the supplied dot-bracket; 4 GraphSAGE blocks; mean pool.
- Protein id and 5 scalars (mfe, 4 wild-type distances) joined after pooling; MLP head; per-protein rank-gauss target fit on train rows only.
- Locked on B validation: 0.458 +- 0.003 (VAL, 3 seeds); the top three recipes were within seed noise.

## 7. Assay-aware targets and structure (fig06, fig07)
- TEST, rank-gauss vs original target (matched GNN rel pair): macro Spearman A +0.019 [+0.002, +0.037], B +0.024 [+0.001, +0.046] (both labelled supported, BH q 0.050 and 0.060), E +0.015 [-0.008, +0.038] not supported.
- Absolute error does not improve: RMSE on E +0.37 [+0.07, +0.68] (worse), R2 on E -0.031; A and B within noise. Rank-gauss helps ranking, not absolute error, and does not denoise.
- Base-pair edges, TEST backbone+base-pair minus backbone-only: A +0.020 [+0.004, +0.036], B +0.002 [-0.015, +0.018] not supported, E +0.047 [+0.026, +0.068]. VAL retrained gains range -0.000 to +0.028 by configuration. Small and configuration dependent.
- No-edge control: 0.333 vs 0.401 (VAL, one seed). Inference-time edge zeroing collapses the model (reliance, not necessity).

## 8. Final held-out results (fig03)
- TEST split B (n = 3,434 rows, 1,354 RNAs, 1,124 clusters), macro Spearman: ridge 0.343, ExtraTrees 0.377, CNN 0.344, OmniBinder 0.297, CORAL 0.288, locked GNN single recipe 0.397 +- 0.012 (mean of 3 seeds), 3-seed mean prediction 0.407 [0.367, 0.448], 4-architecture x 3-seed ensemble 0.418 [0.378, 0.458].
- Paired CIs, locked GNN vs ExtraTrees: A +0.029, B +0.030 [+0.004, +0.055], E +0.063; vs CNN B +0.063 [+0.035, +0.090]; vs ridge B +0.064 [+0.034, +0.094].
- Ensembles: 3-seed vs single seed B +0.010 [+0.004, +0.016] (suggestive); 4-architecture vs single seed +0.021 [+0.011, +0.031] (supported); vs 3-seed +0.011 [+0.001, +0.021] (suggestive, BH q 0.051).
- Test is below validation: VAL (3-seed mean prediction) A 0.483, B 0.467, E 0.390; gap A -0.034 [-0.072, +0.004], B -0.060 [-0.100, -0.019], E +0.025 [-0.011, +0.059] (E not clean generalisation).

## 9. Generalisation across protocols (fig09)
- TEST locked GNN: A 0.449, B 0.407, E 0.415. Models with a protein id cannot be used on a held-out protein.
- Protein-agnostic GNN, TEST (Spearman within held-out protein, 3-seed mean prediction): C PP7 0.384, MS2 0.342, Qb 0.393; D PP7 0.281, MS2 0.380, Qb 0.348. Fold means over seeds: C 0.361, D 0.323.
- Advantage over agnostic ExtraTrees: C_Qb +0.029 supported (BH q 0.009), C_MS2 +0.019 suggestive, others not established (D_PP7 -0.037). Over CNN supported on C_Qb and D_MS2 only.
- Unseen-protein transfer is modest; with three proteins each fold is a case study; MS2 and Qb are homologous.

## 10. External information: negative findings (fig08, fig11)
- VAL B: OmniBinder frozen 0.323 and CORAL adapted 0.31, far below GNN 0.443 to 0.458; adaptation gave no gain over a matched frozen control.
- TEST B paired: GNN + CORAL features -0.067 [-0.099, -0.034] (worse); GNN + Omni -0.012 [-0.031, +0.006] not supported; external MS2 affinity vs data-only +0.005 [-0.001, +0.011] not supported (BH q 0.172). ViennaRNA +0.005 (VAL, 2 of 3 seeds, not significant).
- Why (demonstrated): the external library is local to wild type, 95.8% at the detection floor, 3.4% exact overlap; affinity and rscore disagree on identical sequences. Hypotheses: assay mismatch, pooling loses information.
- Scope: the tested variants did not provide reliable improvements; not a claim that outside information is useless.

## 11. Biology, limitations, future work (fig12; VAL, correlational)
- One shared scoring axis across proteins (SHAP profiles correlate 0.97 to 0.99); stability (mfe) is the strongest descriptor; models fail on the most stable folds and among top binders.
- Errors rise with distance to the nearest training sequence (VAL macro 0.532 at 3 edits to 0.393 at 6+; wide CIs, confounded with length and mfe).
- Limitations: novel RNA folds not independently evaluated (96.31% of B test folds seen); only three proteins; validation reused for selection; test below validation; replicate agreement method dependent.
- Future: new-fold split, more proteins, pretrain-then-finetune on affinity (untested), falsifiable design of one-protein-specific hairpins.

## 12. Conclusion
- A graph model with assay-aware per-protein targets is the strongest approach we tested: TEST B 0.407 (4-architecture ensemble 0.418), best on A, B and E with paired CIs; well below the validation numbers.
- Within what we tested, outside information gave no reliable improvement.
- What generalises is mostly one shared, stability-linked scoring axis, not protein-specific rules; unseen-protein transfer is modest (0.32 to 0.36).
- Archive: S3 s3://interfacehack-a51-905180523122-us-west-2/finalRUN/MODEL/ (PRESENTATION, RESULTS/figures verified).

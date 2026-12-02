# Presentation outline (12 slides, about 12 minutes)

Judging criteria (A51 judging PDF): (i) originality, (ii) generalisation (unseen shapes and proteins; hold a protein out or split by sequence neighbourhood), (iii) scientific rigour (fair splits, real baselines, stated uncertainty, conclusions the evidence supports), (iv) insight into protein-RNA recognition. No leaderboard; negative results count fully.

Conventions: numbers labelled TEST come from the locked final evaluation (MODEL/RESULTS/final_test_metrics.csv, statistical_model_ci_test.csv, statistical_uncertainty.csv); anything else is labelled VALIDATION. Audit verdict: PASS WITH LIMITATIONS (MODEL/RESULTS/leakage_audit.md). The story follows the verified evidence: test is below validation on B and A; the GNN stays best on A, B, E; ensembles help; rank-gauss helps ranking, not absolute error; base-pair edges are small and configuration dependent; the tested external information gave no reliable improvement; unseen-protein transfer is modest; novel RNA folds were not independently evaluated.

| # | slide | message | criterion | figure |
|---|---|---|---|---|
| 1 | Biological problem | Coat proteins bind phage hairpins; the assay measures repression in cells, not affinity | (iv) | fig01 |
| 2 | Central question | Can outside information improve assay-specific function prediction? Tested against matched data-only controls | (i) | none |
| 3 | Dataset and challenges | 25,063 measurements, 9,850 RNAs, heavy negative tail, noisy replicates, shared folds | (iii) | fig05, fig10 |
| 4 | Leakage-controlled evaluation | Five frozen protocols, 166 split checks, independent audit PASS WITH LIMITATIONS, test opened once after the lock | (ii), (iii) | fig02 |
| 5 | Approaches | Trees, CNN, GNN, CORAL, OmniBinder, external MS2 affinity, ViennaRNA | (i) | table |
| 6 | Strongest model | GNN on the nucleotide graph, protein and scalars after pooling | (i), (iv) | fig04 |
| 7 | Assay-aware targets and structure | Rank-gauss improves ranking (A, B) not absolute error; base-pair edges small, configuration dependent | (iii), (iv) | fig06, fig07 |
| 8 | Final held-out results | TEST B 0.407 (single recipe 0.397), ensemble 0.418; GNN best on A, B, E; test below validation | (ii), (iii) | fig03 |
| 9 | Generalisation | A, B, E vs C, D: unseen-protein transfer modest (agnostic GNN 0.32 to 0.36), advantage over trees mostly not established | (ii) | fig09 |
| 10 | External information: negative findings | CORAL, Omni, external affinity, ViennaRNA: no reliable gain | (i), (iii) | fig08, fig11 |
| 11 | Biology, limitations, future work | Shared scoring axis, stability; 96.31% of B test folds seen in training; one-protein models | (iv), (iii) | fig12 |
| 12 | Conclusion | Three takeaways and what would falsify them | all | none |

Time budget: slides 1 to 3 about 3 min, 4 to 6 about 3 min, 7 to 9 about 3.5 min, 10 to 12 about 3 min.

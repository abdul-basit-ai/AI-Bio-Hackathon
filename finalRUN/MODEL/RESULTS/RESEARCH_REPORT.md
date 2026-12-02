# Research report (running draft, validation only)

> Superseded. The authoritative report is `FINAL_RESEARCH_REPORT.md` (test-verified, with confidence intervals, limitations and errata); short version in `EXECUTIVE_SUMMARY.md` and `limitations.md`. Everything below is a development-time validation-only draft, kept unchanged for history. Validation numbers are optimistic; where this draft conflicts with the test CSVs (`final_*.csv`), the audit (`leakage_audit.md`) or `Splitdata/SPLIT_AND_LEAKAGE_GUIDE.md`, trust those. Known conflicts are listed in section 25 of `FINAL_RESEARCH_REPORT.md`.

## 1. Executive summary
- Task: predict `rscore` from an RNA hairpin and a coat protein (PP7, MS2, Qb), on the frozen splits in `Splitdata/v1`. Primary benchmark B (RNA-neighbourhood holdout), model selection on val only.
- Best model on B: a GNN over the nucleotide graph (backbone and base-pair edges), protein-id embedding after pooling, per-row scalars (mfe, WT distances) at the head, trained on per-protein rank-gauss targets. Locked recipe `sage_big_rg_scal`: macro per-protein Spearman 0.458 +- 0.003 (3 seeds); 3-seed ensembles 0.465-0.469, 4-GNN ensemble 0.470 (bootstrap 95% CI about 0.43-0.50; differences between GNN variants are within noise).
- Central question: outside information does not improve generalisation here. Frozen or adapted CORAL and OmniBinder, their features added to a GNN or to trees, external MS2 affinity data (Buenrostro 2014), and ViennaRNA features either do nothing or hurt (differences within seed noise), against a strong data-only baseline.
- What did help: per-protein rank-gauss targets (+0.045 GNN, +0.02 trees) and a structure-aware GNN with protein conditioning after pooling.
- Replicate agreement is method-dependent (0.47 to 0.89 over 55 repeated pairs, wide uncertainty); it is an indicative reliability measure, not an upper bound. Final numbers will come from the audit.

## 2. Implemented architectures
CLASSICAL_ML (ridge, elastic net, random forest, extra trees, LightGBM, XGBoost, CatBoost, SVR); DEEP_LEARNING (CNN, sequence+structure CNN, small Transformer, BiGRU, multitask); GNN (GCN, SAGE, GAT, GIN, GINE, relation-aware, protein-conditioned); CORAL (A1-A4); OMNI (B1-B4, hybrid_gnn); TRANSFER_LEARNING (external MS2 affinity, ViennaRNA, protein transfer matrix); ENSEMBLE; INTERPRETABILITY.

## 3. Results on B (macro Spearman, val, mean over seeds)
| Family | Best experiment | Macro Spearman |
|---|---|---|
| GNN | SAGE / rel / GAT, bb+bp, id after pooling, row scalars, rank-gauss | 0.451-0.458 single, 0.465-0.470 ensembles |
| Ensemble | positive ridge stack, grouped CV on val | 0.437 |
| ViennaRNA features + trees | rank-gauss | 0.416 |
| CNN | seq+struct CNN, separate heads, rank-gauss | 0.393 |
| Trees | ExtraTrees (z target 0.384; rank-gauss about 0.404) | 0.384-0.404 |
| OmniBinder | frozen block 10, rank-gauss | 0.323 |
| CORAL | last 4 RNA blocks + cross layer 1 (rank-gauss: 0.366 pooled) | 0.30-0.31 |
Full per-split table: `model_comparison.csv`, `best_models.md`. Failed and skipped: `failed_experiments.md`.

## 4. Across protocols (locked recipe sage_big_rg_scal, 3 seeds, macro): A 0.473, B 0.458, E 0.371, D_PP7 0.422, D_MS2 0.467, D_Qb 0.451, C_PP7 0.443, C_MS2 0.487, C_Qb 0.468. C and D val contain only seen proteins, so these measure new-RNA generalisation, not transfer to an unseen protein. Unseen-protein proxy on B (train on two proteins, score the third's val rows): agnostic GNN 0.332 / 0.331 / 0.388 (PP7 / MS2 / Qb), about 80% of the in-protein reference.

## 5. Comparisons asked for in the plan
- CORAL vs Omni: both below data-only models; Omni block 10 mean-pooled 0.32 macro vs CORAL 0.30-0.31.
- Frozen vs intermediate: intermediate layers beat final-layer pooling for both models (CORAL 0.17 to 0.29 macro, Omni 0.27 to 0.31).
- Shallow vs deeper adaptation: no gain from adaptation over matched frozen controls for Omni; CORAL gains about 0.03 from adapting the last 4 RNA-encoder blocks.
- With vs without GNN: adding frozen Omni or CORAL to the GNN lowers macro in every seed (0.443 to 0.405 / 0.348).
- Backbone-only vs base-pair GNN: about 0.00 protein-agnostic and +0.02 when protein identity follows pooling (suggestive); removing all edges costs 0.05.
- Classical vs deep learning: GNN above CNN above trees; the gaps are 0.04-0.06 macro.
- External biological information: no reliable benefit (Omni PCA features, affinity feature, hybrids); ViennaRNA +0.005 not significant.

## 6. Interpretability and insights
See `INTERPRETABILITY/FINDINGS.md` and `scientific_findings.md`: a single shared RNA scoring axis across proteins, folding energy as top descriptor, failure on the most stable folds and on ranking among top binders, no complementarity between model families.

## 7. Limitations
Validation-only claims. One seed on several splits. Replicate ceiling is estimated from 55 pairs. C/D val cannot test unseen-protein transfer. The Omni adaptation sweep is thin (one depth and learning rate each). Early stopping and reporting use the same val set.

## 8. Next hypotheses
Fold-novel split evaluation (needs user approval), lower-dimensional regularised pretrained branches, ranking losses restricted to the top binders, ensembling seeds of the final GNN, and a locked-config test evaluation when the user authorises it.

## 9. Reproduction and S3
Scripts and commands are in each experiment folder (`README.md`, `repro.sh`). Archive root: `s3://interfacehack-a51-905180523122-us-west-2/finalRUN/MODEL/`; per-experiment URIs are in the registry and in each `artifacts_manifest.json`.

## 10. Status
All agents are done. The GNN agent finished the diversity ensemble (no measurable gain), top-binder loss variants (none fixes the weakness without costing macro) and the locked recipe on 9 splits (`GNN/LOCKED_CONFIG.md`). Figures from the interpretability analysis are copied to `figures/`. See `research_state.json` and `experiment_queue.json`.

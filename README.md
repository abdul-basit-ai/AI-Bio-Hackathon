# A51 hackathon: predicting rscore from an RNA hairpin and a coat protein (PP7, MS2, Qb)

Question: can outside information (pretrained RNA-protein models, external affinity data, folding software) improve assay-specific function prediction beyond models trained on the hackathon data alone? Answer, within what was tested: no reliable improvement; the gains came from target handling and a structure-aware graph model.

Start here: `MODEL/RESULTS/EXECUTIVE_SUMMARY.md` (1 to 2 pages), then `MODEL/RESULTS/FINAL_RESEARCH_REPORT.md` (full report with confidence intervals, errata and reproduction), `MODEL/RESULTS/limitations.md`, and the plain-language `MODEL/RESULTS/FINAL_RESEARCH_REPORT.md (Appendix A)`. Splits and leakage guide: `Splitdata/SPLIT_AND_LEAKAGE_GUIDE.md`.

## Strongest verified results (held-out TEST; macro per-protein Spearman; 95% paired grouped-bootstrap CIs)

| result | value |
|---|---|
| Primary protocol B, locked GNN `sage_big_rg_scal`, mean of 3 seeds | 0.397 +- 0.012 (validation 0.458, optimistic) |
| B, 3-seed ensemble of the locked recipe | 0.407 (0.367 to 0.448) |
| B, 4 architectures x 3 seeds ensemble | 0.418 (0.378 to 0.458); validation-test gap -0.052 (-0.091 to -0.012) |
| A / E, locked GNN (3-seed mean) | 0.441 / 0.392 (E has no buffer between partitions) |
| Held-out protein, protein-agnostic GNN, C / D (3 seeds) | 0.361 / 0.323 within-protein Spearman |
| Rank-gauss target (ranking), A / B / E | +0.019 supported / +0.024 supported / +0.015 not supported |
| GNN minus CNN, minus ExtraTrees on B | +0.063 supported, +0.030 supported |
| Adding frozen CORAL / Omni to the GNN on B | -0.067 supported / -0.012 not supported |
| External MS2 affinity on B | +0.005 not supported |

Ranking and absolute accuracy are separate: rank-gauss improves ranking but RMSE and R2 are worse on A and E, and R2 is negative on several held-out-protein folds. No state-of-the-art claim and no comparison with the original published numbers is made.

## Scientific contribution

A leakage-audited, five-protocol evaluation with a locked test run and paired uncertainty estimates; a protein-agnostic GNN for held-out proteins (the protein-id model was shown to be invalid there); a test-verified negative result for the tested external information; and a demonstration that selection on validation overstates performance (B validation 0.458 to test 0.397).

## Limitations (details in `MODEL/RESULTS/limitations.md`)

Validation sets are shared across protocols and test sets are exposed to design choices made under other protocols (M1); the absolute scale of an unseen protein is not identifiable (M3); C is not a clean unseen-protein test (M4); B does not test novel RNA folds (96.31% of B test sequences share an exact dot-bracket string with train); E has no buffer; some results are single-seed; many comparisons exist on B only; 70 comparisons without multiplicity correction in the CIs; replicate agreement is method dependent and not an upper bound.

## Folder map

| path | content |
|---|---|
| `rawdata/` | original data (read-only) |
| `Splitdata/` | frozen splits `v1/`, `SPLIT_AND_LEAKAGE_GUIDE.md`, `guide_checks/` (read-only) |
| `code/splitting/` | split construction and `validate.py` |
| `docs/` | problem statement, judging criteria, dataset README |
| `MODEL/` | all models, experiments, evaluation, statistics, presentation (see `MODEL/README.md`) |
| `MODEL/RESULTS/` | reports, final tables, registry, manifests, figures |
| `initial_guide_plan.md`, `final_phase_spec.md`, `agents.md`, `worklog.md` | plan, final-phase specification, agent rules, single worklog |

## Reproducibility

Environment: `PY=/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python`. Verify the frozen splits: `$PY code/splitting/validate.py`. Re-run audits: `MODEL/FINAL_EVALUATION/audit/README.md`. Train one locked-recipe run: `$PY MODEL/GNN/sweep.py --name sage_big_rg_scal --split B --seed 42 --force`. Full command lists: section 20 of `MODEL/RESULTS/FINAL_RESEARCH_REPORT.md`.

## How to rerun the locked evaluation

The manifest `MODEL/RESULTS/final_evaluation_manifest.json` is locked (version 1; sha256 of the splits, checkpoints and evaluation code recorded); do not rebuild or edit it. To regenerate test predictions, tables and statistics from the locked configuration:
```
cd MODEL/FINAL_EVALUATION/code
$PY run_gnn_family.py --model all ; $PY run_omni.py ; $PY run_classical.py --model all ; $PY run_tl.py
for sd in 42 123 2026; do $PY run_coral.py --split B --seed $sd; done
for s in A E C_PP7 C_MS2 C_Qb D_PP7 D_MS2 D_Qb; do $PY run_coral.py --split $s --seed 42; done
$PY make_ensembles.py ; $PY compute_metrics.py ; $PY ablations.py ; $PY register_final.py
cd ../../STATISTICAL_ANALYSIS
$PY run_test_analysis.py --stage comparisons --group cluster_id ; $PY run_test_analysis.py --stage models --group cluster_id ; $PY run_test_analysis.py --stage merge ; $PY finalize_test_outputs.py ; $PY check_final_metrics.py results_test
```
Id-embedding models must never be applied to C or D test; use the protein-agnostic models.

## S3

Archive: `s3://interfacehack-a51-905180523122-us-west-2/finalRUN/`; verified listing and key URIs in `MODEL/RESULTS/s3_artifacts_manifest.json`.

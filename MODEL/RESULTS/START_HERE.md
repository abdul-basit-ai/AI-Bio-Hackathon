# Start here

Read in this order:

1. `EXECUTIVE_SUMMARY.md`: one-page headline results.
2. `FINAL_RESEARCH_REPORT.md`: the authoritative, most detailed report. Sections 1 to 26 are the locked test evaluation, section 27 is the post-hoc addendum (GNN_prior, template features v2), Appendix A is a plain-language guide to data, splits and metrics.
3. `model_family_comparison.md`: CNN, GNN baseline, GNN_prior and hybrid tables on test.
4. `limitations.md` and `leakage_audit.md`: what the results can and cannot claim.

Supporting files:

| File | Content |
|---|---|
| `scientific_findings.md` | Biological and modelling insights |
| `final_test_metrics.csv`, `per_protein_results.csv`, `final_model_comparison.csv`, `ablation_results.csv` | Test numbers |
| `statistical_model_ci_test.csv`, `statistical_uncertainty.csv`, `val_test_gap.csv`, `final_seed_reconciliation.csv` | Confidence intervals and validation versus test gap |
| `final_evaluation_manifest.json`, `final_evaluation_manifest_gnn_prior_addendum.json` | Locked evaluation manifests. The addendum covers GNN_prior only. Do not edit. |
| `experiment_registry.csv` | Registry of every run. Required by `MODEL/COMMON/registry.py` and the audit scripts. |
| `s3_artifacts_manifest.json`, `figures/` | S3 listing and figures |
| `_superseded/` | Old validation-only tables (`best_models.md`, `model_comparison.csv`) and the script that made them. Do not quote. |

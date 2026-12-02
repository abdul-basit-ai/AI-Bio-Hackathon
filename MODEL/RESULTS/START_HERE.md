<div align="center">

# 🧭 Start Here
### Reading guide to the reports, final tables and figures in this folder

![guide](https://img.shields.io/badge/reading%20path-4%20steps-blue)
![evaluation](https://img.shields.io/badge/test%20evaluation-locked-red)
![manifests](https://img.shields.io/badge/manifests-do%20not%20edit-red)

</div>

> Read the four steps below in order, then use the supporting files for the underlying numbers.

⬅️ [Main README](../../README.md) · [MODEL overview](../README.md)

---

## 📖 Reading path

1. 📄 [`EXECUTIVE_SUMMARY.md`](EXECUTIVE_SUMMARY.md): one-page headline results.
2. 📘 [`FINAL_RESEARCH_REPORT.md`](FINAL_RESEARCH_REPORT.md): the authoritative, most detailed report.
   - Sections 1 to 26 are the locked test evaluation.
   - Section 27 is the post-hoc addendum (GNN_prior, template features v2).
   - Appendix A is a plain-language guide to data, splits and metrics.
3. 📊 [`model_family_comparison.md`](model_family_comparison.md): CNN, GNN baseline, GNN_prior and hybrid tables on test.
4. ⚠️ [`limitations.md`](limitations.md) and [`leakage_audit.md`](leakage_audit.md): what the results can and cannot claim.

---

## 📁 Supporting files

| File | Content |
|---|---|
| [`scientific_findings.md`](scientific_findings.md) | Biological and modelling insights |
| [`final_test_metrics.csv`](final_test_metrics.csv), [`per_protein_results.csv`](per_protein_results.csv), [`final_model_comparison.csv`](final_model_comparison.csv), [`ablation_results.csv`](ablation_results.csv) | Test numbers |
| [`statistical_model_ci_test.csv`](statistical_model_ci_test.csv), [`statistical_uncertainty.csv`](statistical_uncertainty.csv), [`val_test_gap.csv`](val_test_gap.csv), [`final_seed_reconciliation.csv`](final_seed_reconciliation.csv) | Confidence intervals and validation versus test gap |
| 🔒 [`final_evaluation_manifest.json`](final_evaluation_manifest.json), [`final_evaluation_manifest_gnn_prior_addendum.json`](final_evaluation_manifest_gnn_prior_addendum.json) | Locked evaluation manifests. The addendum covers GNN_prior only. **Do not edit.** |
| [`experiment_registry.csv`](experiment_registry.csv) | Registry of every run. Required by [`MODEL/COMMON/registry.py`](../COMMON/registry.py) and the audit scripts. |
| [`s3_artifacts_manifest.json`](s3_artifacts_manifest.json), [`figures/`](figures/) | S3 listing and figures |
| 🗄️ [`_superseded/`](_superseded/) | Old validation-only tables (`best_models.md`, `model_comparison.csv`) and the script that made them. **Do not quote.** |

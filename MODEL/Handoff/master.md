# A51 project handoff (master document)

Project: predict the continuous `rscore` (in-vivo repression score, not an affinity) of an RNA hairpin against one coat protein (PP7, MS2 or Qb), and test whether outside information improves assay-specific function prediction beyond models trained on the hackathon data alone.

Written 2026-12-02 for a teammate who has never seen the project. Every number is taken from a file in the repository; the file is cited next to it. Validation numbers are marked **VAL**, held-out test numbers are marked **TEST**. TEST numbers come from one locked evaluation (manifest locked 2026-12-02T09:36:19Z, before any test prediction). Where documents disagree this handoff follows, in order: the TEST CSVs in `MODEL/RESULTS/` (`final_test_metrics.csv`, `statistical_uncertainty.csv`, `statistical_model_ci_test.csv`, `val_test_gap.csv`), the audit `MODEL/RESULTS/leakage_audit.md`, `Splitdata/SPLIT_AND_LEAKAGE_GUIDE.md`, the corrections sections of `MODEL/RESULTS/scientific_findings.md` and the errata (section 25) of `MODEL/RESULTS/FINAL_RESEARCH_REPORT.md`, and only then older findings files. All paths are relative to `/home/ec2-user/SageMaker/finalRUN/` unless they start with `/`.

Metric used everywhere unless stated: macro per-protein Spearman (Spearman inside each protein, then averaged). For protocols C and D the test set holds one protein, so it equals the Spearman inside the held-out protein. Confidence intervals (CI) are 95% paired grouped bootstrap intervals (2,000 resamples over `cluster_id`).

## Table of contents

0. Status board and how to use this handoff
1. DATA/EDA
2. split_data
3. architecture_exploration
4. leakage_and_rigor_audit_results
5. interpretability_and_biology
6. external_information_conclusion
7. final_results_summary
8. running_and_pending_work
9. reproducibility_and_S3
10. glossary and file index

---

## 0. Status board and how to use this handoff

### 0.1 Status board

State of the repository checked on 2026-12-02 between 11:35 and 11:50 UTC (running processes and run folders inspected on the filesystem).

| item | state | owner folder | where results will appear | what the reader should do |
|---|---|---|---|---|
| Splits v1 (A, B, C x3, D x3, E) | done, frozen | `Splitdata/v1/` | `Splitdata/v1/manifests/` | Never regenerate. Verify with `code/splitting/validate.py` (166 checks). |
| Leakage and rigor audit | done (PASS WITH LIMITATIONS) | `MODEL/FINAL_EVALUATION/audit/` | `MODEL/RESULTS/leakage_audit.md` | Quote the limitations M1 to M4 next to every test number. |
| Locked TEST evaluation | done, manifest locked | `MODEL/FINAL_EVALUATION/` | `MODEL/RESULTS/final_*.csv` | Do not rebuild the manifest. Do not tune against test. |
| Statistics (paired bootstrap, 70 comparisons) | done | `MODEL/STATISTICAL_ANALYSIS/` | `MODEL/RESULTS/statistical_uncertainty.csv`, `statistical_model_ci_test.csv`, `val_test_gap.csv` | Use these for any "is it significant" question. |
| Final reports, presentation material | done | `MODEL/RESULTS/`, `MODEL/PRESENTATION/` | see section 7 | Read `EXECUTIVE_SUMMARY.md` first. |
| GNN with crystal-template features (v1 twin versus v2 versus shuffled control) | done, not adopted | `MODEL/GNN_templatefeat/` | `MODEL/GNN_templatefeat/FINDINGS.md`, `results/tables.md`, `results/summary_all.csv`; registry family `GNN_TEMPLATE` (170 rows) | Validation only, test closed. Section 3.12. |
| GNN v3 feature versions v3a to v3e and bundle v3x | done, null result (no version met the pre-registered rule; v1 stays locked) | `MODEL/GNN_v3/` | `MODEL/GNN_v3/FINDINGS.md`, `results/b_selection_paired.csv`; registry family `GNN_V3`; section 3.13 | Validation only, test closed. Nothing to wait for. Keep v1 locked. The test command exists but is not recommended and needs the owner's approval. |
| S3 copy of `experiment_registry.csv` | done | `MODEL/RESULTS/experiment_registry.csv` | `s3://interfacehack-a51-905180523122-us-west-2/finalRUN/MODEL/RESULTS/experiment_registry.csv` | Full `finalRUN/` sync completed after all agents finished; dry run listed 0 files left. |
| S3 archive of `GNN_templatefeat/` and `GNN_prior/` | done | `MODEL/GNN_templatefeat/`, `MODEL/GNN_prior/` | `s3://.../finalRUN/MODEL/GNN_templatefeat/`, `.../GNN_prior/` | Both verified by their agents (1259 and 250 files) and covered by the final sync. |
| `MODEL/RESULTS/s3_artifacts_manifest.json`, `model_comparison.csv`, `_superseded/best_models.md` | intentionally not regenerated (validation-only tables; use `final_*.csv` for TEST) | `MODEL/RESULTS/` | same files | The manifest was listed before it was uploaded and before the two new folders existed; `model_comparison.csv` and `_superseded/best_models.md` are validation-only tables that were deliberately not regenerated (errata item 17). Use `final_*.csv` for TEST. |
| `worklog.md` section "Unfinished work" | done | `worklog.md` | same file | Rewritten after all agents finished. |
| `MODEL/GNN/LOCKED_CONFIG.md`, `FINAL_RESEARCH_REPORT.md`, `FINAL_RESEARCH_REPORT.md (Appendix A)` early sections | validation-era text, pointers added | those files | same files | Quote TEST numbers only from `FINAL_RESEARCH_REPORT.md` and `final_*.csv`. |
| Fold-novel split | blocked, needs the owner's approval | not created | would be a new `Splitdata/` version | Do not create it without approval (section 0.4). |
| TEST evaluation of any new GNN version | blocked, needs the owner's approval | not created | would use `MODEL/FINAL_EVALUATION/` procedure | Do not run test predictions for the running experiments without approval. |

### 0.2 Folder map of `/home/ec2-user/SageMaker/finalRUN`

| path | content |
|---|---|
| `rawdata/` | `interactions.csv` (sha256 `966779257b538aef9f8f114bc660fb66cc0e11d96b560702eb4e6aee6e1e9ed7`) and `RBPs.csv` (`1604fed7f3610fa213c781a9eb6217e186c0565f1e5d4ae9b73a43d599881c4f`). Read-only. |
| `docs/` | hackathon problem statement and judging criteria (PDF) and the dataset `README.md`. |
| `Splitdata/` | `v1/` (frozen manifests, `sequence_table.csv`, `split_config.json`, `stats/`, `figures/`, `README.md`), `SPLIT_AND_LEAKAGE_GUIDE.md`, `guide_checks/` (checker scripts g1 to g9 and expected output), `share_template_features.zip` (a feature package supplied by a collaborator; input of the `GNN_templatefeat` experiment, treated as untrusted and never executed in place). |
| `code/splitting/` | `make_splits.py`, `common.py`, `audit.py`, `stats.py`, `figures.py`, `validate.py`, `run_all.sh`, `tests/`, `requirements.lock.txt`. |
| `MODEL/` | all models and evaluation; see `MODEL/README.md`. Families: `CLASSICAL_ML/`, `DEEP_LEARNING/`, `GNN/`, `CORAL/`, `OMNI/`, `TRANSFER_LEARNING/`, `ENSEMBLE/`, `INTERPRETABILITY/`, plus `COMMON/` (shared code), `FINAL_EVALUATION/`, `STATISTICAL_ANALYSIS/`, `PRESENTATION/`, `RESULTS/`, `GNN_templatefeat/` (running) and `GNN_v3/` (finished, null), and this `Handoff/`. |
| `MODEL/RESULTS/` | reports, final tables, registry, locked manifest, S3 manifest, figures. |
| `MODEL/PRESENTATION/` | outline, slide content, speaker notes, jury Q&A, one-page summary, 12 figures. |
| `README.md`, `initial_guide_plan.md`, `final_phase_spec.md`, `agents.md`, `worklog.md` | project README, original plan, final-phase specification, permanent agent rules, the single worklog. |
| S3 | bucket `interfacehack-a51-905180523122-us-west-2`, prefix `finalRUN/`, mirrors this tree without virtual environments and public weights (`finalRUN/MODEL/`, `Splitdata/`, `code/`, `docs/`, `rawdata/`). |
| Python environment | model code: `PY=/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python` (torch, transformers, peft, sklearn, lightgbm, xgboost, catboost, shap, rapidfuzz, networkx). Splitting code: its own `finalRUN/.venv` with versions pinned in `code/splitting/requirements.lock.txt`. |
| Earlier EDA | `/home/ec2-user/SageMaker/EDA/` (outside `finalRUN`, described in section 1.1). |

### 0.3 How the registry works and the project rules

- Every experiment writes a row to `MODEL/RESULTS/experiment_registry.csv` through `MODEL/COMMON/registry.py` (`log(row)`; file lock; key = exp_id, split, seed; a rerun replaces its row). Columns: exp_id, family, arch, hypothesis, split, seed, status, archive_status, val_* metrics, train_spearman, trainable_params, train_seconds, peak_gpu_mb, config, local_path, s3_uri, notes, timestamp. Status values: Completed 954, Screening only 71, Skipped 4, Failed 2 (1,031 rows at 11:48 UTC on 2026-12-02; the count grows while jobs run). Final-evaluation rows use family `FINAL_EVALUATION` and split `TEST_<split>` and store TEST values in the `val_*` columns (errata item 17), so never read those columns as validation.
- `MODEL/COMMON/s3util.py` archives a run folder to S3 under its relative path and `restore_check` verifies it. Each run folder holds `config.yaml`, `results/metrics.json`, predictions, `training_log.csv`, `artifacts_manifest.json` (with the S3 URI), `repro.sh` and often `best.pt`.
- Rules from `agents.md` that bind everyone: (1) the splits are frozen, never regenerate, edit or re-seed them; (2) select hyperparameters and checkpoints on `val` only; treat `test` as closed unless the user explicitly requests a final evaluation; (3) never use `excluded` rows; (4) start every protocol and fold from a clean initialisation; (5) report skipped folds and why; (6) **no comments in any code file** (remove any you find); (7) keep **exactly one worklog**, `worklog.md` in the repository root, with sections Goal, Current instructions, Owners, Unfinished work, Decisions, State, updated as state changes; do not create duplicate worklogs.

### 0.4 Not done and open decisions for the owner

| open item | why it is open | who decides |
|---|---|---|
| Fold-novel split (unseen dot-bracket string and at least 3 edits) | B shares an exact fold with train for 97.76% of val and 96.31% of test sequences; v1 cannot test fold generalisation. Needs a new split version. | the owner (approval required) |
| TEST evaluation of any new GNN version (template features; v3 is not recommended) | Test sets are closed; the locked procedure refuses unless the manifest is locked; a prepared command exists in `MODEL/GNN_templatefeat/README.md` and has NOT been run. | the owner (approval required) |
| Stronger regularisation of the pretrained branches in GNN hybrids and unpooled token features | Untested; the "frozen features hurt" result is limited to the tested configuration (`MODEL/GNN/FINDINGS.md`). | open research choice |
| Wider Omni adaptation sweep (learning rates, ranks, depths, seeds) | Omni adaptation has one extraction depth, one full-FT learning rate, one LoRA setting, 1 to 2 seeds, six aborted runs. | open research choice |
| Fine-tuning on affinity data, affinity data for PP7 or Qb | Not run; only a feature from one MS2 library was tested, on B only. | open research choice |
| Replicate analysis limits | 55 groups, 155 measurements, 24 sequences (mostly wild types, controls, literature sites); agreement is method dependent and is not an upper bound. More repeats would be needed for a real noise model. | open |
| Single-seed items | ridge, global-transform agnostic GNN control, CORAL A4 on A, E, C, D. | open |
| 4-architecture ensemble on A, E, C, D | exists for B only (members chosen on B VAL). | open |
| Pretrained-weight licences and pretraining overlap | CORAL, OmniBinder, ESM-2 licence status not documented in the files; pretraining corpora cannot be audited. | to confirm before any release |
| External-data overlap check for A, C, D, E | strict removal was run for B only. | open |
| Design of selective binding sites (hackathon "design" direction) | not attempted. | open |
| Ranking of the strongest binders | all tried loss variants failed to fix it without hurting the full range. | open research |

---

## 1. DATA/EDA

### 1.1 Everything in `/home/ec2-user/SageMaker/EDA` (read-only reference, outside `finalRUN`)

| file or folder | what it contains |
|---|---|
| `README.md` | one-screen guide; reproduce everything with `bash code/run_all.sh` (10 to 15 minutes on 2 vCPU; needs pandas, numpy, scipy, scikit-learn, matplotlib, networkx, rapidfuzz, ViennaRNA). |
| `agents.md`, `worklog.md` | copy of the agent rules (no code comments, one worklog) and the worklog of the later embedding-review task (goal, instructions about RiNALMo and GINFINITY embeddings, structure-only embedding proposal). |
| `A51_EDA_notebook.ipynb`, `A51_EDA_notebook.html` | the whole EDA in one notebook (why each analysis, code, inline figures and tables, short findings); the HTML is a read-only copy. |
| `add_bp_distance.ipynb`, `add_paper_onehot.ipynb` | notebooks that build the data files `interactions_with_bp_distance.csv` and `interactions_with_bp_distance_onehot.*` (base-pair-distance feature and the paper's one-hot encoding, shape 25063 x 50 x 9: 4 sequence channels and 5 structure channels LS, B, US, L, N). |
| `split_qb_and_new_rna.ipynb` | builds the Qb-held-out split of the earlier work (section 2.9). |
| `tools/` | `build_notebook.py` (assembles the notebook from `code/`) and `run_notebook.py` (executes it). |
| `code/` | `common.py`, `run_all.sh`, and scripts `s01_audit.py` (file/schema/identity audit), `s02a_distance.py` (all-pairs Levenshtein), `s02b_splits.py` (EDA splits), `s02c_coverage_leakage.py`, `s03_target_repeats.py`, `s04_sequence.py`, `s05_structure.py`, `s06_mutations_hypotheses.py`, `s07_specificity.py`, `s08_landscape.py`, `s09_final_checks.py`. |
| `a51/data/` | source files `interactions.csv`, `RBPs.csv`, `README.md`; the derived `interactions_with_bp_distance*.csv/npz` and `.metadata.json`; `splits_qb_new_rna_seed42/` (the earlier Qb-held-out split: `pair_split_manifest.csv`, `train_ids.csv`, `validation_ids.csv`, `test_new_protein_ids.csv`, `test_new_rna_ids.csv`, `test_new_both_ids.csv`, `excluded_qb_validation_rna_ids.csv`, `aptamer_groups.csv`, `split_config.json`); `synrbpbind_encoding_reference/` (`Data.xlsx`, `structure_matrix.mat`, `TSS.txt`, `mc.txt`, reference files of the original paper's encoding). |
| `a51/docs/` | the two hackathon PDFs (problem statement, judging criteria). |
| `derived/` | large intermediates (distance matrix `dist_levenshtein.npy`, `dist_index.csv`, `alignments.pkl`, `identity_groups.csv`, `seq_table_v2/v3.csv`, `seq_table_with_topology.csv`, `topology.csv`, pair tables, epistasis squares); safe to delete, regenerated by the pipeline. |
| `outputs/tables/` | 127 CSV/JSON tables; every number quoted in the EDA report (prefixes 01 integrity, 02 coverage and leakage, 03 target, 04 repeats, 05 sequence, 06 structure, 07 mutations and hypotheses, 08 specificity, 09 landscape, 10 final checks). |
| `outputs/figures/` | Fig 1 to 10 (`fig01_coverage` ... `fig10_landscape`, plus `fig06b_mfe`). |
| `outputs/splits/` | the two frozen EDA split manifests (`split_manifest_sequences.csv`, `split_manifest_rows.csv`, `split_spec.json`). |
| `outputs/logs/` | run logs of each script. |
| `reports/EDA_REPORT.md` | main EDA report (start here). `SPLIT_SPEC.md` (EDA split specification), `DATA_DICTIONARY.md`, `FEATURE_DICTIONARY.md`, `BASELINE_HANDOFF.md` (the contract for a baseline ladder), `COMBINED_EMBEDDING_PLAN.md` (plan to combine RiNALMo and GINFINITY embeddings), `COMBINED_EMBEDDING_REVIEW.md` (review of those experiments), `RNA_EMBEDDING_MODEL_SHORTLIST.md` (shortlist of RNA embedding models with licences, provisional). |
| `reviews/combined_embedding_20261201/` | the local mirror of an earlier teammate pipeline (`code/cmb`, `code/scripts` 00 to 12, `results/`) and the independent re-checks (`review_checks/`: saved-prediction audit, independent paired comparisons, specificity-scale audit, `audit_summary.json`), the inputs it read (`review_inputs/`: RiNALMo embeddings 9850 x 1280, GINFINITY structure embeddings 388 x 128, the interaction tables) and `review_inventory.json`. |

### 1.2 The dataset

Source: Katz et al., Nature Communications 12:1576 (2021), CC BY 4.0, published screen in living E. coli (`docs/README.md`). Files `rawdata/interactions.csv` and `rawdata/RBPs.csv`, joined on the protein name.

| fact | value | source |
|---|---|---|
| measurements (rows) | 25,063 | `docs/README.md`, `Splitdata/v1/stats/dataset_audit.json` |
| unique RNA sequences | 9,850 (14 to 27 nt); 24,963 unique RNA-protein pairs | `dataset_audit.json` |
| rows per protein | PP7 8,542; MS2 8,526; Qb 7,995 | `docs/README.md` |
| sites measured against 3 / 2 / 1 proteins | 6,003 / 3,107 / 740 sequences | guide section 1 (`g6`) |
| rows that share their RNA with another row | 97.05% | guide (`g6`) |
| binders (rscore > 3.5) | PP7 987, MS2 683, Qb 1,404 | `docs/README.md` |
| rscore range, median | -249.02 to 42.74, median -0.86 | `docs/README.md` |
| dot-bracket structures | 388 distinct; 99.5% simple hairpins | `EDA/reports/EDA_REPORT.md` section 2 |

**What `rscore` means.** An RNA site sits just after the start codon of an mCherry reporter; a bound coat protein blocks translation. The protein is induced at six concentrations, cells are sorted into eight mCherry bins, and rscore is a log-likelihood ratio of a dose-response summary (slope, R2, standard deviation over the three highest bins) under a positive-control Gaussian against a negative-control Gaussian. It measures repression in a living cell, not a dissociation constant, and it is unbounded below: a very negative value means the reporter went up with induction, not weak binding. Only the one-base spacer context is distributed.

**Columns of `interactions.csv`** (`docs/README.md`, `EDA/reports/DATA_DICTIONARY.md`):

| column | meaning |
|---|---|
| `aptamer_id` | 9,851 distinct ids; not one-to-one with sequence (one sequence has two ids) |
| `variant_id` | 9,896 distinct library ids |
| `rbp` | PP7, MS2 or Qb |
| `aptamer_rna` | the RNA site, 9,850 distinct sequences; the real grouping key |
| `prefix` | constant `C` (spacer), provenance only |
| `suffix` | `T` (15,283), empty (8,188) or `CT` (1,592); fully determined by site length (Cramer's V = 1.00), do not use as a feature |
| `position` | constant `d1` |
| `design_class` | 48 values, `<family>_<how it was made>`; a strong feature and a strong leak (variants of one class are near-identical) |
| `site_length` | 14 to 27 |
| `structure` | dot-bracket, 388 distinct |
| `mfe` | supplied minimum free energy, -15.40 to 0.00 (r = 0.96 with ViennaRNA 2.7.2 but only 14% within 0.1 kcal/mol) |
| `edit_dist_pp7`, `edit_dist_ms2`, `edit_dist_qb` | edit distance to each wild-type site |
| `replicate_group` | non-empty on 155 rows in 55 groups |
| `rscore` | the label |

**Columns of `RBPs.csv`** (3 rows, 13 columns, `DATA_DICTIONARY.md`): protein name, amino-acid and nucleotide sequences, source phage and wild-type site. The MS2 wild-type site was corrected to the natural operator `ACAUGAGGAUUACCCAUGU` (the published file listed the higher-affinity C-variant, which stays in the library at edit distance 1). The `ddg` column of the published release was removed because it was an exact affine function of rscore on the top 1,870 rows; 74 rows with a malformed spacer annotation were dropped (`docs/README.md`).

![Coverage](figures/eda_fig01_coverage.png)

*Figure 1.1. EDA Fig 1, library coverage over all 25,063 rows (no labels): rows by designed-for family and measured protein, sequences by which proteins measured them (6,003 crossed), rows by design mode. Source `EDA/outputs/figures/fig01_coverage.png`. No split or metric.*

![Split dataset overview](figures/split_fig01_dataset_overview.png)

*Figure 1.2. Dataset overview from the frozen-split package: measurements per protein (8,542, 8,526, 7,995) and unique RNA sites by the set of proteins they were measured against. Source `Splitdata/v1/figures/fig01_dataset_overview.png`. No split or metric.*

### 1.3 Target distribution, noise and replicate structure

| fact | value | source |
|---|---|---|
| heavy negative tail (development rows) | below -20: PP7 11%, MS2 6%, Qb 24%; Qb below -50: 14% | `EDA_REPORT.md` section 5 |
| training rows of split B below -50 | 6.1% overall (PP7 4.3%, MS2 0.7%, Qb 13.9%); skew -4.4, -2.2, -2.3 | `INTERPRETABILITY/FINAL_FINDINGS.md` Q-A |
| rows within 1 unit of the 3.5 threshold | PP7 10%, MS2 4%, Qb 14% | `EDA_REPORT.md` |
| binder rate of development rows | PP7 11.3%, MS2 8.4%, Qb 17.2% | `EDA_REPORT.md` section 5 |
| repeat structure | 55 (sequence, protein) groups, 155 measurements, 24 distinct sequences; 46 groups of 2, 9 groups of 6 to 8 (63 measurements) | `FINAL_RESEARCH_REPORT.md` section 21 |
| repeat agreement | method dependent: Spearman first two 0.664, random single pair 0.465, all within-group pairs both orders 0.786, group-mean leave-one-out 0.636 | `STATISTICAL_ANALYSIS/results/replicate_reliability.csv` |
| other noise statistics | clipped Pearson 0.757 (the number quoted in `docs/README.md`); ICC 0.68 (95% CI 0.44 to 0.79) on clipped values | `docs/README.md`, `EDA_REPORT.md` |
| binder call flips between repeats | 11 of 55 groups (EDA, 20%); 10 of 55 under the first-two rule (guide `g8`) | see conflicts in 1.8 |

Interpretation limits: the 24 repeated sequences are mostly wild types, controls and literature sites (40% of repeat rows), so they are not a representative noise sample; noise is heteroscedastic (within-group SD grows with the mean, Spearman 0.75); the often-quoted ceiling sqrt(0.757) = 0.87 is therefore not a mathematical upper bound for any model.

![Target distribution](figures/eda_fig02_target_distribution.png)

*Figure 1.3. EDA Fig 2, rscore on the development partition (4,173 PP7, 4,137 MS2, 3,914 Qb rows; values below -60 pooled at -60; log counts), ECDF, rows near the 3.5 threshold, share of rows by score band. Labels used: development rows only. Source `EDA/outputs/figures/fig02_target_distribution.png`.*

![Repeats](figures/eda_fig03_repeats.png)

*Figure 1.4. EDA Fig 3, repeat groups: repeat 1 against repeat 2 (Spearman all pairs 0.88, ICC 0.68), heteroscedastic within-group SD, per-group range (11 of 55 groups straddle 3.5). All 55 groups. Source `EDA/outputs/figures/fig03_repeats.png`.*

![Replicate agreement by method](figures/pres_fig10_replicate_agreement.png)

*Figure 1.5. Replicate agreement by four methods, all 55 groups (first two 0.664 [0.42, 0.83], random pair 0.465, all pairs 0.786, leave-one-out 0.636) and per protein (PP7 19 groups, MS2 20, Qb 16; very wide CIs). Raw data only, no model, no split. Source `MODEL/PRESENTATION/figures/fig10_replicate_agreement.png`.*

### 1.4 Design classes, wild-type distance, structure, position and specificity

- **Design classes.** 48 values; families `pp7_` (9,058 rows), `qb_` (8,103), `ms2_` (7,880), `Control` (22). Suffixes: `_wt`, `_pre_*`/`_NOTpre_*` (mutations at positions known to matter or not), `_Stem_*` (pairing broken or preserved), `_loopLong/_loopShort`, `_changeBulge`, `_delEach`, `_combs` (the bulk), `_SingleSig`, `_Loop`, and literature sites. Effective independent groups are far fewer than rows (for example `pp7_pre_SingleSig` has 642 sequences in 5 communities, effective 4.1). Source `docs/README.md`, `EDA_REPORT.md` section 3.
- **Wild-type distance.** Median 7, mean 6.8, maximum 18 edits from the designed parent; only 18% of rows are within 4 mutations of any wild type. Distance to the wild type is almost uninformative on its own: bias-adjusted omega-squared of distance bins is 1% to 2.5% of variance, against 10% to 12.5% for the exact dot-bracket and 5% to 16% for neighbourhood community; about 87% to 91% of variance lies inside a single dot-bracket group (`EDA_REPORT.md` sections 8 and 10).
- **Folds and MFE.** 80% of sequences are stem-bulge-stem-loop, 14% plain stem-loops; 35% of one-edit neighbour pairs change dot-bracket; MFE tracks length (Spearman -0.56) and GC (-0.44) and correlates with clipped rscore at -0.32 (PP7), -0.21 (MS2), -0.21 (Qb) in development data; after controlling for length and GC, -0.16, -0.11, -0.13 (`EDA_REPORT.md` section 7).
- **Positional effects.** In MS2 designs the conserved loop A (wild-type position 12) tolerates no substitution (binder rate 0.7% to 2.5% against 15.6%); U11 to C raises it to 24.6% against 9.1%; in PP7, U14 to C or deletion drops it to about 5% against 23%. These are marginal and confounded with co-occurring mutations (`EDA_REPORT.md` section 6).
- **Hypotheses tested on development data** (`EDA_REPORT.md` section 8): MS2 strong bulge dependence not established (stratified OR 1.06); PP7 tolerating broader bulge variation insufficient support; pair-preserving stem changes tolerated: supported for MS2 and PP7, contradicted for Qb; loop sequence matters beyond length: supported for MS2 and Qb; distance to native site does not fully explain repression: strongly supported; non-additive mutation effects: suggestive, underpowered.
- **Landscape.** One-edit neighbours differ by mean |delta| of 5.6 to 7.2 clipped units against 7.1 to 10.5 for random pairs; binder status flips between 1-edit neighbours in 14% to 26% of pairs; a sequence correlates only 0.27 to 0.35 (Spearman) with its nearest neighbour. This is the main reason a model cannot approach the replicate-based ceiling.
- **Cross-protein specificity.** Rank correlation between proteins is weak (0.22, 0.29, 0.27); PP7-designed sites bind Qb (20.0%) as often as PP7 (18.4%); among 2,942 fully measured development sites 68.4% bind none, 26.5% exactly one, 5.1% two or more; only 74% of binder calls survive moving the threshold between 2.5 and 4.5. Orthogonality has to be designed for, not assumed (`EDA_REPORT.md` section 9).
- **Dataset-level cautions.** `design_class` leaks the label; `suffix` is collinear with length; unmeasured protein-sequence combinations are unknown, not negative; batch and read-depth effects cannot be assessed (raw reads are not in the files).

![Position effects](figures/eda_fig05_position_effects.png)

*Figure 1.6. EDA Fig 5, log2 odds of binding against the wild-type nucleotide at each position, aligned to each wild type (PP7 designs on PP7, MS2 designs on MS2, Qb designs on Qb); development rows only, marginal and not causal. Source `EDA/outputs/figures/fig05_position_effects.png`.*

![Cross-protein behaviour](figures/eda_fig08_specificity.png)

*Figure 1.7. EDA Fig 8, cross-protein behaviour of fully measured development sites: pairwise rscore scatter (Spearman 0.22, 0.29, 0.27), which proteins each site binds, binder rate by design family and assayed protein, top selective sites. Development rows only. Source `EDA/outputs/figures/fig08_specificity.png`.*

![Landscape ruggedness](figures/eda_fig10_landscape.png)

*Figure 1.8. EDA Fig 10, landscape ruggedness (mean absolute rscore difference against edit distance, with the repeat noise references 7.7 and 5.0), whether binders cluster, and variance explained by each grouping (omega-squared). Development rows only. Source `EDA/outputs/figures/fig10_landscape.png`.*

### 1.5 What the EDA found about split novelty

The EDA built two frozen splits (A exact sequence, B neighbourhood with a 3-edit buffer) and three candidate regimes (wild-type shell, fold, design class). Findings: A leaves near-duplicates in training (67% of A test sequences within 2 edits of train); B removes near-duplicates but 95% of its test sequences share an exact dot-bracket with training and 98% a topology signature, so it answers "new neighbourhood", not "new RNA shape"; only the fold candidate tests unfamiliar shapes (`EDA_REPORT.md` section 4). A first neighbourhood split built the obvious way put 89% of the MS2-designed sequences into validation/test and was rebuilt. These EDA splits were superseded by `Splitdata/v1/` (section 2).

![EDA split novelty](figures/eda_fig09_split_novelty.png)

*Figure 1.9. EDA Fig 9, how close each test sequence is to its nearest training sequence for the EDA regimes (A exact sequence, B neighbourhood, and the candidate shell, fold, design-class regimes), and the community size distribution of the EDA B. These are the earlier EDA splits, NOT the frozen v1 protocols. Inputs only, no labels. Source `EDA/outputs/figures/fig09_split_novelty.png`.*

### 1.6 The hackathon problem statement and judging criteria (`docs/*.pdf`)

- **Challenge.** "Can we enhance function prediction given an assay, drawing on information from outside?" The data are the Katz et al. screen. Katz et al. fitted a deep network using only predicted secondary structure and reached a correlation of about 0.5; repeats agree at r = 0.76. Outside information may be pretrained-model embeddings, another dataset to pretrain on, a biophysical term, or anything else, as long as it is public. Directions suggested: graphs (TuringDB), pretrained models (RNA-FM, RiNALMo, RibonanzaNet, gRNAde, RNAFlow, RNA-BAnG, Boltz-2; "licences differ and some are unstated"), biophysics, design of selective sites; side quests: generalisation across proteins (train MS2 and PP7, predict Qb), bridging assays (Buenrostro 2014 in-vitro MS2 affinity, 129,248 sequences; published agreement with this screen r = 0.17), interpretability.
- **Judging criteria.** (i) Originality ("a bold approach that partly fails scores higher than a safe one that works"); (ii) Generalisation ("does it hold up on RNA shapes and proteins unlike the ones provided ... hold a protein out or split by sequence neighbourhood"); (iii) Scientific rigour ("fair splits, real baselines, stated uncertainty, and conclusions the evidence supports"; a leaky split or absent baseline will not win); (iv) Insight.
- **Ground rules.** Any approach; outside data must be publicly available; check the licence of any weights; no splits are provided and choosing them is part of the problem ("a random split over rows will flatter you: 97% of rows share their RNA site with another row"); no leaderboard; negative results count fully; submission is a repository with a short clear README plus pitch materials.

### 1.7 Prior work before `finalRUN` (what was tried, numbers, pitfalls)

Source: `worklog.md` State section (prior work reviewed 2026-12-01; text copies in `/home/ec2-user/SageMaker/prior_work/`), `EDA/reports/COMBINED_EMBEDDING_REVIEW.md`. All of these used splits other than `Splitdata/v1/`, so their numbers are not comparable with section 3.

| track | what was tried | result (earlier splits, validation) | pitfall |
|---|---|---|---|
| EDA track | frozen EDA splits A and B; sequence and structure descriptors | B shares dot-bracket folds with train | see 1.5 |
| baseline track | multi-task one-hot CNN; protein-agnostic gradient-boosting transfer to MS2 | CNN about 0.43 pooled Spearman on neighbourhood and fold splits; GBM transfer to MS2 below chance | pooled Spearman mixes protein offsets |
| combined-embedding probes (B val, macro Spearman) | frozen pooled RiNALMo-giga (650M, 1280-d), per-nucleotide RiNALMo CNN, GINFINITY GIN structure embedding (388 x 128), fusion heads (concat, film, gated, bilinear, cross), 16-head ensemble | one-hot CNN 0.378; RiNALMo per-nt CNN 0.375 (no gain); frozen pooled RiNALMo ridge 0.276; GIN encodes size, not structure; ensemble of 16 heads 0.396; fusion gave no gain | CNN leans on 5' and start-codon-adjacent positions; independent review confirmed the tables are reproducible but flagged scope, cross-protein scale and unsupported claims |
| GBM, MLP and fusion on the Qb-held-out split | one-hot + k-mer + structure features | GBM best (val 0.478, new protein Qb 0.472); embeddings and fusion no gain | the Qb split groups by exact sequence only: 67% to 69% of val and test RNAs have a train neighbour within 2 edits, so it is leaky for new-RNA claims |
| CORAL and OmniBinder | CORAL heads; OmniBinder zero-shot dG | CORAL heads about 0.24; OmniBinder zero-shot about 0.06; k-mer HGB 0.36; best OmniBinder head roughly matched HGB on new RNA but lost 0.13 to 0.18 on Qb | OmniBinder extraction with `.bfloat16()` silently dropped the RoPE imaginary part (fixed in the final pipeline, section 3.7) |
| licences | RiNALMo weights CC-BY-4.0; GINFINITY current release non-commercial, pinned commit's licence unclear | | |

Three tracks used three different splits, so their numbers cannot be compared with each other. Not tried before the final phase: LoRA fine-tuning (done later, section 3.6), Buenrostro in-vitro bridge (done later, section 3.9), PDB contact prior, TuringDB graph, an intersection split (new fold AND at least 3 edits), pseudo-log-likelihood zero-shot.

### 1.8 Conflicts between documents found while writing this section

| topic | statement A | statement B | what to trust |
|---|---|---|---|
| `aptamer_id` with several `variant_id` | `docs/README.md`: 48 | 24 (EDA report, guide errata 6, `dataset_audit.json`) | 24 |
| repeat agreement | `docs/README.md` and the problem statement: r = 0.76 / rho 0.757 | 0.757 is a clipped Pearson; Spearman of the first two measurements 0.664, ICC 0.68 | the method-dependent table in 1.3 |
| binder-call disagreement between repeats | 11 of 55 (EDA) | 10 of 55 under the first-two rule (guide errata 4) | state the pairing rule |
| "55 sites measured two or more times" | problem statement | 55 (sequence, protein) groups from 24 distinct sequences | 24 sequences |
| split B sizes | EDA B: 6,841 / 1,190 / 1,148 sequences | frozen v1 B: 6,313 / 1,387 / 1,354 sequences | different splits; v1 is the benchmark |
| cross-context correlation in `docs/README.md` | 0.08 and 0.086 shared variance | 0.08 squared is 0.006; second context not distributed, cannot be checked (`EDA_REPORT.md` section 13) | not used |

---

## 2. split_data

Frozen splits v1 (seed 42, frozen 2026-12-01) are in `Splitdata/v1/`. Authoritative documents: `Splitdata/v1/README.md` and `Splitdata/SPLIT_AND_LEAKAGE_GUIDE.md` (read-only; its numbers were recomputed by the checkers in `Splitdata/guide_checks/`). Nine manifests, one per protocol or fold, each listing all 25,063 rows with columns `protocol, fold, row_id, sequence_id, aptamer_id, variant_id, protein_id, replicate_group, cluster_id, community_id, partition, exclusion_reason`. `partition` is `train`, `val`, `test` or `excluded`. There is no label column; labels are joined by `row_id`. The sha256 of every manifest is in `Splitdata/v1/split_config.json` and, independently, in `MODEL/RESULTS/final_evaluation_manifest.json` (all 11 hashes match, `g1`).

Splitting code (`code/splitting/`) never reads `rscore` (the only occurrence of the string is the validator's "no label column" check). Distance everywhere: Levenshtein edit distance, computed exactly for all 9,850 x 9,850 pairs (rapidfuzz, about 2 seconds), and cross-checked by an independent pure-Python dynamic program on 300 pairs with 0 disagreements (`g3`).

### 2.1 Overview of the protocols

| protocol | folds | question it answers | grouping unit |
|---|---|---|---|
| A `A_rna_site` | 1 | can the model predict a new exact sequence (interpolation)? | exact RNA sequence |
| B `B_rna_neighbourhood` (PRIMARY) | 1 | can it predict RNAs from sequence neighbourhoods never seen? | cluster of sequences within 1 edit; Louvain communities of the 3-edit graph |
| C `C_lopo_PP7/MS2/Qb` | 3 | can it predict a protein it has never seen, for RNAs it has seen with other proteins? | B partitions, protein held out |
| D `D_dual_cold_PP7/MS2/Qb` | 3 | unseen protein AND unseen neighbourhood | B partitions, protein held out |
| E `E_wt_distance` | 1 | does it extrapolate to variants designed far from the wild type? | exact RNA sequence, partition by distance to parent wild type |

![Partition sizes](figures/pres_fig02_dataset_splits.png)

*Figure 2.1. Rows per partition (train, validation, test, excluded) for every protocol and fold, out of 25,063 measurements. Frozen manifests `Splitdata/v1`; no metric. In C and D the validation rows come from the two development proteins only. Source `MODEL/PRESENTATION/figures/fig02_dataset_splits.png`.*

![Partition sizes (split package)](figures/split_fig05_partition_sizes.png)

*Figure 2.2. The same partition shares as percentages for every protocol and fold. No metric. Source `Splitdata/v1/figures/fig05_partition_sizes.png`.*

### 2.2 Partition sizes (rows, rows per protein, unique sequences)

From the guide section 2.3 (`g2`; `Splitdata/v1/stats/partition_sizes.csv` agrees).

| protocol | fold | partition | rows | PP7 | MS2 | Qb | unique sequences |
|---|---|---|---|---|---|---|---|
| A | all | train | 17,543 (70.0%) | 5,978 | 5,967 | 5,598 | 6,894 |
| A | all | val | 3,749 (15.0%) | 1,278 | 1,276 | 1,195 | 1,476 |
| A | all | test | 3,771 (15.0%) | 1,286 | 1,283 | 1,202 | 1,480 |
| B | all | train | 16,148 (64.4%) | 5,508 | 5,494 | 5,146 | 6,313 |
| B | all | val | 3,507 (14.0%) | 1,193 | 1,195 | 1,119 | 1,387 |
| B | all | test | 3,434 (13.7%) | 1,159 | 1,174 | 1,101 | 1,354 |
| B | all | excluded | 1,974 (7.9%) | 682 | 663 | 629 | 796 |
| C | held-out PP7 | train / val / test / excluded | 13,686 / 2,314 / 8,542 / 521 | 0 / 0 / 8,542 / 0 | 7,063 / 1,195 / 0 / 268 | 6,623 / 1,119 / 0 / 253 | 7,918 / 1,336 / 8,507 / 311 |
| C | held-out MS2 | train / val / test / excluded | 13,691 / 2,312 / 8,526 / 534 | 7,068 / 1,193 / 0 / 281 | 0 / 0 / 8,526 / 0 | 6,623 / 1,119 / 0 / 253 | 7,965 / 1,352 / 8,492 / 320 |
| C | held-out Qb | train / val / test / excluded | 14,131 / 2,388 / 7,995 / 549 | 7,068 / 1,193 / 0 / 281 | 7,063 / 1,195 / 0 / 268 | 0 / 0 / 7,995 / 0 | 7,936 / 1,356 / 7,964 / 316 |
| D | held-out PP7 | train / val / test / excluded | 10,640 / 2,314 / 1,159 / 10,950 | 0 / 0 / 1,159 / 7,383 | 5,494 / 1,195 / 0 / 1,837 | 5,146 / 1,119 / 0 / 1,730 | 6,144 / 1,336 / 1,159 / 8,785 |
| D | held-out MS2 | train / val / test / excluded | 10,654 / 2,312 / 1,174 / 10,923 | 5,508 / 1,193 / 0 / 1,841 | 0 / 0 / 1,174 / 7,352 | 5,146 / 1,119 / 0 / 1,730 | 6,183 / 1,352 / 1,173 / 8,779 |
| D | held-out Qb | train / val / test / excluded | 11,002 / 2,388 / 1,101 / 10,572 | 5,508 / 1,193 / 0 / 1,841 | 5,494 / 1,195 / 0 / 1,837 | 0 / 0 / 1,101 / 6,894 | 6,163 / 1,356 / 1,100 / 8,352 |
| E | all | train | 19,369 (77.3%) | 6,622 | 6,588 | 6,159 | 7,594 |
| E | all | val | 1,656 (6.6%) | 568 | 561 | 527 | 672 |
| E | all | test | 4,038 (16.1%) | 1,352 | 1,377 | 1,309 | 1,584 |

(Excluded sequences of D overlap other partitions at sequence level: a test sequence's rows for the two development proteins are excluded, by design.)

### 2.3 Distance from each evaluation sequence to its nearest training sequence

Guide 2.4 and 2.5 (`g2`, `g3`; `stats/sequence_similarity_to_train.csv` agrees). "Shared" means the partitions contain identical sequences.

| split, partition | n sequences | min | median | max | share <= 2 edits | share exactly 3 | share >= 4 |
|---|---|---|---|---|---|---|---|
| A val | 1,476 | 1 | 2 | 9 | 68.4% | 15.0% | 16.6% |
| A test | 1,480 | 1 | 2 | 8 | 66.5% | 16.3% | 17.2% |
| **B val** | 1,387 | 3 | 4 | 7 | 0% | 34.5% | 65.5% |
| **B test** | 1,354 | 3 | 4 | 9 | 0% | 28.6% | 71.4% |
| C val (3 folds) | 1,336 / 1,352 / 1,356 | 3 | 4 | 6 | 0% | 40.5% to 41.1% | 58.9% to 59.5% |
| C test (own exact copy ignored) | 8,507 / 8,492 / 7,964 | 1 | 2 | 10 | 63.0% to 63.3% | 16.0% to 16.5% | 20.3% to 20.9% |
| D test PP7 / MS2 / Qb | 1,159 / 1,173 / 1,100 | 3 | 4 | 9 | 0% | 29.6% / 28.2% / 29.7% | 70.4% / 71.8% / 70.3% |
| E val | 672 | 1 | 3 | 6 | 32.6% | 27.2% | 40.2% |
| E test | 1,584 | 2 | 4 | 10 | 30.9% | 14.0% | 55.1% |

Minimum edit distance between partitions: A 1 / 1 / 1 (train-val, train-test, val-test); B 3 / 3 / 3; D 3 / 3 / 3; C train-val 3 but train-test and val-test 0 (shared sequences: 6,816 / 6,859 / 6,393 for PP7 / MS2 / Qb in test-train); E 1 / 2 / 1.

![Test similarity comparison](figures/split_fig06_test_similarity_comparison.png)

*Figure 2.3. Share of test sequences by edit distance to the closest training sequence for the previous splits (the earlier Qb-held-out split, EDA A, EDA fold candidate, EDA shell candidate, EDA B) and the new v1 protocols A, E, B and D. Sequence-level, no labels, no metric. Source `Splitdata/v1/figures/fig06_test_similarity_comparison.png`.*

### 2.4 How split B is built (the primary protocol)

1. Group rows by the exact `aptamer_rna` string (9,850 groups); all proteins and all repeats of a sequence stay together.
2. Units are connected components at <= 1 edit (7,685 units, largest 252). A unit is never split in B.
3. Why not <= 2 edits: single-linkage at 2 edits gives two giants (4,135 and 2,169 sequences, 64% of the library) and at 3 edits one component of 8,225 (83.5%). Keeping a giant whole forces it into train and val/test would come only from isolated variants, which sit farther from the wild type (8.1 edits against 6.0): a hidden distance-shift benchmark (`Splitdata/v1/stats/cluster_threshold_scan.csv`).
4. Units form a graph (edge weight 4 per cross-unit pair at 2 edits, 1 per pair at 3 edits); Louvain communities, any community above 300 sequences re-clustered at 1.5 times the resolution: 1,677 communities, largest 294.
5. Whole communities are allocated within each design family (largest first, then random order) to the partition with the largest deficit; target 64/18/18 before cleaning so kept shares land near 70/15/15.
6. GraphPart-style boundary removal: repeatedly remove the val/test sequence with most links of <= 2 edits to another partition, until none remains; train is never trimmed. 796 sequences (1,974 rows, 7.9%) excluded. GraphPart and DataSAIL themselves were not used (they need their own similarity back ends).
7. 200 seeded candidates; keep the one with the best input-only balance score (candidate 104, score 0.6255 against median 0.9282). Parameters (3-edit graph, community cap 300) were chosen from four settings using sequence statistics only (`stats/B_parameter_scan.csv`).

![Neighbourhood density](figures/split_fig04_neighbourhood_density.png)

*Figure 2.4. Left: distance from each of the 9,850 sequences to the closest other sequence (72.5% have a neighbour within 2 edits). Right: share of sequences in the largest single-linkage cluster at 1, 2, 3 edits (2.6%, 42.0%, 83.5%). Sequence-level, no labels, no metric. Source `Splitdata/v1/figures/fig04_neighbourhood_density.png`. (The README quotes the two largest giants together as 64%; this panel shows only the largest.)*

![Family balance in B](figures/split_fig07_split_B_family_balance.png)

*Figure 2.5. Split B, share of each design family's kept sequences in train, validation and test (PP7 68/17/15, MS2 73/13/15, Qb 69/16/15 percent). Sequence-level, no metric. Source `Splitdata/v1/figures/fig07_split_B_family_balance.png`.*

### 2.5 Each protocol in detail

| | A RNA site | B RNA neighbourhood (primary) | C leave one protein out | D dual cold | E wild-type distance |
|---|---|---|---|---|---|
| question | new exact sequence | new sequence neighbourhood | unseen protein, seen RNAs | unseen protein and unseen neighbourhood | far from the wild type |
| grouping rule | unique sequence; random 70/15/15 within strata of design family x set of proteins measured | unique sequence inside a <= 1-edit unit inside a community (cap 300) | B-val sequences are val; B-train, B-test and safe B-buffer sequences are train for the development proteins; all rows of the held-out protein are test | B partitions reused: train = development proteins on B-train sequences; val = development proteins on B-val sequences; test = held-out protein on B-test sequences | sort by edit distance to the parent wild type of the design family (controls: minimum over the three); train <= 8, val = 9, test >= 10 |
| RNA duplicates | identical sequences always in one partition | same | identical sequences DO appear across train and test by design (80.1% / 80.8% / 80.3% of test sequences for PP7 / MS2 / Qb, measured against another protein); train and val never share a sequence | none shared between partitions | none shared |
| replicates | the 55 groups (155 rows, 24 sequences) never straddle (a group is one sequence and one protein); 53 groups in B train and 2 in B test, none in B val | same | never straddle (held-out protein only in test) | never straddle | never straddle |
| near-duplicates | not controlled: 411 <= 1-edit clusters straddle; 66.5% of test within 2 edits | controlled: every cross-partition pair >= 3 edits, no <= 1-edit cluster split | train-val >= 3 edits (B-buffer sequences within 2 edits of val are excluded: 521 / 534 / 549 rows); test shares RNAs with train; 2 clusters (U00207, U00923) have members in both train and val, exactly 3 edits apart | >= 3 edits between all partitions | not controlled: no buffer; 54 clusters straddle; 30.9% of test and 32.6% of val sequences within 2 edits of train |
| proteins | all three in every partition; all rows of a sequence move together | same | held-out protein absent from train and val; only protein-agnostic models are valid | held-out protein absent from train and val | all three in every partition |
| size | 70.0 / 15.0 / 15.0 / 0% of rows | 64.4 / 14.0 / 13.7 / 7.9% | about 55 / 9 / 33 / 2% | about 43 / 9 / 4.5 / 43%; test folds 1,159 / 1,174 / 1,101 rows | 77.3 / 6.6 / 16.1 / 0% |
| leakage type it prevents | row-level and pair-level leakage (the 97% shared-RNA problem), replicate leakage | exact duplicates, replicate leakage, near-identical mutational neighbours, design-family concentration (each family held near 70/15/15) | unseen-protein information (held-out protein has no row in train or val) | as C plus RNA overlap between train and test under any protein | design-family or distance shortcuts in one direction: tests extrapolation to a distance range not seen in training |
| dataset problem it resolves | multiple measurements of the same RNA | near-duplicate neighbours in a dense library; wild-type-distance bias (via the 1-edit unit) | unseen protein with a fixed RNA pool | unseen protein with no RNA overlap | wild-type-distance structure of the library |
| does NOT guarantee | new neighbourhoods (interpolation; use only to show inflation) | new proteins; new folds (97.76% of val and 96.31% of test sequences share an exact dot-bracket string with train) | new RNAs (80% seen); C validation has only seen proteins; 2 straddling clusters | only 3 proteins (case study); B test and D test are the same sequences (B test is exactly the union of the three D tests); same fold sharing as B | a clean neighbourhood holdout; family balance (PP7 designs are 57.7% of E test, Qb 24.6%, MS2 17.2%) |

E details: distance takes whole values concentrated at 4 to 10 edits, so the best feasible shares are 77.3 / 6.6 / 16.1%. The v1 README sentence "PP7 designs make up 25% of test, against 9% for MS2" reports the share of each family's sequences that fall in test (PP7 25.5%, MS2 8.7%, Qb 12.5%), not the composition (guide errata 1).

C and D exact rules (guide 2.2, `g9`): C_X test = every row of X; development rows on B-val are val, on B-train and B-test are train, on B-buffer are train unless within 2 edits of a B-val sequence (excluded, reason `buffer_within_2_edits_of_val`). D_X excludes, with reasons, `heldout_protein_on_dev_neighbourhood` (6,701 / 6,689 / 6,265 rows), `dev_protein_on_test_neighbourhood` (2,275 / 2,260 / 2,333) and `split_B_buffer` (1,974). B test (3,434 rows) equals exactly the union of the three D test folds.

### 2.6 Other split versions and how they compare

| split | where | description | test within <= 2 edits of train | note |
|---|---|---|---|---|
| EDA regime A (exact sequence) | `EDA/outputs/splits/` | 70/15/15 by sequence | 67% | interpolation; superseded |
| EDA regime B (neighbourhood) | same | Louvain communities with 3-edit buffer (671 buffer sequences) | 0% | train 6,841 / val 1,190 / test 1,148 sequences; equivalent separation to the new B but smaller eval sets (12/12 against 15/15) and less even families (74% to 75% train per family); superseded |
| EDA candidates (shell, fold, design class) | same | defined from inputs, not protected (test overlaps development data) | shell 33%, fold 58%, design class 10% (EDA report) | descriptive only |
| Qb-held-out split of earlier work | `EDA/a51/data/splits_qb_new_rna_seed42/` | groups identical sequences only; test_new_protein (Qb), test_new_rna, test_new_both | 69% to 70% for `test_new_rna` and `test_new_both` | leaky for new-RNA claims; 100% of `test_new_protein` RNAs appear in training (expected) |
| new v1 B | `Splitdata/v1/` | see 2.4 | 0% | 17% more val/test sequences, even families, complete protocol set with automated tests and a byte-identical rebuild |

Comparison table: `Splitdata/v1/stats/comparison_with_previous_splits.csv` (figure 2.3).

### 2.7 Leakage and the jury

Evidence names the checker (`gN` in `Splitdata/guide_checks/`) or the file; "audit" is `MODEL/RESULTS/leakage_audit.md`. Verdict is mine, based on those files.

| # | jury question | answer | evidence | verdict |
|---|---|---|---|---|
| 1 | Do identical RNA sequences appear in different partitions? | No in A, B, D, E (0 shared). In C, test shares 80.1% / 80.8% / 80.3% of its sequences with train and 13.4% to 13.7% with val by design (the held-out protein was measured on RNAs also measured with other proteins); C train and val never share. | `g2`, `g4`, audit `check1/check1_results.csv` | guaranteed in A, B, D, E; deliberately not in C |
| 2 | Are replicates or the same RNA-protein pair split? | No. 55 groups never straddle, no (sequence, protein) pair straddles in any protocol. | `g4` | guaranteed |
| 3 | Near duplicates and the edit-distance guarantee? | B and D: no val or test sequence within 2 edits of any train sequence; minimum 3, median 4 (B val 3: 34.5%, 4: 54.1%, 5: 8.5%, >= 6: 2.9%; B test 28.6%, 55.8%, 11.6%, 4.0%). Not guaranteed in A (68% / 66% within 2), E (33% / 31%), C test (85% within 2 counting exact copies). | `g2`, `g3`, audit `check1/B_min_edit.json` | guaranteed in B and D. Edit distance is not function: two RNAs 3 edits apart can be near-identical in structure and binding. |
| 4 | Same fold shared between train and test? | Yes, and B does not hide it: 97.76% of B val and 96.31% of B test sequences have an exact dot-bracket string that occurs in train (96.1% to 98.5% in A, E, D). Only 388 distinct structures exist. | `g4`, `stats/sequence_similarity_to_train.csv` | NOT guaranteed; fold-novel evaluation needs a new split (open item) |
| 5 | Is a <= 1-edit neighbourhood ever split? | Not in B or D. A (411) and E (54) yes. C: 2 clusters have members in train and val (3 edits apart); `validate.py` has no cluster check for C. | `g4`, `g7` | guaranteed in B and D; minor limitation in C |
| 6 | Same RNA with different proteins across partitions? | A, B, E: never. D: never at sequence level. C: yes, 80% of test sequences are in train under another protein; a shared RNA scoring axis exists (SHAP importance correlation 0.97 to 0.99), so C partly measures "good binder in general". | `g2`, `g4`, `g9`, audit M4 | C is not a clean unseen-protein test; D is the stricter one |
| 7 | Were excluded rows used for training? | No. Training scripts get rows only through `COMMON/data.train_val` (train and val); 631 registry prediction files cover exactly the val rows of their split (0 deviations). C's B-buffer rows that are not near val are train rows by rule, not exclusions. | audit 1f (`check1/prediction_row_membership.csv`) | guaranteed by code path (code read plus file check) |
| 8 | Target-derived features? | None. Manifests have no label. Row scalars (`mfe`, three wild-type distances, own-wild-type distance) are functions of the sequence and of which protein the row is. The old `ddg` column was removed from the released data. | `g4`, audit `check5/scalar_provenance.json`, `docs/README.md` | none found |
| 9 | Preprocessing fitted on train only? | Per audit code reading: row-scalar standardisation, own-WT distance statistics, rank-gauss quantiles (per protein), hybrid feature standardisation and PCA, CORAL/Omni head standardisation, tree scalers: all on train rows. `core.make_target` also transforms non-train rows with train quantiles, never used for fitting. For an unseen protein the back-mapping uses pooled quantiles of the two development proteins' train rows. | audit 3a, `check4/` | pass by code reading (not a mechanical proof) |
| 10 | Validation versus test; was early stopping on validation only? | Yes (macro Spearman on val; patience 12 for GNN). Reported VAL numbers are optimistic because the same rows stop training and are reported (M1). Test never used for a decision. | audit 3b, M1 | VAL optimistic by design; B VAL 0.458 against TEST 0.397 |
| 11 | Hyperparameters chosen on validation only? | Yes. Caveat that cannot be fixed without new splits: recipe, ensemble members and the 4-architecture combination were chosen on B val, and B-val rows are test rows elsewhere (12.3% of A test, 10.8% of E test, 14.0% of every C test fold). Ensembles use equal weights. | audit M1, m4; `g5`; manifest `ensemble_rule` | limitation M1 |
| 12 | Checkpoints reused across splits? | No run loads a checkpoint trained on another split (463 run directories checked: split and seed equal the directory name). Pretrained CORAL and OmniBinder weights are external and used label-free. | audit 3c (`check3/`) | pass |
| 13 | Held-out protein statistics and the protein-id embedding problem? | Id-embedding models have an untrained random vector for a held-out protein (norms identical to 6 digits in two experiments, 4.607577 for D_PP7); they were NOT evaluated on C or D. The fix: protein-agnostic networks trained on the two development proteins, with an assertion (`agnostic_cd.guard`) that the held-out protein has no row in train or val, and a label-scramble test (random labels for the held-out protein change val predictions by at most 1e-4 to 3e-2 rscore units, the GPU re-run noise). Honest limit: the recipe was chosen while all three proteins' labels were visible on B, so the design (not the weights) was not blind. | audit C1, `check5/`, guide Q13 | corrected; limitation M1(b) remains |
| 14 | Did external data overlap? | Only external dataset: Buenrostro 2014 MS2 affinity (129,248 sequences, 19 nt), used as a derived feature, B only. Real overlap (293 of 8,526 MS2 rows exact, 896 within 2 edits). Sequences within 2 edits of any B val or test RNA were removed (4,108 of 129,248); 0 residual near matches. Not run for A, C, D, E. | `MODEL/FINAL_EVALUATION/audit/check6/external_overlap_audit.json`, `MODEL/TRANSFER_LEARNING/FINDINGS.md` | cleaned for B only |
| 15 | Could pretrained models have seen this data? | Cannot be audited. CORAL = DNABERT-2 RNA encoder + ESM-2 150M protein encoder (`coral-epoch-9`); OmniBinder = `omnibinder-XL.pt`. Mitigations: features are frozen and label-free, and gave no reliable gain. Licence status of the weights is not documented in the files read. | audit section 3, `final_evaluation_manifest.json` | unknown, stated limitation |
| 16 | Test labels used before the lock? | No. `locked_at_utc = 2026-12-02T09:36:19Z`; audit written 09:23:07; first test prediction file 09:38:01; first retrained checkpoint 09:38:08. The manifest holds sha256 of splits, code and checkpoints. | `g1`, file times, `MODEL/FINAL_EVALUATION/README.md` | lock time self-declared, corroborated by file timestamps only |
| 17 | Cross-protocol exposure (M1)? | Every protocol's test rows are train rows in several other protocols (97.2% (E) to 100% (B, D) are train rows in at least one other protocol). Weights are clean (each final model trained on its own protocol's train rows), but design choices made under another protocol saw those labels. | `g5`, audit `check2/` | limitation; report test as one frozen benchmark with shared history |
| 18 | Independent audit result? | PASS WITH LIMITATIONS; section 4. | audit | |
| 19 | Is the splitting code label-free and reproducible? | Yes; rebuild documented byte-identical (8 pytest tests); `validate.py` 166/166 on a copy. The guide itself did not rerun the rebuild. | `code/splitting/`, `g1` | pass |
| 20 | Does C/D validation say anything about unseen proteins? | No: C and D validation contain only the two development proteins. | `g2` | never read C/D VAL as transfer |

**Cross-protocol exposure.** Fraction of the TEST rows of the row protocol that are TRAIN rows of the column protocol (`g5`, identical to audit `check2/`):

| test of / other train | A | B | C_PP7 | C_MS2 | C_Qb | D_PP7 | D_MS2 | D_Qb | E |
|---|---|---|---|---|---|---|---|---|---|
| A | - | 0.648 | 0.558 | 0.559 | 0.575 | 0.424 | 0.429 | 0.443 | 0.779 |
| B | 0.705 | - | 0.662 | 0.658 | 0.679 | 0.000 | 0.000 | 0.000 | 0.644 |
| C_PP7 | 0.700 | 0.645 | - | 0.827 | 0.827 | 0.000 | 0.645 | 0.645 | 0.775 |
| C_MS2 | 0.700 | 0.644 | 0.828 | - | 0.828 | 0.644 | 0.000 | 0.644 | 0.773 |
| C_Qb | 0.700 | 0.644 | 0.828 | 0.828 | - | 0.644 | 0.644 | 0.000 | 0.770 |
| D_PP7 | 0.711 | 0.000 | 0.000 | 1.000 | 1.000 | - | 0.000 | 0.000 | 0.651 |
| D_MS2 | 0.702 | 0.000 | 1.000 | 0.000 | 1.000 | 0.000 | - | 0.000 | 0.640 |
| D_Qb | 0.701 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | - | 0.641 |
| E | 0.703 | 0.660 | 0.594 | 0.587 | 0.604 | 0.438 | 0.436 | 0.447 | - |

Test rows that are VAL rows elsewhere (used for early stopping and selection): B val rows are 12.3% of A test, 10.8% of E test and 14.0% of every C test fold; C val and D val are the same row set (B-val rows of the development proteins). Consequence: report test numbers as results of one frozen benchmark with shared development history, not as nine independent experiments.

### 2.8 Guaranteed versus not guaranteed (summary)

| topic | guaranteed (proved by a check) | NOT guaranteed |
|---|---|---|
| exact sequences | none shared among train/val/test in A, B, D, E | in C about 80% of test sequences are exact copies of train sequences (other protein) |
| replicates and pairs | none straddle in any protocol | replicate agreement itself is noisy; only 2 replicate groups are in B test, none in B val |
| near duplicates | B and D: all cross-partition pairs >= 3 edits | edit distance is not function; A, E and C test have many 1 to 2 edit neighbours |
| folds | none | 97.76% / 96.31% of B val / test sequences share an exact fold with train |
| neighbourhood integrity | B and D: no <= 1-edit cluster split; 1,669 communities with kept sequences, 0 spread over more than one partition | A (411) and E (54) split clusters; C has 2 |
| unseen protein | C, D: held-out protein has no row in train or val | C val and D val contain only seen proteins; C is not a clean unseen-protein test; three proteins give a case study per fold |
| B test versus D test | - | B test is exactly the union of the D tests; they are not independent confirmations |
| validation versus test | disjoint sequences, B val-test minimum distance 3 | VAL scores optimistic; design choices shared (M1) |
| E | partitions follow the thresholds exactly | no buffer; val small (672 sequences); family composition unbalanced |
| test never touched before the lock | timestamps and hashes | lock time self-reported; earlier human decisions were informed by prior-work experiments on other splits whose test sets overlap these sequences (not quantified) |
| external data and pretrained models | B val and test cleaned of external near matches | A, C, D, E not run; pretraining corpora not auditable |

### 2.9 Independent audit results for the splits

The independent audit (section 4) found the splits unchanged (hashes match) and `validate.py` 166/166, with no leakage of test labels into training, scaling, quantile fitting, early stopping or checkpoint selection. The one critical issue concerned C and D (protein-id models), not the split files. Checks that the guide did not repeat independently: the code reading of training scripts, the pytest suite, the full rebuild.

---

## 3. architecture_exploration

Primary metric everywhere: macro per-protein Spearman (Spearman inside each protein, then averaged). VAL = validation partition (optimistic: used for early stopping, recipe and ensemble-member selection). TEST = locked test partition, opened once after the manifest lock (`MODEL/RESULTS/final_evaluation_manifest.json`). Seeds: 42, 123, 2026 unless stated (trees data-only/affinity pair: 42, 123, 7). "seed-avg" is the score of the mean of the three seeds' predictions, an ensemble that scores higher than the mean of single seeds. Source of every TEST table: `MODEL/RESULTS/final_test_metrics.csv`, `statistical_model_ci_test.csv`, `val_test_gap.csv`, `per_protein_results.csv` (tables below were generated from those files by a read-only script).

### 3.0 Overview and seeds per protocol

| family | folder | what | seeds on A / B / E | seeds on C / D (unseen protein) | evaluated on TEST |
|---|---|---|---|---|---|
| CLASSICAL_ML | `MODEL/CLASSICAL_ML/` | ridge, elastic net, SVR, random forest, ExtraTrees, LightGBM, XGBoost, CatBoost on assay descriptors | ExtraTrees rank-gauss 3 / 3 / 3; ridge 1 (deterministic) | ExtraTrees global-z agnostic 3 per fold; ridge 1 | ridge, ExtraTrees, LightGBM |
| DEEP_LEARNING | `MODEL/DEEP_LEARNING/` | CNN on one-hot sequence plus dot-bracket, transformer, BiGRU | CNN separate rank-gauss 3 / 3 / 3 | agnostic CNN 3 per fold | CNN separate and agnostic |
| GNN | `MODEL/GNN/` | locked `sage_big_rg_scal` and variants | locked: 3 / 3 / 3; variants on B 3 | protein-agnostic GNN 3 per fold; global-transform control 1 | yes (all rows below) |
| CORAL | `MODEL/CORAL/` | pretrained RNA-protein model, frozen and adapted | A4: 1 / 3 / 1 | 1 per fold | A4 only |
| OMNI | `MODEL/OMNI/` | OmniBinder-XL frozen block 10 | 3 / 3 / 3 | z-target head 3 per fold | block 10 (z and rank-gauss) |
| TRANSFER_LEARNING | `MODEL/TRANSFER_LEARNING/` | external MS2 affinity (Buenrostro 2014) and ViennaRNA features in trees | B only, seeds 42/123/7 | not run | affinity pair |
| ENSEMBLE | `MODEL/ENSEMBLE/` | cross-family blend (VAL only) and the locked GNN ensembles | 3-seed ensemble A, B, E | not run | GNN ensembles only |
| INTERPRETABILITY | `MODEL/INTERPRETABILITY/` | probes, masking, SHAP, residuals | VAL, B | | no |
| hybrids | `MODEL/OMNI/hybrid_gnn/`, `MODEL/CORAL/hybrid_gnn/` | GNN plus frozen pretrained branch, gated | B 3 | | yes (B) |
| GNN_templatefeat | `MODEL/GNN_templatefeat/` | GNN plus crystal-template features | seeds 42,123,2026,7,11 | | VAL only; no gain for seen proteins |
| GNN_prior | `MODEL/GNN_prior/` | baseline copy plus 11 template priors, tested once | seeds 42,123,2026, all 9 splits | | post-hoc TEST addendum |
| GNN_v3 | `MODEL/GNN_v3/` | five single-change GNN versions | 3 on B | | VAL only; null |

Seed bookkeeping: `MODEL/RESULTS/final_seed_reconciliation.csv`, report section 22. Single-seed items (ridge, CORAL on A/E/C/D, global-transform control) are broadcast against the three seeds of the other model in paired comparisons and are capped at "suggestive".

### 3.1 Comparison of all families (TEST and VAL)

Mean +- sd is over seeds of single models; "seed-avg" is the seed-averaged prediction with its 95% paired grouped bootstrap CI (cluster_id, 2,000 resamples). Generated from `final_test_metrics.csv` and `statistical_model_ci_test.csv`.

**Split B** (macro per-protein Spearman; VAL = validation, TEST = locked test; CI = 95% paired grouped bootstrap)

| model | VAL | TEST |
|---|---|---|
| Ridge (assay descriptors) | VAL 0.366 (1 seed) | TEST 0.343 (1 seed) [CI 0.301, 0.384] |
| ExtraTrees, per-protein rank-gauss | VAL 0.402 +- 0.002 | TEST 0.376 +- 0.002; seed-avg 0.377 [0.335, 0.421] |
| CNN seq+structure, separate heads, rank-gauss | VAL 0.392 +- 0.005 | TEST 0.315 +- 0.003; seed-avg 0.344 [0.303, 0.384] |
| GNN backbone-only (rel, mean pool, z) | VAL 0.384 +- 0.015 | TEST 0.362 +- 0.016; seed-avg 0.387 [0.348, 0.427] |
| GNN backbone+base-pair (rel, mean pool, z) | VAL 0.387 +- 0.008 | TEST 0.374 +- 0.007; seed-avg 0.389 [0.348, 0.429] |
| GNN rel big, z target | VAL 0.398 +- 0.006 | TEST 0.368 +- 0.005; seed-avg 0.391 [0.350, 0.431] |
| GNN rel big, rank-gauss | VAL 0.443 +- 0.006 | TEST 0.404 +- 0.008; seed-avg 0.415 [0.374, 0.456] |
| GNN rel big, rank-gauss + row scalars | VAL 0.451 +- 0.002 | TEST 0.407 +- 0.010; seed-avg 0.413 [0.371, 0.453] |
| GNN LOCKED sage_big_rg_scal | VAL 0.458 +- 0.003 | TEST 0.397 +- 0.012; seed-avg 0.407 [0.367, 0.448] |
| GNN gat_big_rg_scal | VAL 0.452 +- 0.013 | TEST 0.401 +- 0.010; seed-avg 0.411 [0.370, 0.453] |
| GNN gine_big_rg_scal | VAL 0.439 +- 0.005 | TEST 0.387 +- 0.011; seed-avg 0.405 [0.363, 0.445] |
| LOCKED GNN 3-seed ensemble | VAL 0.467 (ens) | TEST 0.407 (ens) [CI 0.367, 0.448] |
| GNN ensemble 4 architectures x 3 seeds | VAL 0.470 (ens) | TEST 0.418 (ens) [CI 0.378, 0.458] |
| CORAL A4 (last 4 RNA blocks + cross 1), rank-gauss | VAL 0.306 +- 0.010 | TEST 0.277 +- 0.007; seed-avg 0.288 [0.247, 0.332] |
| OmniBinder frozen block 10, z | VAL 0.312 +- 0.002 | TEST 0.272 +- 0.005; seed-avg 0.285 [0.245, 0.323] |
| OmniBinder frozen block 10, rank-gauss | VAL 0.323 +- 0.008 | TEST 0.286 +- 0.012; seed-avg 0.297 [0.259, 0.335] |
| GNN + frozen CORAL (gated) | VAL 0.348 +- 0.013 | TEST 0.324 +- 0.015; seed-avg 0.349 [0.308, 0.391] |
| GNN + frozen Omni (gated) | VAL 0.409 +- 0.011 | TEST 0.377 +- 0.005; seed-avg 0.403 [0.363, 0.442] |
| Trees data-only (TL pair, seeds 42/123/7) | VAL 0.403 +- 0.001 | TEST 0.366 +- 0.011; seed-avg 0.376 [0.334, 0.419] |
| Trees + external MS2 affinity (TL pair) | VAL 0.405 +- 0.005 | TEST 0.369 +- 0.006; seed-avg 0.381 [0.339, 0.423] |

**Split A** (macro per-protein Spearman; VAL = validation, TEST = locked test; CI = 95% paired grouped bootstrap)

| model | VAL | TEST |
|---|---|---|
| Ridge (assay descriptors) | VAL 0.358 (1 seed) | TEST 0.338 (1 seed) [CI 0.299, 0.378] |
| ExtraTrees, per-protein rank-gauss | VAL 0.443 +- 0.003 | TEST 0.419 +- 0.000; seed-avg 0.420 [0.382, 0.457] |
| CNN seq+structure, separate heads, rank-gauss | VAL 0.416 +- 0.006 | TEST 0.375 +- 0.009; seed-avg 0.394 [0.356, 0.431] |
| GNN backbone-only (rel, mean pool, z) | VAL 0.406 +- 0.002 | TEST 0.380 +- 0.003; seed-avg 0.396 [0.355, 0.437] |
| GNN backbone+base-pair (rel, mean pool, z) | VAL 0.416 +- 0.006 | TEST 0.398 +- 0.015; seed-avg 0.416 [0.376, 0.458] |
| GNN rel big, z target | VAL 0.438 +- 0.011 | TEST 0.410 +- 0.003; seed-avg 0.424 [0.387, 0.462] |
| GNN rel big, rank-gauss | VAL 0.475 +- 0.003 | TEST 0.430 +- 0.010; seed-avg 0.443 [0.406, 0.479] |
| GNN LOCKED sage_big_rg_scal | VAL 0.473 +- 0.004 | TEST 0.441 +- 0.005; seed-avg 0.449 [0.411, 0.487] |
| LOCKED GNN 3-seed ensemble | VAL 0.483 (ens) | TEST 0.449 (ens) [CI 0.411, 0.487] |
| CORAL A4 (last 4 RNA blocks + cross 1), rank-gauss | VAL 0.345 (1 seed) | TEST 0.315 (1 seed) [CI 0.273, 0.352] |
| OmniBinder frozen block 10, z | VAL 0.332 +- 0.011 | TEST 0.316 +- 0.012; seed-avg 0.329 [0.289, 0.367] |
| OmniBinder frozen block 10, rank-gauss | VAL 0.358 +- 0.007 | TEST 0.328 +- 0.005; seed-avg 0.337 [0.299, 0.375] |

**Split E** (macro per-protein Spearman; VAL = validation, TEST = locked test; CI = 95% paired grouped bootstrap)

| model | VAL | TEST |
|---|---|---|
| Ridge (assay descriptors) | VAL 0.283 (1 seed) | TEST 0.291 (1 seed) [CI 0.253, 0.327] |
| ExtraTrees, per-protein rank-gauss | VAL 0.304 +- 0.006 | TEST 0.350 +- 0.002; seed-avg 0.352 [0.317, 0.385] |
| CNN seq+structure, separate heads, rank-gauss | VAL 0.321 +- 0.007 | TEST 0.328 +- 0.017; seed-avg 0.353 [0.318, 0.387] |
| GNN backbone-only (rel, mean pool, z) | VAL 0.341 +- 0.013 | TEST 0.297 +- 0.011; seed-avg 0.315 [0.274, 0.353] |
| GNN backbone+base-pair (rel, mean pool, z) | VAL 0.324 +- 0.010 | TEST 0.336 +- 0.011; seed-avg 0.362 [0.325, 0.397] |
| GNN rel big, z target | VAL 0.337 +- 0.005 | TEST 0.347 +- 0.013; seed-avg 0.366 [0.330, 0.400] |
| GNN rel big, rank-gauss | VAL 0.353 +- 0.011 | TEST 0.361 +- 0.008; seed-avg 0.381 [0.346, 0.415] |
| GNN LOCKED sage_big_rg_scal | VAL 0.371 +- 0.005 | TEST 0.392 +- 0.014; seed-avg 0.415 [0.379, 0.449] |
| LOCKED GNN 3-seed ensemble | VAL 0.390 (ens) | TEST 0.415 (ens) [CI 0.379, 0.449] |
| CORAL A4 (last 4 RNA blocks + cross 1), rank-gauss | VAL 0.255 (1 seed) | TEST 0.251 (1 seed) [CI 0.214, 0.287] |
| OmniBinder frozen block 10, z | VAL 0.257 +- 0.002 | TEST 0.256 +- 0.007; seed-avg 0.260 [0.227, 0.294] |
| OmniBinder frozen block 10, rank-gauss | VAL 0.245 +- 0.006 | TEST 0.274 +- 0.010; seed-avg 0.285 [0.251, 0.319] |

![TEST model comparison](figures/pres_fig03_model_comparison_test.png)

*Figure 3.1. TEST macro Spearman on A, B and E (3-seed mean with CI) for the main models, the 4-architecture ensemble on B, and the protein-agnostic models per fold on C and D. Source `MODEL/PRESENTATION/figures/fig03_model_comparison_test.png`; data `MODEL/RESULTS/final_test_metrics.csv`.*

Held-out-protein protocols (C and D). Only protein-agnostic models are valid (the held-out protein has no id embedding, no statistics). Macro Spearman equals the within-protein Spearman of the held-out protein. TEST first table; VAL second (VAL contains only the two development proteins and is NOT unseen-protein transfer).

| model | C_PP7 | C_MS2 | C_Qb | C_mean3folds | D_PP7 | D_MS2 | D_Qb | D_mean3folds |
|---|---|---|---|---|---|---|---|---|
| GNN protein-agnostic rank-gauss (PRIMARY C/D) | TEST 0.371 +- 0.008 | TEST 0.325 +- 0.011 | TEST 0.388 +- 0.010 | TEST 0.361 +- 0.005 | TEST 0.271 +- 0.005 | TEST 0.362 +- 0.009 | TEST 0.337 +- 0.010 | TEST 0.323 +- 0.004 |
| GNN protein-agnostic, global rank-gauss (control) | TEST 0.341 (1 seed) | TEST 0.310 (1 seed) | TEST 0.367 (1 seed) | TEST 0.339 (1 seed) | TEST 0.305 (1 seed) | TEST 0.315 (1 seed) | TEST 0.317 (1 seed) | TEST 0.312 (1 seed) |
| ExtraTrees, global z, protein-agnostic | TEST 0.369 +- 0.001 | TEST 0.323 +- 0.002 | TEST 0.363 +- 0.001 | TEST 0.352 +- 0.001 | TEST 0.316 +- 0.002 | TEST 0.355 +- 0.003 | TEST 0.333 +- 0.001 | TEST 0.335 +- 0.001 |
| CNN seq+structure, protein-agnostic | TEST 0.355 +- 0.015 | TEST 0.307 +- 0.020 | TEST 0.341 +- 0.019 | TEST 0.334 +- 0.005 | TEST 0.269 +- 0.019 | TEST 0.295 +- 0.007 | TEST 0.316 +- 0.024 | TEST 0.293 +- 0.008 |
| Ridge (assay descriptors) | TEST 0.353 (1 seed) | TEST 0.309 (1 seed) | TEST 0.360 (1 seed) | TEST 0.341 (1 seed) | TEST 0.302 (1 seed) | TEST 0.345 (1 seed) | TEST 0.340 (1 seed) | TEST 0.329 (1 seed) |
| CORAL A4 (last 4 RNA blocks + cross 1), rank-gauss | TEST 0.352 (1 seed) | TEST 0.298 (1 seed) | TEST 0.332 (1 seed) | TEST 0.327 (1 seed) | TEST 0.254 (1 seed) | TEST 0.244 (1 seed) | TEST 0.258 (1 seed) | TEST 0.252 (1 seed) |
| OmniBinder frozen block 10, z | TEST 0.289 +- 0.021 | TEST 0.235 +- 0.010 | TEST 0.270 +- 0.012 | TEST 0.265 +- 0.012 | TEST 0.270 +- 0.011 | TEST 0.282 +- 0.008 | TEST 0.262 +- 0.010 | TEST 0.271 +- 0.002 |

VAL (new RNAs, seen proteins only; NOT unseen-protein transfer):

| model | C_PP7 | C_MS2 | C_Qb | C_mean3folds | D_PP7 | D_MS2 | D_Qb | D_mean3folds |
|---|---|---|---|---|---|---|---|---|
| GNN protein-agnostic rank-gauss (PRIMARY C/D) | VAL 0.407 +- 0.007 | VAL 0.459 +- 0.003 | VAL 0.449 +- 0.013 | VAL 0.438 +- 0.004 | VAL 0.401 +- 0.007 | VAL 0.451 +- 0.009 | VAL 0.426 +- 0.009 | VAL 0.426 +- 0.001 |
| GNN protein-agnostic, global rank-gauss (control) | VAL 0.405 (1 seed) | VAL 0.457 (1 seed) | VAL 0.447 (1 seed) | VAL 0.437 (1 seed) | VAL 0.367 (1 seed) | VAL 0.454 (1 seed) | VAL 0.435 (1 seed) | VAL 0.419 (1 seed) |
| ExtraTrees, global z, protein-agnostic | VAL 0.369 +- 0.002 | VAL 0.420 +- 0.001 | VAL 0.382 +- 0.003 | VAL 0.390 +- 0.001 | VAL 0.365 +- 0.003 | VAL 0.414 +- 0.000 | VAL 0.386 +- 0.002 | VAL 0.388 +- 0.001 |

Reading the family table:
- On B (primary), TEST: 4-architecture GNN ensemble 0.418, locked GNN 0.397 (seed-avg 0.407), ExtraTrees 0.376, GNN+Omni 0.377, ridge 0.343, CNN 0.315 (seed-avg 0.344), CORAL 0.277, Omni 0.272 to 0.286.
- The CNN is below ExtraTrees on A and B on TEST; the validation-based ordering "GNN above CNN above trees" does not hold for the CNN (errata 3).
- On C and D the protein-agnostic GNN is the best or tied on most folds, but ExtraTrees agnostic is within noise on most folds (mean 0.352 C, 0.335 D against GNN 0.361 and 0.323). On D the agnostic ExtraTrees mean (0.335) is numerically above the GNN (0.323). Only C_Qb and D_MS2 against some baselines are supported (ablation table in section 3.4.6).
- Differences between GNN variants on B (0.387 to 0.407 on TEST) are inside seed noise.

### 3.2 CLASSICAL_ML

(a) What and why. Fast, transparent baselines on label-free assay descriptors: `onehot+kmer1-3+struct+mfe+wtdist+protein_id` (`MODEL/CLASSICAL_ML/run_classical.py`, `COMMON/features.py`). They set the floor any deep model must beat.

(b) How. Eight regressors on split B seed 42 with a z target (VAL macro Spearman): ExtraTrees 0.384, random forest 0.380, CatBoost 0.374, LightGBM 0.368, ridge 0.366, SVR 0.365, elastic net 0.361, XGBoost 0.357 (`MODEL/RESULTS/experiment_registry.csv`, family CLASSICAL_ML). The per-protein rank-gauss target lifted trees (VAL: LightGBM 0.397, ExtraTrees 0.404; `CLASSICAL_ML/target_transform/results_B.json`, `INTERPRETABILITY/FINAL_FINDINGS.md`). Final: ExtraTrees rank-gauss (3 seeds) and ridge.

(c) VAL and TEST: rows "Ridge", "ExtraTrees, per-protein rank-gauss" and the tree rows of the table in 3.1. ExtraTrees TEST 0.419 (A), 0.376 (B), 0.350 (E); ridge 0.338 (A), 0.343 (B), 0.291 (E). On C and D, ExtraTrees agnostic (global z, held-out one-hot zeroed) TEST mean 0.352 (C), 0.335 (D); ridge 0.341 and 0.329.

(d) Generalisation. ExtraTrees VAL to TEST gap on B -0.026 [-0.068, +0.017] and on E +0.045 [+0.010, +0.079] (`val_test_gap.csv`); it degrades least from VAL to TEST because it was selected least.

(e) Deductions. Demonstrated (TEST): locked GNN beats ExtraTrees rank-gauss by +0.029 (A), +0.030 (B), +0.063 (E), all supported; beats ridge by +0.112, +0.064, +0.124. The tree gap on B is real but small (CI lower bound +0.004, BH q 0.048). Hypothesis: the strong tree baseline shows that much of the signal is in sequence composition and distance to wild type.

(f) Pitfalls. Absolute metrics (R2, RMSE) of rank-gauss trees are on the wrong scale unless mapped back (audit M2); do not compare them across target transforms. For C and D ridge and trees use the global z target with held-out protein features zeroed.

(g) Code and results: `MODEL/CLASSICAL_ML/` (one `results/<split>_seed<seed>/` per run), final test code `MODEL/FINAL_EVALUATION/code/run_classical.py`. S3 `finalRUN/MODEL/CLASSICAL_ML/`. Reproduce (repository root `/home/ec2-user/SageMaker/finalRUN`): `$PY MODEL/CLASSICAL_ML/run_classical.py` (see its argument parser) and `cd MODEL/FINAL_EVALUATION/code && $PY run_classical.py --model all`.

### 3.3 DEEP_LEARNING

(a) What and why. Sequence-based neural baselines without a graph, to ask whether the GNN's structure encoding matters (`MODEL/DEEP_LEARNING/FINDINGS.md`).

(b) How. `cnn_ss`: residual 1D CNN over one-hot sequence plus dot-bracket structure, with protein id embedding, separate per-protein models, shared encoder with per-protein heads, or protein-agnostic. Also a transformer and a BiGRU. VAL on B (3 seeds): cnn_ss id 0.381 +- 0.008, separate 0.382 +- 0.004, per-protein heads 0.380 +- 0.009, agnostic 0.366 +- 0.003, transformer+structure 0.376, sequence-only transformer 0.368, one-hot CNN no structure 0.349, BiGRU 0.338. Per-protein rank-gauss on the separate CNN: 0.392 (VAL, 3 seeds).

(c) VAL and TEST: CNN rows in 3.1 (separate heads, rank-gauss). TEST 0.394 (A seed-avg; 0.375 +- 0.009 mean), 0.315 +- 0.003 (B; seed-avg 0.344), 0.328 +- 0.017 (E; seed-avg 0.353). Agnostic CNN TEST C mean 0.334, D mean 0.293.

(d) Generalisation. VAL to TEST gap on B -0.075 [-0.116, -0.036], the largest of any family; on E +0.008.

(e) Deductions. Demonstrated on VAL: dot-bracket input adds about +0.03 macro over sequence-only CNNs; joint multi-task training is not better than separate models. Demonstrated on TEST: locked GNN beats the CNN by +0.055, +0.063, +0.062 (A, B, E), all supported. Not demonstrated: the CNN is not clearly different from ExtraTrees on E.

(f) Pitfalls. VAL ordering did not carry to TEST on B (0.392 to 0.315), so CNN VAL scores overstate it; id-conditioned CNNs degrade under the E distance shift (VAL E: agnostic 0.335, separate 0.322, id 0.305).

(g) Code `MODEL/DEEP_LEARNING/`, final run `MODEL/FINAL_EVALUATION/code/` (GNN-family runner covers the CNN, see its `--model` list). S3 `finalRUN/MODEL/DEEP_LEARNING/`.


### 3.4 Best model: GNN

> **Best model: the locked GNN `sage_big_rg_scal`.** Primary protocol B, TEST macro Spearman 0.397 +- 0.012 (mean of seeds 42, 123, 2026; per seed 0.409, 0.396, 0.384), 0.407 [0.367, 0.448] for the seed-averaged prediction, and 0.418 [0.378, 0.458] for the 4-architecture x 3-seed ensemble (VAL 0.458 +- 0.003, 0.467 and 0.470). A: 0.441 +- 0.005 (seed-avg 0.449); E: 0.392 +- 0.014 (seed-avg 0.415). Unseen protein (agnostic variant): C 0.361, D 0.323. Sources `MODEL/RESULTS/final_test_metrics.csv`, `FINAL_RESEARCH_REPORT.md` section 5.

#### 3.4.1 What and why

A graph neural network that treats an RNA hairpin as a graph of nucleotides. It was chosen because the assay depends on local structure (stem, loop, bulge) and a graph with dot-bracket base-pair edges encodes that directly, with few parameters (181,193) for 16k training rows. It was selected on B VAL only; its lock was a selection by point estimate, because the three top single recipes (sage 0.4581, gat 0.4516, rel 0.4511) are within seed noise (`MODEL/GNN/LOCKED_CONFIG.md`).

#### 3.4.2 How it works (locked configuration)

![GNN architecture](figures/pres_fig04_gnn_architecture.png)

*Figure 3.2. Schematic of the locked GNN with a 12-nt example: nucleotide graph with backbone and base-pair edges, four residual GraphSAGE blocks, mean pooling, then protein-id embedding and five row scalars joined after pooling, MLP head, per-protein rank-gauss output mapped back to rscore. Architecture only, no metric. Source `MODEL/PRESENTATION/figures/fig04_gnn_architecture.png`.*

| item | setting (`MODEL/GNN/LOCKED_CONFIG.md`, `configs.py`) |
|---|---|
| input | sequence plus dot-bracket supplied by the dataset; no label-derived input |
| nodes | nucleotides: learned nucleotide embedding plus learned position embedding |
| edges | backbone (i, i+1) and base-pair edges from the dot-bracket |
| layers | dense GraphSAGE (self plus mean of neighbours), hidden 128, 4 residual blocks, LayerNorm, GELU, dropout 0.2 |
| pooling | mean pool to one 128-d vector per RNA |
| after pooling | 16-d protein-id embedding plus 5 row scalars (mfe, edit distance to the PP7, MS2 and Qb wild types, own-wild-type distance; standardised on train rows) |
| head | MLP 256 then regression output |
| target | per-protein rank-gauss fitted on train rows only; predictions mapped back to rscore through train quantiles |
| loss, optimiser | Huber (delta 1), AdamW lr 2e-3, weight decay 1e-2, batch 128, OneCycle, gradient clip 1.0 |
| training | up to 60 epochs, early stopping patience 12 on VAL macro Spearman |
| seeds | 42, 123, 2026 |
| parameters | 181,193 (agnostic variant for C and D: 242,585) |

Protein-agnostic variant for C and D (`MODEL/GNN/protein_agnostic_cd/`, `agnostic_cd.py`): no id embedding; trained on the two development proteins; pooled quantile back-map; the code asserts that the held-out protein has no row in train or val (`agnostic_cd.guard`). Registry name `agnostic_rg_unseen_pooled`.

How it was used: trained per split on that protocol's train rows with early stopping on its VAL rows; at final evaluation, stored checkpoints were reused for inference with train-row statistics of the same split, and ridge/trees/CORAL/Omni were retrained (`MODEL/FINAL_EVALUATION/README.md`); retrained or reloaded models reproduced their registry VAL macro Spearman within 0.005.

#### 3.4.3 Ladder of what mattered (B)

Each row changes one thing relative to the row above or as stated. VAL from 3 seeds (`MODEL/GNN/FINDINGS.md`), TEST from `final_test_metrics.csv` (mean of 3 seeds; seed-avg in 3.1).

| step | model | VAL B | TEST B (mean of seeds) | what changed and verdict |
|---|---|---|---|---|
| 0 | no-edge control (nucleotide and position embeddings, mean pool, seed 42) | 0.333 | not run | VAL only, one seed; same-seed backbone model 0.401 (errata 5) |
| 1 | GNN backbone-only, z target | 0.384 | 0.362 | local backbone context |
| 2 | + base-pair edges | 0.387 | 0.374 | TEST +0.002 [-0.015, +0.018] on B, not supported; supported on A (+0.020) and E (+0.047) |
| 3 | rel big (hidden 128, 4 layers), z target | 0.398 | 0.368 | capacity: little |
| 4 | + per-protein rank-gauss target | 0.443 | 0.404 | TEST +0.024 [+0.001, +0.046] on B (q 0.060), +0.019 on A (q 0.050), +0.015 on E not supported |
| 5 | + 5 row scalars at head | 0.451 | 0.407 | VAL +0.009, 3 of 3 seeds positive; suggestive |
| 6 | sage architecture (locked) | 0.458 | 0.397 | selection by point estimate; TEST the three recipes within noise (gat 0.401, rel 0.407) |
| 7 | 3-seed ensemble of the locked recipe | 0.467 | 0.407 | +0.010 [+0.004, +0.016] over a single seed (suggestive) |
| 8 | 4 architectures x 3 seeds | 0.470 | 0.418 | +0.021 [+0.011, +0.031] over a single seed (supported); +0.011 [+0.001, +0.022] over the 3-seed ensemble (suggestive, q 0.051) |

Tried and not adopted (VAL, `MODEL/GNN/FINDINGS.md`): attention or max pooling (overfit), SWA, wider and deeper nets (hidden 192, 5 layers), pairwise ranking loss, tail-weighted loss, auxiliary top-20% head, two-stage gating; frozen CORAL or Omni branches (hybrids, 3.9). Protein-id placement: id after pooling (head) was +0.02 macro and +0.08 pooled over agnostic; id at node and head equal.

![Rank-gauss ablation](figures/pres_fig06_rankgauss_ablation.png)

*Figure 3.3. Matched pair on TEST (rel big, protein-id head, 3 seeds): per-protein rank-gauss against the original z target on A, B and E, ranking and error metrics. TEST. Source `MODEL/PRESENTATION/figures/fig06_rankgauss_ablation.png`; data `MODEL/RESULTS/statistical_uncertainty.csv`.*

![Structural ablation](figures/pres_fig07_structural_ablation.png)

*Figure 3.4. (a) No-edge control against backbone model, VAL B (0.333 against 0.401, seed 42); (b) base-pair gain by configuration, VAL B; (c) base-pair gain on A, B, E, TEST. Source `MODEL/PRESENTATION/figures/fig07_structural_ablation.png`.*

![Target transformation](figures/pres_fig05_target_transformation.png)

*Figure 3.5. TRAIN rscore distributions per protein (heavy negative tail) and the share of VAL squared residual from the tail under the z and rank-gauss targets (VAL B, 3 seeds). Source `MODEL/PRESENTATION/figures/fig05_target_transformation.png`; data `MODEL/INTERPRETABILITY/final/results/qa_*.csv`.*

#### 3.4.4 Why it works (demonstrated against hypothesis; descriptive, no causal claims)

Demonstrated (`MODEL/INTERPRETABILITY/FINAL_FINDINGS.md`, report section 15; VAL B unless stated):
- The target has a heavy negative tail (skew -4.4, -2.2, -2.3 for PP7, MS2, Qb; 6.1% of train rows below -50). Those rows hold 77% of the squared deviation under the global-z target but about 21% under rank-gauss.
- The gain is not scale equalisation: per-protein z keeps the tail and gives 0.3978 against global z 0.3975 and rank-gauss 0.4427 (matched, 3 seeds; paired +0.044, +0.057, +0.034).
- Rank-gauss improves ranking (TEST macro Spearman +0.019 on A, +0.024 on B), not original-scale error: RMSE and R2 are not better, and on E significantly worse (RMSE +0.369, R2 -0.031).
- Local backbone context carries the most signal (no-edge control 0.068 below). Base-pair edges give a small, configuration-dependent gain (TEST supported on A and E, not on B). Zeroing pair edges at inference drops VAL macro from 0.442 to 0.210, yet retraining without them costs at most about 0.03, so the information is largely recoverable from sequence and backbone context.
- Protein identity acts mostly as an offset (permutation drop 0.02 to 0.06) with a small protein-specific refinement (about +0.02 with base-pair edges).
- Row scalars add +0.009 (3 of 3 seeds).

Hypothesis only (not isolated by an experiment): rank-gauss aligns the squared-error objective with within-protein Spearman; the small-parameter graph acts as a regulariser on 16k rows.

#### 3.4.5 TEST results with confidence intervals (A, B, E; agnostic variant on C and D)

Table 3.1 of section 3.1 lists every model. Locked GNN rows, TEST:

| protocol | seeds mean +- sd | seed-avg prediction [95% CI] | VAL (seed mean) |
|---|---|---|---|
| B | 0.397 +- 0.012 | 0.407 [0.367, 0.448] | 0.458 +- 0.003 |
| A | 0.441 +- 0.005 | 0.449 [0.411, 0.487] | 0.473 +- 0.004 |
| E | 0.392 +- 0.014 | 0.415 [0.379, 0.449] | 0.371 +- 0.005 |
| B, 4 architectures x 3 seeds (ensemble) | n/a | 0.418 [0.378, 0.458] | 0.470 |
| C mean of folds (agnostic) | 0.361 +- 0.005 | PP7 0.384 [0.357, 0.412], MS2 0.342 [0.316, 0.368], Qb 0.393 [0.363, 0.422] | 0.438 (seen proteins only) |
| D mean of folds (agnostic) | 0.323 +- 0.004 | PP7 0.281 [0.217, 0.343], MS2 0.380 [0.324, 0.430], Qb 0.348 [0.287, 0.406] | 0.426 (seen proteins only) |

Per fold (3-seed mean): C PP7 0.371, MS2 0.325, Qb 0.388; D PP7 0.271, MS2 0.362, Qb 0.337 (`comp_CD`). For C and D the R2 is negative on 3 of 6 folds and on average (C mean -0.280, D -0.320) because the unseen protein's scale is not identifiable (audit M3); only Spearman is meaningful.

Per-protein TEST Spearman of the locked GNN (mean of 3 seeds, `per_protein_results.csv`):

| split | partition | protein | Spearman (mean of 3 seeds) | n |
|---|---|---|---|---|
| A | TEST | MS2 | 0.436 +- 0.006 | 1283 |
| A | TEST | PP7 | 0.440 +- 0.011 | 1286 |
| A | TEST | Qb | 0.446 +- 0.010 | 1202 |
| A | VAL | MS2 | 0.508 +- 0.009 | 1276 |
| A | VAL | PP7 | 0.467 +- 0.005 | 1278 |
| A | VAL | Qb | 0.446 +- 0.008 | 1195 |
| B | TEST | MS2 | 0.438 +- 0.010 | 1174 |
| B | TEST | PP7 | 0.368 +- 0.018 | 1159 |
| B | TEST | Qb | 0.384 +- 0.017 | 1101 |
| B | VAL | MS2 | 0.432 +- 0.006 | 1195 |
| B | VAL | PP7 | 0.499 +- 0.009 | 1193 |
| B | VAL | Qb | 0.443 +- 0.002 | 1119 |
| E | TEST | MS2 | 0.417 +- 0.016 | 1377 |
| E | TEST | PP7 | 0.400 +- 0.009 | 1352 |
| E | TEST | Qb | 0.359 +- 0.023 | 1309 |
| E | VAL | MS2 | 0.354 +- 0.009 | 561 |
| E | VAL | PP7 | 0.354 +- 0.001 | 568 |
| E | VAL | Qb | 0.406 +- 0.007 | 527 |

![Generalisation on TEST](figures/pres_fig09_generalisation_test.png)

*Figure 3.6. TEST macro Spearman on A, B and E with the VAL-to-TEST gap (A -0.034, B -0.060, E +0.025) and agnostic results on C and D. TEST with VAL marked. Source `MODEL/PRESENTATION/figures/fig09_generalisation_test.png`.*

#### 3.4.6 Ablations and paired comparisons on TEST

Paired grouped bootstrap on TEST (cluster_id, 2,000 resamples, identical draws for both models of a pair); verdict rule in section 4.2; BH q over the 70 units. Differences are TEST macro Spearman of seed-averaged predictions of model A minus model B. 34 supported, 15 suggestive, 21 not supported; 45 have q < 0.05. Source `MODEL/RESULTS/statistical_uncertainty.csv` (`group == cluster_id`, primary metric), appendix of the report section 26.

| comparison (model A minus model B) | split | difference, TEST | 95% CI | verdict | BH q |
|---|---|---|---|---|---|
| T1_rankgauss_vs_original_target_rel_big: gnn_rel_big_rankgauss minus gnn_rel_big_z | A | +0.019 | +0.002 to +0.037 | supported | 0.050 |
| T1_rankgauss_vs_original_target_rel_big: gnn_rel_big_rankgauss minus gnn_rel_big_z | B | +0.024 | +0.001 to +0.046 | supported | 0.060 |
| T1_rankgauss_vs_original_target_rel_big: gnn_rel_big_rankgauss minus gnn_rel_big_z | E | +0.015 | -0.008 to +0.038 | not supported | 0.244 |
| T2_locked_gnn_vs_cnn: gnn_sage_big_rg_scal minus cnn_ss_separate_rankgauss | A | +0.055 | +0.034 to +0.076 | supported | 0.002 |
| T2_locked_gnn_vs_cnn: gnn_sage_big_rg_scal minus cnn_ss_separate_rankgauss | B | +0.063 | +0.035 to +0.090 | supported | 0.002 |
| T2_locked_gnn_vs_cnn: gnn_sage_big_rg_scal minus cnn_ss_separate_rankgauss | E | +0.062 | +0.038 to +0.087 | supported | 0.002 |
| T2_agnostic_gnn_vs_agnostic_cnn: gnn_agnostic_rg_unseen_pooled minus cnn_ss_agnostic | C_PP7 | +0.012 | -0.003 to +0.027 | not supported | 0.149 |
| T2_agnostic_gnn_vs_agnostic_cnn: gnn_agnostic_rg_unseen_pooled minus cnn_ss_agnostic | C_MS2 | +0.015 | -0.003 to +0.033 | not supported | 0.137 |
| T2_agnostic_gnn_vs_agnostic_cnn: gnn_agnostic_rg_unseen_pooled minus cnn_ss_agnostic | C_Qb | +0.033 | +0.014 to +0.054 | supported | 0.002 |
| T2_agnostic_gnn_vs_agnostic_cnn: gnn_agnostic_rg_unseen_pooled minus cnn_ss_agnostic | D_PP7 | -0.007 | -0.058 to +0.044 | not supported | 0.850 |
| T2_agnostic_gnn_vs_agnostic_cnn: gnn_agnostic_rg_unseen_pooled minus cnn_ss_agnostic | D_MS2 | +0.069 | +0.026 to +0.113 | supported | 0.005 |
| T2_agnostic_gnn_vs_agnostic_cnn: gnn_agnostic_rg_unseen_pooled minus cnn_ss_agnostic | D_Qb | +0.011 | -0.031 to +0.053 | not supported | 0.662 |
| T3a_locked_gnn_vs_extratrees_rankgauss: gnn_sage_big_rg_scal minus extra_trees_rankgauss | A | +0.029 | +0.008 to +0.050 | supported | 0.012 |
| T3a_locked_gnn_vs_extratrees_rankgauss: gnn_sage_big_rg_scal minus extra_trees_rankgauss | B | +0.030 | +0.004 to +0.055 | supported | 0.048 |
| T3a_locked_gnn_vs_extratrees_rankgauss: gnn_sage_big_rg_scal minus extra_trees_rankgauss | E | +0.063 | +0.040 to +0.087 | supported | 0.002 |
| T3b_locked_gnn_vs_lightgbm_rankgauss_tlbaseline: gnn_sage_big_rg_scal minus tl_data_only_lightgbm | B | +0.046 | +0.020 to +0.075 | supported | 0.002 |
| T3_agnostic_gnn_vs_agnostic_trees: gnn_agnostic_rg_unseen_pooled minus extra_trees_agnostic_z | C_PP7 | +0.014 | -0.001 to +0.030 | not supported | 0.104 |
| T3_agnostic_gnn_vs_agnostic_trees: gnn_agnostic_rg_unseen_pooled minus extra_trees_agnostic_z | C_MS2 | +0.019 | +0.002 to +0.037 | suggestive | 0.041 |
| T3_agnostic_gnn_vs_agnostic_trees: gnn_agnostic_rg_unseen_pooled minus extra_trees_agnostic_z | C_Qb | +0.029 | +0.009 to +0.048 | supported | 0.009 |
| T3_agnostic_gnn_vs_agnostic_trees: gnn_agnostic_rg_unseen_pooled minus extra_trees_agnostic_z | D_PP7 | -0.037 | -0.097 to +0.022 | not supported | 0.269 |
| T3_agnostic_gnn_vs_agnostic_trees: gnn_agnostic_rg_unseen_pooled minus extra_trees_agnostic_z | D_MS2 | +0.023 | -0.019 to +0.062 | not supported | 0.349 |
| T3_agnostic_gnn_vs_agnostic_trees: gnn_agnostic_rg_unseen_pooled minus extra_trees_agnostic_z | D_Qb | +0.013 | -0.028 to +0.057 | not supported | 0.565 |
| T4_backbone_plus_basepair_vs_backbone_only: gnn_backbone_basepair_rel_mean minus gnn_backbone_only_rel_mean | A | +0.020 | +0.004 to +0.036 | supported | 0.031 |
| T4_backbone_plus_basepair_vs_backbone_only: gnn_backbone_basepair_rel_mean minus gnn_backbone_only_rel_mean | B | +0.002 | -0.015 to +0.018 | not supported | 0.860 |
| T4_backbone_plus_basepair_vs_backbone_only: gnn_backbone_basepair_rel_mean minus gnn_backbone_only_rel_mean | E | +0.047 | +0.026 to +0.068 | supported | 0.002 |
| T5_gnn_coral_vs_gnn: gnn_hybrid_coral minus gnn_rel_big_rankgauss | B | -0.067 | -0.099 to -0.034 | supported | 0.002 |
| T5b_gnn_coral_vs_locked_gnn: gnn_hybrid_coral minus gnn_sage_big_rg_scal | B | -0.058 | -0.088 to -0.026 | supported | 0.002 |
| T6_gnn_omni_vs_gnn: gnn_hybrid_omni minus gnn_rel_big_rankgauss | B | -0.012 | -0.031 to +0.006 | not supported | 0.230 |
| T6b_gnn_omni_vs_locked_gnn: gnn_hybrid_omni minus gnn_sage_big_rg_scal | B | -0.004 | -0.026 to +0.017 | not supported | 0.775 |
| T7_ext_affinity_vs_data_only: tl_ext_affinity minus tl_data_only | B | +0.005 | -0.001 to +0.011 | not supported | 0.172 |
| T7_ext_affinity_vs_data_only_extratrees: tl_ext_affinity_extra_trees minus tl_data_only_extra_trees | B | +0.000 | -0.005 to +0.005 | not supported | 0.989 |
| T7_ext_affinity_vs_data_only_lightgbm: tl_ext_affinity_lightgbm minus tl_data_only_lightgbm | B | +0.002 | -0.007 to +0.011 | not supported | 0.752 |
| T8a_3seed_ensemble_vs_single_seed: gnn_sage_3seed_ensemble minus gnn_sage_big_rg_scal | A | +0.009 | +0.005 to +0.012 | supported | 0.002 |
| T8a_3seed_ensemble_vs_single_seed: gnn_sage_3seed_ensemble minus gnn_sage_big_rg_scal | B | +0.010 | +0.004 to +0.016 | suggestive | 0.002 |
| T8a_3seed_ensemble_vs_single_seed: gnn_sage_3seed_ensemble minus gnn_sage_big_rg_scal | E | +0.023 | +0.016 to +0.031 | supported | 0.002 |
| T8b_4arch_ensemble_vs_single_seed: gnn_ensemble_4arch_x3seed minus gnn_sage_big_rg_scal | B | +0.021 | +0.011 to +0.031 | supported | 0.002 |
| T8c_4arch_ensemble_vs_3seed_ensemble: gnn_ensemble_4arch_x3seed minus gnn_sage_3seed_ensemble | B | +0.011 | +0.001 to +0.022 | suggestive | 0.051 |
| R1_locked_gnn_vs_ridge: gnn_sage_big_rg_scal minus ridge_baseline | A | +0.112 | +0.087 to +0.137 | supported | 0.002 |
| R1_locked_gnn_vs_ridge: gnn_sage_big_rg_scal minus ridge_baseline | B | +0.064 | +0.034 to +0.094 | supported | 0.002 |
| R1_locked_gnn_vs_ridge: gnn_sage_big_rg_scal minus ridge_baseline | E | +0.124 | +0.094 to +0.152 | supported | 0.002 |
| R1_agnostic_gnn_vs_ridge: gnn_agnostic_rg_unseen_pooled minus ridge_baseline | C_PP7 | +0.031 | +0.013 to +0.051 | supported | 0.002 |
| R1_agnostic_gnn_vs_ridge: gnn_agnostic_rg_unseen_pooled minus ridge_baseline | C_MS2 | +0.032 | +0.014 to +0.052 | supported | 0.002 |
| R1_agnostic_gnn_vs_ridge: gnn_agnostic_rg_unseen_pooled minus ridge_baseline | C_Qb | +0.033 | +0.012 to +0.055 | supported | 0.004 |
| R1_agnostic_gnn_vs_ridge: gnn_agnostic_rg_unseen_pooled minus ridge_baseline | D_PP7 | -0.021 | -0.068 to +0.025 | not supported | 0.453 |
| R1_agnostic_gnn_vs_ridge: gnn_agnostic_rg_unseen_pooled minus ridge_baseline | D_MS2 | +0.035 | -0.007 to +0.077 | not supported | 0.143 |
| R1_agnostic_gnn_vs_ridge: gnn_agnostic_rg_unseen_pooled minus ridge_baseline | D_Qb | +0.007 | -0.033 to +0.048 | not supported | 0.705 |
| R2_locked_gnn_vs_omni_rankgauss: gnn_sage_big_rg_scal minus omni_b10_rg | A | +0.112 | +0.086 to +0.140 | supported | 0.002 |
| R2_locked_gnn_vs_omni_rankgauss: gnn_sage_big_rg_scal minus omni_b10_rg | B | +0.109 | +0.077 to +0.144 | supported | 0.002 |
| R2_locked_gnn_vs_omni_rankgauss: gnn_sage_big_rg_scal minus omni_b10_rg | E | +0.130 | +0.099 to +0.158 | supported | 0.002 |
| R2_agnostic_gnn_vs_omni_z: gnn_agnostic_rg_unseen_pooled minus omni_b10_z | C_PP7 | +0.092 | +0.071 to +0.115 | supported | 0.002 |
| R2_agnostic_gnn_vs_omni_z: gnn_agnostic_rg_unseen_pooled minus omni_b10_z | C_MS2 | +0.102 | +0.078 to +0.125 | supported | 0.002 |
| R2_agnostic_gnn_vs_omni_z: gnn_agnostic_rg_unseen_pooled minus omni_b10_z | C_Qb | +0.107 | +0.082 to +0.135 | supported | 0.002 |
| R2_agnostic_gnn_vs_omni_z: gnn_agnostic_rg_unseen_pooled minus omni_b10_z | D_PP7 | +0.003 | -0.071 to +0.079 | not supported | 0.932 |
| R2_agnostic_gnn_vs_omni_z: gnn_agnostic_rg_unseen_pooled minus omni_b10_z | D_MS2 | +0.094 | +0.039 to +0.146 | supported | 0.004 |
| R2_agnostic_gnn_vs_omni_z: gnn_agnostic_rg_unseen_pooled minus omni_b10_z | D_Qb | +0.078 | +0.024 to +0.133 | supported | 0.004 |
| R3_locked_gnn_vs_coral_best: gnn_sage_big_rg_scal minus coral_a4_rna4_cross0_rg | A | +0.135 | +0.103 to +0.165 | suggestive | 0.002 |
| R3_locked_gnn_vs_coral_best: gnn_sage_big_rg_scal minus coral_a4_rna4_cross0_rg | B | +0.119 | +0.081 to +0.158 | supported | 0.002 |
| R3_locked_gnn_vs_coral_best: gnn_sage_big_rg_scal minus coral_a4_rna4_cross0_rg | E | +0.164 | +0.132 to +0.198 | suggestive | 0.002 |
| R3_agnostic_gnn_vs_coral_best: gnn_agnostic_rg_unseen_pooled minus coral_a4_rna4_cross0_rg | C_PP7 | +0.032 | +0.013 to +0.052 | suggestive | 0.002 |
| R3_agnostic_gnn_vs_coral_best: gnn_agnostic_rg_unseen_pooled minus coral_a4_rna4_cross0_rg | C_MS2 | +0.044 | +0.025 to +0.063 | suggestive | 0.002 |
| R3_agnostic_gnn_vs_coral_best: gnn_agnostic_rg_unseen_pooled minus coral_a4_rna4_cross0_rg | C_Qb | +0.061 | +0.038 to +0.084 | suggestive | 0.002 |
| R3_agnostic_gnn_vs_coral_best: gnn_agnostic_rg_unseen_pooled minus coral_a4_rna4_cross0_rg | D_PP7 | +0.027 | -0.041 to +0.093 | not supported | 0.506 |
| R3_agnostic_gnn_vs_coral_best: gnn_agnostic_rg_unseen_pooled minus coral_a4_rna4_cross0_rg | D_MS2 | +0.135 | +0.077 to +0.193 | suggestive | 0.002 |
| R3_agnostic_gnn_vs_coral_best: gnn_agnostic_rg_unseen_pooled minus coral_a4_rna4_cross0_rg | D_Qb | +0.090 | +0.036 to +0.145 | suggestive | 0.002 |
| T9_pooled_quantile_vs_global_transform_agnostic_gnn: gnn_agnostic_rg_unseen_pooled minus gnn_agnostic_rg_global | C_PP7 | +0.043 | +0.026 to +0.060 | suggestive | 0.002 |
| T9_pooled_quantile_vs_global_transform_agnostic_gnn: gnn_agnostic_rg_unseen_pooled minus gnn_agnostic_rg_global | C_MS2 | +0.032 | +0.018 to +0.046 | suggestive | 0.002 |
| T9_pooled_quantile_vs_global_transform_agnostic_gnn: gnn_agnostic_rg_unseen_pooled minus gnn_agnostic_rg_global | C_Qb | +0.026 | +0.015 to +0.037 | suggestive | 0.002 |
| T9_pooled_quantile_vs_global_transform_agnostic_gnn: gnn_agnostic_rg_unseen_pooled minus gnn_agnostic_rg_global | D_PP7 | -0.024 | -0.062 to +0.011 | not supported | 0.239 |
| T9_pooled_quantile_vs_global_transform_agnostic_gnn: gnn_agnostic_rg_unseen_pooled minus gnn_agnostic_rg_global | D_MS2 | +0.064 | +0.020 to +0.106 | suggestive | 0.002 |
| T9_pooled_quantile_vs_global_transform_agnostic_gnn: gnn_agnostic_rg_unseen_pooled minus gnn_agnostic_rg_global | D_Qb | +0.031 | +0.001 to +0.063 | suggestive | 0.067 |

Key readings (all TEST): rank-gauss supported on A and B, not E; GNN over CNN +0.055/+0.063/+0.062 and over ExtraTrees +0.029/+0.030/+0.063 (A/B/E); base-pair edges supported on A and E only; GNN+CORAL -0.067 (supported, harmful), GNN+Omni -0.012 (not supported); external affinity +0.005 (not supported); pooled-quantile back-map beats the global transform on 5 of 6 folds (suggestive; control has one seed); the agnostic GNN's advantage over agnostic trees or CNN is established only for C_Qb (and suggestive for C_MS2) and over the CNN on D_MS2. The "suggestive" labels on R3 follow the rule for a one-seed reference (CORAL).

#### 3.4.7 Validation to test gap

Test minus validation, macro Spearman of the same predictions (`MODEL/RESULTS/val_test_gap.csv`). Positive means test above validation.

| model | split | VAL | TEST [95% CI] | TEST minus VAL [95% CI] |
|---|---|---|---|---|
| CNN seq+structure, separate heads, rank-gauss | A | VAL 0.437 | TEST 0.394 [0.356, 0.431] | -0.043 [-0.081, -0.006] |
| ExtraTrees, per-protein rank-gauss | A | VAL 0.444 | TEST 0.420 [0.382, 0.457] | -0.024 [-0.062, +0.013] |
| GNN backbone+base-pair (rel, mean pool, z) | A | VAL 0.432 | TEST 0.416 [0.376, 0.458] | -0.015 [-0.055, +0.026] |
| GNN backbone-only (rel, mean pool, z) | A | VAL 0.429 | TEST 0.396 [0.355, 0.437] | -0.033 [-0.074, +0.008] |
| GNN rel big, rank-gauss | A | VAL 0.483 | TEST 0.443 [0.406, 0.479] | -0.040 [-0.077, -0.004] |
| GNN rel big, z target | A | VAL 0.454 | TEST 0.424 [0.387, 0.462] | -0.030 [-0.067, +0.008] |
| LOCKED GNN 3-seed ensemble | A | VAL 0.483 | TEST 0.449 [0.411, 0.487] | -0.034 [-0.072, +0.004] |
| GNN LOCKED sage_big_rg_scal | A | VAL 0.483 | TEST 0.449 [0.411, 0.487] | -0.034 [-0.072, +0.004] |
| OmniBinder frozen block 10, rank-gauss | A | VAL 0.368 | TEST 0.337 [0.299, 0.375] | -0.031 [-0.069, +0.007] |
| OmniBinder frozen block 10, z | A | VAL 0.348 | TEST 0.329 [0.289, 0.367] | -0.019 [-0.058, +0.020] |
| CNN seq+structure, separate heads, rank-gauss | B | VAL 0.419 | TEST 0.344 [0.303, 0.384] | -0.075 [-0.116, -0.036] |
| CORAL A4 (last 4 RNA blocks + cross 1), rank-gauss | B | VAL 0.319 | TEST 0.288 [0.247, 0.332] | -0.031 [-0.072, +0.013] |
| ExtraTrees, per-protein rank-gauss | B | VAL 0.403 | TEST 0.377 [0.335, 0.421] | -0.026 [-0.068, +0.017] |
| GNN backbone+base-pair (rel, mean pool, z) | B | VAL 0.398 | TEST 0.389 [0.348, 0.429] | -0.009 [-0.049, +0.031] |
| GNN backbone-only (rel, mean pool, z) | B | VAL 0.399 | TEST 0.387 [0.348, 0.427] | -0.012 [-0.051, +0.028] |
| GNN ensemble 4 architectures x 3 seeds | B | VAL 0.470 | TEST 0.418 [0.378, 0.458] | -0.052 [-0.091, -0.012] |
| GNN gat_big_rg_scal | B | VAL 0.469 | TEST 0.411 [0.370, 0.453] | -0.058 [-0.098, -0.016] |
| GNN gine_big_rg_scal | B | VAL 0.455 | TEST 0.405 [0.363, 0.445] | -0.050 [-0.092, -0.010] |
| GNN + frozen CORAL (gated) | B | VAL 0.366 | TEST 0.349 [0.308, 0.391] | -0.017 [-0.058, +0.025] |
| GNN + frozen Omni (gated) | B | VAL 0.432 | TEST 0.403 [0.363, 0.442] | -0.028 [-0.069, +0.010] |
| GNN rel big, rank-gauss | B | VAL 0.452 | TEST 0.415 [0.374, 0.456] | -0.036 [-0.078, +0.004] |
| GNN rel big, rank-gauss + row scalars | B | VAL 0.465 | TEST 0.413 [0.371, 0.453] | -0.052 [-0.094, -0.012] |
| GNN rel big, z target | B | VAL 0.423 | TEST 0.391 [0.350, 0.431] | -0.031 [-0.072, +0.009] |
| LOCKED GNN 3-seed ensemble | B | VAL 0.467 | TEST 0.407 [0.367, 0.448] | -0.060 [-0.100, -0.019] |
| GNN LOCKED sage_big_rg_scal | B | VAL 0.467 | TEST 0.407 [0.367, 0.448] | -0.060 [-0.100, -0.019] |
| OmniBinder frozen block 10, rank-gauss | B | VAL 0.336 | TEST 0.297 [0.259, 0.335] | -0.039 [-0.077, -0.001] |
| OmniBinder frozen block 10, z | B | VAL 0.322 | TEST 0.285 [0.245, 0.323] | -0.037 [-0.077, +0.001] |
| Trees data-only (TL pair, seeds 42/123/7) | B | VAL 0.412 | TEST 0.376 [0.334, 0.419] | -0.036 [-0.078, +0.007] |
| tl_data_only_extra_trees | B | VAL 0.404 | TEST 0.374 [0.332, 0.418] | -0.030 [-0.072, +0.013] |
| tl_data_only_lightgbm | B | VAL 0.402 | TEST 0.361 [0.318, 0.403] | -0.041 [-0.084, +0.001] |
| Trees + external MS2 affinity (TL pair) | B | VAL 0.413 | TEST 0.381 [0.339, 0.423] | -0.032 [-0.074, +0.010] |
| tl_ext_affinity_extra_trees | B | VAL 0.404 | TEST 0.375 [0.332, 0.418] | -0.029 [-0.071, +0.015] |
| tl_ext_affinity_lightgbm | B | VAL 0.404 | TEST 0.362 [0.320, 0.406] | -0.041 [-0.084, +0.002] |
| CNN seq+structure, separate heads, rank-gauss | E | VAL 0.345 | TEST 0.353 [0.318, 0.387] | +0.008 [-0.027, +0.042] |
| ExtraTrees, per-protein rank-gauss | E | VAL 0.306 | TEST 0.352 [0.317, 0.385] | +0.045 [+0.010, +0.079] |
| GNN backbone+base-pair (rel, mean pool, z) | E | VAL 0.341 | TEST 0.362 [0.325, 0.397] | +0.020 [-0.017, +0.055] |
| GNN backbone-only (rel, mean pool, z) | E | VAL 0.355 | TEST 0.315 [0.274, 0.353] | -0.040 [-0.081, -0.002] |
| GNN rel big, rank-gauss | E | VAL 0.367 | TEST 0.381 [0.346, 0.415] | +0.013 [-0.022, +0.048] |
| GNN rel big, z target | E | VAL 0.352 | TEST 0.366 [0.330, 0.400] | +0.014 [-0.022, +0.048] |
| LOCKED GNN 3-seed ensemble | E | VAL 0.390 | TEST 0.415 [0.379, 0.449] | +0.025 [-0.011, +0.059] |
| GNN LOCKED sage_big_rg_scal | E | VAL 0.390 | TEST 0.415 [0.379, 0.449] | +0.025 [-0.011, +0.059] |
| OmniBinder frozen block 10, rank-gauss | E | VAL 0.256 | TEST 0.285 [0.251, 0.319] | +0.030 [-0.005, +0.064] |
| OmniBinder frozen block 10, z | E | VAL 0.260 | TEST 0.260 [0.227, 0.294] | +0.000 [-0.033, +0.034] |
| CNN seq+structure, protein-agnostic | C_PP7 | VAL 0.382 | TEST 0.372 [0.345, 0.400] | -0.011 [-0.038, +0.018] |
| ExtraTrees, global z, protein-agnostic | C_PP7 | VAL 0.371 | TEST 0.369 [0.341, 0.399] | -0.001 [-0.030, +0.028] |
| GNN protein-agnostic rank-gauss (PRIMARY C/D) | C_PP7 | VAL 0.415 | TEST 0.384 [0.357, 0.412] | -0.031 [-0.058, -0.003] |
| OmniBinder frozen block 10, z | C_PP7 | VAL 0.290 | TEST 0.292 [0.265, 0.319] | +0.002 [-0.025, +0.029] |
| CNN seq+structure, protein-agnostic | C_MS2 | VAL 0.382 | TEST 0.327 [0.301, 0.353] | -0.054 [-0.081, -0.029] |
| ExtraTrees, global z, protein-agnostic | C_MS2 | VAL 0.421 | TEST 0.323 [0.298, 0.347] | -0.098 [-0.123, -0.074] |
| GNN protein-agnostic rank-gauss (PRIMARY C/D) | C_MS2 | VAL 0.468 | TEST 0.342 [0.316, 0.368] | -0.126 [-0.152, -0.100] |
| OmniBinder frozen block 10, z | C_MS2 | VAL 0.346 | TEST 0.240 [0.211, 0.268] | -0.106 [-0.134, -0.078] |
| CNN seq+structure, protein-agnostic | C_Qb | VAL 0.389 | TEST 0.360 [0.333, 0.387] | -0.028 [-0.056, -0.002] |
| ExtraTrees, global z, protein-agnostic | C_Qb | VAL 0.384 | TEST 0.364 [0.337, 0.390] | -0.020 [-0.047, +0.006] |
| GNN protein-agnostic rank-gauss (PRIMARY C/D) | C_Qb | VAL 0.462 | TEST 0.393 [0.363, 0.422] | -0.069 [-0.098, -0.040] |
| OmniBinder frozen block 10, z | C_Qb | VAL 0.338 | TEST 0.285 [0.259, 0.313] | -0.053 [-0.079, -0.025] |
| CNN seq+structure, protein-agnostic | D_PP7 | VAL 0.376 | TEST 0.288 [0.231, 0.347] | -0.088 [-0.145, -0.029] |
| ExtraTrees, global z, protein-agnostic | D_PP7 | VAL 0.366 | TEST 0.318 [0.259, 0.372] | -0.048 [-0.108, +0.006] |
| GNN protein-agnostic rank-gauss (PRIMARY C/D) | D_PP7 | VAL 0.415 | TEST 0.281 [0.217, 0.343] | -0.134 [-0.198, -0.072] |
| OmniBinder frozen block 10, z | D_PP7 | VAL 0.295 | TEST 0.278 [0.216, 0.339] | -0.017 [-0.079, +0.044] |
| CNN seq+structure, protein-agnostic | D_MS2 | VAL 0.385 | TEST 0.310 [0.254, 0.366] | -0.074 [-0.131, -0.019] |
| ExtraTrees, global z, protein-agnostic | D_MS2 | VAL 0.415 | TEST 0.357 [0.304, 0.410] | -0.058 [-0.111, -0.004] |
| GNN protein-agnostic rank-gauss (PRIMARY C/D) | D_MS2 | VAL 0.457 | TEST 0.380 [0.324, 0.430] | -0.077 [-0.133, -0.027] |
| OmniBinder frozen block 10, z | D_MS2 | VAL 0.343 | TEST 0.285 [0.231, 0.337] | -0.058 [-0.112, -0.006] |
| CNN seq+structure, protein-agnostic | D_Qb | VAL 0.383 | TEST 0.337 [0.276, 0.397] | -0.046 [-0.107, +0.014] |
| ExtraTrees, global z, protein-agnostic | D_Qb | VAL 0.387 | TEST 0.335 [0.274, 0.394] | -0.052 [-0.113, +0.007] |
| GNN protein-agnostic rank-gauss (PRIMARY C/D) | D_Qb | VAL 0.442 | TEST 0.348 [0.287, 0.406] | -0.095 [-0.155, -0.037] |
| OmniBinder frozen block 10, z | D_Qb | VAL 0.325 | TEST 0.270 [0.208, 0.330] | -0.054 [-0.116, +0.005] |

Figure 3.6 shows the A, B and E gaps. Locked GNN on B: -0.060 [-0.100, -0.019] (single-seed means 0.458 to 0.397, -0.062); 4-architecture ensemble -0.052 [-0.091, -0.012]; E +0.025 [-0.011, +0.059], not distinguishable from zero. The most heavily selected models lose most (trees about -0.026, ridge -0.024). This is consistent with selection and early stopping on VAL (audit M1) but is not isolated by an experiment. E rises partly because E has no buffer (30.9% of test sequences within 2 edits of train) and PP7 designs dominate E test.

#### 3.4.8 Failure modes and limits

- Top binders: recall of the true top 10% inside the predicted top 10% is 0.38 (PP7), 0.18 (MS2), 0.18 (Qb) against 0.10 by chance; within-top-10% Spearman 0.14, 0.00, -0.17. Tail-weighted loss raises within-top Spearman from 0.033 to 0.087 on VAL but costs 0.019 macro; a two-stage model does not fix it (stage 1 recalls only about 27 to 30% of true top rows).
- Strongly negative rows: models predict the rows below -50 far too high (mean prediction minus truth about +56 to +58); mfe below -10 (the most stable folds): Spearman about 0 to 0.2.
- Distance from training: macro Spearman falls from 0.532 at 3 edits to 0.404 at 5 and 0.393 at 6 or more (VAL, seed-averaged; CIs wide beyond 4 edits; confounded with length and mfe).
- Unseen protein: the id-embedding model cannot represent it (critical issue C1); the agnostic variant ranks at 0.32 to 0.36 mean but its absolute scale is wrong (R2 negative).
- Novel folds not tested: 97.76% of B VAL and 96.31% of B TEST sequences share an exact dot-bracket string with train; on VAL rows with an unseen fold (n = 80) macro was 0.393 against 0.469 on seen folds.
- PP7 is the weakest protein on B TEST (0.368 against MS2 0.438) while it is the strongest on B VAL (0.499): per-protein VAL numbers do not carry to TEST.
- Statistical power: B TEST has 1,124 clusters; CI half-width about 0.04, so differences below about 0.03 between GNN variants cannot be resolved.

![Interpretability and distance](figures/pres_fig12_interpretability.png)

*Figure 3.7. Interpretability summary on VAL B: macro Spearman by distance to the nearest training sequence (0.532, 0.430, 0.404, 0.393), region sensitivity and the top-binder weakness. VAL, locked recipe, seed-averaged. Source `MODEL/PRESENTATION/figures/fig12_interpretability.png`.*

#### 3.4.9 Code, results, S3, reproduction

Code `MODEL/GNN/` (`configs.py`, `core.py`, `models_gnn.py`, `sweep.py`, `protein_agnostic_cd/`), locked checkpoints `MODEL/GNN/ensemble_diversity/sage_big_rg_scal/<split>_seed<seed>/` (27 on S3), agnostic checkpoints `MODEL/GNN/protein_agnostic_cd/` (30), final predictions `MODEL/FINAL_EVALUATION/predictions/`. S3 `finalRUN/MODEL/GNN/`, `finalRUN/MODEL/FINAL_EVALUATION/`. Reproduce one split and seed:

```
cd /home/ec2-user/SageMaker/finalRUN
PY=/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python
$PY MODEL/GNN/sweep.py --name sage_big_rg_scal --split B --seed 42 --force
$PY MODEL/GNN/protein_agnostic_cd/agnostic_cd.py --name agnostic_rg_unseen_pooled --split C_PP7 --seed 42 --force
```

Pitfalls (also section 8): do not apply the id-embedding GNN to C or D; do not quote VAL as performance; do not compare R2 or RMSE across target transforms; `GNN/LOCKED_CONFIG.md` still says test partitions were not touched (stale, test has been evaluated once).


### 3.5 CORAL

(a) What and why. CORAL is a pretrained RNA-protein interaction model (checkpoint `coral-epoch-9`): DNABERT-2-117M RNA encoder (12 blocks, 768-d), ESM-2 t30 150M protein encoder (30 blocks, projected to 768-d), two cross-modal layers, pooler, 2-way matching head. It tests whether outside information from a model trained on natural RNA-protein pairs helps this assay.

(b) How. Features were extracted label-free at four stages (before cross, after cross 1, after cross 2, pooler). Frozen heads (MLP 1024, dropout 0.6) and adaptation (bf16 autocast, pretrained LR 2e-5, head LR 3e-4, 12 epochs, patience 4) were tried. Best: A4 = last 4 RNA blocks plus cross layer 1 adapted, 60.9M trainable, per-protein rank-gauss target. VAL B macro (`MODEL/CORAL/FINDINGS.md`): final pooler 0.170, frozen stage-1 0.287 +- 0.011, A4 0.299 +- 0.014 (z), 0.306 (rank-gauss). Cross-layer adaptation did not help (A3 0.24 to 0.26, both cross layers 0.195).

(c) Results. TEST macro: A 0.315 (1 seed), B 0.277 +- 0.007 (seed-avg 0.288 [0.247, 0.332]), E 0.251 (1 seed); C mean 0.327 (1 seed, pooled-quantile fallback), D mean 0.252 (1 seed). VAL B 0.306 +- 0.010 (A4, rank-gauss). Full rows in 3.1.

(d) Generalisation. B VAL-to-TEST gap -0.031 [-0.072, +0.013]. On C and D, which are unseen-protein folds, a single seed only.

(e) Deductions. Demonstrated: locked GNN minus CORAL on B +0.119 [+0.081, +0.158], supported; the final pooled vector is the weakest representation; intermediate stages are better than the pooler; no reliable gain from adapting cross layers; adapting the RNA encoder gives a small gain (+0.012 +- 0.011 in macro, seed-sd level). Hypothesis: the protein stream carries only a per-protein offset and the cross layers add nothing for regression (VAL macro 0.22 for protein stream alone, not tested on TEST).

(f) Pitfalls. An early bug cut the graph under `no_grad` so encoder blocks got no gradient; caught by the step-5 gradient check and the affected runs were rerun (the reported numbers are from fixed code). Three runs hit CUDA OOM from a shared GPU and were re-run. "CORAL gains about 0.03 from adapting" refers to pooled Spearman (errata 7). No CI-based CORAL versus Omni comparison was run.

(g) Code and results `MODEL/CORAL/` (frozen features cache from `common/extract_features.py`); S3 `finalRUN/MODEL/CORAL/<exp_id>/<split>_seed<seed>`. Reproduce:

```
$PY MODEL/CORAL/common/extract_features.py
$PY MODEL/CORAL/common/train_adapt.py --exp CORAL_A4_rna4_cross0 --folder deep_intermediate --rna_blocks 4 --cross 0 --n_layers 1 --split B --seed 42
```

### 3.6 OMNI (OmniBinder-XL)

(a) What and why. OmniBinder-XL (`omnibinder-XL.pt`) is a 24-block, d = 3072 encoder (2.28B parameters, bf16 checkpoint) trained to predict protein-RNA binding energy. Zero-shot -dG correlates about 0 with rscore (Spearman -0.03 pooled), so the question was whether its internal features help when a head is trained on rscore.

(b) How. Input `<protein>AA<EOS><RNA>SEQ<EOS>` (RNA written with T). Features from intermediate blocks (first token, protein mean, RNA mean) are frozen and a small MLP head (2,376,065 parameters) is trained. Layer screen of about 60 configurations on seed 42 (so the best layer is optimistic); block 10 chosen. VAL B macro: final first token 0.268, block 10 0.312, rank-gauss 0.323; adapting block 12 +0.003 to +0.006 over a lr-0 control, 2 to 4 blocks and LoRA at or below control.

(c) Results. TEST macro rank-gauss: A 0.328 +- 0.005, B 0.286 +- 0.012 (seed-avg 0.297 [0.259, 0.335]), E 0.274 +- 0.010; z target: A 0.316, B 0.272, E 0.256; C mean 0.265, D mean 0.271 (z heads, 3 seeds per fold). VAL B 0.323 +- 0.008 (rank-gauss), 0.312 +- 0.002 (z).

(d) Generalisation. B gap -0.039 [-0.077, -0.001]; on C and D z heads have extreme negative R2 (down to -24 on C_MS2 and -4.4 on C_PP7) because the head is not calibrated for an unseen protein.

(e) Deductions. Demonstrated: locked GNN minus Omni rank-gauss +0.109 [+0.077, +0.144] on B (supported), +0.112 on A, +0.130 on E; agnostic GNN beats Omni z on 5 of 6 C and D folds (supported; D_PP7 not). Ridge probes show less within-protein linear information in Omni features than in one-hot sequence (0.28 against 0.33) and strong protein-offset content (protein identity decodable at accuracy 1.00; 54% of feature variance). Hypotheses: projection overfitting on 16k rows, pretraining mismatch with the reporter assay (pretraining corpora cannot be audited).

(f) Pitfalls. `model.bfloat16()` casts the complex RoPE buffer `freqs_cis` to real and silently discards the rotation; the prior-work extraction used it; here only parameters are cast. Zero-shot conclusion is unchanged. The adaptation sweep is thin (one extraction depth, one full fine-tuning LR, one LoRA setting, 1 to 2 seeds, six aborted runs): "no gain from adaptation" holds only for the settings tried. Omni rank-gauss and z heads are not valid for C and D with rank-gauss.

(g) Code `MODEL/OMNI/`; S3 `finalRUN/MODEL/OMNI/<exp_id>/<split>_seed<seed>`. Reproduce: `python MODEL/OMNI/common/extract_features.py`, then `common/run_official_b.sh`, `run_seeds_b.sh`, `run_splits.sh` (see `MODEL/OMNI/FINDINGS.md`); final test `$PY MODEL/FINAL_EVALUATION/code/run_omni.py`.

### 3.7 TRANSFER_LEARNING (external information)

(a) What and why. Tests whether external biology helps: (i) the Buenrostro 2014 MS2 affinity library (Table S2, 129,248 19-nt variants with -dG), used as a derived feature; (ii) ViennaRNA thermodynamic features.

(b) How. An affinity model trained on the external library (CV Spearman 0.26 to 0.29, 96% of labels at the detection floor) predicts a feature for each of our RNAs (best 19-nt window, Hamming to wild type, out-of-fold flag). Leakage control for B: 4,108 external sequences within 2 edits of any B VAL or TEST RNA removed, 5-fold out-of-fold predictions for in-library train RNAs; no external label of a held-out RNA is used. Trees (LightGBM and ExtraTrees, average rank, per-protein rank-gauss). Affinity and rscore were never merged.

(c) Results. VAL B (seeds 42, 7, 123): baseline 0.409, Vienna 0.414, external affinity 0.409. TEST B matched pair: data-only trees 0.366 +- 0.011 (seed-avg 0.376), with external affinity 0.369 +- 0.006 (0.381); difference +0.005 [-0.001, +0.011]; ExtraTrees arm +0.000 [-0.005, +0.005]; LightGBM arm +0.002 [-0.007, +0.011]. All not supported.

(d) Generalisation. B only; A, C, D, E not run. Gap -0.036 (data only) and -0.032 (with affinity).

(e) Deductions. Demonstrated: the external affinity feature gives no reliable gain on B; the library covers a tiny neighbourhood of the wild type (only 293 of 8,526 MS2 rows exact, 896 within 2 edits); on exact-match sequences external -dG against rscore Spearman is about zero (MS2 -0.04 [-0.17, +0.10], n = 234; PP7 -0.08; Qb +0.01); near the wild type the windowed correlation is 0.30 (n = 74) but -0.08 over all windowed rows. ViennaRNA +0.005 on VAL (2 of 3 seeds), not significant, not run on TEST. Hypothesis: binding affinity in vitro differs from reporter repression in vivo; not isolated by an experiment. Not done: pretrain-then-fine-tune on the affinity data (judged unlikely to help; untested).

(f) Pitfalls. 96% of external labels are censored at the floor. Residual asymmetry: train RNAs near the wild type get predictions from a model that saw their neighbours, VAL and TEST RNAs do not. The strict overlap removal exists for B only.

(g) Code and results `MODEL/TRANSFER_LEARNING/` (`prep_ext.py`, `vienna_feats.py`, `audit/audit_overlap.py`, `run.py`); S3 `finalRUN/MODEL/TRANSFER_LEARNING/<exp>/B_seed<seed>`. Reproduce:

```
python MODEL/TRANSFER_LEARNING/prep_ext.py 429_ESM.xlsx data/ms2_ext.csv
python vienna_feats.py data/ms2_ext.csv seq data/vienna_ext.csv
python audit/audit_overlap.py
python run.py --exp X1_ext_affinity --split B --feats ext --mode strict
```

![External information](figures/pres_fig08_external_information.png)

*Figure 3.8. (a) TEST B: effect of adding external or pretrained information (GNN+CORAL, GNN+Omni, external MS2 affinity) with paired CIs; (b) VAL only: ViennaRNA features, cross-family blend and Omni PCA features. Source `MODEL/PRESENTATION/figures/fig08_external_information.png`.*

### 3.8 ENSEMBLE

(a) What and why. Two kinds. (i) Locked GNN ensembles (equal-weight mean of rscore-scale predictions; no fitted weights): 3-seed locked ensemble on A, B, E and the 4-architecture (sage, gat, gine, rel) x 3-seed ensemble on B. (ii) An exploratory cross-family blend on B VAL (`MODEL/ENSEMBLE/results/blend_B.json`): members ExtraTrees (CLASSICAL_ML), CORAL A4, cnn_ss separate, rel GNN rank-gauss, Omni block 10 and the ViennaRNA tree.

(b) How. Ensemble members and the 4-architecture combination were chosen on B VAL (limitation m4). Rule recorded as `ensemble_rule` in `MODEL/RESULTS/final_evaluation_manifest.json`.

(c) Results. TEST B: 3-seed 0.407 [0.367, 0.448]; 4-architecture 0.418 [0.378, 0.458]. A: 0.449; E: 0.415. VAL B: 0.467 and 0.470. Cross-family blend VAL B only: mean of all families macro 0.424, ridge stack (group CV) pooled 0.464 Spearman and 0.437 macro; both below the GNN alone; never run on TEST.

(d) Generalisation. Gap -0.060 (3-seed, B), -0.052 (4-architecture, B).

(e) Deductions. Demonstrated (TEST): 4-architecture ensemble over single locked seed +0.021 [+0.011, +0.031]; over the 3-seed ensemble +0.011 [+0.001, +0.022], suggestive (q 0.051). VAL showed architecture diversity gave no gain over a 3-seed single-architecture ensemble (+0.001 to +0.005, CIs include 0); the TEST result softens this (errata 4). Ensembling is as large as many architecture differences.

(f) Pitfalls. The audit text describes ridge-stacked weights; the locked ensembles use equal weights (errata 10, 15). The 4-architecture ensemble exists for B only (checkpoints for gat, gine, rel on A and E do not exist).

(g) Code `MODEL/ENSEMBLE/blend.py`, `MODEL/FINAL_EVALUATION/code/make_ensembles.py`. Reproduce `cd MODEL/FINAL_EVALUATION/code && $PY make_ensembles.py`.

### 3.9 Hybrids (GNN plus frozen pretrained features)

(a) What and why. Test whether a pretrained representation adds information to the GNN. A frozen standardised feature vector (Omni block 10, 9,216-d; CORAL stage-1 RNA mean+cls+max and protein mean, 3,072-d) is projected linearly to 128 and fused with the pooled GNN vector (concat or gated), protein-id embedding at the head.

(b) Folders `MODEL/OMNI/hybrid_gnn/`, `MODEL/CORAL/hybrid_gnn/`; B only, 3 seeds, rel big rank-gauss GNN without row scalars as base.

(c) VAL B macro (3 seeds): GNN only 0.4427 +- 0.0057; Omni concat 0.4047, gated 0.4095; CORAL concat 0.3476, gated 0.3476. TEST B: GNN+Omni 0.377 +- 0.005 (seed-avg 0.403), GNN+CORAL 0.324 +- 0.015 (seed-avg 0.349). Rows in 3.1.

(d)-(e) Demonstrated: hybrid minus its base rel GNN on TEST -0.067 [-0.099, -0.034] for CORAL (supported, 0 of 3 seeds positive) and -0.012 [-0.031, +0.006] for Omni (not supported, 0 of 3 seeds positive); against the locked GNN -0.058 and -0.004. Hypothesis: the high-dimensional projection overfits 16k rows and memorises protein and sequence-family identity; stronger regularisation was not tried.

(f) Pitfalls. Hybrid variant (gated) was chosen on B VAL; base is the rel GNN without scalars; B only.

(g) Code `MODEL/OMNI/hybrid_gnn/`, `MODEL/CORAL/hybrid_gnn/`, `MODEL/GNN/models_hybrid.py`.

### 3.10 INTERPRETABILITY

(a) What and why. Explain why rank-gauss and the GNN work and why external information did not (`MODEL/INTERPRETABILITY/FINAL_FINDINGS.md`; code and tables in `MODEL/INTERPRETABILITY/final/`). All VAL B unless stated; no test label read; importance is not causality.

(b) How. Matched-pair retraining, residual shares, bootstrap, single-nucleotide masking, SHAP on trees, linear probes with grouped CV, nearest-train-distance bins, fold-novelty check (`MODEL/INTERPRETABILITY/fold_novelty/`).

(c) Key results: section 5.

(e) Demonstrated versus hypothesis separation: `MODEL/INTERPRETABILITY/final/results/qc_explanations_demonstrated_vs_hypothesis.csv`.

(f) Pitfalls: "roughly 96% of val folds occur in training" is 97.76% of B VAL sequences (errata 6); masking is not retraining (section 3.4.4).

(g) Reproduce: commands in `MODEL/INTERPRETABILITY/final/README.md`; S3 `finalRUN/MODEL/INTERPRETABILITY/`.

### 3.11 Cross-family blend

See 3.8 (ii). VAL B only; mean of six families 0.424 macro Spearman (pooled Spearman 0.448), ridge stack 0.437 macro; below the locked GNN (VAL 0.458). Not run on TEST and not part of the locked evaluation.

### 3.12 GNN with crystal-template features (`MODEL/GNN_templatefeat/`)

**Done (validation only, test never opened).** v2 = v1 plus 11 label-free crystal-template features (`sage_big_rg_scal_tmpl`), with a v1 twin and a shuffled-feature control; 5 seeds, paired grouped bootstrap (cluster_id, 2000 resamples). v2 is not adopted; v1 stays locked.

| setting | v1 | v2 | diff | 95% CI | seeds up | verdict |
|---|---|---|---|---|---|---|
| B, id GNN | 0.4670 | 0.4703 | +0.003 | -0.008 to 0.015 | 3/5 | not supported |
| unseen-protein stand-in | 0.3571 | 0.3576 | +0.001 | -0.015 to 0.016 | 3/5 | not supported |
| A, id | 0.4872 | 0.4823 | -0.005 | -0.015 to 0.006 | 2/5 | not supported |
| E, id | 0.3907 | 0.3760 | -0.015 | -0.036 to 0.005 | 1/5 | not supported |
| D_PP7 agnostic | 0.4229 | 0.4189 | -0.004 | -0.020 to 0.010 | 2/5 | not supported |
| D_MS2 agnostic | 0.4574 | 0.4889 | +0.032 | 0.013 to 0.051 | 5/5 | supported |
| D_Qb agnostic | 0.4486 | 0.4665 | +0.018 | 0.003 to 0.034 | 5/5 | supported |
| C_PP7 agnostic | 0.4180 | 0.4358 | +0.018 | 0.004 to 0.033 | 5/5 | supported |
| C_MS2 agnostic | 0.4684 | 0.4960 | +0.028 | 0.010 to 0.046 | 5/5 | supported |
| C_Qb agnostic | 0.4695 | 0.4850 | +0.016 | -0.001 to 0.032 | 5/5 | not supported |

Shuffled control: part of the C/D gain is extra capacity or protein identity (v2 minus shuffled averages +0.014; only D_MS2 excludes zero). On the unseen-protein stand-in v2 is not better than v1 and the collaborator's +0.031 is not reproduced. C/D validation holds only seen proteins, so those rows measure new-RNA generalisation. The collaborator's file has 25,062 rows (row_id 17065 missing); recomputed from a clean copy it matches exactly. Multiplicity caveat: many settings were tested.

What exists: README and VERSION (`MODEL/GNN_templatefeat/README.md`, `VERSION.md`), runner `tmpl_gnn.py` (imports `MODEL/GNN/core.py`, nothing in `MODEL/GNN` is edited), feature table `template_features_aligned.csv` aligned to `rawdata/interactions.csv`, `analyze.py` (paired grouped bootstrap, cluster_id, 2,000 resamples) and `check_repro.py`. Seeds 42, 123, 2026, 7, 11. Kinds: `id` (A, B, E), `agn` (Bproxy_PP7/MS2/Qb), `agncd` (D and C folds). Runs for the id kind on A, B and E are done (15 metrics each for v1twin and tmplv2, 5 for the shuffled control); the `agn` and `agncd` runs are still running. The third-party feature extraction in `friend_features/` is untrusted and was never executed in place.

What the reader should do: wait for `FINDINGS.md`; then run `$PY MODEL/GNN_templatefeat/check_repro.py` and `analyze.py`; compare v2 with both v1twin and the shuffled control; apply the same verdict rule as section 4.2. A TEST run is a prepared command that is NOT run and needs explicit user approval, and must go through the final-evaluation procedure that refuses to run unless the manifest is locked (`README.md` of that folder). Do not quote any number for it before the result files exist.

### 3.13 GNN v3 versions (`MODEL/GNN_v3/`): completed, null result (VAL only)

The five single-change versions were pre-registered before any training (`MODEL/GNN_v3/FINDINGS.md`). Rule: a version qualifies if its seed-matched mean macro-Spearman gain over the locked v1 on B VAL exceeds +0.005 and is positive in at least 2 of 3 seeds; the bundle `v3x_bundle` would then be trained. **No version qualified; no bundle was trained; work stopped as pre-registered.** v1 stays locked. Test partitions were not read.

v1 reproduction in the v3 code path: 0.4580 / 0.4610 / 0.4553 per seed, mean 0.4581 +- 0.0028, against 0.4580 / 0.4610 / 0.4553 in the registry (max difference 0.0001).

| version | change | params | VAL B macro (3 seeds) | seed-matched mean diff (42 / 123 / 2026) | diff of 3-seed mean predictions [95% CI] | verdict |
|---|---|---|---|---|---|---|
| v1 locked | baseline | 181,193 | 0.4581 +- 0.0028 | | | |
| v3a roles | structural role one-hot, distance to hairpin apex, positions | 182,345 | 0.4529 +- 0.0110 | -0.0052 (-0.0178 / -0.0017 / +0.0039) | -0.0050 [-0.0173, +0.0075] | not supported |
| v3b soft pairs | ViennaRNA pair probabilities as extra weighted edges and node input | 246,857 | 0.4504 +- 0.0136 | -0.0077 (-0.0219 / +0.0022 / -0.0035) | -0.0053 [-0.0169, +0.0074] | not supported |
| v3c WT structure | 5 scalars: structure distance to the row's wild type | 182,473 | 0.4558 +- 0.0079 | -0.0023 (-0.0079 / +0.0039 / -0.0028) | -0.0017 [-0.0137, +0.0097] | not supported |
| v3d typed edges | 5 typed pair and stack relations with gating | 249,289 | 0.4508 +- 0.0144 | -0.0073 (-0.0238 / -0.0020 / +0.0040) | -0.0045 [-0.0159, +0.0073] | not supported |
| v3e flank | suffix and site-length embeddings at the head | 183,273 | 0.4600 +- 0.0022 | +0.0019 (+0.0045 / -0.0020 / +0.0031) | +0.0079 [-0.0030, +0.0198] | not supported |

All of these are VAL B; every paired CI includes zero. v3b and v3d add about 36 to 38% parameters. v3e is the only borderline case: +0.0019 under the rule as pre-registered and +0.0079 if the rule is read as a difference of 3-seed mean predictions (which would have qualified), but its Pearson (-0.016) and R2 (-0.022) are worse than v1, its CI includes zero and seeds disagree, so there is no evidence of a real gain. Not run because the rule was not met: the bundle on A, E, C, D, the unseen-protein stand-in and the ensemble comparison. A one-version v3e bundle (about 35 minutes) is possible if the owner wants that reading; `bundle_members.json` is empty so a bundle cannot be built by accident. The test command exists but needs `GNN_V3_TEST_AUTHORISED=yes` and the user's approval. Limitations: one implementation per idea (a null result means these implementations did not help), B VAL only, 3 seeds (effects below about 0.01 are not resolvable), five variants tried (multiplicity). Disclosed slip (reported by the coordinator of the v3 run; not recorded in the folder files): an early version of the test-prediction script wrote test-row predictions for v3e seed 42 to a temporary directory; it was deleted unopened and no test labels or predictions were read or kept. Files: `MODEL/GNN_v3/FINDINGS.md`, `VERSION.md`, `results/b_selection_paired.csv`, `results/b_selection_points.csv`. S3: uploaded 2026-12-02 11:39 UTC (140 of 140 local files; section 9).


### 3.14 GNN_prior: baseline plus template priors, one-time TEST (`MODEL/GNN_prior/`)

Copy of the locked baseline with the 11 `tmpl_*` crystal features concatenated to the 5 row scalars (standardised on train rows, +2,816 parameters). Seeds 42, 123, 2026 on all 9 splits. Locked in `MODEL/RESULTS/final_evaluation_manifest_gnn_prior_addendum.json` (2026-12-02T12:20:12Z) and tested once. It ran after the v1 test numbers were known, so it is a post-hoc addendum, not independent confirmation. Baseline files are byte-identical before and after (sha256). Test macro Spearman, 3-seed ensemble, paired grouped bootstrap (cluster_id, 2000 resamples):

| split | v1 | GNN_prior | diff | 95% CI | verdict |
|---|---|---|---|---|---|
| A | 0.4492 | 0.4456 | -0.004 | -0.015 to 0.007 | not supported |
| B | 0.4068 | 0.4232 | +0.016 | 0.001 to 0.032 | suggestive (one seed negative) |
| E | 0.4151 | 0.4046 | -0.011 | -0.025 to 0.005 | not supported |
| C_PP7 | 0.3838 | 0.3917 | +0.008 | -0.002 to 0.017 | not supported |
| C_MS2 | 0.3418 | 0.3575 | +0.016 | 0.004 to 0.027 | supported |
| C_Qb | 0.3929 | 0.4315 | +0.039 | 0.025 to 0.053 | supported |
| D_PP7 | 0.2813 | 0.2898 | +0.009 | -0.022 to 0.040 | not supported |
| D_MS2 | 0.3798 | 0.3722 | -0.008 | -0.043 to 0.027 | not supported |
| D_Qb | 0.3479 | 0.3628 | +0.015 | -0.012 to 0.042 | not supported |

After Benjamini-Hochberg over 9 units only C_MS2 (q 0.045) and C_Qb (q 0.009) survive. C-fold mean 0.361 to 0.383; D-fold mean 0.323 to 0.330. The C gain uses crystal information about the held-out protein that v1 lacks. Seed sd (0.005-0.02) is comparable to many differences. v1 stays the locked model.

## 4. leakage_and_rigor_audit_results

### 4.1 Audit summary

Independent audit before any test access (`MODEL/RESULTS/leakage_audit.md`, date 2026-12-02; scripts and outputs in `MODEL/FINAL_EVALUATION/audit/`). No test label was read. Verdict: **PASS WITH LIMITATIONS** for proceeding to the final test evaluation, conditional on (1) never applying id-embedding models to C or D, (2) absolute-error metrics only for models mapped back to the rscore scale, (3) stating limitations M1, M4 and others beside the numbers. No leakage of test labels into training, scaling, quantile fitting, early stopping or checkpoint selection was found. Splits unchanged (hashes match), `validate.py` 166/166.

| check | result | evidence |
|---|---|---|
| 1a split hashes | PASS | `audit/check1/check1_stdout.txt` |
| 1b `validate.py` 166/166 | PASS | `check1/validate_stdout.txt` |
| 1c duplicates, replicate groups, pairs never straddle (A, B, D, E; C train/val) | PASS | `check1/check1_results.csv` |
| 1d B minimum edit distance 3 (val-train, test-train, val-test) | PASS | `check1/B_min_edit.json` |
| 1e held-out protein absent from C/D train and val | PASS | `check1/check1_stdout.txt` |
| 1f excluded rows never in a training path; 631 prediction files cover exactly val rows | PASS | `check1/prediction_row_membership.csv` |
| 2 cross-protocol contamination | PASS WITH LIMITATIONS (M1) | `check2/` |
| 3a train-only fitting of scalers, quantiles, PCA | PASS (code read) | audit section 3 |
| 3b early stopping on val only | PASS | `core.py::fit_one`, `head_lib.py` |
| 3c no cross-split checkpoint reuse (463 run dirs) | PASS | `check3/` |
| 3d no target-derived inputs | PASS | `check5/scalar_provenance.json` |
| 4 rank-gauss fitted on train rows only | PASS for seen proteins; FAIL for unseen protein in `core.py` (identity) and OMNI (zeros) | `check4/` |
| 5 unseen-protein handling of id GNN runs | FAIL (critical C1), corrected by protein-agnostic models | audit section 6, `check5/` |
| 6 external MS2 affinity removal | PASS for B only | `check6/` |
| 7 replicate agreement recomputed | PASS with caveats | `check7/`, section 4.4 |
| 8 three-seed claims | PASS for the locked recipe; others 3 seeds on B only | `check8/` |

**Critical issue C1 and its fix.** The protein-id GNN (`sage_big_rg_scal`, `rel_bbbp_id_head_big_rankgauss`) uses `nn.Embedding(3,16)`. For a held-out protein in C or D that id never occurs in training or validation, so its embedding row keeps its random initial value (norm identical to 6 digits in two experiments, 4.607577 for D_PP7). `core.make_target` also builds quantile statistics only for proteins with train rows, so predictions for a held-out protein would be in gaussian units. No label leaks, but any claim of transfer to an unseen protein would be false. Fix: protein-agnostic GNNs (no id) with row scalars, trained on the two development proteins only, early-stopped on their validation rows only, back-mapped through pooled train quantiles, with an assertion that the held-out protein is absent from train and val, plus a label-scramble check. Id-embedding models were not evaluated on C or D.

**Major limitations.**

| id | limitation | consequence |
|---|---|---|
| M1 | cross-protocol exposure and selection on shared validation sets. B-val rows are test rows elsewhere (12.3% of A test, 10.8% of E test, 14.0% of every C test fold); every test set shares 97 to 100% of its rows with train rows of another protocol; recipe, ensemble members and C/D design were chosen while all three proteins' labels were visible on B; B test equals the union of the three D tests; reported VAL is optimistic | report test as one frozen benchmark with shared development history; the weights are blind, the design is not |
| M2 | rank-gauss tree and transfer runs report MAE, RMSE and R2 on the wrong scale in the registry | use `final_*.csv` (mapped back) for absolute metrics |
| M3 | absolute scale of an unseen protein not identifiable (SD 21, 10, 33 for PP7, MS2, Qb) | C and D R2, RMSE, MAE are calibration dependent; Spearman is primary |
| M4 | C is not a clean unseen-protein test (80 to 81% of C test RNAs are in train under another protein; shared scoring axis, SHAP correlation 0.97 to 0.99) | D is the stricter test |

Moderate: m1 (OMNI rank-gauss runs invalid for unseen-protein back-mapping), m2 (classical, CORAL and Omni heads saved no model files; retrained and compared with registry val within 0.005), m3 (three-seed statements hold for the locked recipe only), m4 (the 4-architecture ensemble members chosen on val), m5 (for a held-out protein the own-WT-distance scalar takes a pattern unseen in training). Minor: n1 (external affinity strict removal for B only), n2 (replicate agreement), n3 (pooled vectors need split's train statistics). The full list of 30 limitations with evidence is in `MODEL/RESULTS/limitations.md`.

Other audit facts: lock time `2026-12-02T09:36:19Z` in the manifest, first test prediction file 09:38:01, first retrained checkpoint 09:38:08, audit written 09:23:07 (timestamps only; no external clock); `ensemble_rule` equal weights; 4,104 metric values recomputed from prediction files with 0 mismatches above 1e-6 (report section 20).

### 4.2 Statistics method

- Paired grouped bootstrap (`MODEL/STATISTICAL_ANALYSIS/paired_bootstrap.py`, `run_test_analysis.py`): resample `cluster_id` groups (<= 1-edit neighbourhood units) with replacement, 2,000 resamples, identical draws for both models of a pair; a second analysis groups by `sequence_id` and agrees in direction. Macro Spearman recomputed inside each resample.
- Model CIs: 95% percentile interval of the seed-averaged prediction (`statistical_model_ci_test.csv`).
- Verdict rule: **supported** = CI of the seed-averaged difference excludes zero and every seed pair has the same sign; **suggestive** = CI excludes zero but seeds disagree, only one seed pair exists, or a reference model has one seed (broadcast); **not supported** = CI includes zero.
- Multiplicity: 70 comparison-by-split units; Benjamini-Hochberg q-values are reported; 45 of 70 have q < 0.05; Bonferroni at 0.05/70 is below the resolution of 2,000 draws, so verdicts are uncorrected 95% intervals. Of 70 units: 34 supported, 15 suggestive, 21 not supported. Supported or suggestive units with q at or above 0.05: T1 A (0.050) and B (0.060), T8c (0.051), T9 D_Qb (0.067).
- What the CI does and does not cover: finite-test-set uncertainty for the trained models. It does not cover retraining variance beyond the seeds shown and does not remove the dependence of M1 to M4.
- Seed-level uncertainty is reported separately (mean +- sd over seeds, ddof 1; seed-matched differences).

### 4.3 What the audit means for how to talk about results

1. Quote TEST numbers; call VAL numbers optimistic.
2. For C and D quote Spearman only; say the protein-agnostic GNN is a case study per held-out protein and that C is not a clean unseen-protein test.
3. For B say the split removes near-duplicate neighbourhoods (>= 3 edits) but not shared folds (96.31% of TEST sequences have a fold seen in training).
4. For E say there is no buffer.

### 4.4 Replicate reliability

55 (sequence, protein) groups, 155 measurements, only 24 distinct sequences (46 groups with 2 measurements, 9 groups with 6 to 8 measurements holding 63 measurements). Bootstrap CIs over groups (2,000 draws); `MODEL/STATISTICAL_ANALYSIS/results/replicate_reliability*.csv`, audit check 7. Spearman agreement:

| subset | first two measurements | random single pair | all within-group pairs (symmetrised) | leave-one-out vs mean of others |
|---|---|---|---|---|
| all (55 groups) | 0.664 (0.42 to 0.83) | 0.465 (0.19 to 0.70) | 0.786 (0.44 to 0.85) | 0.636 (0.34 to 0.79) |
| PP7 (19) | 0.674 | 0.353 (-0.14 to 0.68) | 0.685 (-0.04 to 0.76) | 0.544 (-0.05 to 0.71) |
| MS2 (20) | 0.863 | 0.733 (0.34 to 0.92) | 0.546 (-0.02 to 0.83) | 0.718 (0.31 to 0.89) |
| Qb (16) | 0.424 | 0.247 (-0.38 to 0.73) | 0.486 (-0.11 to 0.66) | 0.360 (-0.27 to 0.63) |
| groups of 2 only (46) | 0.578 | 0.368 | 0.361 | 0.361 |
| groups of 6 to 8 only (9) | 0.900 | 0.834 | 0.851 | 0.882 |

Source: `FINAL_RESEARCH_REPORT.md` section 21. Agreement is method dependent (0.47 to 0.79 pooled) and dominated by the nine large groups. It is an indicative reliability measure, not a mathematical upper bound for model performance: the 24 sequences are wild types, literature variants and controls with a different value distribution, and per-protein CIs are very wide. Statements that Qb sits at its noise ceiling are withdrawn. `docs/README.md` reports 0.757, a clipped Pearson correlation; the Spearman of the first two measurements is 0.664.

![Replicate agreement](figures/pres_fig10_replicate_agreement.png)

*Figure 4.1. Replicate agreement by method and protein (55 replicate groups). Not a model metric. Source `MODEL/PRESENTATION/figures/fig10_replicate_agreement.png`. Caution: its data file `figures/data/fig10_replicate_agreement.csv` holds an unsymmetrised all-pairs value of 0.89; the symmetrised value is 0.786 (errata 8).*

## 5. interpretability_and_biology

All statements are descriptive, from validation partitions of B unless marked TEST (`MODEL/INTERPRETABILITY/FINAL_FINDINGS.md`, `FINAL_RESEARCH_REPORT.md` section 15). Importance is not causality.

| question | finding | evidence label |
|---|---|---|
| why does per-protein rank-gauss help? | heavy negative tail (skew -4.4, -2.2, -2.3; 6.1% rows below -50) holds 77% of squared deviation under z, about 21% under rank-gauss; not a scale effect (per-protein z gives 0.3978 against 0.3975 and rank-gauss 0.4427); gains at the top of each protein's range (AUROC top 10% 0.585 to 0.648); ranking improves on TEST (+0.019 A, +0.024 B), absolute error does not | demonstrated (VAL) and TEST |
| why does the GNN work? | local backbone context (no-edge control -0.068), small conditional base-pair benefit, protein id as offset (+0.02 refinement), scalars +0.009 | demonstrated (VAL matched pairs); base-pair TEST supported A and E, not B |
| which nucleotides matter? | single-nucleotide masking sensitivity per nucleotide: 5' overhang 0.15 to 0.17, stem, hairpin loop, 3' overhang 0.11 to 0.14, bulge or internal loop 0.07 to 0.08; GNN and tree agree at region level (rank correlation 0.75 to 0.79), weakly per position | descriptive |
| shared recognition across proteins | SHAP profiles correlate 0.97 to 0.99 across proteins; a one-protein descriptor model transfers to another at Spearman 0.28 to 0.34 (0.34 to 0.46 within) | descriptive; hypothesis that this is a generic stability/fold axis |
| folding energy | lower mfe goes with higher rscore (Spearman -0.35, -0.27, -0.23 for PP7, MS2, Qb) but models fail for mfe below -10 (Spearman about 0 to 0.2) | descriptive |
| top binders | recall of true top 10% in predicted top 10%: 0.38, 0.18, 0.18 (PP7, MS2, Qb) against 0.10; within-top Spearman 0.14, 0.00, -0.17 | demonstrated weakness |
| reliability by protein | replicate agreement differs by protein and method | section 4.4 |
| distance to training | macro Spearman 0.532 at 3 edits, 0.430 at 4, 0.404 at 5, 0.393 at 6 or more; confounded with length and mfe; only 3 to 7 edits occur in B | VAL, descriptive |
| novel folds | not independently evaluated: 97.76% of B VAL and 96.31% of B TEST sequences share an exact dot-bracket string with train; VAL rows with unseen fold (n = 80) macro 0.393 against 0.469 for seen; TEST has 116 rows (44 folds) with unseen folds, not analysed | open item |

The 0.430 at 4 edits comes from `MODEL/INTERPRETABILITY/final/results/qb_performance_by_nn_distance.csv` (bins 3, 4, 5, >= 6 edits; n = 1,195, 1,902, 310, 100 rows; CIs wide beyond 4 edits).

![Interpretability](figures/pres_fig12_interpretability.png)

*Figure 5.1. VAL B interpretability panels (same file as Figure 3.7): distance to nearest training sequence against macro Spearman (0.532, 0.430, 0.404, 0.393), sensitivity by region, and top-binder recall. VAL, locked recipe, seed-averaged. Source `MODEL/PRESENTATION/figures/fig12_interpretability.png`.*

Do not claim: causal mechanisms; that Qb is at its noise ceiling; that the base-pair edges are essential (retraining shows the information is largely recoverable from sequence and backbone); that biology was validated experimentally.

## 6. external_information_conclusion

Restricted to what was tested (`FINAL_RESEARCH_REPORT.md` section 13).

What was tested: frozen and adapted CORAL (final pooler, frozen intermediate, last-4-block adaptation); frozen and adapted OmniBinder (final token, intermediate blocks, block-12 adaptation, multi-block adaptation, LoRA); GNN hybrids with frozen CORAL or Omni (concat and gated); Omni PCA features added to trees; one external affinity library (Buenrostro 2014, MS2 only, 129,248 variants, strict overlap removal on B); ViennaRNA features; cross-family blends.

| partition and protocol | item | result | label |
|---|---|---|---|
| TEST B | CORAL A4 and Omni block 10 alone | 0.277 and 0.286 against GNN 0.397 | supported (GNN minus CORAL +0.119, minus Omni +0.109) |
| TEST B | GNN+CORAL, GNN+Omni | -0.067 [-0.099, -0.034] and -0.012 [-0.031, +0.006] against the base GNN | supported harmful / not supported |
| TEST B | external MS2 affinity, matched pair | +0.005 [-0.001, +0.011]; ExtraTrees +0.000, LightGBM +0.002 | not supported |
| VAL B | ViennaRNA features | +0.005 (0.414 against 0.409; 2 of 3 seeds) | not significant; not run on TEST |
| VAL B | cross-family blend | mean 0.424, ridge stack 0.437, both below the GNN | not run on TEST |
| VAL B | Omni PCA-16 or 64 added to trees | -0.004 to -0.017 (1 seed) | no gain |
| VAL B proxy | Omni protein tokens, AA composition for an unseen protein | no gain; Omni tokens collapse on Qb | no gain |
| VAL B | GNN with crystal-template features | +0.003 (CI -0.008 to 0.015), not supported; see 3.12 | no gain |
| VAL B | GNN structural variants v3a to v3e | null (3.13) | not supported |

Conclusion: none of these information sources gave a reliable improvement over the data-trained models, and CORAL features in a GNN reduced performance. This does not show that external information is useless in general.

Demonstrated (VAL unless noted): weak original representations (CORAL pooler 0.170, Omni final token 0.268); no reliable adaptation gain at the settings tried; harm when frozen features are added to the GNN (every seed on VAL; CORAL also on TEST); less within-protein linear information than the raw sequence (ridge probes: Omni 0.28, one-hot 0.33, GNN pooled 0.36 to 0.39); strong protein-offset content in Omni features; low overlap and censoring of the external library (95.8% of labels at the detection floor; 293 of 8,526 MS2 rows exact; 21% of MS2 train and val rows are 19 nt; 78% are 8 or more edits from wild type); external -dG disagrees with rscore on identical sequences (MS2 -0.04 [-0.17, +0.10], n = 234; PP7 -0.08, n = 248; Qb +0.01, n = 220).

Hypotheses (not isolated): projection overfitting on about 16k rows; binding affinity (in vitro) against reporter repression (in vivo); short RNAs and distribution differences from pretraining data; local wild-type landscape of the library against distant variants; pooling losing information (unpooled token features not tested); pretraining corpora overlapping this assay (cannot be audited).

Not run: fine-tuning on affinity data; affinity data for PP7 or Qb; unpooled token features; other pretrained models; stronger regularisation of the projection; larger LoRA sweeps; A, C, D, E for the affinity feature.

![External information](figures/pres_fig08_external_information.png)

*Figure 6.1. External information (same file as Figure 3.8): (a) TEST B effect of CORAL, Omni and external affinity; (b) VAL only extras. Source `MODEL/PRESENTATION/figures/fig08_external_information.png`.*


## 7. final_results_summary

### 7.1 Headline numbers

All TEST unless marked VAL. Macro per-protein Spearman. Sources: `MODEL/RESULTS/final_test_metrics.csv`, `statistical_model_ci_test.csv`, `val_test_gap.csv`, `FINAL_RESEARCH_REPORT.md`.

| claim | number | where |
|---|---|---|
| dataset | 25,063 measurements, 9,850 sequences, 3 proteins | section 1 |
| primary protocol B, locked GNN, TEST | 0.397 +- 0.012 (3 seeds); seed-avg 0.407 [0.367, 0.448] | 3.4.5 |
| same, VAL | 0.458 +- 0.003 (optimistic) | 3.4.5 |
| B, 4-architecture x 3-seed ensemble, TEST | 0.418 [0.378, 0.458] (VAL 0.470) | 3.4.3 |
| A (random exact RNA), locked GNN, TEST | 0.441 +- 0.005; seed-avg 0.449 [0.411, 0.487] | 3.4.5 |
| E (distance from wild type), locked GNN, TEST | 0.392 +- 0.014; seed-avg 0.415 [0.379, 0.449]; E has no buffer | 3.4.5 |
| C, protein-agnostic GNN, TEST (mean of folds) | 0.361 +- 0.005 (PP7 0.371, MS2 0.325, Qb 0.388) | 3.1 |
| D, protein-agnostic GNN, TEST (mean of folds) | 0.323 +- 0.004 (PP7 0.271, MS2 0.362, Qb 0.337) | 3.1 |
| VAL to TEST gap on B | -0.060 [-0.100, -0.019] (locked, seed-avg); -0.052 [-0.091, -0.012] (4-arch) | 3.4.7 |
| GNN over CNN (A, B, E) | +0.055, +0.063, +0.062, all supported | 3.4.6 |
| GNN over ExtraTrees rank-gauss (A, B, E) | +0.029, +0.030, +0.063, all supported | 3.4.6 |
| rank-gauss target over z (A, B, E) | +0.019, +0.024 supported; +0.015 not supported | 3.4.6 |
| base-pair edges (A, B, E) | +0.020, +0.002, +0.047 (A and E supported) | 3.4.6 |
| adding frozen CORAL or Omni to the GNN (B) | -0.067 (supported, harmful), -0.012 (not supported) | 3.9 |
| external MS2 affinity feature (B) | +0.005 [-0.001, +0.011], not supported | 3.7 |
| baselines B TEST | ridge 0.343, ExtraTrees 0.376, CNN 0.315, CORAL 0.277, Omni 0.286 | 3.1 |
| replicate agreement | 0.47 to 0.79 depending on method (first two: 0.664) | 4.4 |
| comparisons | 70 units: 34 supported, 15 suggestive, 21 not supported; 45 with BH q < 0.05 | 4.2 |
| audit | PASS WITH LIMITATIONS; critical C1 corrected | 4.1 |

![TEST model comparison](figures/pres_fig03_model_comparison_test.png)

*Figure 7.1. TEST macro Spearman for the main models on A, B and E and the agnostic models on C and D (same file as Figure 3.1). TEST. Source `MODEL/PRESENTATION/figures/fig03_model_comparison_test.png`.*

### 7.2 Ten-bullet pitch narrative

1. **The task.** Predict the continuous in-vivo repression score `rscore` of an RNA hairpin for one of three coat proteins (PP7, MS2, Qb) from sequence and protein, and test whether outside information helps. The score is a repression readout, not affinity.
2. **The data.** 25,063 measurements of 9,850 sequences; 97% of rows share their RNA with another row, so a naive random split leaks. Replicates are few (55 groups, 24 sequences).
3. **Splits designed against leakage.** Five frozen protocols from one label-free code path: A random RNA (shown only to quantify inflation), B RNA neighbourhoods at least 3 edits apart (primary), C leave one protein out, D dual cold, E distance from wild type. Hashes verified, `validate.py` 166/166.
4. **An independent audit before any test access** (PASS WITH LIMITATIONS). It found one critical issue (protein-id models cannot represent an unseen protein) and fixed it with protein-agnostic models; limitations M1 to M4 are stated beside the numbers.
5. **Best model.** A small structure-aware GNN (nucleotide graph with backbone and base-pair edges, protein id and five row scalars after pooling, per-protein rank-gauss target): 0.397 on B TEST (0.407 seed-averaged), 0.418 with the 4-architecture ensemble.
6. **What produced the gain.** Target handling (per-protein rank-gauss, +0.024 on B), structure-aware message passing (+0.03 to +0.06 over CNN and trees) and ensembling (+0.02), not outside information.
7. **Honest generalisation.** VAL overstates TEST by 0.06 on B for the most selected model; A 0.441, E 0.392; an unseen protein is ranked at 0.32 to 0.36 by the protein-agnostic GNN but its absolute scale is not identifiable.
8. **External information tested widely and did not help.** Pretrained CORAL and OmniBinder (frozen and adapted), hybrids, one external MS2 affinity library, ViennaRNA: no reliable gain; CORAL features hurt. The statement is restricted to what was tested.
9. **Statistics that can be defended.** Paired grouped bootstrap by neighbourhood cluster, 2,000 resamples, BH-corrected; 34 of 70 comparisons supported; seed variation reported separately.
10. **Limits and next steps.** B does not test novel folds (96.31% of TEST sequences share a fold with train); E has no buffer; C is not a clean unseen-protein test; strongest binders are ranked poorly. A fold-novel split and regularised pretrained branches are the open work.

### 7.3 Pointers

| need | file |
|---|---|
| authoritative numbers and errata | `MODEL/RESULTS/FINAL_RESEARCH_REPORT.md` |
| short summary | `MODEL/RESULTS/EXECUTIVE_SUMMARY.md` |
| 30 limitations | `MODEL/RESULTS/limitations.md` |
| audit | `MODEL/RESULTS/leakage_audit.md` |
| split guide and 20-item leakage Q&A | `Splitdata/SPLIT_AND_LEAKAGE_GUIDE.md` |
| slides, speaker notes, jury Q&A, one-page summary | `MODEL/PRESENTATION/` (`slide_content.md`, `speaker_notes.md`, `jury_questions_and_answers.md`, `one_page_summary.md`, `presentation_outline.md`) |
| figure index and their data | `MODEL/PRESENTATION/figures/FIGURE_INDEX.md`, `figures/data/` |
| table of all 70 comparisons | `MODEL/RESULTS/statistical_uncertainty.csv`, report section 26 |
| scientific findings (with corrections section) | `MODEL/RESULTS/scientific_findings.md` |
| problem statement and judging criteria | `docs/A51_Hackathon-Problem_Statement.pdf`, `docs/A51_Hackathon-Judging_Criteria.pdf` |

### 7.4 Conflicts between documents and how they were resolved

Priority order: test CSVs, `leakage_audit.md`, `SPLIT_AND_LEAKAGE_GUIDE.md`, corrections sections, `FINAL_RESEARCH_REPORT.md` and errata, older findings.

| conflict | resolution |
|---|---|
| `GNN/LOCKED_CONFIG.md` and `GNN/FINDINGS.md` say test was not touched and give VAL as the headline (0.458, 0.470) | test was evaluated once after the lock; quote TEST (0.397, 0.418) |
| `RESULTS/FINAL_RESEARCH_REPORT.md` and early `FINAL_RESEARCH_REPORT.md (Appendix A)` ordering GNN > CNN > trees | on TEST the CNN is below ExtraTrees on A and B |
| audit text describes ridge-stacked ensemble weights | the locked ensembles use equal weights (`final_evaluation_manifest.json`) |
| `Splitdata/v1/README.md` says PP7 designs make up 25% of E test against 9% for MS2 | those are shares of each family's sequences in test; composition is PP7 57.7%, Qb 24.6%, MS2 17.2% (guide errata 1) |
| 97.7% against 97.76% of B VAL sequences sharing a fold | 97.76% sequence level (guide), 97.7% row level |
| `Splitdata/v1/README.md` B table kept shares 69.6 / 15.3 / 14.9% | recomputed 69.7 / 15.3 / 15.0% of 9,054 kept sequences (6,313, 1,387, 1,354); rounding only (guide errata 2, `g6`) |
| `docs/README.md` replicate rho 0.757 | a clipped Pearson; Spearman of the first two measurements is 0.664 (errata 8) |
| figure data `fig10_replicate_agreement.csv` all-pairs 0.89 | unsymmetrised; symmetrised value 0.786 |
| "GNN backbone 0.333 against 0.384" in `GNN/FINDINGS.md` | mixes a seed-42 value with a 3-seed mean; the same-seed value is 0.401 (gap 0.068) |
| `INTERPRETABILITY/FINDINGS.md` "roughly 96% of val folds in training" | 97.76% of B VAL sequences (errata 6) |
| `aptamer_id`/`variant_id` 48 against 24 repeated sequences (EDA text) | 24 sequences, 55 replicate groups (section 1.8) |
| EDA split B against v1 split B sizes | different splits; v1 is authoritative (section 2.6) |
| `model_comparison.csv`, `_superseded/best_models.md` hold TEST values in `val_*` columns after the final run | not regenerated; use `final_*.csv` (errata 17) |
| `worklog.md` "Unfinished work" lists agents as running | stale |
| the 11 against 10 of 55 replicate groups (EDA text) | see section 1.8 |


## 8. running_and_pending_work

State at 2026-12-02 about 11:50 UTC.

### 8.1 What is running or finished since the locked evaluation

| item | state | owner folder | where results appear | what the reader should do |
|---|---|---|---|---|
| GNN with crystal-template features | done, not adopted | `MODEL/GNN_templatefeat/` | `FINDINGS.md`, `results/tables.md` | Section 3.12. Validation only. |
| GNN_prior (baseline copy plus template priors, one-time TEST, post-hoc) | done | `MODEL/GNN_prior/` | `FINDINGS.md`, `results/test_metrics.csv`, `comparison_vs_v1_test*.csv`, addendum manifest | Section 3.14. Supported gain only on C_MS2 and C_Qb. |
| GNN v3 (v3a roles, v3b soft pairs, v3c WT structure distance, v3d typed pair edges, v3e flank, bundle v3x) | done, null (section 3.13) | `MODEL/GNN_v3/` | `FINDINGS.md`, `results/b_selection_paired.csv` | Nothing to wait for. Keep v1 locked. |
| S3 sync of registry and of `GNN_templatefeat/`, `GNN_prior/` | done | `MODEL/RESULTS/`, both folders | S3 prefixes in section 9 | Final sync complete; dry run 0 pending. |
| stale documents | resolved | see section 0.1 | | Worklog rewritten; LOCKED_CONFIG note added. |

Processes seen at 11:42 UTC: two `MODEL/GNN_templatefeat/tmpl_gnn.py` jobs (`--kind agn` on the Bproxy splits and `--kind agncd` on D and C folds, seeds 42, 123, 2026, 7, 11) running under `cml_work/work/venv_coral/bin/python`. Check with `ps aux | grep tmpl_gnn`.

### 8.2 Short update checklist for the template-feature result

1. Wait until `ps aux | grep tmpl_gnn` is empty, then confirm `ls MODEL/GNN_templatefeat/results` has files and `FINDINGS.md` exists.
2. Run `$PY MODEL/GNN_templatefeat/check_repro.py` (v1 twin must reproduce the locked v1 runs).
3. Read the paired comparisons v2 minus v1 twin and v2 minus the shuffled control (B, A, E, Bproxy, D, C); apply the verdict rule of section 4.2.
4. (done) Replace the old pending block in section 3.12 and the status-board and section 6 rows with the numbers (VAL only), citing `MODEL/GNN_templatefeat/results/`.
5. Remove the label from the status board; update the open decision on a TEST run (needs approval; not recommended unless VAL shows a supported gain over both the v1 twin and the shuffled control).
6. `aws s3 sync MODEL/GNN_templatefeat s3://interfacehack-a51-905180523122-us-west-2/finalRUN/MODEL/GNN_templatefeat/` and the registry file; compare sizes.
7. Update `MODEL/RESULTS/s3_artifacts_manifest.json` only with the owner's go-ahead (it is an existing file).

### 8.3 Pending research items (not started)

See section 0.4 for owners; research hypotheses from the report: (1) fold-novel split; (2) regularised low-dimensional pretrained branches or unpooled tokens; (3) fine-tuning on affinity data and affinity data for PP7 and Qb; (4) ranking losses for the top binders; (5) calibration of an unseen protein from a few labelled measurements (a different benchmark); (6) a wider Omni adaptation sweep; (7) replicate-aware noise modelling with more repeats.

## 9. reproducibility_and_S3

### 9.1 Environment

| item | value |
|---|---|
| repository root | `/home/ec2-user/SageMaker/finalRUN` |
| model Python | `PY=/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python` (torch, transformers, peft, sklearn, lightgbm, xgboost, catboost, shap, rapidfuzz, networkx); run scripts from the repository root |
| split code | `code/splitting/` with its own `.venv` and `requirements.lock.txt`; rebuild documented byte-identical (8 tests) |
| GPU note | shared GPU: runs have hit CUDA OOM when other jobs were running; use a retry wrapper |
| threads | set `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1` for bootstrap analysis |

### 9.2 Commands (from `MODEL/RESULTS/FINAL_RESEARCH_REPORT.md` section 20)

```
cd /home/ec2-user/SageMaker/finalRUN
PY=/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python
$PY code/splitting/validate.py
$PY MODEL/GNN/sweep.py --name sage_big_rg_scal --split B --seed 42 --force
$PY MODEL/GNN/protein_agnostic_cd/agnostic_cd.py --name agnostic_rg_unseen_pooled --split C_PP7 --seed 42 --force
cd MODEL/FINAL_EVALUATION/code
$PY run_gnn_family.py --model all ; $PY run_omni.py ; $PY run_classical.py --model all ; $PY run_tl.py
$PY make_ensembles.py ; $PY compute_metrics.py ; $PY ablations.py ; $PY register_final.py
cd ../../STATISTICAL_ANALYSIS
$PY run_test_analysis.py --stage comparisons --group cluster_id
$PY run_test_analysis.py --stage merge
$PY finalize_test_outputs.py
$PY check_final_metrics.py results_test
```

Do not rebuild `final_evaluation_manifest.json`. The final-evaluation code refuses to run unless the manifest is locked. The leakage audit scripts are listed in `MODEL/FINAL_EVALUATION/audit/README.md`. Interpretability: `MODEL/INTERPRETABILITY/final/README.md`. Figures: `MODEL/PRESENTATION/figures/FIGURE_INDEX.md`. Every run folder holds `config.yaml`, `repro.sh`, `results/metrics.json`, predictions and `artifacts_manifest.json`.

### 9.3 Registry

`MODEL/RESULTS/experiment_registry.csv` written by `MODEL/COMMON/registry.py` (file lock, key exp_id + split + seed). 1,031 rows at 11:48 UTC (954 Completed, 71 Screening only, 4 Skipped, 2 Failed); families include `FINAL_EVALUATION` rows with TEST values in the `val_*` columns (errata 17).

### 9.4 S3 layout

Bucket `s3://interfacehack-a51-905180523122-us-west-2/`, prefix `finalRUN/`:

| prefix | content | state |
|---|---|---|
| `finalRUN/rawdata/`, `docs/`, `code/`, `Splitdata/` | raw data, hackathon documents, splitting code, frozen splits | uploaded |
| `finalRUN/MODEL/{CLASSICAL_ML, COMMON, CORAL, DEEP_LEARNING, ENSEMBLE, FINAL_EVALUATION, GNN, INTERPRETABILITY, OMNI, PRESENTATION, RESULTS, STATISTICAL_ANALYSIS, TRANSFER_LEARNING}/` | model families and results | uploaded; 27 locked `sage_big_rg_scal` checkpoints and 30 agnostic checkpoints under `GNN/` |
| `finalRUN/MODEL/GNN_v3/` | v3 experiment | uploaded 11:39 UTC (140 files, 23.9 MB), not in `s3_artifacts_manifest.json` |
| `finalRUN/MODEL/GNN_templatefeat/` | template-feature experiment | uploaded (1259 files) |
| `finalRUN/MODEL/GNN_prior/` | GNN_prior addendum | uploaded (250 files) |
| `finalRUN/MODEL/RESULTS/experiment_registry.csv` | registry | uploaded in the final sync |
| `finalRUN/MODEL/Handoff/` | this document and its figures | uploaded by `aws s3 sync` |

`MODEL/RESULTS/s3_artifacts_manifest.json` records the verified listing (5,735 objects, 0.89 GB in the listed MODEL families on 2026-12-02) and was listed before it was itself uploaded and before the two new folders existed. Weights of pretrained models (CORAL checkpoint, `omnibinder-XL.pt`) and virtual environments are not mirrored. Restore check: `MODEL/COMMON/s3util.py` (`restore_check`). Check a prefix: `aws s3 ls s3://interfacehack-a51-905180523122-us-west-2/finalRUN/MODEL/<folder>/ --recursive --summarize`.

### 9.5 Seeds and determinism

Seeds 42, 123, 2026 (trees pair 42, 123, 7; template-feature experiment 42, 123, 2026, 7, 11). GPU reruns differ at about 1e-4 to 3e-2 rscore units and 0.003 to 0.01 macro Spearman (seed noise). Retrained models reproduced registry VAL within 0.005.

## 10. glossary and file index

### 10.1 Glossary

| term | meaning |
|---|---|
| rscore | log-likelihood ratio of a dose-response summary of the reporter repression; in-vivo repression, unbounded below; binder if > 3.5 |
| macro Spearman | Spearman correlation inside each protein, then averaged over proteins (primary metric) |
| pooled Spearman | Spearman over all rows; inflated by per-protein offsets |
| VAL / TEST | validation partition (optimistic, used for selection) / locked test partition (opened once) |
| A, B, C, D, E | split protocols (section 2) |
| cluster_id | <= 1-edit sequence cluster; bootstrap resampling unit |
| rank-gauss | per-protein transform: empirical train quantile then normal inverse CDF; prediction mapped back through train quantiles |
| agnostic model | model without protein id or per-protein head; valid for unseen proteins |
| id-embedding | learned 16-d vector per protein; invalid for an unseen protein |
| row scalars | mfe, three wild-type edit distances, own-wild-type distance |
| GraphSAGE / GAT / GINE / rel | graph layers: mean aggregation / attention / edge-aware GIN / relation-aware |
| CORAL | pretrained RNA-protein interaction model (DNABERT-2 plus ESM-2 plus cross layers) |
| OmniBinder-XL | pretrained 2.28B protein-RNA binding-energy encoder |
| A4 | CORAL last 4 RNA blocks plus cross layer 1 adapted |
| block 10 | OmniBinder intermediate block used for frozen features |
| BH q | Benjamini-Hochberg false-discovery-adjusted p-value |
| supported / suggestive / not supported | verdict labels (section 4.2) |
| M1 to M4, C1 | audit issues (section 4.1) |
| mfe | minimum free energy of the predicted fold (ViennaRNA) |
| WT | wild-type hairpin of a coat protein |
| bundle v3x | combination of qualifying v3 versions; never built |
| [NEEDS UPDATE] | item whose result is still pending or stale |

### 10.2 File index

| path (relative to `/home/ec2-user/SageMaker/finalRUN`) | content |
|---|---|
| `MODEL/Handoff/master.md` | this document |
| `MODEL/RESULTS/FINAL_RESEARCH_REPORT.md` | authoritative report with errata |
| `MODEL/RESULTS/final_test_metrics.csv` | per model, split, seed TEST and VAL metrics |
| `MODEL/RESULTS/statistical_model_ci_test.csv` | CIs per model |
| `MODEL/RESULTS/statistical_uncertainty.csv` | 70 paired comparisons (and sequence-level duplicates) |
| `MODEL/RESULTS/val_test_gap.csv` | VAL to TEST gap |
| `MODEL/RESULTS/per_protein_results.csv` | per-protein Spearman |
| `MODEL/RESULTS/final_seed_reconciliation.csv` | seed counts |
| `MODEL/RESULTS/final_evaluation_manifest.json` | locked manifest with hashes |
| `MODEL/RESULTS/leakage_audit.md`, `limitations.md`, `scientific_findings.md`, `EXECUTIVE_SUMMARY.md` | audit, limitations, findings, summary |
| `MODEL/RESULTS/experiment_registry.csv` | all runs |
| `Splitdata/v1/`, `Splitdata/SPLIT_AND_LEAKAGE_GUIDE.md`, `Splitdata/guide_checks/` | frozen splits, guide, checkers g1 to g9 |
| `MODEL/FINAL_EVALUATION/` | audit scripts, locked evaluation code, predictions, retrained checkpoints |
| `MODEL/STATISTICAL_ANALYSIS/` | bootstrap code and tables, replicate reliability |
| `MODEL/INTERPRETABILITY/FINAL_FINDINGS.md`, `final/` | interpretability findings, tables, scripts |
| `MODEL/GNN/` (`LOCKED_CONFIG.md`, `FINDINGS.md`) | GNN code and results (note stale test statements) |
| `MODEL/CORAL/FINDINGS.md`, `MODEL/OMNI/FINDINGS.md`, `MODEL/TRANSFER_LEARNING/FINDINGS.md`, `MODEL/DEEP_LEARNING/FINDINGS.md` | family findings (validation) |
| `MODEL/ENSEMBLE/results/blend_B.json` | cross-family blend (VAL) |
| `MODEL/GNN_templatefeat/`, `MODEL/GNN_v3/` | experiments of section 3.12 and 3.13 |
| `MODEL/PRESENTATION/` | slides, speaker notes, jury Q&A, figures |
| `EDA/` (`/home/ec2-user/SageMaker/EDA/`) | earlier exploratory analysis and its figures |
| `docs/` | problem statement, judging criteria, data README |
| `worklog.md`, `agents.md`, `final_phase_spec.md`, `initial_guide_plan.md` | project management files |

## Addendum: errata from the detailed architecture check (added after the main write-up)
- The protein-agnostic GNN used for C and D is the relation-aware variant (arch "rel", 242,585 parameters), not the SAGE network (181,193 parameters). The pooled-quantile fallback lives only in `GNN/protein_agnostic_cd/agnostic_cd.py`. See `GNN/GNN_ARCHITECTURE_DETAILED.md` (new, with figures in `GNN/architecture_figures/`) for the verified architecture, and its errata (no self loop in the SAGE layer, no dot-bracket node features, no mixed precision, post-norm residual blocks).
- `MODEL/GNN_prior/` (baseline copy with crystal-template priors, tested once on the test partitions, post-hoc) is finished; see section 3.14.

## Update 2026-12-02: template-feature GNN variants

- GNN_templatefeat (v2, validation only): no gain for seen proteins or the unseen-protein stand-in; modest gain only in agnostic C/D validation folds; shuffled control shows part of that is capacity or protein identity. Not adopted. See MODEL/GNN_templatefeat/FINDINGS.md.
- GNN_prior (test, one time, post-hoc addendum): supported gain only on C_MS2 and C_Qb; B suggestive; A, E, D not supported. See MODEL/GNN_prior/FINDINGS.md and MODEL/RESULTS/final_evaluation_manifest_gnn_prior_addendum.json.
- Neither is in FINAL_RESEARCH_REPORT.md.

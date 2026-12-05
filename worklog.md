# Worklog

## Goal

Build the final A51 hackathon submission from scratch in `finalRUN/`: design splits and experiments, then predict `rscore` for RNA hairpin and coat protein pairs (PP7, MS2, Qb), showing whether outside information improves generalisation over a data-only baseline.

- Present the architecture clip and complete project video in the public README.

## Current instructions

- Work only inside `finalRUN/`. Read data only from `finalRUN/rawdata/`, and never modify the raw files.
- Design splits, experiments and everything else from scratch. Do not reuse the `cml_work/` pipeline or the frozen EDA splits unless the user asks.
- The EDA in `SageMaker/EDA/` and the hackathon docs in `finalRUN/docs/` are reference material for data analysis.
- Follow `agents.md`: keep this single worklog and write no comments in any code file.
- 2026-12-01 task: implement dataset splitting only (five protocols A-E, leakage tests, docs, agents.md training rules). No model training, fine-tuning, GNN or ablations in this task.
- 2026-12-01 night, user going to sleep: keep working after the plan is finished. Keep exploring new approaches aimed at the hackathon solution, and at every new approach reflect on the hackathon docs and the work done so far, then record the reflection here. Stop only if the user says so.
- 2026-12-02 final phase: the user authorised the final held-out TEST evaluation, provided the leakage audit passes. Spec in `final_phase_spec.md`. Order: audit agent (`leakage_audit.md`, verdict) -> lock `final_evaluation_manifest.json` -> test evaluation agent -> statistics agent -> consolidation. Interpretability gap-fill and presentation scaffolding agents run in parallel on validation data only. No tuning against test. The folder `kd_run_seq+struct` stays untouched and unmentioned.
- Save every figure as PNG under `Splitdata/v1/figures/` for the user's slides.
- The splits in `Splitdata/v1/` are frozen. Never regenerate or change them without explicit user approval.
- 2026-12-01 night: the user authorised a fully autonomous overnight research run per `initial_guide_plan.md` (models, GNNs, pretrained adaptation, ablations, S3 archival, registry). Model code lives in `MODEL/`. Select on val only, test sets stay closed, no comments in code.

- Keep the 15-second architecture clip in the former YouTube position. Place a compact preview of the full project video immediately before Data splits.

- Enlarge the GNN animation and preserve the approved project-story preview.

## Owners

- User: research direction, split choice, final decisions.
- Claude: implementation, analysis and maintenance of this worklog.

- Codex: public README media placement and verification.

## Unfinished work

- [x] Splits frozen, audited and documented (`Splitdata/v1`, split and leakage guide).
- [x] Classical, CORAL, Omni, GNN, deep learning, transfer, ensemble and interpretability experiments finished.
- [x] Independent leakage audit passed; evaluation manifest locked; final test evaluation, paired bootstrap statistics and final reports done.
- [x] GNN v3, template-feature GNN (validation) and GNN_prior (one-time post-hoc test) finished; v1 stays locked.
- [x] Presentation material, GNN architecture document and handoff `MODEL/Handoff/master.md` written; all of `finalRUN/` synced to S3.
- [ ] Optional, needs user approval: a fold-novel split (B shares 96% of test folds with train).
- [ ] Optional, needs user approval: a test run of the template-feature v2.
- [ ] Pretrained-weight licences and the external-data overlap check for A, C, D, E remain undocumented.

- [x] Publish and verify the README media placement.

- [x] Publish and verify the larger GNN animation.

## Decisions

- 2026-12-01: The raw dataset is limited to the two files the hackathon provided. Derived files (bp distance, one-hot encodings, splits) are excluded. Consequence: everything derived is regenerated inside `finalRUN/`.
- 2026-12-01: Restarting from scratch in `finalRUN/`. Consequence: the old scripts in `cml_work/` still point at moved files and are not maintained.

- 2026-12-01: The Split B unit is a <=1-edit cluster, never split. Single-linkage at <=2 edits gives two giant components holding 64% of sequences, which would force val/test to come only from isolated, far-from-WT sequences. The >=3-edit separation is enforced GraphPart-style by removing val/test boundary sequences (796 excluded).
- 2026-12-01: Split B graph parameters (3-edit graph, community cap 300) were chosen from a four-setting scan on sequence statistics only, never labels (`stats/B_parameter_scan.csv`). Allocation targets 64/18/18 before buffer removal so kept shares come out near 70/15/15.
- 2026-12-01: Split E thresholds (train <=8, val 9, test >=10 edits to the parent WT) minimise deviation from 70/15/15. Consequence: val is small (6.8%), families are imbalanced, and there is no near-duplicate buffer. Treat E as a distribution-shift benchmark.
- 2026-12-01: C and D validation reuse the B-val neighbourhoods, so every protocol is model-selected on the same neighbourhood-separated sequences.
- 2026-12-01: The split pipeline uses its own venv, `finalRUN/.venv`, with pinned versions in `code/splitting/requirements.lock.txt`. GraphPart and DataSAIL were not used, because exact all-pairs Levenshtein takes about 2 s.

- 2026-12-01 night: the plan text says Split B is 64/14/14 with 8% excluded. The frozen v1 manifest is 16,148 train / 3,507 val / 3,434 test rows with 1,974 excluded rows (796 excluded sequences). v1 is the approved split and is used unchanged. Consequence: the report quotes the v1 numbers.
- 2026-12-01 night: shared venv is `cml_work/work/venv_coral` (torch 2.12, transformers, peft, sklearn; lightgbm, xgboost, catboost, shap added). Resources: one A10G 23 GB, 4 CPUs, 15 GB RAM. Agents get GPU budgets of about 8 GB CORAL, 10 GB Omni, 3 GB GNN and 1 CPU thread each. Consequence: the classical sweep runs with 2 threads.

- 2026-12-02 reflection after the first stage: judging rewards generalisation, rigor and insight, and the first result is negative for outside information (pretrained models at or below from-scratch models) with a low replicate noise ceiling. Next approaches: rank-gauss targets (+0.02 for trees), neighbour-similarity models, hybrid Omni+GNN stacking, cross-assay transfer, and an honest report framing noise ceiling plus negative result.
- 2026-12-02 reflection 2: outside information tested so far (Omni/CORAL features and adaptation, external MS2 affinity, ViennaRNA) does not give a reliable gain on B; the gains came from target handling (rank-gauss) and a structure-aware GNN. Next: hybrid fusion check (GNN agent), seeds on all splits, interpretability, then the research report. Honest framing for judges: low replicate ceiling, negative result for outside information, rigorous splits.
- 2026-12-02 reflection 3: all planned agents are done. Outside information gives no reliable gain; best is the locked GNN recipe `sage_big_rg_scal` (B macro 0.458, ensembles about 0.47). Residual open issues: top-binder ranking, E extrapolation, fold-level generalisation (97.7% of B val folds are seen in train; needs the user-approved fold-novel split) and unseen-protein transfer (test fold closed). Reports: `MODEL/RESULTS/RESEARCH_REPORT.md` and `researchreportsimple.md`.

- Reuse the repository’s GIF and MP4 for the inline architecture preview and the existing YouTube URL and thumbnail for the project story. Fixed widths keep both previews compact, and the GIF appears only once.

- Set the GNN animation to 720 px to make it easier to see. Keep using the same linked MP4 and leave the 240 px project-story preview as approved.

## State

- Codex added and verified two lines after the README answer. The first reports the validation gain from base-pair edges. The second links the locked split B comparison to scope the generalization claim to held-out RNA sequence neighbourhoods.

- S3 backup (2026-12-01): `finalRUN/` without `.venv` is synced to `s3://interfacehack-a51-905180523122-us-west-2/finalRUN/` (51 objects, 32.9 MB). Not uploaded, because they can be re-downloaded: virtual environments, pip/HuggingFace caches, public weights (`cml_work/work/omni_w`, `coral_weights`, `dnabert2_w`).

- `finalRUN/rawdata/`: `interactions.csv` (sha256 966779257b538aef9f8f114bc660fb66cc0e11d96b560702eb4e6aee6e1e9ed7) and `RBPs.csv`, both byte-identical to the S3 originals.
- `finalRUN/docs/`: problem statement PDF, judging criteria PDF, dataset README.
- `finalRUN/agents.md`: the agent rules, copied from `EDA/agents.md`.
- `code/splitting/`: `common.py`, `make_splits.py`, `audit.py`, `validate.py`, `stats.py`, `figures.py`, `run_all.sh`, `tests/test_splits.py`. No models.
- `Splitdata/v1/`: 9 row-level manifests (A, B, C x3, D x3, E), `sequence_table.csv`, `split_config.json` (fingerprints and manifest hashes), `stats/`, `figures/`, `README.md`.
- Split B: 6,313 train, 1,387 val, 1,354 test, 796 excluded sequences. Val/test are >=3 edits from train; median nearest-train distance is 4.
- Compared with the previous splits: new B matches the previous EDA B on separation, with larger and better family-balanced val/test. The previous Qb-held-out split and both A splits leak: about 70% of "new RNA" test sequences are within 2 edits of train.
- Prior work reviewed (2026-12-01), local text copies in `SageMaker/prior_work/`:
  - EDA track: frozen splits A (exact sequence) and B (neighbourhood, at least 3 edits, buffer). B shares folds with train.
  - Baseline track (`scripts/`): a multi-task one-hot CNN reached about 0.43 pooled Spearman on neighbourhood and fold splits. Protein-agnostic GBM transfer to MS2 was below chance.
  - Combined Embedding probes on B val (macro Spearman): one-hot CNN 0.378. RiNALMo per-nt CNN 0.375 (no gain). Frozen pooled RiNALMo ridge 0.276. GIN is a size encoder. Ensemble of 16 heads 0.396. Mutagenesis shows the CNN leans on 5' positions.
  - GBM, MLP and MLP_Fusion experiments on the Qb-held-out split: onehot+kmer+struct GBM best (val 0.478, new protein Qb 0.472). Embeddings and fusion gave no gain.
  - Conditioned ML: CORAL heads (0.24) and the OmniBinder zero-shot dG (about 0.06) were worse than the k-mer HGB (0.36). The best OmniBinder head roughly matched the HGB on new RNA but lost 0.13-0.18 on Qb.
  - The Qb split groups by exact sequence only: 67-69% of val and test RNAs have a train neighbour within 2 edits, so it is leaky for new-RNA claims.
  - Licences: RiNALMo weights CC-BY-4.0. GINFINITY current release is non-commercial and the pinned commit's licence is unclear.

- 2026-12-02 GNN/DEEP_LEARNING agent: ladder done on B (3 seeds for bb vs bbbp), best configs run on A, E, C_*, D_* (seed 42, val only). 191 registry rows, all archived to S3 (GNN/..., DEEP_LEARNING/...). Findings in MODEL/GNN/FINDINGS.md and MODEL/DEEP_LEARNING/FINDINGS.md. Key result: base-pair edges add about +0.02 macro Spearman only with protein-conditioned heads, none when protein-agnostic; best GNN B macro 0.400 +- 0.012 (3-seed ensemble 0.412). C/D val contains only seen proteins, so unseen-protein transfer is untested on val. Pooled graph vectors: MODEL/GNN/export.py. Follow-up: C/D transfer needs test-time evaluation (not authorised).

- 2026-12-02 OMNI agent: B1-B4 ladder done on split B (frozen, intermediate blocks, B3 one block, B4 2/4 blocks and LoRA) with seeds 42/123/2026 for frozen; B2 block 10 and B1 also run on A, C, D, E. Best: B2 block 10 first+protein+RNA pooling, val Spearman 0.377 (B, 3 seeds), macro 0.31, below LightGBM macro 0.368 and GNN. Adaptation gave no gain over a matched frozen control. Details in MODEL/OMNI/FINDINGS.md. Found that .bfloat16() on OmniBindER destroys RoPE freqs_cis (fixed in OMNI/common/omni_lib.py).
- 2026-12-02 GNN agent: per-protein rank-gauss targets tested on B (3 seeds): GNN big id_head macro 0.398 -> 0.443 (+0.045, 3/3 seeds), CNN separate 0.382 -> 0.392; ran best on A, E, D_* (all improved for GNN). Details in GNN/FINDINGS.md and DEEP_LEARNING/FINDINGS.md.

- CORAL agent (2026-12-02): A1-A4 ladder finished on B plus A2 s1/s0s1 and A4 (last 4 DNABERT-2 blocks + cross layer 1) on all splits. Best CORAL on B val: Spearman 0.347 +- 0.004 / macro 0.299 (3 seeds); frozen final pooler 0.188. Cross-modal layers add nothing beyond RNA encoder features; adapting RNA encoder blocks gives about +0.03. Details and caveats in MODEL/CORAL/FINDINGS.md; all runs archived to S3 under CORAL/<exp_id>/<split>_seed<seed>.
- 2026-12-02 GNN agent: hybrid GNN + frozen Omni/CORAL features is worse than GNN alone (B macro 0.405/0.348 vs 0.443); rank-gauss GNN 3 seeds on A,E,D,C done; scalars-at-head +0.008 (suggestive). See GNN/FINDINGS.md.
- 2026-12-02 status report v1 saved as `MODEL/RESULTS/research_status_report_v1_2026-12-02.md` (audit only, no training). Best B model: GNN rel bbbp id-head big, rank-gauss target + scalars, val macro 0.451 (3 seeds). Outside information (Omni, CORAL, external affinity, ViennaRNA, hybrids) gives no gain. No test evaluation found in the registry or result files. Stale entries above: classical, CORAL, Omni and GNN ladders are complete in the registry. S3: 475 archived registry rows verified; 85 rows still "Upload pending" (CLASSICAL_ML 72, TRANSFER_LEARNING 11, ENSEMBLE 2); TRANSFER_LEARNING, INTERPRETABILITY, COMMON, ENSEMBLE and this worklog uploaded additively.
- 2026-12-02 GNN agent: Bproxy protein hold-out proxy done (agnostic+scalars 0.350 mean held-out Spearman vs in-protein 0.436; AA-comp, Omni token, Omni PCA16 do not help). See GNN/FINDINGS.md.

- CORAL agent: rank-gauss follow-up done. A4 (last 4 RNA blocks + cross 1) B 3 seeds 0.366 +- 0.009 / macro 0.306; frozen A2 s1 0.346 / 0.279. Runs in MODEL/CORAL/{frozen_intermediate_rg,deep_intermediate_rg}, archived to S3 as CORAL/<exp_id>/<split>_seed<seed>.
- 2026-12-02 GNN agent: diversity ensemble gives no gain over single-arch 3-seed ensemble; top-tail variants do not fix top-binder ranking; locked recipe sage_big_rg_scal (GNN/LOCKED_CONFIG.md) run on all 9 splits x 3 seeds.

- [Agent 4, 2026-12-02] Priority 4 findings and interpretability: analyses, figures and FINAL_FINDINGS.md written in MODEL/INTERPRETABILITY/final and MODEL/INTERPRETABILITY/FINAL_FINDINGS.md (validation only, no test data); S3 prefix finalRUN/MODEL/INTERPRETABILITY/final.

- [Agent 2, 2026-12-02] Final locked TEST evaluation done: manifest MODEL/RESULTS/final_evaluation_manifest.json (v1), predictions and code in MODEL/FINAL_EVALUATION, tables in MODEL/RESULTS (final_test_metrics, final_model_comparison, per_protein_results, ablation_results). Registry rows FINAL_<model> split TEST_<split>. Statistics agent: use prediction_index.json.

- [Agent 5a, 2026-12-02] Final report consolidation done (no retraining, no change to splits, predictions or metric files). Written in MODEL/RESULTS: FINAL_RESEARCH_REPORT.md (authoritative, with errata), EXECUTIVE_SUMMARY.md, limitations.md, s3_artifacts_manifest.json (real listing summary), plus a 'Final test-verified findings' section appended to scientific_findings.md, a plain-language 'Final test results' section (4B) in researchreportsimple.md, header pointers in RESEARCH_REPORT.md and best_models.md; also created README.md (repository root) and MODEL/README.md. model_comparison.csv and best_models.md were not regenerated because the registry now holds 216 FINAL_EVALUATION rows with test values in val_* columns. Headline: B test locked GNN 0.397 +- 0.012 (validation 0.458), 3-seed ensemble 0.407, 4-architecture ensemble 0.418 (CI 0.378 to 0.458); C 0.361, D 0.323; external information gave no reliable gain as tested. Computed read-only: B test fold sharing 96.6% of rows (guide: 96.31% of sequences). Split-guide facts (E has no buffer, C cluster pair U00207/U00923, E composition, equal-weight ensembles, lock time corroborated by timestamps only) incorporated in the report errata. All changed files uploaded to s3://interfacehack-a51-905180523122-us-west-2/finalRUN/.

GNN_templatefeat (template-feature twin experiment, validation only): v1 twin vs v2 (11 crystal-template features) on B, unseen-protein stand-in, A, E, C, D; shuffled control; v2 not supported on B/A/E/stand-in, modest gain only in agnostic C/D folds; see MODEL/GNN_templatefeat/FINDINGS.md. Feature file lacked row_id 17065; recomputed. Archived to S3 under GNN_templatefeat.

- 2026-12-02 RESULTS cleanup: kept FINAL_RESEARCH_REPORT.md as the single report (added section 27 addendum and Appendix A plain-language guide); deleted RESEARCH_REPORT.md, researchreportsimple.md, research_status_report_v1, experiment_queue.json, research_state.json, failed_experiments.md (folded into section 27) and the four final_model_comparison_wide_*.csv (regenerated by FINAL_EVALUATION/code/compute_metrics.py); moved stale best_models.md, model_comparison.csv, build_tables.py to RESULTS/_superseded/; added RESULTS/START_HERE.md. experiment_registry.csv stays because COMMON/registry.py and audit scripts read it. GNN_templatefeat was found in the Jupyter trash and not restored.

- README media changes drafted. The architecture GIF and MP4 paths are tracked and their proposed positions have been checked.

- README media changes published on `main`. Verified the 320 px GNN preview at the top, the 240 px full project video thumbnail immediately before Data splits, and the tracked GIF and MP4 paths. YouTube playback could not be checked with the web tool.

- Verified the 720 px GNN animation and 240 px project-story thumbnail on `main`.

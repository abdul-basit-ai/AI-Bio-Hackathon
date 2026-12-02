# Research status report v1 (2026-12-02)

Read-only audit of `finalRUN/`: `worklog.md`, `MODEL/RESULTS/experiment_registry.csv` (636 rows), `scientific_findings.md`, the per-family `FINDINGS.md` files, target-transform code, running processes and the S3 listing. Nothing was retrained for this report. All scores are validation only, macro Spearman (mean of per-protein Spearman) unless stated.

## 1. Experiments completed

Registry: 559 Completed, 71 Screening only, 4 Skipped, 2 Failed (aborted OMNI B2/B3 runs, GPU out of memory). Rows by family: GNN 248, OMNI 146, DEEP_LEARNING 81, CLASSICAL_ML 72, CORAL 72, TRANSFER_LEARNING 11, INTERPRETABILITY 4, ENSEMBLE 2.

Best validation result per family on split B (primary):

| family | best configuration | macro | note |
|---|---|---|---|
| GNN | relation-aware, backbone + base-pair edges, protein id at head, per-protein rank-gauss target, scalars | 0.451 (3 seeds), 3-seed ensemble 0.465 | best overall |
| Classical | ExtraTrees, per-protein rank-gauss | 0.404 | LightGBM rank-gauss 0.397 |
| From-scratch DL | multitask CNN (separate heads) | 0.39 to 0.41 | rank-gauss 0.392 |
| OmniBinder (frozen block 10) | first token + protein + RNA mean pooling | 0.31 (0.323 with rank-gauss) | pooled Spearman 0.377 |
| CORAL (DNABERT-2 + RNA encoder) | A4: last 4 RNA blocks adapted | 0.299 | frozen final pooler 0.188 |
| Transfer learning | external MS2 affinity feature | 0.404 vs 0.4085 data-only | no gain; ViennaRNA +0.005, not significant |
| Ensemble | ridge stack over families (grouped CV on val) | 0.437 | mean blend 0.424; below the best single GNN |

Noise ceiling: replicate Spearman 0.66 overall (MS2 0.86, PP7 0.67, Qb 0.42), from 55 repeated pairs, so indicative only.

## 2. Current best model

`GNN_protein_conditioned_rel_bbbp_id_head_big_rg_scal`: relation-aware message passing, 4 layers, hidden 128, backbone + base-pair edges, mean pooling, dropout 0.2, protein-id embedding concatenated after pooling, head hidden 256, per-row scalars (mfe, WT distances) at the head, Huber loss on a per-protein rank-gauss target fit on train rows. 246,729 parameters, about 100 s and 93 MB GPU per run. B val macro 0.449 / 0.452 / 0.452 (seeds 42, 123, 2026), pooled Spearman 0.52 to 0.53. Without scalars (`..._big_rankgauss`) it is 0.443 +- 0.006. The scalar gain (+0.008) is suggestive, not established.

## 3. Performance across splits (rank-gauss GNN, 3 seeds, val only)

| split | macro | pooled |
|---|---|---|
| A (RNA site) | 0.475 | 0.519 |
| B (RNA neighbourhood, primary) | 0.443 (0.451 with scalars) | 0.522 |
| C_PP7 / C_MS2 / C_Qb | 0.425 / 0.472 / 0.462 | 0.516 / 0.494 / 0.506 |
| D_PP7 / D_MS2 / D_Qb | 0.418 / 0.456 / 0.445 | 0.507 / 0.470 / 0.492 |
| E (WT distance) | 0.353 | 0.429 |

C and D validation contains only the two training proteins (it reuses the B-val RNA neighbourhoods). These rows therefore measure new-RNA generalisation for seen proteins, not transfer to the held-out protein. The held-out protein appears only in test. No result in the registry measures unseen-protein transfer. E falls to 0.353 because val sits at WT distance 9, outside the training range.

## 4. Running now

- One CORAL adaptation job (`MODEL/CORAL/common/train_adapt.py`, an A4 variant). It uses the shared GPU.
- No GNN, Omni or DL sweep process was alive at the time of the check; the GNN logs end with the Omni proxy hybrids.

## 5. Incomplete

- `worklog.md` still lists the classical sweep and the CORAL/Omni/GNN ladders as "running", but the registry has them complete: the worklog is stale.
- Unseen-protein transfer on C and D test: not evaluated (needs your authorisation). No unseen-protein-capable variant (agnostic or distance-conditioned) was run with rank-gauss targets.
- CORAL and Omni have cross-split numbers from one seed only. No grouped bootstrap confidence intervals.
- Fold-novel split (unseen dot-bracket and at least 3 edits): needs your approval.
- Hybrid fusion only on B; final research report, README and pitch materials not written.
- S3: 85 registry rows still "Upload pending" (section 8).

## 6. CORAL + GNN and Omni + GNN

Completed on B, 3 seeds, rank-gauss GNN baseline 0.443:

| hybrid | macro |
|---|---|
| GNN + Omni block 10, concat | 0.405 |
| GNN + Omni, gated | 0.410 |
| GNN + Omni, input-side | 0.313 |
| GNN + CORAL, concat | 0.348 |
| GNN + CORAL, gated | 0.348 |
| GNN + CORAL, input-side | 0.271 |

Every hybrid is worse than the GNN alone in every seed. Not done: hybrids on other splits, and CORAL hybrids on the protein-holdout proxy (`Bproxy_*`, `Binprot_*`, Omni only; I did not audit how the proxy is defined).

## 7. Leakage and test access

Target transformations. I read `GNN/core.py` and `TRANSFER_LEARNING/run.py`. The z-score, per-protein z and rank-gauss statistics are computed from the training indices only, per protein present in train, and predictions are mapped back with the sorted train quantiles. Scalers are fit on train. The CORAL, Omni, classical and interpretability implementations follow the same pattern (same `searchsorted` and `norm.ppf` on train rows) but I only matched them by grep, not read in full. For unseen proteins the transform has no statistics for the held-out protein, so its rows are never transformed on training information; that is leak-free but also means unseen-protein behaviour is untested.

Caveats found:
- `TRANSFER_LEARNING` reads the val and test row ids, but only their sequences, to remove overlapping external-affinity rows. No labels are used. Input-level only.
- Early stopping and checkpoint choice use the same val set that is reported (small selection bias, noted by the CORAL agent). Ensemble stack weights are also fit on val (grouped CV), so 0.437 is optimistic.
- C/D validation reuse B-val neighbourhoods by design.

Final test partitions. The registry has val columns only. A search of all result CSV and JSON files for `test_spearman`, `test_pearson` and `test_r2` found none. The only code that touches the test row ids is the sequence-overlap filter above, plus the split validator. No evidence of any test evaluation. I cannot rule out an ad hoc shell command outside the saved code.

## 8. S3 archival (s3://interfacehack-a51-905180523122-us-west-2/finalRUN/)

- Verified by listing: 475 registry rows marked Archived or Uploaded all have their `s3_uri` prefix present in S3 (0 missing).
- Still marked "Upload pending": CLASSICAL_ML 72 rows, TRANSFER_LEARNING 11, ENSEMBLE 2 (all Completed). The classical files are already in S3 by key and size; the registry status was not updated. TRANSFER_LEARNING, INTERPRETABILITY, COMMON, ENSEMBLE and `worklog.md` were not in S3 before this audit; I uploaded them (additive, nothing deleted). The registry `archive_status` column was not changed.
- Not archived by design: `MODEL/OMNI/cache` (35 GB of re-derivable hidden-state caches), virtual environments, public weights. OMNI and CORAL use a different S3 layout (`<family>/<exp_id>/<split>_seed<seed>/`, code under `_code_and_docs`), so a path comparison against local folders shows false gaps.
- Splits, docs, raw data, code and `agents.md` were verified present by key and size.

## 9. Findings and interpretability

1. Outside information does not help on B: pretrained OmniBinder and CORAL features, external MS2 affinity, ViennaRNA features, and hybrids with the GNN are all at or below the data-only models.
2. The gains came from target handling (per-protein rank-gauss: GNN 0.398 to 0.443, trees +0.02 to +0.03; the heavy negative tail, 6% of rows below -50, dominates squared error) and from a structure-aware GNN.
3. Base-pair edges give about +0.02 only when the protein id is supplied after pooling. A no-edge control drops to 0.333. Zeroing edges at inference collapses the GNN (0.442 to 0.134) but retraining without them costs 0.02, so inference-time ablation overstates edge importance.
4. One shared RNA scoring axis across proteins (SHAP rank correlation 0.97 to 0.99); protein identity acts as an offset. MFE is the top descriptor; sequence content beats structure descriptors.
5. Models fail on the most stable folds (mfe < -10: Spearman 0 to 0.2) and cannot rank among the top binders (within-top Spearman 0.14, 0.00, -0.17). Residuals of all families correlate 0.62 to 0.79, so blending adds little.
6. Cross-protein transfer between seen proteins is 0.28 to 0.34 against 0.34 to 0.46 within protein: a transferred model loses 0.05 to 0.18.
7. Omni adaptation (1, 2, 4 blocks, LoRA) gives nothing over a matched frozen control. A `.bfloat16()` cast destroys OmniBinder's RoPE frequencies (fixed).

## 10. Promising directions

- Unseen-protein evaluation with a model that can represent a new protein (agnostic, WT-distance or amino-acid-composition conditioning, rank-gauss targets), then C/D test, which needs your authorisation.
- Seeds and ensembling of the best GNN (ensembling was the most reliable gain), with grouped bootstrap confidence intervals.
- Targeted work on what models miss: very stable folds and ranking among top binders.
- Fold-novel split (needs approval), and updating the worklog.



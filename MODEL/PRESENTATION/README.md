# PRESENTATION

## What we did and why
We prepared the talk for the A51 hackathon: slides, speaker notes, jury questions, figures and a deck builder.
Every model number comes from the locked evaluation in `MODEL/RESULTS` and is labelled TEST. Other numbers are labelled VALIDATION.
The story follows the evidence: test is below validation, the GNN is best on A, B and E, ensembles help a little, rank-gauss helps ranking but not absolute error, and the tested external information gave no reliable gain.
Audit verdict stated in the files: PASS WITH LIMITATIONS.

## Deliverables
| file or folder | content |
|---|---|
| `presentation_outline.md` | 12-slide outline mapped to the four judging criteria, about 12 minutes |
| `slide_content.md` | bullets per slide with TEST numbers and CIs |
| `speaker_notes.md` | about one minute per slide |
| `jury_questions_and_answers.md` | 20 likely questions with evidence-based answers |
| `one_page_summary.md` | one-page team summary |
| `figures/` | 12 figures (PNG dpi 200 and SVG), `FIGURE_INDEX.md`, `scripts/`, `data/` |
| `deck_v2/` | final slide deck: `TensorBOUND_A51_results.pptx` and `.pdf` (11 slides), `preview/`, `figures/` |
| `deck/` | earlier longer deck by model family: `A51_results_by_model_family.pptx` |

## Key numbers used (TEST unless stated)
| item | value |
|---|---|
| Locked GNN, split B, 3-seed mean prediction | 0.407 (95% CI 0.367 to 0.448); single recipe 0.397 +- 0.012 |
| 4-architecture x 3-seed ensemble, B | 0.418 (0.378 to 0.458) |
| Baselines on B | ExtraTrees 0.377, CNN 0.344, ridge 0.343, Omni 0.297, CORAL 0.288 |
| Best on other splits | A 0.449, E 0.415 |
| Validation to test gap | B -0.060, A -0.034, E +0.025 (E has no buffer) |
| Rank-gauss paired gain | A +0.019, B +0.024, E not supported |
| Base-pair edges (TEST) | A +0.020, B +0.002, E +0.047 |
| External information (TEST, B) | GNN+CORAL -0.067, GNN+Omni -0.012 (ns), external affinity +0.005 (ns) |
| Unseen proteins (C, D) | agnostic GNN 0.28 to 0.39 per fold |

## Figures
| fig | shows | split |
|---|---|---|
| 1 | Reporter construct and rscore readout (repression, not affinity) | none |
| 2 | Rows per partition for A, B, C, D, E | counts |
| 3 | Model comparison on A, B, E; C and D per fold | TEST, CI |
| 4 | Locked GNN architecture | none |
| 5 | rscore distributions before and after rank-gauss | TRAIN and VALIDATION |
| 6 | Rank-gauss matched pair on A, B, E | TEST |
| 7 | Structural ablation: no-edge, base-pair gain, TEST backbone vs base-pair | VALIDATION (a, b), TEST (c) |
| 8 | External information: paired changes and evidence | TEST (a), VALIDATION (b) |
| 9 | Generalisation across A, B, E, C, D with validation-to-test gap | TEST |
| 10 | Replicate agreement, four methods | rawdata only |
| 11 | External MS2 library vs hackathon MS2 rows | sequences only |
| 12 | Region and position importance, performance vs distance to training | VALIDATION |

## Deck v2 slides
1 Title. 2 Data split. 3 Approaches. 4 Classical ML. 5 Deep learning. 6 Pretrained and outside data. 7 GNN baseline. 8 GNN_prior. 9 GNN_v3. 10 Why GNNs win. 11 Takeaways.

## Method step by step
1. Figures: `make_test_figures.py` reads `MODEL/RESULTS/{final_test_metrics, statistical_model_ci_test, statistical_uncertainty, val_test_gap}.csv` and INTERPRETABILITY result CSVs. It writes figures 3, 6, 7, 8, 9, 12 and copies figure 5 from `INTERPRETABILITY/final/figures`. The other scripts draw figures 1, 2, 4, 10, 11.
2. Deck v2: `deck_v2/make_figs.py` draws the slide figures. `deck_v2/build_deck.py` builds the PPTX with python-pptx, renders the PDF and writes `preview/` PNGs. It prints any text overflow.
3. Slide text and notes are written by hand in the .md files from the verified numbers.

## Files and rerun
Python: `/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python` (PY below).
```
cd /home/ec2-user/SageMaker/finalRUN/MODEL/PRESENTATION/figures
PYTHONPATH=scripts $PY scripts/make_test_figures.py
PYTHONPATH=scripts $PY scripts/fig01_problem_assay.py
PYTHONPATH=scripts $PY scripts/fig02_dataset_splits.py
PYTHONPATH=scripts $PY scripts/fig04_gnn_architecture.py
PYTHONPATH=scripts $PY scripts/fig10_replicate_agreement.py
PYTHONPATH=scripts $PY scripts/fig11_cross_assay_mismatch.py
```
Deck (not run for this README): `$PY deck_v2/make_figs.py` then `$PY deck_v2/build_deck.py`. The older deck: `$PY deck/build_deck.py`.
S3: `s3://interfacehack-a51-905180523122-us-west-2/finalRUN/MODEL/PRESENTATION/`.

## Caveats
- Protein-aware A, B, E and protein-agnostic C, D are different protocols and are never pooled. The locked GNN was not evaluated on C or D.
- E has no buffer: about 31% of E test sequences are within 2 edits of train, so its rise is not clean generalisation.
- Fig 6 uses the `rel` architecture, not the locked recipe. Fig 7(a) is one seed. Fig 12 is validation and correlational.
- 96.31% of B test folds are seen in training, so novel folds were not independently tested.
- Replicate agreement depends on method (0.465 to 0.786) and is not an upper bound.
- Deck v2 slide numbers were not re-checked line by line for this README; check the split label (VAL or TEST) on each slide before quoting.

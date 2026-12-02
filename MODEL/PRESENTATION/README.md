<div align="center">

# 🎤 Presentation
### Slides, speaker notes and figures for the A51 talk

![talk](https://img.shields.io/badge/A51-hackathon%20talk-blue)
![deck](https://img.shields.io/badge/deck%20v2-11%20slides-purple)
![figures](https://img.shields.io/badge/figures-12-blue)
![labels](https://img.shields.io/badge/numbers-labelled%20TEST%20or%20VALIDATION-green)

</div>

> The talk follows the evidence: test is below validation, the GNN is best on A, B and E, ensembles help a little, and external information gave no reliable gain.

⬅️ [Main README](../../README.md) · [MODEL overview](../README.md)

<p align="center">
  <img src="figures/fig03_model_comparison_test.png" width="760" alt="Model comparison on TEST">
</p>
<p align="center"><sub>Figure 3: all models on the locked TEST partitions with 95% CIs. The GNN is best on A, B and E.</sub></p>

---

## 🎯 At a glance

| | |
|---|---|
| **Purpose** | Prepare the A51 hackathon talk: slides, speaker notes, jury questions, figures and a deck builder. |
| **What it contains** | 12-slide outline, speaker notes, 20 jury Q&A, one-page summary, 12 figures, two decks. |
| **Key finding** | Locked GNN on B: 0.407 (95% CI 0.367 to 0.448) for the 3-seed mean prediction (TEST). |
| **Verdict** | Every model number comes from the locked evaluation in [`MODEL/RESULTS`](../RESULTS/) and is labelled TEST. Other numbers are labelled VALIDATION. Audit verdict stated in the files: PASS WITH LIMITATIONS. |
| **Protein input** | Not a model folder. Protein-aware A, B, E and protein-agnostic C, D are shown separately. |

---

## 📦 Deliverables

| file or folder | content |
|---|---|
| [`presentation_outline.md`](presentation_outline.md) | 12-slide outline mapped to the four judging criteria, about 12 minutes |
| [`slide_content.md`](slide_content.md) | bullets per slide with TEST numbers and CIs |
| [`speaker_notes.md`](speaker_notes.md) | about one minute per slide |
| [`jury_questions_and_answers.md`](jury_questions_and_answers.md) | 20 likely questions with evidence-based answers |
| [`one_page_summary.md`](one_page_summary.md) | one-page team summary |
| [`figures/`](figures/) | 12 figures (PNG dpi 200 and SVG), [`FIGURE_INDEX.md`](figures/FIGURE_INDEX.md), [`scripts/`](figures/scripts/), [`data/`](figures/data/) |
| [`deck_v2/`](deck_v2/) | final deck [`TensorBOUND_A51_results.pptx`](deck_v2/TensorBOUND_A51_results.pptx) and [`.pdf`](deck_v2/TensorBOUND_A51_results.pdf), [`preview/`](deck_v2/preview/), [`figures/`](deck_v2/figures/) (11 slides) |
| [`deck/`](deck/) | earlier longer deck by model family, [`A51_results_by_model_family.pptx`](deck/A51_results_by_model_family.pptx) |

---

## 📊 Key numbers used

**Split B, TEST, ranked** (macro Spearman; models as quoted in the talk)

| rank | model | TEST B |
|:---:|---|:---:|
| 🥇 | 4-architecture x 3-seed ensemble | **0.418** (0.378 to 0.458) |
| 🥈 | Locked GNN, 3-seed mean prediction | 0.407 (95% CI 0.367 to 0.448); single recipe 0.397 +- 0.012 |
| 🥉 | ExtraTrees | 0.377 |
| | CNN | 0.344 |
| | ridge | 0.343 |
| | Omni | 0.297 |
| | CORAL | 0.288 |

ExtraTrees, CNN, ridge, Omni and CORAL are the baselines on B.

<details>
<summary><b>📊 Other key numbers (all numbers, seeds, splits)</b></summary>

Key numbers used (TEST unless stated):

| item | value |
|---|---|
| Best on other splits | A 0.449, E 0.415 |
| Validation to test gap | B -0.060, A -0.034, E +0.025 (E has no buffer) |
| Rank-gauss paired gain | A +0.019, B +0.024, E not supported |
| Base-pair edges (TEST) | A +0.020, B +0.002, E +0.047 |
| External information (TEST, B) | GNN+CORAL -0.067, GNN+Omni -0.012 (ns), external affinity +0.005 (ns) |
| Unseen proteins (C, D) | agnostic GNN 0.28 to 0.39 per fold |

</details>

<p align="center">
  <img src="figures/fig09_generalisation_test.png" width="700" alt="Generalisation across protocols">
</p>
<p align="center"><sub>Figure 9: TEST scores with the validation-to-test gap (A -0.034, B -0.060, E +0.025). Test is below validation on A and B.</sub></p>

<p align="center">
  <img src="figures/fig08_external_information.png" width="700" alt="External information">
</p>
<p align="center"><sub>Figure 8: external information gave no reliable gain (TEST left, VALIDATION right).</sub></p>

<p align="center">
  <img src="figures/fig01_problem_assay.png" width="640" alt="The assay and the rscore readout">
</p>
<p align="center"><sub>Figure 1: the reporter construct and how rscore is read out. rscore is not a binding affinity.</sub></p>

---

## 🧩 How it is built

### Figures
- **Set:** fig 1 assay (no split); 2 rows per partition (counts); 3 model comparison A, B, E, C, D (TEST, CI); 4 locked GNN architecture; 5 rscore before and after rank-gauss (TRAIN, VALIDATION); 6 rank-gauss matched pair (TEST); 7 structural ablation (VALIDATION a, b; TEST c); 8 external information (TEST a, VALIDATION b); 9 generalisation with validation-to-test gap (TEST); 10 replicate agreement (rawdata only); 11 external MS2 library vs hackathon MS2 rows (sequences only); 12 region and position importance, performance vs distance (VALIDATION).
- **Script:** [`make_test_figures.py`](figures/scripts/make_test_figures.py) reads `MODEL/RESULTS/{final_test_metrics, statistical_model_ci_test, statistical_uncertainty, val_test_gap}.csv` and INTERPRETABILITY result CSVs. It writes figures 3, 6, 7, 8, 9, 12 and copies figure 5 from [`INTERPRETABILITY/final/figures`](../INTERPRETABILITY/final/figures/). The other scripts draw figures 1, 2, 4, 10, 11.

### Deck v2
- **Slides (11):** 1 Title, 2 Data split, 3 Approaches, 4 Classical ML, 5 Deep learning, 6 Pretrained and outside data, 7 GNN baseline, 8 GNN_prior, 9 GNN_v3, 10 Why GNNs win, 11 Takeaways.
- **Build:** [`deck_v2/make_figs.py`](deck_v2/make_figs.py) draws the slide figures. [`deck_v2/build_deck.py`](deck_v2/build_deck.py) builds the PPTX with python-pptx, renders the PDF and writes `preview/` PNGs. It prints any text overflow.

### Text
- Slide text and notes are written by hand in the .md files from the verified numbers.

---

## 📁 Files and how to rerun

<details>
<summary><b>📁 Commands</b></summary>

Python: `/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python` (PY below).

```bash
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

</details>

---

## ⚠️ Caveats

> **Read this before quoting numbers.**
> - Protein-aware A, B, E and protein-agnostic C, D are different protocols and are never pooled. The locked GNN was not evaluated on C or D.
> - E has no buffer: about 31% of E test sequences are within 2 edits of train, so its rise is not clean generalisation.
> - Fig 6 uses the `rel` architecture, not the locked recipe. Fig 7(a) is one seed. Fig 12 is validation and correlational.
> - 96.31% of B test folds are seen in training, so novel folds were not independently tested.
> - Replicate agreement depends on method (0.465 to 0.786) and is not an upper bound.
> - Deck v2 slide numbers were not re-checked line by line for this README; check the split label (VAL or TEST) on each slide before quoting.

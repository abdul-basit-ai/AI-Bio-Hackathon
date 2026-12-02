# MODEL/PRESENTATION

Presentation materials for the A51 hackathon (rscore prediction from RNA hairpin and protein PP7, MS2, Qb). All model numbers are read from the locked final evaluation in MODEL/RESULTS (TEST) or tagged VALIDATION. Audit verdict: PASS WITH LIMITATIONS.

| file | content |
|---|---|
| presentation_outline.md | 12-slide outline aligned with the four judging criteria and time budget |
| slide_content.md | bullets per slide with verified TEST numbers and CIs |
| speaker_notes.md | about one minute of notes per slide and backup facts |
| jury_questions_and_answers.md | 20 likely questions with evidence-based answers (test drop, ensemble selection, C/D, statistics, novel folds, E, Katz et al.) |
| one_page_summary.md | one-page team summary |
| figures/FIGURE_INDEX.md | all 12 figures, what each shows, split and metric labels, sources |
| figures/*.png, *.svg | figures at dpi 200 (copies also in MODEL/RESULTS/figures) |
| figures/scripts/ | plotting scripts (no test-set retraining; read CSVs only) |
| figures/data/ | numbers behind figures 2, 10, 11 |

## Regenerate figures

```
cd /home/ec2-user/SageMaker/finalRUN/MODEL/PRESENTATION/figures
PY=/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python
PYTHONPATH=scripts $PY scripts/make_test_figures.py
PYTHONPATH=scripts $PY scripts/fig01_problem_assay.py
PYTHONPATH=scripts $PY scripts/fig02_dataset_splits.py
PYTHONPATH=scripts $PY scripts/fig04_gnn_architecture.py
PYTHONPATH=scripts $PY scripts/fig10_replicate_agreement.py
PYTHONPATH=scripts $PY scripts/fig11_cross_assay_mismatch.py
```

make_test_figures.py writes figures 3, 6, 7, 8, 9, 12 and copies figure 5 from MODEL/INTERPRETABILITY/final/figures. Inputs: MODEL/RESULTS/{final_test_metrics, statistical_model_ci_test, statistical_uncertainty, val_test_gap}.csv and MODEL/INTERPRETABILITY results CSVs.

## S3

Archived with MODEL/COMMON/s3util.py to s3://interfacehack-a51-905180523122-us-west-2/finalRUN/MODEL/PRESENTATION/ and .../RESULTS/figures/ (upload verified by size).

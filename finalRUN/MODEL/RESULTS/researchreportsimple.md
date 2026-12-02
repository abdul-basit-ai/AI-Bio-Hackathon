# Simple report: what we trained on, what we predicted, what we held out

Written for teammates who have not seen the data splits. Sections 1 to 9 describe the validation results used for development (validation numbers are optimistic, because the same validation rows were used to stop training and to pick models). The final held-out TEST results were produced once, afterwards, with a locked set of models, and are in the new section 4B. When validation and test differ, trust the test numbers. The authoritative report is `FINAL_RESEARCH_REPORT.md`.

## 1. The data in plain words
- Each row is one experiment: a short RNA hairpin (14 to 27 letters) tested against one of three coat proteins (PP7, MS2 or Qb).
- 25,063 rows, 9,850 different RNAs, many RNAs measured against more than one protein.
- The number we predict is `rscore`: how strongly the RNA switches off a fluorescent reporter in the cell assay. It is not a binding strength and not a probability. Higher means more repression. About 6% of rows are strongly negative (below -50), which makes the numbers very skewed.
- Inputs: the RNA sequence, its folded shape (dot-bracket), its folding energy (mfe), how many letters differ from each protein's natural (wild-type) RNA, and which protein.

## 2. Why splits matter
If similar RNAs are in both training and evaluation, a model can look good just by memorising. So each split decides what the model never sees. We use the saved split files in `Splitdata/v1/`. They were frozen and never changed after being made. Each split has three parts:
- train: the model learns from these rows.
- val (validation): we measure and choose between models on these rows. This is where every number below comes from.
- test: kept closed. Not used so far.
Some rows are excluded on purpose, as a safety gap between train and val/test.

| Split | What we train on | What we predict (validation) | What this tests | Size (rows: train / val / test) |
|---|---|---|---|---|
| **B (main)** | RNAs from some "families" of similar sequences | RNAs that are at least 3 letters different from every training RNA | Does the model work on genuinely new RNA sequences? | 16,148 / 3,507 / 3,434 (1,974 excluded) |
| **A** | A random 70% of RNA sequences | Other RNA sequences (exact copies never shared, but near-copies can be) | Easiest check. Can leak through near-duplicates, so scores look high | 17,543 / 3,749 / 3,771 |
| **C** (3 versions) | Two proteins' data (for example MS2 and PP7) | In validation: new RNAs for those same two proteins. The third protein (for example Qb) is only in test | Held-out protein. Validation does not measure it | C_Qb: 14,131 / 2,388 / 7,995 |
| **D** (3 versions) | Two proteins, with RNAs far from the held-out ones | Same as C in validation. Test is a new protein with new RNA neighbourhoods | Hardest: new RNA and new protein together | D_Qb: 11,002 / 2,388 / 1,101 (10,572 excluded) |
| **E** | RNAs at most 8 letters from the wild type | RNAs exactly 9 letters away (test: 10 or more) | Can the model extrapolate to RNAs far from nature? | 19,369 / 1,656 / 4,038 |

Important: in C and D, the validation part only contains the proteins the model was trained on. So the C and D numbers in this report measure "new RNAs, familiar proteins", not "unseen protein". Only the test part would show unseen-protein behaviour, and we have not opened it. For a fair look at unseen proteins, we made a stand-in (section 5).

## 3. How to read the scores
- **Spearman**: how well the model puts the RNAs in the right order, from -1 to 1. 0 is guessing, 1 is perfect. This is our main number.
- **Macro Spearman**: Spearman worked out for each protein separately, then averaged. Fairer than a single pooled number, which also rewards telling the proteins apart.
- How good is good? Only 55 RNA-protein pairs were measured more than once (155 measurements). How well repeats agree depends on how you count: 0.47 (one random pair per group) to 0.89 (all pairs, dominated by a few groups with 6 to 8 repeats), with wide uncertainty. The audit fixed the numbers: first two measurements 0.66, random single pair 0.47, all pairs 0.79 (the 0.89 above was an unsymmetrised version), leave-one-out 0.64, from 55 groups, 155 measurements and only 24 distinct RNAs. Repeat agreement is an indicative reliability guide, not a hard limit.
- Differences below about 0.02 to 0.03 are noise (seeds, or "random starts", change results by that much).

## 4. Main result on validation: Split B (trained on one set of RNA families, predicted completely new ones)
Every row below is a VALIDATION number (optimistic): trained on the B train rows, scored on the B validation rows, macro Spearman. The test numbers are in section 4B. Seeds are repeat runs with a different random start.

| Model | In words | Macro Spearman |
|---|---|---|
| GNN (graph network), ensembles of 3 to 4 models | Reads the RNA as a graph of letters joined along the backbone and by base pairs, plus the protein name and fold energy | **0.465 to 0.470** |
| GNN, single model, 3 seeds (our chosen recipe) | Same, one model | **0.458** |
| Blend of all model families | Averages the different model types | 0.437 |
| Trees + ViennaRNA features | Tree models plus fold-prediction software features | 0.416 |
| CNN (small neural net on sequence and fold) | | 0.393 |
| Tree models (ExtraTrees and others) on hand-made features | Letter counts, fold shape, fold energy, distance to wild type | 0.38 to 0.40 |
| OmniBinder (big pretrained RNA-protein model), frozen | We use its internal features, trained only a small head | 0.323 |
| CORAL (pretrained RNA-protein model), partly retrained | | 0.30 to 0.31 |

What helped most: changing the target. Instead of raw `rscore`, we trained on each protein's rank (ranked, then mapped to a bell curve, using training rows only). This gave the GNN +0.045 and the tree models about +0.02, because the very negative outliers were distorting training.

## 4A. Our best model explained: the graph network (GNN)

**Main idea in one sentence.** A short RNA is a tiny molecule with a shape, so instead of reading it as a flat string of letters we read it as a graph: every letter is a node, neighbouring letters and base-paired letters are connected, and the network lets each letter "talk" to its neighbours before we predict the score.

**How it works, step by step**
```
RNA letters + predicted fold (dot-bracket)
        |
  1. Build a graph: one node per letter (A, C, G or U, plus its position)
     edges = backbone neighbours (letter i - letter i+1)
           + base pairs (letters paired in the fold)
        |
  2. Message passing, 4 rounds (GraphSAGE): each letter updates itself from
     itself + the average of its neighbours; so after 4 rounds each letter
     "knows" about letters up to 4 steps away along the backbone or across a pair
        |
  3. Pooling: average all letters into one vector (128 numbers) = summary of the RNA
        |
  4. Add: which protein (PP7, MS2 or Qb: a small learned label) + 5 plain numbers
     (fold energy, distance to the three natural RNAs, distance to this protein's natural RNA)
        |
  5. Small neural head (256 units) -> one number = predicted rscore
```
- Training target: for each protein we use the rank of each training rscore turned into a bell-curve value, then convert back to the original rscore scale at the end.
- Size is small: 128 numbers per letter, 4 residual layers with normalisation, dropout 0.2. Each run trains in about 1.5 minutes.
- Locked settings: `MODEL/GNN/LOCKED_CONFIG.md`.

**Why it works (what the experiments showed)**
1. **It sees the RNA in context.** Removing all edges (letters can no longer see neighbours) costs about 0.07 macro Spearman (one seed). The neighbour context along the backbone is the most important part.
2. **Base-pair edges help only a little.** Averaged over six designs the gain is about +0.005, and it is clearly positive only in some set-ups (up to about +0.03 when the protein label is added after pooling). We do not claim base pairs are a big win.
3. **The target trick matters.** Using each protein's ranks instead of the raw score added +0.03 to +0.045 macro Spearman (confidence interval of the 3-seed average 0.012 to 0.046). It improves ranking, mainly near the top of each protein's range. It does not improve absolute errors: RMSE and R squared got slightly worse. So it helps ordering, not exact values.
4. **Protein label and the 5 numbers.** The protein label shifts the level for each protein (the three proteins mostly agree on which RNAs are good). The 5 numbers added about +0.009.
5. **It beats simpler models.** Same data and target: GNN is above a CNN by +0.055 (interval 0.033 to 0.077) and above tree models by +0.064 (interval 0.041 to 0.088). It is above them in every seed.

**What we do not know**
- Why exactly neighbour context beats the CNN is an interpretation (the graph gives a better built-in sense of local stem and loop structure), not a proven cause.
- Different graph layer types (SAGE, GAT, relation-aware, GINE) are within noise of each other, so SAGE was picked by a small margin, not a significant win.
- Adding the pretrained OmniBinder or CORAL features to it made it worse, and the outside MS2 binding data did not help.
- The protein label cannot represent a protein the model has never seen. For a new protein we use a version without the label (about 0.35 macro Spearman in our stand-in test).
- Numbers in this section are validation results; see section 4B for test results.

## 4B. Final test results (held-out test rows, locked models, evaluated once)

How it was done: before looking at any test row, we froze the list of models, their settings, seeds and ensemble members (`final_evaluation_manifest.json`), and an independent audit checked that no test information leaked into training (verdict: pass with limitations). Then every model was scored on the test rows of each split. Nothing was changed after seeing the test numbers.

How to read the tables: macro Spearman is the main score (ranking quality inside each protein, averaged; 0 is guessing). Numbers after "+-" are the spread over three random starts (seeds). "CI" is a 95% range that reflects how much the score would move with a different sample of test RNAs. A score is "seed-averaged" when the three seeds' predictions are averaged, which is an ensemble and scores a little higher than a single model.

### Trained on / scored on (macro Spearman, test)

| Trained on | Scored on | Model | Seeds | Test score | 95% CI | Validation score (optimistic) |
|---|---|---|---|---|---|---|
| B train (new-neighbourhood split) | B test: new RNA neighbourhoods | locked GNN, single model | 3 (mean) | 0.397 +- 0.012 | per seed 0.384 to 0.409 | 0.458 |
| B train | B test | locked GNN, 3-seed ensemble | ensemble | 0.407 | 0.367 to 0.448 | 0.467 |
| B train | B test | 4 GNN architectures x 3 seeds, ensemble | ensemble | 0.418 | 0.378 to 0.458 | 0.470 |
| B train | B test | ExtraTrees (rank target) | 3 | 0.376 +- 0.002 | seed-averaged 0.335 to 0.421 | 0.402 |
| B train | B test | CNN | 3 | 0.315 +- 0.003 | seed-averaged 0.303 to 0.384 | 0.392 |
| B train | B test | ridge (simple baseline) | 1 | 0.343 | 0.301 to 0.384 | 0.366 |
| B train | B test | OmniBinder frozen | 3 | 0.286 +- 0.012 | seed-averaged 0.259 to 0.335 | 0.323 |
| B train | B test | CORAL partly retrained | 3 | 0.277 +- 0.007 | seed-averaged 0.247 to 0.332 | 0.306 |
| A train (random sites) | A test | locked GNN | 3 (mean) | 0.441 +- 0.005 | ensemble 0.411 to 0.487 | 0.473 |
| E train (near wild type) | E test (10 or more letters from wild type) | locked GNN | 3 (mean) | 0.392 +- 0.014 | ensemble 0.379 to 0.449 | 0.371 |
| two proteins | third protein, C folds (PP7 / MS2 / Qb held out) | GNN without protein name | 3 | 0.371 / 0.325 / 0.388 (mean 0.361) | seed-averaged 0.357 to 0.412, 0.316 to 0.368, 0.363 to 0.422 | not comparable |
| two proteins, new RNAs | third protein, D folds (hardest) | GNN without protein name | 3 | 0.271 / 0.362 / 0.337 (mean 0.323) | seed-averaged 0.217 to 0.343, 0.324 to 0.430, 0.287 to 0.406 | not comparable |

### Plain-language reading

- On the main split B our best single GNN scores 0.397 on the test rows and the best ensemble 0.418. The simple baseline gets 0.343 and the trees 0.376. So the GNN is better than the baselines, with the clearest gains over the CNN (+0.063, supported) and over the trees (+0.030, supported but small).
- The drop from validation to test is real. The locked GNN fell from 0.458 (validation) to 0.397 (test), and the ensemble from 0.470 to 0.418 (gap -0.052, 95% range -0.091 to -0.012). Why: we picked the recipe, stopped training and chose ensemble members using the validation rows, so validation flatters the models we picked most carefully. The simpler models fell by only about 0.02 to 0.03. This is the likely reason, but we did not run an experiment that isolates it.
- Split E went up instead (0.371 to 0.392). That rise cannot be told apart from noise, and E has no safety gap between its parts: about 31% of E test RNAs are within 2 letters of a training RNA, so E partly measures near-copies, not clean extrapolation.
- Held-out proteins (C and D): only models without the protein name can be used on a protein the model has never seen. They score 0.36 (C) and 0.32 (D) on average, clearly above guessing but below the familiar-protein scores. Their advantage over trees or a CNN is mostly not established. Their absolute errors are not meaningful (R2 is negative in half of the folds) because the score scale of a new protein cannot be known. In C, 80% of the test RNAs also appear in training with another protein, so C is not a clean new-protein test; D is stricter.
- Ranking is not the same as accuracy. Training on each protein's ranks improves how well the model orders RNAs (B: +0.024, supported; A: +0.019, supported; E: not supported) but does not reduce the size of the errors (RMSE and R2 are worse on E, slightly worse on A).
- Outside information did not help in what we tested. Adding CORAL features to the GNN made it worse on test (-0.067, supported). Adding OmniBinder features changed it by -0.012 (cannot be told from zero). The outside MS2 binding data changed trees by +0.005 (cannot be told from zero). This says nothing about outside information in general, only about these models and this data.
- Base-pair edges in the graph help a little on A (+0.020) and E (+0.047) but not on B (+0.002): a small, setting-dependent benefit.
- New RNA fold shapes were not tested: 96% of B test RNAs have a fold shape that also occurs in training.

### Caveats for the test numbers

Some validation rows of one split are test rows of another split, and the recipe was chosen on B validation, so no test set is completely independent of our choices. We compared 70 pairs of models, without correction for multiple comparisons. Ridge, CORAL (outside B) and one control model have a single seed.

## 5. Does outside information help? (the research question)
Short answer: not in what we tested. Each test was on split B validation unless noted.
- **Pretrained models (OmniBinder, CORAL):** worse than small models trained from scratch. Partly retraining them gave no real gain over keeping them frozen.
- **Pretrained features added to our best model:** made it worse in every seed (GNN 0.443 to 0.405 with OmniBinder, 0.348 with CORAL).
- **Pretrained features added to the tree models:** no gain (0.397 to 0.392 and 0.380 depending on size).
- **External measured data (Buenrostro 2014, MS2 binding for 129,248 RNAs):** no gain (0.404 versus 0.4085 without). Their RNAs are mostly near the wild type, ours mostly far from it. We removed every external RNA within 2 letters of anything in validation or test, so nothing was leaked.
- **ViennaRNA fold-prediction features:** tiny gain (+0.005), not significant.
- **Unseen-protein stand-in (not the real C or D test):** trained on two proteins' B train rows, scored on the third protein's B validation rows. A GNN without protein name scored 0.33 (PP7), 0.33 (MS2), 0.39 (Qb), about 80% of what a model trained on that protein itself gets. Adding OmniBinder protein features or amino-acid composition did not help.

## 6. Other splits: VALIDATION scores (our chosen GNN recipe, 3 seeds each, macro Spearman; optimistic, test scores are in section 4B)
| Split | Trained on | Predicted | Score |
|---|---|---|---|
| A | random 70% of sequences | other sequences | 0.473 |
| B | RNA families | new families | 0.458 |
| E | at most 8 letters from wild type | 9 letters away | 0.371 |
| D_PP7 / D_MS2 / D_Qb | the other two proteins | new RNAs, seen proteins (validation does not contain the held-out protein) | 0.422 / 0.467 / 0.451 |
| C_PP7 / C_MS2 / C_Qb | the other two proteins | new RNAs, seen proteins | 0.443 / 0.487 / 0.468 |
E is the hardest: models lose a lot when the RNA is far from the natural one.

## 7. What we learned about the biology (from the models, validation only)
- The three proteins like roughly the same RNA features (agreement 0.97 to 0.99). Protein identity mainly shifts the level.
- Stable folds (low fold energy) score higher. Letter content matters more than fold shape. Distance to wild type matters little.
- The models fail on the most stable folds and cannot order the very best RNAs (the top 10%). We tried weighting the loss towards the top, an extra top-binder head and a two-step model. Only the weighted loss helped a little with the top, and it cost 0.02 overall, so we did not adopt it.
- Using different network designs together (SAGE, GAT, relation-aware, GINE) did not give a measurable gain: all of them are within noise (confidence interval about 0.43 to 0.50).
- Different model types make the same mistakes, so blending them does not help.
- These are patterns, not proof of cause.

## 8. Caveats
- In split B validation, 98% of the RNAs fold into a shape that also appears in training. We therefore know the model handles new sequences, but we cannot say whether it handles new fold shapes (only 80 validation rows have one, too few to judge). A stricter split for this exists as an idea and needs your approval.
- Sections 1 to 9 are validation results; the test results are in section 4B.
- The same validation set was used to pick the best models and to report, so numbers are slightly optimistic.
- Some splits have one seed only. Repeat runs on B show about +/-0.01.
- C and D validation does not test unseen proteins (section 2).
- The replicate-agreement estimate comes from only 55 repeated pairs and depends on the method used.

## 9. Where things are
- Authoritative full report: `FINAL_RESEARCH_REPORT.md`; short version `EXECUTIVE_SUMMARY.md`; limitations `limitations.md`. Older draft: `RESEARCH_REPORT.md`. Numbers by model and split: `model_comparison.csv`, `best_models.md`. All findings: `scientific_findings.md`. Pictures: `figures/`.
- Split details: `Splitdata/v1/README.md`.
- Backup: `s3://interfacehack-a51-905180523122-us-west-2/finalRUN/MODEL/RESULTS/`.

# Can outside information improve function prediction under distribution shift?
**A51 hackathon, protein-RNA track** · PP7 / MS2 / Q-beta coat-protein hairpin assay (9,850 hairpins, 25,062 measurements)

> **Answer in one paragraph.** Yes, modestly, and precisely where the protein is new. The one piece of outside information that helps consistently is a
> **public crystal structure used as a template** (which wild-type nucleotides touch the protein): in the strongest data-only models it adds
> **+0.031 Spearman on a held-out protein and +0.021 on a held-out protein with unseen sequence neighbourhoods**, and about nothing (+0.003 to +0.005) when only the hairpins are new.
> A **pretrained protein-RNA contact transformer** (our own, frame-averaging, trained on 2,248 public PDB complexes) genuinely learns contacts on structures it has never seen
> (AUROC 0.82 on the three assay dimers, 0.85 on held-out PDB families) **but its frozen outputs do not improve rscore prediction**, and shuffled-structure, no-3D and even
> untrained-network controls are as good. We show *why*: it cannot see mutation effects at the contacting bases. Fine-tuned end to end, pretraining beats random initialisation
> only on unseen sequence neighbourhoods (+0.04). The best predictor is a **4-seed Katz-style CNN + boosting ensemble with the crystal template**; most of the gain of ensembling is seed variance
> (4 seeds alone: +0.04). A GNRPA design search optimises its surrogate well, but an independent judge only agrees when the search is anchored by the template prior.
> Negative results are reported with the same weight as positive ones.

![pipeline](figures/fig1_pipeline.png)

```mermaid
flowchart LR
  subgraph OUT[Outside information]
    PDB[Public PDB protein-RNA complexes<br/>1,761 entries -> 2,248 samples] --> CM[STAGE 1<br/>frame-averaging contact transformer<br/>4.7 M params]
    XT[Crystal templates<br/>2QUX, 1ZDI, 4L8H]
  end
  subgraph ASSAY[The assay]
    H[9,850 hairpins] --> RF[RhoFold+ 3D, single sequence]
    RF --> CM2[Frozen contact model<br/>maps, base head, node embeddings]
    CM --> CM2
    CM2 --> S2[STAGE 2 rscore predictors<br/>boosting, Katz CNN, ensemble, fine-tuning]
    XT --> S2
    BASE[Data-only baselines] -.paired twin.-> S2
  end
  S2 --> EV[4 OOD splits + paired bootstrap + controls]
  EV --> DES[Design: GNRPA search vs best-of-N<br/>judged by an independent model]
```

---

## 1. What is evaluated, and how (the out-of-distribution splits)

Hairpins in the library come in clusters of look-alikes (mutational neighbours), so a random split is badly leaky (it is shown only as a reference).
Every split below is defined by *what the test set has never seen*; test hairpins are at least 4 edits from every training hairpin where marked.

| id | regime | what is held out | gap to training |
|---|---|---|---|
| ref | `random` | random hairpins (all three proteins in training) | none (leaky reference) |
| **A** | `newseq` | whole clusters of look-alike hairpins (leader clusters, radius 9 edits) | training hairpins within 3 edits of any test hairpin are removed, so every test hairpin is >= 4 edits away (3 shuffles x 5 folds) |
| **B** | `newshape` | whole **design classes** (the organisers' mutation logics: loop / bulge / stem variants), 15 folds | same 3-edit gap |
| **C** | `lopo` | one **protein** (train on two, test on the third) | none (hairpins may repeat across proteins) |
| **D** | `lopo_strict` | a new protein **and** new neighbourhoods at once (hardest) | same 3-edit gap |

Metrics: Spearman with rscore (headline), AUROC for binder (> 3.5), enrichment of binders in the top 10%. Confidence intervals come from a **bootstrap over
the held-out clusters / classes** (not over rows), and every comparison is a **paired difference** against the model's own twin without the feature.
Contact model: proteins split by 30%-identity clusters (mmseqs2); the 17 PDB chains homologous to PP7/MS2/Q-beta were removed from training
and kept as a separate "coat complexes" validation set.

## 2. The contact transformer (stage 1)

Own implementation inspired by the FAFormer idea (no code or weights from its authors): per molecule, PCA **frame averaging** with the 4 *proper* rotations
(chirality is preserved), attention logits get an **invariant pair bias** (distance RBFs, angles of 4 orientation vectors per node, sequence offset),
then cross-attention between protein and RNA **without any docking pose**, then a pair head for contacts at 6 Å and 4.5 Å (variant `main4` adds base-contact and backbone-contact heads).
Rotation invariance verified numerically (max change in logits 2e-7, mirror images differ by 1000x more, `scripts/test_invariance.py`). ESM-2 embeddings are optional inputs.

![contact validation](figures/fig2_contact_validation.png)

| AUROC (6 Å contact) | held-out PDB val | held-out PDB test | coat-protein complexes | 3 assay dimers |
|---|---|---|---|---|
| untrained network | 0.46 | 0.46 | 0.37 | 0.36 |
| no 3D input (same net) | 0.79 | 0.77 | 0.62 | 0.68 |
| no ESM embeddings | 0.85 | 0.83 | 0.81 | 0.85 |
| **main** | **0.86** | **0.85** | 0.79 | 0.82 |
| main4 (+ base head) | 0.86 | 0.85 | 0.85 | 0.83 |

3D geometry is what gives the model its power, and it generalises to the coat proteins it never saw. Absolute precision is modest (AUPRC about 7 times chance) and it resolves *which protein
surface* touches RNA much better than *which nucleotide* a residue touches. ESM is not needed (and slightly hurts on the coat set).

## 3. Does outside information help rscore prediction? (stage 2)

![ladder](figures/fig3_ladder.png)

Rungs of an "outside information ladder", each added to a data-only model and compared with its own twin (paired):

| rung | what it is | verdict |
|---|---|---|
| **crystal template** | wild-type nucleotides in contact with the protein in the public structure; per variant: how much of the contacting sequence is kept | **helps most when the protein is new.** Boosting: +0.014 A, +0.006 B, +0.017 C, +0.017 D (all CIs above 0). Best (seed-averaged) ensemble: **+0.005 A, +0.003 B (n.s.), +0.031 C, +0.021 D**. Per protein: PP7 +0.045 and Q-beta +0.046 on a held-out protein, MS2 +0.003 (no gain); Q-beta loses 0.009 on new design classes |
| folding physics | ViennaRNA energies and pairing features | no gain |
| RhoFold embedding | internal single representation of the hairpin | no gain except a small one for new protein + neighbourhoods |
| explicit 3D geometry | compactness, stem bend, loop width of the RhoFold model | slightly harmful |
| **frozen contact model** | contact summaries, contact at the crystal base-contact sites, base-readout head | **no gain; controls (shuffled structures, no 3D, untrained network) are as good** |
| fine-tuned contact model | whole transformer trained end to end on rscore, pretrained vs random init (1 seed) | beats the same net from scratch by **+0.039** [0.013, 0.053] on A, but only +0.005 (n.s.) on B and +0.002 on C; below the Katz-style CNN everywhere |

### Headline accuracy (macro-average Spearman, 95% CI)

| model | random (leaky ref.) | A new neighbourhoods | B new design classes | C new protein | D new protein + neighbourhoods |
|---|---|---|---|---|---|
| distance to wild type | 0.002 [-0.01, 0.01] | 0.002 [-0.02, 0.03] | 0.002 [-0.03, 0.03] | 0.002 [-0.01, 0.01] | 0.002 [-0.03, 0.03] |
| k-mer boosting | 0.390 [0.38, 0.40] | 0.287 [0.26, 0.30] | 0.247 [0.22, 0.26] | 0.340 [0.33, 0.35] | 0.261 [0.23, 0.29] |
| k-mer boosting + crystal template | 0.396 [0.38, 0.41] | 0.302 [0.27, 0.32] | 0.253 [0.22, 0.27] | 0.357 [0.35, 0.37] | 0.278 [0.25, 0.30] |
| Katz-style CNN | 0.404 [0.39, 0.42] | 0.313 [0.27, 0.33] | 0.267 [0.23, 0.29] | 0.352 [0.34, 0.36] | 0.288 [0.25, 0.32] |
| Katz-style CNN + crystal template | 0.400 [0.39, 0.41] | 0.307 [0.27, 0.33] | 0.278 [0.23, 0.30] | 0.373 [0.36, 0.38] | 0.292 [0.25, 0.32] |
| Katz-style CNN, mean of 4 seeds | - | 0.352 [0.31, 0.37] | 0.308 [0.26, 0.33] | 0.371 [0.36, 0.38] | 0.322 [0.28, 0.35] |
| Katz-style CNN + crystal template, 4 seeds | - | 0.350 [0.31, 0.37] | 0.309 [0.26, 0.34] | 0.401 [0.39, 0.41] | 0.336 [0.29, 0.36] |
| ensemble: 4-seed CNN + boosting (data only) | - | 0.363 [0.32, 0.38] | 0.324 [0.28, 0.35] | 0.369 [0.36, 0.38] | 0.321 [0.28, 0.35] |
| ensemble: 4-seed CNN + boosting + crystal template | - | 0.368 [0.33, 0.39] | 0.327 [0.28, 0.35] | 0.400 [0.39, 0.41] | 0.342 [0.30, 0.37] |
| k-mer boosting + frozen contact model | 0.385 [0.37, 0.40] | 0.290 [0.27, 0.30] | 0.245 [0.22, 0.26] | 0.325 [0.31, 0.34] | 0.261 [0.23, 0.29] |
| fine-tuned pretrained contact model | - | 0.275 [0.21, 0.31] | 0.246 [0.20, 0.27] | 0.313 [0.30, 0.32] | - |
| same net from scratch | - | 0.236 [0.19, 0.27] | 0.241 [0.20, 0.26] | 0.311 [0.30, 0.32] | - |

(fine-tuning rows use only the first of the 3 shuffles for regimes A and B, so they are compared with their own twins in `metrics_finetune.csv`)

Notes. (i) The distance-to-wild-type rule has no predictive power across the library (0.002), although it matters among the closest variants (Spearman 0.42 within 1 edit).
(ii) **Seed averaging is the cheap strong baseline:** four seeds of the same Katz-style CNN are +0.039 (A), +0.040 (B), +0.018 (C), +0.034 (D) better than one seed, which is as much as adding boosting
(a 1-seed CNN + boosting ensemble scored 0.350 on A; 4 seeds alone 0.352). Any claim about outside information has to be made against that, so every template comparison above is paired against the
equally seed-averaged twin.
(iii) The template matters more the more the *protein* is new: +0.031 [0.024, 0.038] on a held-out protein, +0.021 [0.010, 0.032] on a held-out protein with new neighbourhoods, versus +0.005 [0.000, 0.008] on new neighbourhoods
and +0.003 [-0.003, 0.007] on new design classes (paired against the same ensemble without it).

### Per protein, how stable?

| regime | PP7 Spearman | MS2 Spearman | Q$\beta$ Spearman | PP7 AUROC | MS2 AUROC | Q$\beta$ AUROC |
|---|---|---|---|---|---|---|
| A new neighbourhoods | 0.405 [0.34, 0.44] | 0.328 [0.28, 0.37] | 0.371 [0.31, 0.41] | 0.671 [0.64, 0.69] | 0.555 [0.52, 0.60] | 0.573 [0.55, 0.59] |
| B new design classes | 0.381 [0.29, 0.44] | 0.280 [0.23, 0.32] | 0.322 [0.23, 0.37] | 0.676 [0.63, 0.71] | 0.521 [0.50, 0.54] | 0.544 [0.51, 0.57] |
| C new protein | 0.430 [0.41, 0.45] | 0.349 [0.33, 0.37] | 0.421 [0.40, 0.44] | 0.637 [0.62, 0.65] | 0.418 [0.40, 0.44] | 0.584 [0.57, 0.60] |
| D new protein + neighbourhoods | 0.384 [0.30, 0.44] | 0.304 [0.24, 0.37] | 0.336 [0.27, 0.39] | 0.633 [0.60, 0.66] | 0.435 [0.41, 0.46] | 0.553 [0.53, 0.58] |

**Spearman is stable across proteins (0.28 to 0.43), but "who binds" is not.** On a held-out MS2 the model ranks the bulk well yet scores *binders* below chance (AUROC 0.42):
what transfers is the shape of the loss landscape, not the identity of the strongest binders of a protein it has never seen. PP7 is the easiest.

![distance](figures/fig4_distance.png)

### Why does the contact model not transfer? (mechanism check, `scripts/16_mechanism.py`)

Among variants within 1 / 3 / 6 edits of a wild-type site, Spearman of each feature with rscore:

| feature | ≤1 edit | ≤3 edits | ≤6 edits |
|---|---|---|---|
| edit distance to wild type | 0.42 | 0.05 | -0.02 |
| crystal template: base-contact identity kept | 0.19 | 0.20 | 0.17 |
| contact model: contact at crystal base-contact sites vs wild type | -0.02 | -0.08 | -0.09 |
| contact model: base-readout head at crystal sites | 0.07 | 0.03 | -0.02 |
| contact model: total predicted contact | -0.10 | -0.05 | -0.01 |

![mechanism](figures/fig6_mechanism.png)

A network trained on one-structure-per-complex data predicts *where a nucleotide could touch*, not *whether a point mutation destroys the contact*. The template carries exactly that missing piece, because it is anchored to the
wild type. This is also why the untrained-network control (+0.023 on A) shows the contact-feature gains on A are not evidence of learned contact knowledge.

## 4. Design stretch: GNRPA over hairpins

Fixed anatomy (stem / bulge / loop pattern of each protein's wild-type site), nucleotides chosen by nested rollout policy adaptation (GNRPA core copied and simplified from the author's earlier `montparnasse` project),
objective = predicted specificity (target minus best other protein) minus 3 per base pair by which the sequence's minimum-free-energy fold differs from the intended hairpin (all designs fold correctly). Equal budget
of 3,000 evaluations for best-of-N random sampling. The search model (A) is trained on one half of the library, the **independent judge (B) is a Katz-style CNN trained on the disjoint other half**
(look-alike clusters kept together). 8 searches per method and protein.

![design](figures/fig5_design.png)

* GNRPA beats best-of-N on what it optimises (model A, +1.3 to +3.3 units, much more with the template prior) but **not on the independent judge** for PP7 and Q-beta: the classic *optimising the surrogate* effect.
  A trust region (stay within 3 edits of the training hairpins) does not fix it.
* **Only anchoring the search with the crystal-template prior on MS2 gives a consistent gain** under the judge (+1.16 units, 8 of 8 searches better than random).
* Designs are near the measured library (on average 2 to 8 edits from the nearest measured hairpin), so none is a fantasy sequence, and none is a claim about the real assay: it would need wet-lab validation.

## 5. Take-aways

1. Outside information helps **as a prior on where the protein reads the RNA** (public template), and the gain appears **when the protein is new** (+0.03), not when only the hairpins are new.
2. A pretrained 3D contact model **learns contacts but not mutation effects**; this explains the null transfer, and the controls (shuffled structure, no 3D, untrained network) show it is null.
3. Pretraining helps **end-to-end fine-tuning only on new sequence neighbourhoods** (+0.04), not on new design classes or new proteins.
4. Seed-averaged data-only models are a strong baseline that outside information must beat; the template does, on new proteins.
5. In design, **surrogate gains do not imply real gains**; prior knowledge from the structure is what makes the search trustworthy.

### Limitations
Contact labels come from the asymmetric unit of public crystal structures (no crystal-contact symmetry mates); hairpin 3D comes from single-sequence RhoFold+ (mean pLDDT 0.72, so 3D is approximate);
fine-tuning was run with one seed and fewer shuffles than the baselines (stated in the tables); the design judge is another model, not an experiment.

## 6. Folder map

```
README.md  THIRD_PARTY.md  requirements.txt  LOG.md (chronological notes, including dead ends)
figures/   fig1..fig6 (presentation-ready) + scripts/2x_fig_*.py that rebuild them from results/tables
notebooks/exploration.ipynb  executed walkthrough of the assay, the splits and every result
src/a51ood/  geom (structure -> nodes), model (frame-averaging transformer), dataset, assay (splits, metrics), baselines (GBM, Katz CNN),
             outside (template, physics, geometry features), transfer / finetune, gnrpa + design, evalu (paired bootstrap)
scripts/   00 fetch PDB, 00b fold hairpins (RhoFold), 01-03 PDB samples + split + ESM, 04 assay inputs, 05 train contact model,
           06 run rscore models on every split, 07-08, 13 outside features, 09 evaluate, 10 contact validation, 14 design, 15 fine-tune,
           16 mechanism, 17 ensembles, 2x figures, 30 notebook
runs/contact/  trained contact models (main.pt, main4.pt) + training curves (*_results.json)
results/tables/  every metric and paired delta (csv);  contact_validation.json;  design/ and design_trust/ (all designed sequences)
```
Large data (`data/`, 5.5 GB: raw mmCIFs, ESM embeddings, feature caches), the hackathon files and out-of-fold predictions are not committed.

## 7. Reproduce

```bash
python -m venv --system-site-packages .venv && .venv/bin/pip install -r requirements.txt          # + RhoFold+ repo and mmseqs2, see requirements.txt
python scripts/00_fetch_pdb.py data/raw_pdb                      # RCSB search + download (public only)
python scripts/01_parse_pdb.py data/raw_pdb/raw data/pdb_samples && python scripts/02_split_pdb.py data && python scripts/03_esm_embed.py data
python scripts/00b_fold_hairpins_rhofold.py master.csv data/fold_all --shard 0 --nshards 1      # single-sequence RhoFold+ models (GPU, ~2 h)
python scripts/04_prepare_assay.py data data/fold_all <organisers' interactions.csv>              # place the hackathon RBPs.csv + PDB dimers under data/assay
python scripts/05_train_contact.py --data data --out runs/contact --name main --epochs 60         # about an hour on one GPU; --n_out 4 for main4
python scripts/10_contact_validation.py data results/contact_validation.json runs/contact/main.pt
python scripts/07_outside_features.py data data/fold_all data/cache/outside.npz && python scripts/08_contact_features.py data runs/contact/main.pt data/cache/cf_main_v1.npz
python scripts/06_run_models.py data results/oof --models gbm_seq,gbm_seq@tmpl,katz,katz#tmpl --features tmpl=data/cache/outside.npz:tmpl --regimes newseq,newshape,lopo,lopo_strict
python scripts/17_ensembles.py data results/oof results/oof_ens ens_tmpl=katz#tmpl+gbm_seq@tmpl ens_data=katz+gbm_seq
python scripts/09_evaluate.py data results/oof,results/oof_ens results/tables --models ... --pairs ens_tmpl:ens_data,...
python scripts/14_design.py data results/design --budget 3000 --seeds 8
python scripts/30_build_notebook.py
```
Random seeds are fixed in the splitters (`src/a51ood/assay.py`); results vary in the third decimal between GPU runs of the contact model.

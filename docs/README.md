# A51 Hackathon dataset

This folder holds the hackathon problem statement and judging criteria (PDFs) and this description of the provided dataset.

Protein-RNA binding measured in living *E. coli*, from Katz et al., *Nature Communications*
**12**:1576 (2021), CC BY 4.0. The problem statement gives the short version; this file has the rest.

## Files

| file | rows | what it is |
|---|---|---|
| `interactions.csv` | 25,063 | 9,850 designed hairpins against 3 coat proteins, one spacer context |
| `RBPs.csv` | 3 | the three coat proteins: amino-acid and nucleotide sequence, source phage, wild-type site |

Join on the protein name: `interactions.rbp` to `RBPs.name` (`PP7`, `MS2`, `Qb`).

## Columns

| column | type | notes |
|---|---|---|
| `aptamer_id` | string | 9,851 distinct; the stable key for an RNA site |
| `variant_id` | string | 9,896 distinct; the original library design identifier |
| `rbp` | enum | `PP7` (8,542 rows), `MS2` (8,526), `Qb` (7,995) |
| `aptamer_rna` | string | the RNA site, 9,850 distinct sequences, 14 to 27 nt, RNA alphabet |
| `prefix` | string | constant `C`, the spacer; see below |
| `suffix` | string | `T` (15,283), empty (8,188), `CT` (1,592) |
| `position` | string | constant `d1`; redundant with `prefix` |
| `design_class` | string | 48 values, how the variant was designed; see below |
| `site_length` | int | 14 to 27, length of `aptamer_rna` |
| `structure` | string | dot-bracket secondary structure, 388 distinct |
| `mfe` | float | minimum free energy of that fold, −15.40 to 0.00 |
| `edit_dist_pp7` | int | edit distance to the PP7 wild-type site, 0 to 20 |
| `edit_dist_ms2` | int | edit distance to the MS2 wild-type site, 0 to 18 |
| `edit_dist_qb` | int | edit distance to the Qβ wild-type site, 0 to 18 |
| `replicate_group` | string | non-empty on 155 rows in 55 groups; rows sharing a value are repeat measurements |
| `rscore` | float | **the label.** −249.02 to 42.74, median −0.86 |

## What `rscore` is

Each aptamer sits one base past the start codon of an mCherry reporter, inside the ribosomal
initiation region, and the coat protein is induced separately as an RBP-GFP fusion. A strong site
drops mCherry by ten to a hundred fold.

Each library was grown at six inducer concentrations and sorted into eight mCherry bins. `rscore` is a
log-likelihood ratio of the variant's dose-response summary: the regression slope, the R² and the
standard deviation over the three highest induction bins. That summary is scored under a
positive-control Gaussian against a negative-control Gaussian. The published binder threshold is
**3.5**, the positive-control mean minus one standard deviation. This file clears it for **987 PP7,
683 MS2 and 1,404 Qβ** sites.

So `rscore` measures repression in a living cell, and affinity only through it. Expression, folding
and ribosome accessibility all feed into the same number. It is unbounded below: a very negative value
means the reporter went *up* with induction, not that binding was weak.

## Biological background

MS2, Qβ and PP7 are single-stranded RNA bacteriophages, the first two of *E. coli* and the third of
*Pseudomonas*. In each one the coat protein binds a single hairpin in its own genome and shuts off
translation of the replicase gene behind it. The assay is that native repression moved into a reporter.

An aptamer here is a hairpin with four parts: a **lower stem**, a **bulge**, an **upper stem** and a
**loop**. Specificity comes from structural elements formed by specific sequence motifs, not from a
linear motif. The three proteins read that anatomy differently, which is the concrete reason a model
fitted to one has no automatic claim on another:

| | upper stem | loop | bulge |
|---|---|---|---|
| **PCP** (PP7) | 4 bp or more | 5-8 nt, some sequence specificity | weak dependence; tolerates no bulge or a 2 nt bulge |
| **MCP** (MS2) | 2 bp | 4-5 nt, conserved sequence signature | required, separating the two stems; negligible tolerance for none |
| **QCP** (Qβ) | between the two | | tolerates some deviation, much less than PCP |

They are also **not mutually orthogonal**: QCP has measurable affinity for the MS2 wild-type site, and
MCP binds the Qβ wild-type site. Orthogonality is a property to be designed for.

The same grip is how RNA is watched inside a living cell, and the usual construct is a tandem array of
identical copies. The screen exists to supply enough distinct aptamers, of known strength and known
specificity, to build such an array without repeating a sequence.

## Design classes

48 values, read as `<family>_<how it was made>`. Families: `pp7_` (9,058 rows), `qb_` (8,103),
`ms2_` (7,880), `Control` (22). Within a family:

- `_wt` — the wild-type site itself
- `_pre_*` / `_NOTpre_*` — mutations at positions previously shown to matter for binding, or not
- `_Stem_notGC` / `_Stem_preGC` / `_Stem_change` / `_Stem_NOTchange` — stem mutations, pairing broken or preserved
- `_loopLong_*` / `_loopShort_*` — loop length altered
- `_changeBulge`, `_delEach` — bulge mutations, single deletions
- `_combs` — combinations of the above, the bulk of the library
- `_SingleSig`, `_Loop` — single significant-position and loop-sequence variants
- `ms2_LitGreenleaf`, `ms2_LitSinger`, `pp7_LitPeabody` — sites taken from the literature

`design_class` is a strong feature and a strong leak. Variants in one class are near-identical to each
other, so a random split spreads a class across train and test.

## One spacer context

The original screen placed every aptamer at two offsets from the start codon: one base (`prefix` `C`,
`position` `d1`) and two bases (`GC`, `d2`). They behave like two different assays.

| comparison | r |
|---|---|
| same aptamer, same protein, one base against two | **0.08** |
| repeat measurements within one context | **0.76** |
| among aptamers binding in either context, one base against two | **negative** (−0.14 PP7, −0.30 MS2, −0.17 Qβ) |

The two contexts share 0.086 of their variance, so a model trained on the pooled data without being
told the offset is capped near r = 0.29. Only the one-base context is distributed here, chosen for
holding 20% more binders overall and 50% more MS2 binders, the scarcest class. The two-base context is
a separate assay and is not part of this challenge.

## The noise floor and the ceiling

The 55 `replicate_group` sets are the only repeat measurements, and they are complete: every
(aptamer, protein) pair appearing more than once carries a group label. Repeat pairs agree at
**ρ = 0.757** (clipped to [−20, 50]; raw 0.636), 95% CI 0.616 to 0.851. By the usual attenuation
argument, a model predicting the true underlying value perfectly would still correlate with a single
noisy measurement at only √ρ ≈ **0.87**. So read the ceiling as 0.8 to 0.9, where the published models
reached about 0.5.

The noise is heteroscedastic: within-group standard deviation has a median of 3.36 and a maximum of
51.86. **11 of the 55 repeat pairs (20%) disagree on the binder call** at the 3.5 threshold. Treat a
single `rscore` near the threshold as unresolved.

## Splits

Each aptamer is measured against up to three proteins, so 97% of rows share their `aptamer_rna` with
another row. Split by `aptamer_id`, by sequence cluster, by `design_class`, or by distance from the
wild type, and say which. Edit distance to the wild type a variant was designed from: median 7, mean
6.8, maximum 18. Only 18% of rows are within 4 mutations of any wild type, so holding out the outer
shell is a real generalisation test.

## Changes from the published release

1. **`ddg` removed.** It was an exact per-protein affine function of `rscore` on the top 1,870 rows by
   `rscore`, with a maximum residual of ~1e-15. Both its value and its presence leaked the label.
2. **One spacer context kept and the other dropped**, instead of pooling them. See above.
3. **74 rows with a malformed spacer annotation dropped** (blank `prefix`, blank `position`, or
   `position == 'd3'`).
4. **The MS2 wild-type site in `RBPs.csv` corrected** to `ACAUGAGGAUUACCCAUGU`, the natural operator
   and the sequence `edit_dist_ms2` is anchored on. The published file listed the higher-affinity
   C-variant `ACAUGAGGAUCACCCAUGU`, which stays in the library at edit distance 1 under
   `design_class = ms2_LitGreenleaf`. The two differ at one unpaired position, so the declared
   structure is unchanged. PP7 and Qβ already agreed.

Both files are reproduced from the original release by `prepare_dataset.py`, which then checks that
each protein's declared wild type is the sequence at edit distance 0.

## Known issues

- **48 `aptamer_id` values carry more than one `variant_id`**, and there are 9,851 `aptamer_id` values
  for 9,850 distinct sequences. Key on `aptamer_id` unless you mean to merge by sequence.
- `prefix` and `position` are constant and kept only for traceability.
- The wild-type sites vary widely across their own repeats. The MS2 wild type spans `rscore` 5.08 to
  36.01 over six measurements; the Qβ wild type spans −6.00 to 2.85 and straddles the threshold.

## Citation and licence

Katz, N. et al. Overcoming the design, build, test bottleneck for synthesis of nonrepetitive
protein-RNA cassettes. *Nature Communications* **12**, 1576 (2021). CC BY 4.0.
Raw reads: SRA `SRP301887`. Original analysis: `github.com/OrensteinLab/SynRBPbind`, Zenodo
`10.5281/zenodo.4421793`.

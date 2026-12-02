# Crystal-template features: add them to your GNN and test

## What this is
11 numbers per (hairpin, protein) that say **how much of the real crystal contact surface a variant keeps**.
Source: the public crystal complexes PP7 2QUX, MS2 1ZDI, Qb 4L8H (in `crystal/`). For each wild-type nucleotide we counted protein heavy atoms within 4.5 A of its base atoms and of its backbone atoms. Each library hairpin is aligned to its protein's wild-type site and scored against that map.

**No label is used** (only sequence, dot-bracket, protein name, crystal files), so the features are safe to compute for val and test rows.

| file | what |
|---|---|
| `template_features.csv` | the 11 features for our 25,062 rows, keys `variant_id`, `aptamer_id`, `protein` |
| `make_template_features.py` | recomputes them for ANY table (needs numpy, pandas, scipy, gemmi, rapidfuzz); verified to give identical numbers |
| `crystal/`, `wild_types.csv` | the 3 crystal files and the 3 wild-type sites it needs |

Recompute on your own table (columns: sequence, dot-bracket structure, protein in {PP7, MS2, Qb}):
```bash
python make_template_features.py YOUR_TABLE.csv OUT.csv --seq_col aptamer_rna --struct_col structure --prot_col protein
```
Merge on `variant_id` (or on the same table row order). Your report says 25,063 rows and ours has 25,062: recompute on your own table rather than merging if a key is missing.

## The 11 features (`tmpl_*`)
`base_id_w` base-contact-weighted identity to wild type | `bb_kept_w` backbone contacts that still have a nucleotide | `n_sub_base` / `n_del_base` substitutions / deletions at base-contacting positions | `strong_kept` / `strong_lost` of the 6 strongest contacts | `n_insert` insertions | `n_changed_span` changed positions inside the contact span | `pair_state_w` pairing state agrees at contacting positions | `transversion_w` weighted purine<->pyrimidine swaps | `len_diff` length difference.

## What to do
1. Concatenate the 11 numbers to the "5 plain numbers" block before the head (standardise with **training rows only**, per protein).
2. Train the **twin pair** with identical recipe and seeds: GNN with vs without the 11 features. At least 3 seeds each, 5 if cheap.
3. Report macro Spearman per seed for both, and the **paired difference** (with vs without) with an interval from a bootstrap over RNA families, not rows.
4. Where to look, in this order:
   - the **unseen-protein** setting (train on two proteins, score the third; your GNN has no protein label here, so these features are the only protein-specific input);
   - split B (new RNA families).
5. **Decide before looking**: use all 11 features, no feature selection, no tuning on test. Run val to check it works, then open the test **once** and report whatever comes out, including a null result.

## What we found (so you know what to expect)
Paired against the same model without them, seed-averaged ensemble, macro Spearman:

| test | gain |
|---|---|
| held-out protein | **+0.031** |
| held-out protein and new neighbourhoods | **+0.021** |
| new sequence neighbourhoods | +0.005 |
| new design classes | +0.003 (n.s.) |

On a held-out protein the gain was large for PP7 (+0.045) and Qb (+0.046) and absent for MS2 (+0.003). It helps most when the protein is new and almost nothing when only the hairpins are new.

Two cautions:
- Your 5 numbers already include distances to the wild types, which overlaps with part of this; the gain may be smaller for you.
- Do **not** feed per-position contact weights as extra node features: when we gave the CNN the weights at every position it got worse (-0.015 to -0.025). The 11 summary numbers worked, the position-level version did not.

Send back: per-seed macro Spearman with and without, for each setting, and the paired difference with its interval.

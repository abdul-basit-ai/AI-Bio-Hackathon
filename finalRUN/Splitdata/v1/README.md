# A51 benchmark splits, version v1 (frozen 2026-12-01)

Splits are made from the two raw hackathon files in `finalRUN/rawdata/`, which were not modified. Seed 42.

| file | sha256 |
|---|---|
| `interactions.csv` | `966779257b538aef9f8f114bc660fb66cc0e11d96b560702eb4e6aee6e1e9ed7` |
| `RBPs.csv` | `1604fed7f3610fa213c781a9eb6217e186c0565f1e5d4ae9b73a43d599881c4f` |

These splits are frozen. Training code must read the manifests and never regenerate them. `make_splits.py` refuses to overwrite this folder unless `--force` is given, and `--force` needs explicit approval from the project owner.

## Reproduce and validate

```bash
cd finalRUN/code/splitting
./run_all.sh /tmp/a51_rebuild
../../.venv/bin/python validate.py
../../.venv/bin/python -m pytest -q tests
```

- `./run_all.sh /tmp/a51_rebuild` rebuilds everything elsewhere, for comparison.
- `validate.py` runs 166 leakage and integrity checks on the frozen splits.
- The pytest suite (8 tests) checks four things:
  - the frozen splits pass every check;
  - a fresh rebuild is byte-identical;
  - the validator catches each of five deliberately planted leaks;
  - the frozen folder cannot be overwritten.

The environment is `finalRUN/.venv`, with exact versions in `code/splitting/requirements.lock.txt`. A full rebuild takes about 3.5 minutes on 4 CPUs.

## Folder contents

| path | content |
|---|---|
| `manifests/<protocol>.csv` | One row per raw measurement (all 25,063 rows) in every manifest. Columns: `protocol`, `fold`, `row_id` (0-based row of `interactions.csv`), `sequence_id`, `aptamer_id`, `variant_id`, `protein_id`, `replicate_group`, `cluster_id` (≤1-edit neighbourhood), `community_id`, `partition` (`train`/`val`/`test`/`excluded`), `exclusion_reason`. There is no label column; join `rscore` on `row_id`. |
| `sequence_table.csv` | One row per unique RNA, with its descriptors and its partition in every protocol. |
| `split_config.json` | Fingerprints, seed, every parameter, and the sha256 of every manifest. |
| `stats/` | Dataset audit, cluster-threshold scan, partition sizes, family balance, distance to training, comparison with previous splits, the Split B parameter scan, and validation results. |
| `figures/` | PNG figures for slides (`fig01` to `fig07`). |

## Dataset audit (`stats/dataset_audit.json`)

- **Size:** 25,063 measurements: PP7 8,542, MS2 8,526, Qβ 7,995. These cover 9,850 unique RNA sequences, 14 to 27 nt, and 24,963 unique RNA–protein pairs.
- **Repeats:** 55 pairs were measured more than once (155 rows). All of them carry a `replicate_group`, and they come from only 24 distinct sequences.
- **Identifiers:** one sequence has two `aptamer_id`s. 24 `aptamer_id`s have several `variant_id`s, and one `variant_id` spans two `aptamer_id`s, but no `aptamer_id` or `variant_id` maps to two different sequences. **The grouping key is therefore the exact `aptamer_rna` string.** Seven sequences appear under more than one design family; they are assigned their most common family.
- **Shared RNAs:** 97.0% of rows share their RNA with another row, because the same RNA is measured against up to three proteins.
- **Wild-type distance:** edit distance to the wild type a variant was designed from has median 7, mean 6.8, maximum 18.
- **The library is dense:** 29% of sequences have another sequence within 1 edit, and 72.5% within 2 (`fig04`).

## Why the neighbourhood unit is ≤1 edit, not ≤2

| threshold | clusters | largest cluster | share of library in the two largest |
|---|---|---|---|
| ≤1 edit | 7,685 | 252 | 4% |
| ≤2 edits | 2,972 | 4,135 | **64%** |
| ≤3 edits | 1,447 | 8,225 | 84% |

Single-linkage clusters at ≤2 edits chain together into two giant components:
- one of 4,135 sequences, mixing MS2 and PP7 designs;
- one of 2,169 sequences, almost all Qβ designs.

Keeping those whole forces both into train. Validation and test would then be built only from isolated sequences, which sit further from the wild type on average (8.1 edits against 6.0). That would make the neighbourhood benchmark a hidden distance-shift benchmark.

So the unit that is never broken is the ≤1-edit cluster. The ≥3-edit separation between partitions is then enforced by removing boundary sequences, in the style of GraphPart. GraphPart and DataSAIL themselves were not used: both need their own similarity back ends, and exact all-pairs Levenshtein over 9,850 sequences takes only about 2 seconds.

## The five protocols

| protocol | question | train / val / test / excluded (rows) | key guarantee |
|---|---|---|---|
| **A** RNA site | unseen exact sequences | 70.0 / 15.0 / 15.0 / 0% | no sequence, `aptamer_id`, `variant_id`, replicate group or pair crosses partitions |
| **B** RNA neighbourhood (**primary**) | unseen sequence neighbourhoods | 64.4 / 14.0 / 13.7 / 7.9% | as A, plus every val/test sequence is ≥3 edits from every sequence in any other partition; no ≤1-edit cluster is split |
| **C** leave one protein out (3 folds) | unseen protein, seen RNAs | about 55 / 9 / 33 / 2% | the test protein never appears in train/val; val is ≥3 edits from train |
| **D** dual cold (3 folds) | unseen protein **and** unseen neighbourhood | about 43 / 9 / 4.5 / 43% | the test protein is absent from train/val, and test RNAs are ≥3 edits from all train/val RNAs |
| **E** WT distance | far from the wild type | 77.3 / 6.6 / 16.1 / 0% | sequence-grouped; partitions are defined by distance thresholds |

### A: RNA-site holdout

- **Unit:** the unique sequence.
- **Allocation:** sequences are allocated 70/15/15 at random within strata of design family × set of proteins measured.
- **Use:** this split is an interpolation benchmark. 67% of its test sequences have a training sequence within 2 edits. Report it only to show how much the easier split inflates scores.

### B: sequence-neighbourhood holdout (primary benchmark)

1. **Build units:** connected components at ≤1 edit (7,685 units).
2. **Build the unit graph:** edges carry the number of cross-unit sequence pairs at 2 edits (weight 4) and 3 edits (weight 1).
3. **Form communities:** Louvain communities, with any community over 300 sequences re-clustered at 1.5× resolution. Result: 1,677 communities, the largest 294 sequences.
4. **Allocate:** whole communities are assigned inside each design family, largest first and then in random order, to the partition with the largest deficit. Allocation targets 64/18/18 so that the result after removal is close to 70/15/15.
5. **Remove boundary sequences:** repeatedly remove the val/test sequence with the most ≤2-edit links to another partition, until no such link remains. Training sequences are never removed.
6. **Choose among 200 seeded candidates:** pick the one with the best input-only balance score, which covers kept shares, family shares, protein coverage and the fraction removed. No labels are used.

The final parameters (3-edit graph, community cap 300) were picked from four settings using sequence statistics only (`stats/B_parameter_scan.csv`).

| | train | val | test | excluded |
|---|---|---|---|---|
| sequences | 6,313 | 1,387 | 1,354 | 796 |
| share of kept sequences | 69.6% | 15.3% | 14.9% | — |
| median distance to closest train sequence | — | 4 | 4 | — |
| ≥4 edits from train | — | 65.5% | 71.4% | — |

Family shares of train, val and test for kept sequences:

| design family | train | val | test |
|---|---|---|---|
| PP7 | 67.7% | 17.2% | 15.1% |
| MS2 | 72.5% | 12.5% | 15.0% |
| Qβ | 69.4% | 15.9% | 14.7% |

**Limitation:** 96% of B test sequences share an exact dot-bracket fold with training. B tests new sequence neighbourhoods, not new RNA shapes.

### C: leave one protein out

There are three folds: hold out PP7, MS2 or Qβ.
- **Test:** every row of the held-out protein.
- **Validation:** the two development proteins on the B-val sequences.
- **Train:** the development proteins on the B-train and B-test sequences, plus any B-buffer sequence that is not within 2 edits of validation. The rest (about 2%) is excluded as buffer.

RNA overlap between train and test is intended here: 80–81% of test sequences were seen in training with another protein. This protocol therefore isolates protein transfer. With only three proteins, report each fold as a case study.

### D: dual cold

D reuses the B neighbourhoods.
- **Train:** development proteins on B-train sequences.
- **Validation:** development proteins on B-val sequences.
- **Test:** the held-out protein on B-test sequences.

Every other row is excluded, with one of these reasons:
- `heldout_protein_on_dev_neighbourhood`: the held-out protein measured on train or validation RNAs;
- `dev_protein_on_test_neighbourhood`: a development protein measured on test RNAs;
- `split_B_buffer`: the RNA was removed as buffer in Split B.

About 43% of rows are excluded. Each test fold holds about 1,100–1,170 measurements (PP7 1,159; MS2 1,174; Qβ 1,101). That is the cost of a test where both the RNA and the protein are new.

### E: wild-type distance holdout

- **Distance used:** edit distance to the wild type of the variant's own design family. Controls use the minimum over the three wild types.
- **How the thresholds were chosen:** the contiguous cut points that bring the sequence shares closest to 70/15/15, using only the distance distribution.
- **Thresholds:** train ≤ 8 edits, val = 9, test ≥ 10.
- **Feasibility:** the distance takes only whole values and is concentrated at 4 to 10 edits. The best feasible result is 77.1 / 6.8 / 16.1% of sequences, so validation is small (672 sequences).

Limitations:
1. **Families are imbalanced across partitions:** PP7 designs make up 25% of test, against 9% for MS2.
2. **No near-duplicate buffer:** 31% of test and 33% of validation sequences have a training sequence within 2 edits.
3. **Read it as a distribution-shift benchmark,** not a clean neighbourhood holdout.

## Comparison with the previous splits

Previous splits compared (`stats/comparison_with_previous_splits.csv`, `figures/fig06`):
- EDA regimes A and B;
- the EDA candidate regimes (shell, fold, design class);
- the Qβ-held-out split in `EDA/a51/data/splits_qb_new_rna_seed42`.

| split | test within ≤2 edits of train | test ≥4 edits | eval sequences (val + test) | excluded rows | train share of kept, by family |
|---|---|---|---|---|---|
| previous Qβ-held-out, `test_new_rna` and `test_new_both` | **69–70%** | 16% | 4,291 | 4.6% | — |
| previous EDA A, exact sequence | 67% | 17% | 2,955 | 0% | 70% |
| previous EDA fold candidate | 58% | 22% | 2,953 | 0% | — |
| previous EDA B, neighbourhood | 0% | 70.6% | 2,338 | 7.0% | 74–75% |
| **new B, neighbourhood** | **0%** | **71.4%** | **2,741** | 7.9% | **68–72%** |
| new D, dual cold | 0% | 70–72% | — | 42–44% | — |

On the previous Qβ-held-out split, 100% of `test_new_protein` RNAs appear in training. That is expected for a protein-transfer test.

The new B and the previous EDA B are equivalent on separation: both guarantee ≥3 edits, and about 71% of test sequences are ≥4 edits from training. The new B is better in three ways:
1. **Larger, better-balanced evaluation sets:** 17% more val/test sequences, at 15/15 rather than 12/12.
2. **Even families:** each design family sits at 68–72% train, against 74–75%. In particular, Qβ designs make up 15% of test, against 11%.
3. **Complete protocol set:** it comes with C, D and E manifests built on the same neighbourhoods, plus automated leakage tests and a byte-identical rebuild.

The previous EDA B keeps about 500 more training sequences and excludes 0.9 points fewer rows.

Both the Qβ-held-out split and either version of A only group exact sequences. About 70% of their "new RNA" test sequences have a training sequence 1–2 edits away, which is why they overstate generalisation.

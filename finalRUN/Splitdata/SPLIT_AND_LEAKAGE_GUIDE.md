# A51 benchmark: data splits and leakage guide (v1)

Audience: a reader (juror, reviewer, teammate) who knows nothing about this project.
Scope: how the benchmark splits were made, what each one guarantees, what it does not, and how to check every claim yourself.
Status of this document: read-only documentation written on 2026-12-02. No split, manifest, config or code was created, regenerated or edited for it. Every number below was either read from a named file or recomputed by one of the checker scripts in `Splitdata/guide_checks/` (output stored in `Splitdata/guide_checks/expected_output/`). Where an earlier project document disagrees with the files, the files win and the disagreement is listed in section 9 (Errata).

All paths are relative to `/home/ec2-user/SageMaker/finalRUN/` unless stated otherwise.

---

## 0. What the hackathon asks for (extracted from `docs/`)

Sources: `docs/A51_Hackathon-Problem_Statement.pdf`, `docs/A51_Hackathon-Judging_Criteria.pdf`, `docs/README.md` (read with pypdf).

| statement (quoted or closely paraphrased) | source | how this benchmark answers it |
|---|---|---|
| "Generalisation. Does it hold up on RNA shapes and proteins unlike the ones provided? ... Hold a protein out or split by sequence neighbourhood." | Judging criteria (ii) | Protocol B (sequence neighbourhood), C and D (protein held out). |
| "Scientific rigour. Fair splits, real baselines, stated uncertainty ... A result resting on a leaky split or an absent baseline will not win." | Judging criteria (iii) | Section 5 (leakage Q&A), section 6 (limits), section 7 (verification). |
| "No splits are provided. Choosing them is part of the problem. A random split over rows will flatter you: 97% of rows share their RNA site with another row ... Split by site, or by sequence cluster, or by distance from the wild type. Decide which generalisation you care about, split for it, and say so." | Ground rules (both PDFs) | Protocols A (site), B (cluster), E (distance from wild type); each one states its question (section 2). 97.05% recomputed (`g6`). |
| "Any data you use beyond what is provided must be publicly available ... Check the licence on any weights you use." | Ground rules | External data and pretrained weights: section 5, questions 14 and 15. |
| "No leaderboard. No held-out set is scored and no team is ranked by a single number." | Ground rules | The held-out test sets here are our own; they exist for our own honest reporting. |
| "Negative results count fully. A well-supported negative beats an unexamined positive." | Ground rules | Limits are reported next to the guarantees (sections 6 and 9). |
| Side quest: "Generalization across proteins: train on MS2 and PP7, predict Qb." | Problem statement | Protocol C and D, fold `heldout_Qb`. |
| "How does this improve prediction on held out binding pairs? What about the out-of-distribution performance? What is a good benchmark in this case?" | Problem statement | This guide is the answer to the benchmark question. |
| "Split by `aptamer_id`, by sequence cluster, by `design_class`, or by distance from the wild type, and say which." / "`design_class` is a strong feature and a strong leak." | `docs/README.md` | Unit of splitting is the exact RNA sequence, never the row; `aptamer_id` is not one-to-one with sequence (section 1). |
| "The 55 `replicate_group` sets are the only repeat measurements" | `docs/README.md` | Replicate groups are never split (section 5, question 2). |

---

## 1. Overview

**The data.** 25,063 measurements (rows of `rawdata/interactions.csv`), 9,850 distinct RNA sequences (14 to 27 nt), and 3 phage coat proteins: PP7 (8,542 rows), MS2 (8,526), Qb (7,995). A measurement is one RNA hairpin tested against one protein inside living E. coli (Katz et al. 2021). The label `rscore` is a log-likelihood-ratio score of how strongly the protein, when induced, switches off a fluorescent reporter placed behind the hairpin: high means repression (binding), near zero means no effect, very negative means the reporter went up. It is not an affinity. Its range is -249.02 to 42.74, median -0.859 (`g6`). 24,963 distinct RNA-protein pairs exist; 6,003 sequences were measured against all three proteins, 3,107 against two, 740 against one (`g6`). 97.05% of rows share their RNA sequence with another row (`g6`), which is why splitting by row would leak.

**The unit of splitting.** The exact RNA sequence string (`aptamer_rna`), never the row. Identifiers are not safe keys: one sequence has two `aptamer_id`s, 24 `aptamer_id`s have several `variant_id`s, one `variant_id` spans two `aptamer_id`s (recomputed from `rawdata/interactions.csv`; `Splitdata/v1/stats/dataset_audit.json`). In the neighbourhood protocols (B, C, D) the unit is larger: a cluster of sequences within 1 edit of each other.

**What "frozen v1" means.**
- Seed 42, version `v1`, frozen 2026-12-01 (`Splitdata/v1/split_config.json`, `Splitdata/v1/README.md`).
- 9 manifests in `Splitdata/v1/manifests/` (A, B, C x3, D x3, E). Each lists all 25,063 rows keyed by `row_id` (0-based row of `interactions.csv`), with columns `protocol, fold, row_id, sequence_id, aptamer_id, variant_id, protein_id, replicate_group, cluster_id, community_id, partition, exclusion_reason`. There is no label column; labels are joined from the raw file by `row_id` (checked: `g4`, "label column present in any manifest: False").
- Partition values are `train`, `val`, `test`, `excluded` (rows deliberately unused, with a reason).
- sha256 fingerprints of the two raw files and of every manifest are stored in `split_config.json` and, independently, in `MODEL/RESULTS/final_evaluation_manifest.json` (locked 2026-12-02T09:36:19Z). All 11 hashes match (`g1`, section 7).
- The generator `code/splitting/make_splits.py` refuses to overwrite a frozen folder without `--force`; the splitting code never reads the `rscore` column (grep of `code/splitting/*.py`: the only occurrence of the string is a check that the manifest has no such column in `validate.py`).

---

## 2. Map of the five protocols

### 2.1 Questions, grouping and rules

| protocol | question it answers | how RNAs are grouped | how proteins are handled | train / val / test / excluded rule | what it does NOT test |
|---|---|---|---|---|---|
| **A** RNA site | Can the model predict a new exact sequence? (interpolation) | unique sequence | all three proteins in every partition; all protein rows of one sequence stay together | random 70/15/15 of sequences within strata (design family x set of proteins measured); nothing excluded | New neighbourhoods: 66.5% of A test sequences have a train sequence within 2 edits (`g3`). Not a generalisation test; use only to show how much an easy split inflates scores. |
| **B** RNA neighbourhood (PRIMARY) | Can the model predict RNAs from sequence neighbourhoods it has never seen? | <=1-edit clusters are atoms; Louvain communities of the 3-edit graph (cap 300); boundary sequences removed | all three proteins in every partition; a sequence's rows (all proteins) stay together | whole communities assigned to train/val/test; any val/test sequence within 2 edits of another partition is excluded; train is never trimmed | New proteins. New folds: 97.76% of val and 96.31% of test sequences share an exact dot-bracket structure with some train sequence (`g4`). |
| **C** leave one protein out (3 folds: PP7, MS2, Qb) | Can the model predict a protein it has never seen, for RNAs it has seen with other proteins? | B-val sequences are val; everything else (B-train, B-test, safe B-buffer) is train | held-out protein: all its rows are test; the other two ("development" proteins) supply train and val | see 2.2 | New RNAs: about 80% of test sequences also appear in train through another protein. Unseen protein is tested only on test; C val has only seen proteins. |
| **D** dual cold (3 folds) | Unseen protein AND unseen neighbourhood | B partitions reused | held-out protein: only its rows on B-test sequences are test; development proteins only | train = dev proteins on B-train sequences; val = dev proteins on B-val sequences; test = held-out protein on B-test sequences; everything else excluded (about 43%) | Large test sets (only 1,101 to 1,174 rows per fold). Same fold-sharing limit as B. Only 3 proteins. |
| **E** wild-type distance | Does the model extrapolate to variants designed far from the wild type? | unique sequence; split by edit distance to the parent wild type | all proteins in every partition | train: distance <= 8; val: = 9; test: >= 10 | A clean neighbourhood holdout: no buffer, 30.9% of test and 32.6% of val sequences are within 2 edits of train (`g3`). Families are imbalanced across partitions. |

Distance used by E: edit distance to the wild type of the design family the variant came from (`parent_wt_dist` in `sequence_table.csv`; controls use the minimum over the three wild types). Thresholds minimise deviation from 70/15/15 of sequence shares (`split_config.json`, `protocols.E_wt_distance`).

### 2.2 Exact rules for C and D (from `code/splitting/make_splits.py`, confirmed by `g9`)

- **C, held-out protein X.** test = every row of X (all 8,542 / 8,526 / 7,995 rows). Development-protein rows: B-val sequences are val; B-train and B-test sequences are train; B-buffer sequences are train unless within 2 edits of a B-val sequence, in which case they are excluded (reason `buffer_within_2_edits_of_val`, 521 / 534 / 549 rows).
- **D, held-out protein X.** development-protein rows on B-train sequences: train; on B-val sequences: val; X rows on B-test sequences: test. Excluded, with reasons `heldout_protein_on_dev_neighbourhood` (6,701 / 6,689 / 6,265 rows), `dev_protein_on_test_neighbourhood` (2,275 / 2,260 / 2,333) and `split_B_buffer` (1,974) (`g4`).

### 2.3 Row and sequence counts per partition (all from `g2`; `Splitdata/v1/stats/partition_sizes.csv` agrees)

Columns: rows per partition, rows per protein, number of unique RNA sequences.

| protocol | fold | partition | rows | PP7 | MS2 | Qb | unique sequences |
|---|---|---|---|---|---|---|---|
| A | all | train | 17,543 (70.0%) | 5,978 | 5,967 | 5,598 | 6,894 |
| A | all | val | 3,749 (15.0%) | 1,278 | 1,276 | 1,195 | 1,476 |
| A | all | test | 3,771 (15.0%) | 1,286 | 1,283 | 1,202 | 1,480 |
| B | all | train | 16,148 (64.4%) | 5,508 | 5,494 | 5,146 | 6,313 |
| B | all | val | 3,507 (14.0%) | 1,193 | 1,195 | 1,119 | 1,387 |
| B | all | test | 3,434 (13.7%) | 1,159 | 1,174 | 1,101 | 1,354 |
| B | all | excluded | 1,974 (7.9%) | 682 | 663 | 629 | 796 |
| C | held-out PP7 | train | 13,686 | 0 | 7,063 | 6,623 | 7,918 |
| C | held-out PP7 | val | 2,314 | 0 | 1,195 | 1,119 | 1,336 |
| C | held-out PP7 | test | 8,542 | 8,542 | 0 | 0 | 8,507 |
| C | held-out PP7 | excluded | 521 | 0 | 268 | 253 | 311 |
| C | held-out MS2 | train | 13,691 | 7,068 | 0 | 6,623 | 7,965 |
| C | held-out MS2 | val | 2,312 | 1,193 | 0 | 1,119 | 1,352 |
| C | held-out MS2 | test | 8,526 | 0 | 8,526 | 0 | 8,492 |
| C | held-out MS2 | excluded | 534 | 281 | 0 | 253 | 320 |
| C | held-out Qb | train | 14,131 | 7,068 | 7,063 | 0 | 7,936 |
| C | held-out Qb | val | 2,388 | 1,193 | 1,195 | 0 | 1,356 |
| C | held-out Qb | test | 7,995 | 0 | 0 | 7,995 | 7,964 |
| C | held-out Qb | excluded | 549 | 281 | 268 | 0 | 316 |
| D | held-out PP7 | train | 10,640 | 0 | 5,494 | 5,146 | 6,144 |
| D | held-out PP7 | val | 2,314 | 0 | 1,195 | 1,119 | 1,336 |
| D | held-out PP7 | test | 1,159 | 1,159 | 0 | 0 | 1,159 |
| D | held-out PP7 | excluded | 10,950 | 7,383 | 1,837 | 1,730 | 8,785 |
| D | held-out MS2 | train | 10,654 | 5,508 | 0 | 5,146 | 6,183 |
| D | held-out MS2 | val | 2,312 | 1,193 | 0 | 1,119 | 1,352 |
| D | held-out MS2 | test | 1,174 | 0 | 1,174 | 0 | 1,173 |
| D | held-out MS2 | excluded | 10,923 | 1,841 | 7,352 | 1,730 | 8,779 |
| D | held-out Qb | train | 11,002 | 5,508 | 5,494 | 0 | 6,163 |
| D | held-out Qb | val | 2,388 | 1,193 | 1,195 | 0 | 1,356 |
| D | held-out Qb | test | 1,101 | 0 | 0 | 1,101 | 1,100 |
| D | held-out Qb | excluded | 10,572 | 1,841 | 1,837 | 6,894 | 8,352 |
| E | all | train | 19,369 (77.3%) | 6,622 | 6,588 | 6,159 | 7,594 |
| E | all | val | 1,656 (6.6%) | 568 | 561 | 527 | 672 |
| E | all | test | 4,038 (16.1%) | 1,352 | 1,377 | 1,309 | 1,584 |

Notes:
- "Unique sequences" of D-excluded rows (8,785 etc.) overlap with other partitions' sequences at sequence level: a sequence can have some rows excluded and others kept (D test sequence rows of the other two proteins are excluded). That is intentional; it is the point of D (no row of a test sequence for any development protein is in train/val).
- C unique test sequences (8,507 etc.) are larger than the number of sequences of any B partition because the held-out protein's rows cover almost the whole library.
- B-excluded rows per protein (682 / 663 / 629) and sequences (796) sum with B train/val/test to 25,063 rows and 9,850 sequences.

### 2.4 Minimum edit distance between partitions (exact Levenshtein, `g2`)

"0 (shared)" means the partitions share exact sequences.

| protocol (fold) | train-val | train-test | val-test |
|---|---|---|---|
| A | 1 | 1 | 1 |
| B | 3 | 3 | 3 |
| C (any fold) | 3 | 0 (shared: 6,816 / 6,859 / 6,393 sequences for PP7 / MS2 / Qb) | 0 (shared: 1,142 / 1,160 / 1,088) |
| D (any fold) | 3 | 3 | 3 |
| E | 1 | 2 | 1 |

An independent pure-Python dynamic-programming Levenshtein reproduced rapidfuzz on the 300 closest B val/test-to-train pairs with 0 disagreements (`g3`); the audit did the same on 200 pairs (`MODEL/FINAL_EVALUATION/audit/check1/check1_stdout.txt`).

### 2.5 Distance from each evaluation sequence to its nearest train sequence (`g3`; `stats/sequence_similarity_to_train.csv` agrees)

| split, partition | n sequences | min | median | max | share <= 2 edits | share exactly 3 | share >= 4 |
|---|---|---|---|---|---|---|---|
| A val | 1,476 | 1 | 2 | 9 | 68.4% | 15.0% | 16.6% |
| A test | 1,480 | 1 | 2 | 8 | 66.5% | 16.3% | 17.2% |
| **B val** | 1,387 | 3 | 4 | 7 | 0% | 34.5% | 65.5% |
| **B test** | 1,354 | 3 | 4 | 9 | 0% | 28.6% | 71.4% |
| C val (3 folds) | 1,336 / 1,352 / 1,356 | 3 | 4 | 6 | 0% | 40.5% to 41.1% | 58.9% to 59.5% |
| C test (3 folds), `g3`: the sequence's own copy in train is ignored | 8,507 / 8,492 / 7,964 | 1 | 2 | 10 | 63.0% to 63.3% | 16.0% to 16.5% | 20.3% to 20.9% |
| D test PP7 / MS2 / Qb | 1,159 / 1,173 / 1,100 | 3 | 4 | 9 | 0% | 29.6% / 28.2% / 29.7% | 70.4% / 71.8% / 70.3% |
| E val | 672 | 1 | 3 | 6 | 32.6% | 27.2% | 40.2% |
| E test | 1,584 | 2 | 4 | 10 | 30.9% | 14.0% | 55.1% |

Full histogram for B (exact counts of sequences at each nearest-train distance):

| B partition | distance 3 | 4 | 5 | 6 or more |
|---|---|---|---|---|
| val (1,387) | 479 (34.5%) | 750 (54.1%) | 118 (8.5%) | 40 (2.9%) |
| test (1,354) | 387 (28.6%) | 756 (55.8%) | 157 (11.6%) | 54 (4.0%) |

The C test row of this table (from `g3`) ignores a sequence's own exact copy in train. `Splitdata/v1/stats/sequence_similarity_to_train.csv`, which counts exact copies at distance 0, gives for C test: exact copy in train 80.1% / 80.8% / 80.3% (PP7 / MS2 / Qb) and within 2 edits 85.2% to 85.3%.

### 2.6 How rows move between partitions

Rows of the raw file are assigned once per protocol. B is the hub: C and D are built on top of it.

```
                         split B (sequence level, all 3 proteins together)
              +-------------+-------------+-------------+--------------------+
              | B-train     | B-val       | B-test      | B-buffer (excluded)|
              | 6,313 seqs  | 1,387 seqs  | 1,354 seqs  | 796 seqs           |
              | 16,148 rows | 3,507 rows  | 3,434 rows  | 1,974 rows         |
              +------+------+------+------+------+------+---------+----------+
                     |             |             |                |
   development      |             |             |                |
   proteins (2)     v             v             v                v
  C_X          train        val          train          train (excluded if
  (X held out)                                           <=2 edits from B-val)
  D_X          train        val          excluded       excluded
  (X held out)                           (dev protein)  (split_B_buffer)

   held-out        |             |             |                |
   protein X       v             v             v                v
  C_X          test         test         test           test
  D_X          excluded     excluded     TEST           excluded
                (heldout_    (heldout_    (only these     (split_B_buffer)
                 protein_on_  protein_on_  rows)
                 dev_nbhd)    dev_nbhd)

  A, B, E:  all proteins of a sequence follow the sequence (B: buffer rows excluded).
```

Counts behind the diagram for held-out PP7 (`g9`): C_PP7 test = 5,508 (B-train seqs) + 1,193 (B-val) + 1,159 (B-test) + 682 (B-buffer) PP7 rows = 8,542; C_PP7 train = 10,640 (dev rows on B-train) + 2,275 (dev rows on B-test) + 771 (dev rows on B-buffer not near val) = 13,686; D_PP7 test = 1,159 PP7 rows on B-test sequences. B test (3,434 rows) equals exactly the union of the three D test folds (1,159 + 1,174 + 1,101; `g5`).

---

## 3. How the RNA split is done (protocol B, step by step)

Code: `code/splitting/common.py`, `code/splitting/make_splits.py` (parameters at the top of the file, all echoed into `split_config.json`). All figures below were re-derived by `g6`.

### 3.0 What "edit distance" means
The Levenshtein edit distance between two sequences is the smallest number of single-letter operations (substitute one nucleotide, insert one, delete one) needed to turn one into the other. "GAUC" and "GAUG" are 1 edit apart; "GAUC" and "GUC" are 1 edit apart (one deletion); two 19-nt hairpins that are 3 edits apart differ at about 16% of their length. Levenshtein, not Hamming, is used because the library has variable length (14 to 27 nt) and contains loop-length and bulge variants made by insertion or deletion, so a shifted sequence would look very different under Hamming distance. It is computed exactly for all 9,850 x 9,850 pairs with rapidfuzz (about 2 seconds), so no approximation or heuristic search is involved.

### 3.1 Steps
1. **Exact-sequence grouping.** Rows are keyed by the exact `aptamer_rna` string, giving 9,850 unique sequences (`sequence_id` S00000... assigned in sorted order). All rows of one sequence (up to three proteins, plus repeats) always move together in A, B, E.
2. **Replicate groups.** 55 groups (155 rows) from 24 distinct sequences. Each group is one sequence and one protein, so keeping the sequence together keeps the group together; `g4` confirms 0 groups straddle partitions in any protocol.
3. **<=1-edit clusters ("units").** Sequences connected through chains of single-edit steps form 7,685 units; the largest has 252 sequences; the two largest hold 3.8% of the library. A unit is never split in B (`g4`: 0 split units among kept sequences). 29.0% of sequences have a neighbour within 1 edit and 72.5% within 2 (`g6`).
4. **Why not <=2 or <=3 as the unit.** Single-linkage at <=2 edits gives 2,972 clusters but two giants of 4,135 and 2,169 sequences (64.0% of the library); at <=3 edits one component of 8,225 (83.5%). Keeping a giant whole forces it into train, and val/test would then be built only from isolated sequences, which are farther from the wild type (8.1 edits against 6.0; `Splitdata/v1/README.md`), turning the benchmark into a hidden distance-shift benchmark. Table recomputed in `g6` and stored in `stats/cluster_threshold_scan.csv`.
5. **3-edit graph and communities.** Units are nodes. Two units are joined by an edge whose weight counts the cross-unit sequence pairs at 2 edits (weight 4 each) and at 3 edits (weight 1 each). Louvain community detection (networkx, seed 42, resolution 1.0) groups units that are densely linked. Any community larger than 300 sequences is re-clustered at 1.5 times the resolution, repeatedly. Result: 1,677 communities, largest 294, none above 300 (`g6`).
6. **Allocation.** Within each design family (PP7, MS2, Qb; communities labelled by their majority family, controls to Qb) communities are assigned whole to train/val/test, the three largest first and the rest in seeded random order, each to the partition with the largest remaining deficit. Targets before cleaning are 64/18/18 (not 70/15/15) because the next step removes some val/test sequences and the targets were chosen so the kept shares land near 70/15/15.
7. **GraphPart-style boundary removal.** Any val/test sequence that has any sequence within <=2 edits in a different partition is a "boundary" sequence. The one with the most such links is removed (excluded) repeatedly until no <=2-edit link crosses partitions. Train sequences are never removed, so train keeps all of its data; val and test lose sequences. 796 sequences (1,974 rows, 7.9%) were excluded. This is why every cross-partition pair in B is at least 3 edits apart. "GraphPart-style" means the same idea as the GraphPart method (remove nodes on the boundary until partitions are separated by a threshold); GraphPart itself and DataSAIL were not used because they require their own similarity back ends, while exact all-pairs Levenshtein is trivially cheap.
8. **200 seeded candidates, scored without labels.** The allocation and removal are repeated for 200 random orderings; the candidate with the lowest balance score is kept (candidate 104, score 0.6255 against a median of 0.9282; excluded sequences ranged from 796 to 1,247 over the 200 candidates; `g6`, `stats/B_candidate_scores.csv`). The score uses only sequence-level inputs: kept shares per partition, per design family and per protein coverage, and the fraction removed. No `rscore` is read anywhere in the splitting code.
9. **Parameters chosen from four settings, on sequence statistics only.** `stats/B_parameter_scan.csv` (also reprinted by `g6`):

| graph max edit | community cap | train / val / test sequences | excluded | median nearest-train distance val / test | share >= 4 edits val / test | chosen |
|---|---|---|---|---|---|---|
| 2 | 300 | 6,295 / 1,367 / 1,343 | 845 | 3 / 3 | n/a | no |
| 2 | 400 | 6,223 / 1,352 / 1,376 | 899 | 3 / 4 | 47.0% / 54.3% | no |
| 3 | 400 | 6,173 / 1,364 / 1,310 | 1,003 | 4 / 4 | 64.4% / 60.2% | no |
| 3 | 300 | 6,313 / 1,387 / 1,354 | 796 | 4 / 4 | 65.5% / 71.4% | yes |

The chosen setting has the fewest exclusions and the largest share of val/test sequences far from train. The criterion is geometric (distance and size), not predictive; no model was trained to make this choice, and the choice was made before any model was run (worklog Decisions, 2026-12-01).

### 3.2 How val and test end up far from train
Whole communities (dense neighbourhoods) go to one partition, and the sequences on the border of a community that still sit within 2 edits of another partition are removed. The result, measured exactly (section 2.5), is that no B val or test sequence is closer than 3 edits to any train sequence, and the typical distance is 4. The val and test partitions are also at least 3 edits from each other, so test is not a near-copy of validation.

### 3.3 Protocols A and E in one paragraph
A: for each stratum (family x set of proteins measured) sequences are shuffled with seed 42 and cut 70/15/15; no neighbourhood logic (411 <=1-edit clusters straddle partitions, `g4`). E: sort sequences by distance to their parent wild type and cut at the contiguous thresholds that bring shares closest to 70/15/15 (train <= 8, val = 9, test >= 10; only integer distances exist so the feasible best is 77.3 / 6.6 / 16.1% of rows; 54 <=1-edit clusters straddle, `g4`).

---

## 4. How proteins are handled

| protocol | protein handling | consequence |
|---|---|---|
| A, B, E | All three proteins appear in train, val and test. An RNA is a single unit, so its PP7, MS2 and Qb rows are never separated. | The model may use the protein identity (id embedding or per-protein head). Familiar proteins only. |
| C (leave one protein out) | All rows of the held-out protein are test. Train and val contain only the two other proteins. The RNA of a test row is usually (80%) also in train, measured against another protein. | Isolates protein transfer for known RNAs. Validation contains only the two seen proteins, so it says nothing about the unseen protein. |
| D (dual cold) | Held-out protein: only its rows on B-test sequences are test. The development proteins' rows on those same sequences are excluded, so no test RNA is in train or val under any protein. | Strictest unseen-protein test, at the cost of 42% to 44% of rows excluded and about 1,100 test measurements per fold. |
| Cross-protein effects | Same RNA, different protein, is the common case in the library. In A/B/E it is kept in one partition. In C it is split across train (dev proteins) and test (held-out protein) on purpose. In D it never spans partitions. | See section 5, question 6. |

Protein-id embedding problem (found by the independent audit, critical issue C1): a model that gives each protein a learned id embedding has an embedding row for the held-out protein that never receives a gradient in C and D, so predictions for it come from an untrained random vector, not from transfer. The held-out labels were not leaked, but a claim of "unseen-protein generalisation" would have been false. Correction: new protein-agnostic networks (no protein id, no protein-specific head) trained on the two development proteins, with target statistics from train rows only; the audit verified that replacing all labels of the held-out protein by random numbers changes validation predictions no more than GPU re-run noise (`MODEL/FINAL_EVALUATION/audit/check5/heldout_label_invariance.json`: max absolute difference 1e-4 to 3e-2 rscore units, the same as two re-runs with identical labels). Only protein-agnostic models were evaluated on C and D (`MODEL/RESULTS/final_evaluation_manifest.json`, `protocols`).

---

## 5. Leakage Q&A

"Evidence" names the checker (`gN`, in `Splitdata/guide_checks/`) or the file that proves the answer. "Audit" is `MODEL/RESULTS/leakage_audit.md` with its scripts in `MODEL/FINAL_EVALUATION/audit/`.

| # | Question a judge could ask | Answer | Evidence |
|---|---|---|---|
| 1 | Do identical RNA sequences appear in different partitions? | No in A, B, D, E (0 sequences shared between train, val and test). In C, test shares sequences with train (80.1%, 80.8%, 80.3% of test sequences for PP7, MS2, Qb) and with val (13.4% to 13.7%) by design, because the held-out protein was measured on RNAs also measured with other proteins; train and val of C never share a sequence. | `g2` (shared_sequences), `g4` (seq_straddle = 0, and "test_in_train" shares), audit `check1/check1_results.csv` |
| 2 | Are replicates, or the same RNA-protein pair, split across partitions? | No. 55 replicate groups (155 rows, 24 sequences) never straddle partitions; no (sequence, protein) pair straddles partitions in any protocol (C: checked on train/val; the held-out protein's pairs exist only in test). In B, 53 groups are in train and 2 in test, none in val. | `g4` columns replicate_group_straddle and seq_protein_pair_straddle all 0; replicate-group partition counts |
| 3 | Are there near-duplicate sequences across partitions (distance guarantee)? | In B and D: no val or test sequence is within 2 edits of any train sequence. Measured minimum is 3 for val-train, test-train and val-test. Distribution of nearest-train distance in B val: 3 (34.5%), 4 (54.1%), 5 (8.5%), >=6 (2.9%), median 4; B test: 3 (28.6%), 4 (55.8%), 5 (11.6%), >=6 (4.0%), median 4. Not guaranteed in A (68% / 66% of val/test within 2 edits), E (33% / 31%), or C test (85% within 2 edits counting exact copies; 80% are exact copies). | `g2`, `g3` (recomputed with rapidfuzz and a pure-Python DP, 300 pairs, 0 disagreements), audit `check1/B_min_edit.json` (min 3, 3, 3), `stats/B_parameter_scan.csv` |
| 4 | Same fold or same structure shared between train and test? | Yes, and B does not hide it. 97.76% of B val sequences and 96.31% of B test sequences have an exact dot-bracket structure string that also occurs among train sequences (96.1% to 98.5% in A, E and D, `g4`). Only 388 distinct structures exist in the whole library. B guarantees new sequence neighbourhoods, not new RNA shapes. A fold-novel split would need a separate, not-yet-approved protocol. | `g4` (structure section), `stats/sequence_similarity_to_train.csv` (`eval_structure_seen_in_train`), `worklog.md` unfinished-work list |
| 5 | Is a ≤1-edit neighbourhood ever split? | Not in B or D (0 clusters straddle, `g4`). In A (411) and E (54) yes, by design. In C, 2 clusters (U00207, U00923) have members in both train and val: they are cluster members that B had excluded as buffer and C moved to train because they are >= 3 edits from every val sequence (the closest train-val pair inside those clusters is exactly 3 edits). The distance guarantee train-val >= 3 holds for C. `validate.py` does not test cluster integrity for C. | `g4`, `g7` |
| 6 | Does the same RNA appear in rows of different proteins across partitions? | A, B, E: never, all proteins of a sequence move together. D: never at sequence level (train/val/test sequence sets are disjoint; the development proteins' rows on test sequences are excluded). C: yes, intentionally: 80% of test sequences are in train under another protein (C_PP7 test: 6,816 of 8,507 sequences). Consequence: a C score can partly reflect "this RNA is a good binder in general" learned from other proteins; the audit measured a shared RNA scoring axis across proteins (SHAP rank correlation 0.97 to 0.99). | `g2`, `g4`, `g9`, audit M4 |
| 7 | Were excluded rows ever used for training? | No. Excluded rows carry `partition = excluded` and a reason (B: 1,974 rows; C: 521 to 549; D: 10,572 to 10,950). Every training script gets rows only through `COMMON/data.train_val`, which returns the `train` and `val` row_ids; the audit checked that 631 registry prediction files cover exactly the validation rows of their split (0 deviations). Exception that is not an exclusion: in C, B-buffer rows that are not near val are put in train, by rule (they are train rows in the manifest). | `g4` (reasons), audit check 1f (`check1/prediction_row_membership.csv`), `code/splitting/validate.py` ("every excluded row has a reason") |
| 8 | Are there target-derived features? | No. The splits and manifests contain no label. The row-level scalars given to models (`mfe`, three wild-type edit distances, own-wild-type distance) are deterministic functions of the sequence (and of which protein the row is), not of `rscore`; `edit_dist_*` equals Levenshtein to one fixed wild-type per protein. The dataset README documents that the old `ddg` column, which was an exact affine function of `rscore` on the top rows, was removed from the released file. | `g4` (no `rscore` column), audit `check5/scalar_provenance.json` (check 3d), `docs/README.md` "Changes from the published release" |
| 9 | Were normalisation, quantile transforms, PCA or feature selection fitted on train only? | Per the audit code read: GNN row-scalar standardisation (`sc[tr]`), own-WT distance statistics, target rank-gauss quantiles (per protein, train rows), hybrid-feature standardisation and PCA (train rows), CORAL/Omni head standardisation (`X[tr]`), tree `StandardScaler().fit(X[tr])`. Minor note: one function (`core.make_target`) also transforms non-train rows with train quantiles; they are never used for fitting. For an unseen protein the back-mapping uses pooled quantiles of the two development proteins' train rows. This is a code reading, not a mechanical proof; the audit's synthetic round-trip tests are in `check4/`. | Audit section 3 (check 3a), `check4/check4_results.csv`, `check5/heldout_label_invariance.json` |
| 10 | Are validation and test separated, and was early stopping done on validation? | Yes by sequence (B: val-test min distance 3; A, D, E: no shared sequences) and by procedure: early stopping and checkpoint selection used validation macro Spearman only (audit 3b). Caveat: the validation numbers reported in development are optimistic because the same validation rows both stop the training and are reported (audit M1). Test was not used for any decision (see question 17). | `g2`, audit 3b and M1 |
| 11 | Were hyperparameters chosen on validation only? | Yes, on B validation (and on the other protocols' validation for protocol-specific runs). Caveat that cannot be fixed without new splits: the recipe, the ensemble members and the 4-architecture combination were chosen on B val; B-val rows are test rows in other protocols (12.3% of A test, 10.8% of E test, 14.0% of every C test fold), so those test sets are not fully independent of design choices (audit M1, m4). The final ensembles use equal weights, no fitted weights. | Audit M1, m4; `g5`; `MODEL/RESULTS/final_evaluation_manifest.json` (`ensemble_rule`) |
| 12 | Were model weights reused across splits? | No run loads a checkpoint trained on another split: `torch.load` of trained weights occurs only in the export/interpretability code (B on B) and in the new `predict_rows.py`; 463 run directories have `config.yaml` with split and seed equal to the directory name. Frozen pretrained weights (CORAL, OmniBinder) are loaded from external files and their features are computed without labels. | Audit check 3c (`check3/`) |
| 13 | Were held-out protein statistics used in C or D (the protein-id embedding problem)? | The audit found that protein-id models cannot represent an unseen protein (C1). They were not evaluated on C/D test. The protein-agnostic replacements use train rows of the two development proteins only; an assertion in `agnostic_cd.guard` checks that the held-out protein has no row in train or val; label-scramble invariance holds within GPU noise. Honest limit: the recipe (architecture, hyperparameters, selection among models) was chosen while all three proteins' labels were visible on B, so the architecture was not blind to the held-out protein (the weights are). The cleanest development evidence for unseen-protein transfer is the B-based proxy (held-out protein only from B-val rows): mean Spearman about 0.35 against 0.436 in-protein. | Audit C1, M1 (b), section 6, `check5/` |
| 14 | Did external data leak? | The only external dataset used is Buenrostro et al. 2014 MS2 affinity (129,248 sequences, 19 nt), as a derived feature, on B only. Overlap with our library is real (293 of 8,526 MS2 rows are exact matches, 896 within 2 edits). Mitigation: external sequences within 2 edits of any val or test RNA were removed (4,108 of 129,248 for B); after removal 0 val/test sequences have a kept external sequence within 2 edits, or contain an external 19-mer. The check was run only for B; for A, C, D, E the external-feature models were not run (not valid there). The feature gave no gain (macro Spearman 0.409 against 0.409). | `MODEL/FINAL_EVALUATION/audit/check6/external_overlap_audit.json`, `MODEL/TRANSFER_LEARNING/FINDINGS.md` |
| 15 | Could pretrained models (CORAL, OmniBinder, ESM-2) have seen this data? | Cannot be audited from the repository. CORAL = DNABERT-2 RNA encoder + ESM-2 150M protein encoder (`coral-epoch-9`); OmniBinder = `omnibinder-XL.pt`. Their pretraining corpora are not available here and could include related RNA-protein interaction data; the audit lists this as a stated limitation. Mitigations visible in the data: the pretrained features gave no reliable gain over from-scratch models, and features are frozen and label-free. Licence status of the weights is not documented in the files read for this guide and should be confirmed separately. RiNALMo was used only in earlier prior-work probes, not in the final locked model list. | Audit section 3 (CORAL/OMNI bullet), `MODEL/CORAL/FINDINGS.md`, `final_evaluation_manifest.json` `models` list |
| 16 | Were test labels used before the locked evaluation? | No test label was read, used or computed on before the lock. The manifest `final_evaluation_manifest.json` has `locked_at_utc = 2026-12-02T09:36:19Z`; file mtimes: manifest 09:36:19, first test prediction file 09:38:01, first retrained checkpoint 09:38:08; the audit (`leakage_audit.md`) was written at 09:23:07, before the lock. The manifest holds the sha256 of the 9 split manifests, `sequence_table.csv`, `split_config.json`, the evaluation code and the checkpoints. Limits of this evidence: the lock time is self-declared and is corroborated only by file timestamps, not by an external timestamp. | `g1` (locked_at_utc, hashes), `stat` of the files, `MODEL/FINAL_EVALUATION/README.md`, audit check 1f |
| 17 | Could earlier models and decisions have implicitly used the test sets (cross-protocol exposure)? | Yes in a limited sense, and it cannot be removed without changing the splits. Every protocol's test rows are train rows of several other protocols (97.2% (E) to 100% (B, D) of a protocol's test rows are train rows in at least one other protocol: A 98.0%, C 99.3%; audit `check2/exposure_summary.csv`). Model weights are clean (each final model is trained on its own protocol's train rows only), but design choices made under another protocol (e.g. on B) saw those labels. Matrices below. | `g5`, audit check 2 (`check2/`) |
| 18 | What did the independent audit find? | Verdict PASS WITH LIMITATIONS. One critical issue (C1: protein-id models invalid for held-out proteins; corrected by new protein-agnostic models); four major issues (M1 cross-protocol exposure and selection on shared validation; M2 absolute-error metrics on the wrong scale for rank-gauss runs; M3 absolute scale of an unseen protein not identifiable; M4 C is not a clean unseen-protein test); moderate and minor issues listed in the audit. No leakage of test labels into training, scaling, quantile fitting, early stopping or checkpoint selection was found; hashes matched; `validate.py` 166/166. | `MODEL/RESULTS/leakage_audit.md`, `MODEL/FINAL_EVALUATION/audit/README.md` |
| 19 | Is the splitting code itself label-free and reproducible? | Yes. The only `rscore` string in `code/splitting/*.py` is the validator's "no label column" check. A rebuild is documented as byte-identical (`Splitdata/v1/README.md`, 8 pytest tests) with seed 42; this guide did not re-run the rebuild or the pytest suite (a rebuild takes about 3.5 minutes and writes files; it was not needed to verify the frozen files). The independent hashes in section 7 prove the frozen files are untouched. | `code/splitting/`, `g1` |
| 20 | Does the validation set of C/D say anything about unseen proteins? | No. C and D validation contain only the two development proteins (new RNAs, familiar proteins). The unseen-protein result exists only on test. | `g2` (val columns), `Splitdata/v1/README.md` |

### 5.1 Cross-protocol exposure matrices (recomputed, `g5`; identical to audit `check2/matrix_frac_test_rows_in_other_train.csv`, `..._val.csv`)

Fraction of the TEST rows of the row-protocol that are TRAIN rows of the column-protocol (C_x and D_x denote the held-out protein x):

| test of / other train | A | B | C_PP7 | C_MS2 | C_Qb | D_PP7 | D_MS2 | D_Qb | E |
|---|---|---|---|---|---|---|---|---|---|
| A | - | 0.648 | 0.558 | 0.559 | 0.575 | 0.424 | 0.429 | 0.443 | 0.779 |
| B | 0.705 | - | 0.662 | 0.658 | 0.679 | 0.000 | 0.000 | 0.000 | 0.644 |
| C_PP7 | 0.700 | 0.645 | - | 0.827 | 0.827 | 0.000 | 0.645 | 0.645 | 0.775 |
| C_MS2 | 0.700 | 0.644 | 0.828 | - | 0.828 | 0.644 | 0.000 | 0.644 | 0.773 |
| C_Qb | 0.700 | 0.644 | 0.828 | 0.828 | - | 0.644 | 0.644 | 0.000 | 0.770 |
| D_PP7 | 0.711 | 0.000 | 0.000 | 1.000 | 1.000 | - | 0.000 | 0.000 | 0.651 |
| D_MS2 | 0.702 | 0.000 | 1.000 | 0.000 | 1.000 | 0.000 | - | 0.000 | 0.640 |
| D_Qb | 0.701 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | - | 0.641 |
| E | 0.703 | 0.660 | 0.594 | 0.587 | 0.604 | 0.438 | 0.436 | 0.447 | - |

Fraction of the TEST rows of the row-protocol that are VAL rows (used for early stopping and selection) of the column-protocol:

| test of / other val | A | B | C_PP7 | C_MS2 | C_Qb | D_PP7 | D_MS2 | D_Qb | E |
|---|---|---|---|---|---|---|---|---|---|
| A | - | 0.123 | 0.081 | 0.080 | 0.085 | 0.081 | 0.080 | 0.085 | 0.063 |
| B | 0.136 | - | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.105 |
| C_PP7 | 0.150 | 0.140 | - | 0.140 | 0.140 | 0.000 | 0.140 | 0.140 | 0.066 |
| C_MS2 | 0.150 | 0.140 | 0.140 | - | 0.140 | 0.140 | 0.000 | 0.140 | 0.066 |
| C_Qb | 0.149 | 0.140 | 0.140 | 0.140 | - | 0.140 | 0.140 | 0.000 | 0.066 |
| D_PP7 | 0.138 | 0.000 | 0.000 | 0.000 | 0.000 | - | 0.000 | 0.000 | 0.106 |
| D_MS2 | 0.136 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | - | 0.000 | 0.103 |
| D_Qb | 0.133 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | - | 0.106 |
| E | 0.149 | 0.107 | 0.071 | 0.072 | 0.072 | 0.071 | 0.072 | 0.072 | - |

(Differences of one digit in the E and A rows against the audit text, e.g. 0.447 against 0.448 and 0.107 against 0.108, are rounding of the same ratio in different tools.)

How to read it, and consequences for interpretation:
- A row that is test in protocol P and train in protocol Q is a problem only if a model, hyperparameter or design trained or chosen under Q is evaluated on P test. Each final model is trained on its own protocol's train rows, so weights are clean. The influence is through design decisions.
- The zeros are by construction: B test rows are never train rows of any D fold, and D test rows are never train rows of B or of any D fold. The ones show that D test rows (held-out protein X, B-test sequences) are train rows of the C folds of the other two proteins (C_Y and C_Z train on every B-test sequence measured with their proteins, and X is a development protein there). A model trained for C_Y has therefore seen the D_X test rows; this matters only if a C_Y-derived design choice is used for D_X.
- B test (3,434 rows) equals exactly the union of the three D test folds (`g5`). So B test and D test are not independent confirmations.
- C val and D val are identical row sets (B-val rows of the development proteins, `g5`) and are subsets of B val, so every protocol except A and E reuses the B-val sequences for early stopping and selection.
- Consequence: report test numbers as results of one frozen benchmark with shared development history, not as 9 independent experiments, and quote limitation M1 next to them.

---

## 6. What is guaranteed and what is not

| topic | guaranteed (proved by a check) | NOT guaranteed (honest limit) |
|---|---|---|
| Exact sequences | No exact sequence shared among train/val/test in A, B, D, E (`g2`, `g4`). | In C, about 80% of test sequences are exact copies of train sequences (other protein) by design. |
| Replicates and pairs | No replicate group and no (sequence, protein) pair straddles partitions in any protocol (`g4`). | The replicate agreement is a noisy, small-sample quantity (section 9). Only 2 replicate groups are in B test, none in B val. |
| Near duplicates | B and D: every cross-partition pair is >= 3 edits apart (min 3, `g2`). | Edit distance is about sequence, not function: two RNAs 3 edits apart can be nearly identical in structure and binding. A, E and C test have many sequences 1-2 edits from train. |
| Fold / structure | None. | B is not a fold-novel benchmark: 97.76% of val and 96.31% of test sequences share an exact dot-bracket structure with train (`g4`). |
| Neighbourhood integrity | B and D: no <=1-edit cluster split, communities capped at 300 and not split among kept sequences (`g4`, `g6`: 1,669 communities with kept sequences, 0 spread over >1 partition). | A (411) and E (54) split clusters. C: 2 clusters have train and val members (3 edits apart). |
| Unseen protein | C and D: held-out protein has no row in train or val (`validate.py`, `g2`). | C val and D val contain only seen proteins; unseen-protein ability is measured only on test. With only three proteins the result is a case study per fold, not a statistic over proteins. Protein-agnostic models must extrapolate the own-WT distance scalar (audit m5). |
| C is a clean unseen-protein test | No. | 80% to 81% of C test RNAs are in train through another protein; shared RNA scoring axis (rank correlation 0.97 to 0.99). D is the stricter test. |
| D | No test RNA appears in train or val under any protein (`g4`: test_in_train 0.0000). | 42% to 44% of rows are excluded; each test fold has 1,101 to 1,174 measurements; D test sequences are the same as B test sequences. |
| B test vs D test | - | B test (3,434 rows) is exactly the union of D test folds (`g5`), so they are not independent. |
| Validation vs test | Disjoint sequences, B val-test min distance 3. | Reported validation scores are optimistic (same rows stop training and are reported). Ensemble members and the 4-architecture combination were chosen on B val (audit M1, m4); B-val rows are test rows of A, E and C. |
| E | Partitions follow the distance thresholds exactly (`validate.py`). | No buffer: 30.9% of test and 32.6% of val sequences are within 2 edits of train; val is small (672 sequences, 6.6% of rows); families unbalanced: share of each family's sequences in test is PP7 25.5%, Qb 12.5%, MS2 8.7% (`stats/family_balance.csv`), and the composition of E test is PP7 57.7%, Qb 24.6%, MS2 17.2% (`g6`). |
| Protein-agnostic models for C/D | Protein id is absent; no held-out statistic is used. | Absolute-error metrics (MAE, RMSE, R2) for an unseen protein are not interpretable (scale not identifiable; B-proxy R2 negative). Use within-protein rank metrics. |
| Test never touched | Lock before first test prediction (timestamps, section 5, question 16). | The lock time is self-reported and corroborated only by file mtimes. Earlier human decisions were informed by prior-work experiments on other splits whose test sets overlap these sequences (not quantified in these files). |
| External data and pretrained models | External MS2 affinity data cleaned against B val and test (0 residual near matches). | Not run for A, C, D, E. Pretraining corpora of CORAL/OmniBinder/ESM-2 cannot be audited here. |
| Replicate numbers | 55 (sequence, protein) groups, 155 rows, 24 sequences, recomputed (`g8`). | Spearman agreement between repeats ranges from 0.66 (first two measurements) to 0.79 (all pairs); not a strict ceiling (24 sequences are wild types, controls and literature variants). |

---

## 7. How to verify yourself (all read-only)

Environment: `PY=/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python` (has pandas, numpy, scipy, rapidfuzz 3.14.5, networkx). The splitting code's own interpreter, `finalRUN/.venv/bin/python`, also has rapidfuzz.

**1. Hash checks (shell only).**
```
cd /home/ec2-user/SageMaker/finalRUN
sha256sum rawdata/interactions.csv rawdata/RBPs.csv Splitdata/v1/manifests/*.csv Splitdata/v1/sequence_table.csv Splitdata/v1/split_config.json
```
Compare with `Splitdata/v1/split_config.json` and `MODEL/RESULTS/final_evaluation_manifest.json` (or run `g1` below, which does it for you). Expected raw `interactions.csv`: `966779257b538aef9f8f114bc660fb66cc0e11d96b560702eb4e6aee6e1e9ed7`; B manifest `85c65d014bdbc8923f7c3d4e6e0914cb03873ae5dfa4212a5a6c4bdc60f7c519`.

**2. validate.py (166 leakage and integrity checks).** It writes `stats/validation_checks.csv` into its own output folder, so run it on a copy:
```
mkdir -p /tmp/a51_copy/finalRUN/code /tmp/a51_copy/finalRUN/Splitdata
cd /home/ec2-user/SageMaker/finalRUN
cp -r code/splitting /tmp/a51_copy/finalRUN/code/
cp -r rawdata /tmp/a51_copy/finalRUN/
cp -r Splitdata/v1 /tmp/a51_copy/finalRUN/Splitdata/
cd /tmp/a51_copy/finalRUN/code/splitting && $PY validate.py | tail -1
```
Expected last line: `166/166 checks passed`. (Run for this guide; the rewritten `validation_checks.csv` was byte-for-byte identical to the frozen one, and the printed output is stored in `Splitdata/guide_checks/expected_output/validate_py_on_copy.txt`.) `make_splits.py` must never be run in place; `run_all.sh /tmp/a51_rebuild` rebuilds elsewhere for comparison.

**3. Checker scripts written for this guide (`Splitdata/guide_checks/`, print numbers only, write nothing).**
```
cd /home/ec2-user/SageMaker/finalRUN/Splitdata/guide_checks
for s in g1_hashes g2_partitions g3_nearest_train g4_leakage g5_cross_protocol g6_construction g7_c_cluster_detail g8_replicates g9_row_flow; do $PY $s.py > /tmp/$s.txt; done
sha256sum /tmp/g?_*.txt
```
(`FINALRUN` environment variable overrides the project root if you work on a copy.) Runtime: a few seconds each, `g3` and `g6` about a minute (all-pairs distance matrix).

| script | what it proves | sections that quote it |
|---|---|---|
| `g1_hashes.py` | raw, manifest, sequence table and config hashes against both `split_config.json` and the locked evaluation manifest; seed, version, lock time | 1, 7 |
| `g2_partitions.py` | rows, rows per protein, unique sequences per partition; minimum edit distance between partitions per protocol | 2.3, 2.4 |
| `g3_nearest_train.py` | nearest-train distance distribution (B, A, E, C, D); 300-pair pure-Python DP cross-check | 2.5, 5 |
| `g4_leakage.py` | straddling of sequences, ids, replicate groups, pairs and clusters; structure sharing; sequence overlap per protocol; exclusion reasons; no label column | 5, 6 |
| `g5_cross_protocol.py` | exposure matrices; B test equals union of D tests; C/D val equals B val rows | 5.1 |
| `g6_construction.py` | dataset size, share of rows sharing sequences, cluster and community statistics, family shares, candidate scan | 1, 3 |
| `g7_c_cluster_detail.py` | the two clusters in C with members in train and val | 5 (question 5) |
| `g8_replicates.py` | replicate agreement under three pairing rules | 6, 9 |
| `g9_row_flow.py` | row flow between B partitions and C/D partitions | 2.6 |

**4. Independent audit scripts** (already run by the audit; re-runnable): `MODEL/FINAL_EVALUATION/audit/check1_split_integrity.py` etc., output in `MODEL/FINAL_EVALUATION/audit/check1` to `check8`; reproduction loop in `leakage_audit.md` section 11.

### Appendix: sha256 of the stored checker outputs (`Splitdata/guide_checks/expected_output/`)

```
ce38f74b19a649c6a2a5135cba9b2414b395d11fd0b874e16b45d1a4401864f9  g1_hashes.txt
313eb00a5124af08d56a31c477eaaf2bda31fc96e9e0757e5bec05073e241798  g2_partitions.txt
790ead7e6cadb6fd18b217031d4dfc7e9154eeedfef930211fdcf3265e8e894d  g3_nearest_train.txt
a64d36bb9abda62cb9d9325ff97d0419b6561948193cc2a117618cd2070a1a80  g4_leakage.txt
457ba2f0c254a66a221f2e616de98cc14cd81ec2429b1383d2f75753e1374753  g5_cross_protocol.txt
ae844f329a1a317cd0572e2762360db939859593235f05b7e919769ba9ddeb0f  g6_construction.txt
4910ac807a2a05b08be64591ae67781932c86864aa5776d17a460f3583cb4345  g7_c_cluster_detail.txt
2a64be2ca2bd660270b27acbedf19e1b8636be0e4d08e0b7322c7759b66b8294  g8_replicates.txt
a5ad0813cb523932b16f93bd12cd410676268c04203b6b3bf89d07769cae5417  g9_row_flow.txt
614963c4a53fafa94193a22a78ea91dd1781e5ac10ea8c5899e427d416d08205  validate_py_on_copy.txt
```
Sample (`g1_hashes.txt` tail): `file split_config.json e9edfc8afe94800e05b84f337bec0c7c576b2b7e6a1e92ce52aa06b6d45aafcf match_locked_manifest True` then `MISMATCHES 0`. Sample (`g3`): `B_rna_neighbourhood,val,1387,3,3,3,3,4,4,7,0.0000,0.3453,0.6547,479,750,118,40` and `pairs_checked 300 disagreements 0`.

---

## 8. Answers for the jury (ten likely questions)

1. **"Is any test sequence also in training?"** No for A, B, D, E: 0 shared sequences, and 0 replicate groups or RNA-protein pairs straddle partitions (`g2`, `g4`). Only protocol C shares sequences, deliberately, because its question is "new protein, known RNAs"; D is the version where that sharing is removed.
2. **"How similar is the nearest training RNA to a test RNA?"** In B the minimum is 3 edits, median 4, with 71.4% of test sequences at 4 or more edits, measured exactly over all pairs and cross-checked by an independent implementation (`g3`). In D test the same holds (70.3% to 71.8% at 4 or more).
3. **"Could it still be the same fold?"** Yes. 96.3% of B test sequences have an exact dot-bracket structure that also appears in train. B tests new sequence neighbourhoods, not new shapes, and we do not claim otherwise (`g4`).
4. **"Why 3 edits, and why not cluster everything at 2?"** At 2 edits the library chains into two giants holding 64% of sequences; keeping them whole would make val and test come only from isolated variants far from the wild type. So the atom is the 1-edit cluster and the 3-edit separation is enforced by removing 796 boundary sequences (1,974 rows, 7.9%) from val and test only (`g6`).
5. **"Were splits tuned on labels?"** No. The splitting code never reads `rscore`; the four-setting parameter scan and the 200-candidate choice use only sequence statistics (`stats/B_parameter_scan.csv`, `stats/B_candidate_scores.csv`).
6. **"Is the unseen-protein result real?"** Only test (C and D) tests it, and only protein-agnostic models were run there, after the audit found that id-embedding models would have used an untrained vector. C test is partly easy (80% of its RNAs are seen with another protein); D is the strict version. Absolute-error metrics for an unseen protein are not meaningful; use within-protein rank metrics.
7. **"Did validation leak into test?"** Sequences are disjoint and at least 3 edits apart in B. But recipe and ensemble choices were made on B validation, and B-val rows are test rows of other protocols (12.3% of A test, 14.0% of every C test fold, 10.8% of E test), so test sets are not fully independent of design history. We state this as limitation M1.
8. **"Was the test touched before it was frozen?"** The manifest was locked at 2026-12-02T09:36:19Z with hashes of splits, code and checkpoints; the first test prediction file dates from 09:38:01Z and the leakage audit from 09:23:07Z. All 631 registry prediction files audited covered validation rows only. The lock time is corroborated by file timestamps, not by an external clock.
9. **"Could external data or pretrained models contain these labels?"** The only external dataset (MS2 affinity, Buenrostro 2014) was cleaned of anything within 2 edits of B val/test (4,108 of 129,248 removed; 0 residual matches) and gave no gain; the cleaning was done for B only. Pretraining corpora of the pretrained models cannot be audited from here, and the pretrained features did not improve results.
10. **"What did the independent audit find?"** PASS WITH LIMITATIONS. One critical issue (protein-id models invalid for held-out proteins, corrected with protein-agnostic models), four major (shared-validation selection, wrong-scale absolute metrics, unseen-protein scale, C not clean), no label leakage into training, scaling, early stopping or selection; splits unchanged, `validate.py` 166/166.

### Glossary

- **Edit (Levenshtein) distance**: minimum number of single-nucleotide substitutions, insertions and deletions turning one sequence into another.
- **Fold**: here, the dot-bracket secondary structure string of an RNA (e.g. `((((...))))`). "Same fold" means identical string. Do not confuse with a cross-validation fold; C and D "folds" are the three held-out-protein variants.
- **Neighbourhood (unit, cluster)**: set of sequences connected by chains of at most 1 edit; the smallest block that is never split (`cluster_id`).
- **Community**: group of units that are densely connected through 2-edit and 3-edit links, found by Louvain detection, capped at 300 sequences (`community_id`); the block that is assigned whole to a partition.
- **Boundary exclusion (buffer)**: removal of val/test sequences that are within 2 edits of another partition, so that partitions end up at least 3 edits apart (GraphPart-style).
- **Macro Spearman**: Spearman rank correlation computed separately within each protein and then averaged; for C and D test (one protein only) it equals the Spearman within the held-out protein.
- **Held-out protein**: the coat protein whose rows are test in protocol C or D and absent from train and val.
- **Development proteins**: the two proteins that remain in train and val in C and D.
- **Frozen**: manifests identified by sha256 and never regenerated; training code reads them and never rewrites them.
- **rscore**: label; positive-control-versus-negative-control log-likelihood ratio of a dose-response summary; binder threshold 3.5.

---

## 9. Errata (disagreements between earlier documents and the files)

| # | where | statement in the earlier document | what the files say | evidence |
|---|---|---|---|---|
| 1 | `Splitdata/v1/README.md`, section E, limitation 1 | "PP7 designs make up 25% of test, against 9% for MS2" | These are the shares of each family's sequences that fall in test (PP7 25.5%, MS2 8.7%, Qb 12.5%; `stats/family_balance.csv`). The composition of E test is PP7 57.7%, Qb 24.6%, MS2 17.2%, control 0.5%. | `g6`, `stats/family_balance.csv` |
| 2 | `Splitdata/v1/README.md`, B table | kept shares 69.6 / 15.3 / 14.9% | 69.7 / 15.3 / 15.0% (6,313, 1,387, 1,354 of 9,054) | `g6` (rounding only) |
| 3 | worklog, limitation statements | "97.7% of B val folds are in train" | 97.76% (rounds to 97.8%); test 96.31% (README says 96%) | `g4` |
| 4 | `docs/README.md`, "The noise floor" | repeat agreement "rho = 0.757" | 0.757 is the Pearson correlation after clipping to [-20, 50]; Pearson raw 0.636; Spearman of the first two measurements 0.664 (0.674 clipped); all ordered pairs 0.786. The audit reports 0.66 and 0.79. Disagreement on the binder call at 3.5: 10 of 55 under the first-two rule (the document says 11 of 55; its pairing rule is not stated). | `g8` |
| 5 | Problem statement | "Repeats: 55 sites measured two or more times" | 55 (sequence, protein) pairs from only 24 distinct sequences, 155 rows | `g8`, `dataset_audit.json` |
| 6 | `docs/README.md`, known issues | "48 `aptamer_id` values carry more than one `variant_id`" | 24 `aptamer_id` values (recomputed from `rawdata/interactions.csv` and `dataset_audit.json`); one `variant_id` spans two `aptamer_id`s, one sequence has two `aptamer_id`s. 9,851 `aptamer_id` and 9,896 `variant_id` agree. | direct recomputation |
| 7 | `Splitdata/v1/README.md`, B and C | "no <=1-edit cluster is split" is stated for B only; the C description reads as if the C val/train separation were cluster-clean | In C two clusters (U00207, U00923) have members in both train and val, 3 edits apart (B-buffer members moved to train). The separation guarantee (>= 3 edits) still holds. `validate.py` has no cluster-integrity check for C. | `g4`, `g7` |
| 8 | Audit section 3 (ENSEMBLE bullet) | ensemble weights are ridge-stacked on val | The final locked evaluation uses equal-weight means with no fitted weights (`final_evaluation_manifest.json`, `ensemble_rule`; `MODEL/FINAL_EVALUATION/README.md`). Not a contradiction, but the audit bullet describes the earlier blend code, not the final ensembles. | manifest |
| 9 | Audit text | C/D "80-81%" of test shares RNA with train | Rows: 80.2% to 80.8%; sequences: 80.1% to 80.8%. Consistent. | `g4`, audit `check1_stdout.txt` |

No numerical disagreement was found in: the 25,063 / 9,850 / 3 counts, the 97.05% shared-RNA share, the 796 excluded sequences and 1,974 rows, the minimum distances (3, 3, 3), the 166 validation checks, the partition sizes of any protocol, or the nine manifest hashes.

Not verified by this guide (stated so the limits are explicit): the audit's code reading of training scripts (section 5, questions 9 to 12) was not independently repeated; the `pytest` suite and the full rebuild were not re-run; external pretraining corpora and licences of CORAL / OmniBinder / ESM-2 weights were not examined; the effect of prior-work experiments on other splits on human design choices was not quantified.

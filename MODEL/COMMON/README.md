<div align="center">

# 🧰 COMMON shared library
### Shared data, split, feature, metric and logging code used by every model family

![type](https://img.shields.io/badge/type-support%20code-lightgrey)
![models](https://img.shields.io/badge/models-none-lightgrey)
![splits](https://img.shields.io/badge/splits-frozen%20v1-blue)
![metric](https://img.shields.io/badge/primary%20metric-macro%20Spearman-green)

</div>

> The shared code every model family uses: same data, same splits, same metrics, same log. It has no models and no results.

⬅️ [Main README](../../README.md) · [MODEL overview](../README.md)

---

## 🎯 At a glance

| | |
|---|---|
| **Purpose** | Keep data loading, split reading, hand-made features, metrics, the experiment registry and S3 archiving in one place. |
| **What it contains** | `data.py`, `features.py`, `metrics.py`, `registry.py`, `s3util.py`, `download_weights.sh`, `__init__.py`. |
| **Key finding** | Every family reads the same frozen splits and logs the same way. Paths are set from the project root (`finalRUN`): raw data in `rawdata/`, splits in `Splitdata/v1/manifests/`. |
| **Verdict** | Support code only; nothing to score. |

---

## 🔧 Functions

- [**data.py**](data.py): load the table, proteins and frozen splits; encode RNA (one-hot, ids)
- [**features.py**](features.py): k-mer counts, 12 structure descriptors, full feature matrix
- [**metrics.py**](metrics.py): Pearson, Spearman, R2, RMSE, MAE; macro Spearman (primary); grouped bootstrap
- [**registry.py**](registry.py): write or replace rows in `MODEL/RESULTS/experiment_registry.csv`
- [**s3util.py**](s3util.py): archive a folder to S3 and check sizes; restore check
- [**download_weights.sh**](download_weights.sh): fetch ESM2 150M and 650M, DNABERT-2, CORAL repo

<details>
<summary><b>📊 Full function table (inputs and outputs)</b></summary>

| file | function | input | output |
|---|---|---|---|
| `data.py` | `file_sha(path)` | file path | sha256 hex string |
| `data.py` | `load_table()` | none (reads `rawdata/interactions.csv`) | DataFrame with added `row_id` (0..n-1), `seq` (= aptamer_rna), `struct` (= structure) |
| `data.py` | `load_proteins()` | none (reads `rawdata/RBPs.csv`) | dict protein name to amino-acid sequence |
| `data.py` | `load_split(key)` | split key (A, B, C_PP7, C_MS2, C_Qb, D_PP7, D_MS2, D_Qb, E) | dict train / val / test to arrays of `row_id` from the frozen manifest |
| `data.py` | `split_fingerprint(key)` | split key | dict with manifest name, sha256, version v1 |
| `data.py` | `train_val(key)` | split key | train and val `row_id` arrays (test not returned) |
| `data.py` | `onehot(seq)` | RNA string | array 27 x 4 (zero padded) |
| `data.py` | `seq_ids(seq)` | RNA string | int array of length 27, A,C,G,U = 1..4, pad 0 |
| `data.py` | `struct_ids(st)` | dot-bracket string | int array of length 27: "(" =1, ")" =2, other =3, pad 0 |
| `data.py` | `is_assay_protein_allowed(key, protein)` | split key, protein | always True |
| `data.py` | constants | | `PROTEINS` (PP7, MS2, Qb), `PROTOCOLS` (split key to manifest file), `MAXLEN` 27, `NT` ACGU |
| `features.py` | `kmer_counts(seq, k)` | RNA string, k in 1..3 | normalised k-mer frequency vector |
| `features.py` | `struct_desc(st)` | dot-bracket | list of 12 numbers (length, paired fraction, number of "(", stem runs, longest stem, loop totals, hairpin loop size, dots, starts/ends with dot) |
| `features.py` | `build_features(df, use_protein_identity=True, held_out=None)` | table with seq, struct, mfe, edit_dist_*, rbp | matrix: one-hot, 1-3-mers, structure descriptors, GC fraction, mfe, three WT distances, own-WT distance, optional protein one-hot (held-out protein column zeroed) |
| `metrics.py` | `basic(y, p)` | true and predicted values | dict pearson, spearman, r2, rmse, mae, n (NaN if fewer than 3 points or constant) |
| `metrics.py` | `full(y, p, proteins)` | values and protein labels | dict overall, per_protein, and macro_* means (macro_spearman is the primary metric) |
| `metrics.py` | `grouped_bootstrap(y, p, groups, stat, n=500, seed=0)` | values and group labels | dict mean, lo, hi (95% interval, resampling groups) |
| `registry.py` | `log(row)` | dict of registry columns | writes or replaces a row (key: exp_id, split, seed) in `MODEL/RESULTS/experiment_registry.csv`, file-locked |
| `registry.py` | `from_metrics(exp_id, family, arch, hypothesis, split, seed, m, train_m, extra)` | output of `metrics.full` | builds a validation row (status Completed) and calls `log` |
| `s3util.py` | `archive(local_dir, rel, exclude)` | local folder, path under `finalRUN/MODEL` | `aws s3 sync` to the project bucket, then checks file sizes; returns ok, uri, missing |
| `s3util.py` | `restore_check(rel, tmp)` | S3 path | True if sync back to `tmp` succeeds |
| `download_weights.sh` | (script) | env `PY`, `W` | downloads ESM2 150M and 650M, DNABERT-2, clones the CORAL repo; prints manual steps for the CORAL adapter and OmniBinder-XL weights and the sha256 check |

</details>

---

## 📁 Files and how to use them

<details>
<summary><b>Show files and usage</b></summary>

| file | role |
|---|---|
| [`data.py`](data.py), [`features.py`](features.py), [`metrics.py`](metrics.py) | data, features, metrics |
| [`registry.py`](registry.py), [`s3util.py`](s3util.py) | experiment log and S3 archive |
| [`download_weights.sh`](download_weights.sh) | fetches pretrained weights (`bash MODEL/COMMON/download_weights.sh`) |
| [`__init__.py`](__init__.py) | empty, makes it a package |

Use from a family folder (project root on the path; the package uses relative imports):

```python
from MODEL.COMMON import data, metrics
```

</details>

---

## ⚠️ Caveats

> **Read this before using it.**
> - `load_split` returns test row ids too. Callers must not read test data during training or selection.
> - `build_features` with `held_out` only zeroes the held-out protein column; it does not remove protein-specific distance features (own-WT distance uses the row's protein).
> - `registry.log` overwrites a row with the same exp_id, split and seed.
> - `from_metrics` writes validation columns only.
> - The S3 bucket name and prefix are hard-coded in `s3util.py`.

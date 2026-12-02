# code/splitting: code that creates the data splits

Builds `Splitdata/v1/` from `rawdata/`, then audits, validates and summarises it.

| file | what it does |
|---|---|
| `run_all.sh` | runs the full pipeline below in order |
| `make_splits.py` | creates the split manifests A to E |
| `audit.py` | leakage audit of every split |
| `validate.py` | consistency checks on the manifests |
| `stats.py` | split statistics |
| `figures.py` | split figures |
| `common.py` | shared helpers |
| `tests/test_splits.py` | unit tests |
| `requirements.lock.txt` | exact package versions |

Run `bash code/splitting/run_all.sh` from the repository root (about 3.5 minutes on 4 CPUs).

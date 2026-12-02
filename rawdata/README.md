# rawdata: the data provided by the hackathon

The two original A51 hackathon files, unmodified. Every split, feature and model in this repository is built from these two files.

| file | rows | what it is |
|---|---|---|
| `interactions.csv` | 25,063 | 9,850 designed RNA hairpins measured against 3 coat proteins (PP7, MS2, Qb); target column `rscore` |
| `RBPs.csv` | 3 | the three coat proteins: amino-acid and nucleotide sequence, source phage, wild-type binding site |

Join `interactions.rbp` to `RBPs.name`. The full column description is in `docs/README.md`.

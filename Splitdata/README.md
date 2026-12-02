# Splitdata: the train / validation / test splits we created

Splits built from `rawdata/` by the code in `code/splitting/` (seed 42, frozen as version `v1`). They are designed to avoid leakage, because 97% of rows share their RNA with another row.

| split | manifest | what is held out |
|---|---|---|
| A | `v1/manifests/A_rna_site.csv` | unseen RNA sites |
| B | `v1/manifests/B_rna_neighbourhood.csv` | unseen sequence neighbourhoods |
| C | `v1/manifests/C_lopo_{PP7,MS2,Qb}.csv` | leave one protein out |
| D | `v1/manifests/D_dual_cold_{PP7,MS2,Qb}.csv` | unseen protein and unseen RNA neighbourhood |
| E | `v1/manifests/E_wt_distance.csv` | RNAs far from the wild-type sites |

- `v1/`: manifests, `sequence_table.csv`, `split_config.json`, statistics and figures (details in `v1/README.md`)
- `SPLIT_AND_LEAKAGE_GUIDE.md`: how the splits work and how leakage was checked
- `guide_checks/`: scripts that verify the claims in the guide

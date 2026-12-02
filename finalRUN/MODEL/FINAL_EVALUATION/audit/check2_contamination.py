from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "check2"
raw = pd.read_csv(ROOT / "rawdata" / "interactions.csv")
raw["row_id"] = np.arange(len(raw))
names = {"A": "A_rna_site", "B": "B_rna_neighbourhood", "C_PP7": "C_lopo_PP7", "C_MS2": "C_lopo_MS2", "C_Qb": "C_lopo_Qb",
         "D_PP7": "D_dual_cold_PP7", "D_MS2": "D_dual_cold_MS2", "D_Qb": "D_dual_cold_Qb", "E": "E_wt_distance"}
part = {}
for k, n in names.items():
    m = pd.read_csv(ROOT / "Splitdata" / "v1" / "manifests" / f"{n}.csv").set_index("row_id")
    part[k] = m["partition"].reindex(raw.row_id)
part = pd.DataFrame(part)
seq = raw["aptamer_rna"]
rows = []
for p in names:
    t = part[p] == "test"
    ts = set(seq[t])
    for q in names:
        if q == p:
            continue
        r = {"test_of": p, "n_test_rows": int(t.sum()), "n_test_seqs": len(ts), "other_protocol": q}
        for pn in ["train", "val", "test", "excluded"]:
            r[f"rows_in_{pn}"] = int((t & (part[q] == pn)).sum())
            r[f"frac_rows_in_{pn}"] = round(r[f"rows_in_{pn}"] / t.sum(), 4)
        for pn in ["train", "val"]:
            qs = set(seq[part[q] == pn])
            r[f"seqs_in_{pn}"] = len(ts & qs)
            r[f"frac_seqs_in_{pn}"] = round(len(ts & qs) / len(ts), 4)
        rows.append(r)
R = pd.DataFrame(rows)
R.to_csv(OUT / "test_rows_in_other_protocols_long.csv", index=False)
for pn in ["train", "val"]:
    R.pivot(index="test_of", columns="other_protocol", values=f"frac_rows_in_{pn}").reindex(index=list(names), columns=list(names)).to_csv(OUT / f"matrix_frac_test_rows_in_other_{pn}.csv")
    R.pivot(index="test_of", columns="other_protocol", values=f"rows_in_{pn}").reindex(index=list(names), columns=list(names)).to_csv(OUT / f"matrix_rows_test_rows_in_other_{pn}.csv")
    R.pivot(index="test_of", columns="other_protocol", values=f"frac_seqs_in_{pn}").reindex(index=list(names), columns=list(names)).to_csv(OUT / f"matrix_frac_test_seqs_in_other_{pn}.csv")
pd.set_option("display.width", 250)
print("fraction of each protocol's TEST rows that are TRAIN rows in other protocols (row = test of, col = other protocol train)")
print(pd.read_csv(OUT / "matrix_frac_test_rows_in_other_train.csv", index_col=0).round(3))
print("... that are VAL rows")
print(pd.read_csv(OUT / "matrix_frac_test_rows_in_other_val.csv", index_col=0).round(3))
print("sequence level, train")
print(pd.read_csv(OUT / "matrix_frac_test_seqs_in_other_train.csv", index_col=0).round(3))
b = part["B"]
summ = []
for p in names:
    t = part[p] == "test"
    anytrain = (part.drop(columns=p)[t] == "train").any(axis=1)
    anyval = (part.drop(columns=p)[t] == "val").any(axis=1)
    summ.append({"protocol": p, "n_test_rows": int(t.sum()), "rows_train_in_any_other": int(anytrain.sum()), "frac": round(anytrain.mean(), 4),
                 "rows_val_in_any_other": int(anyval.sum()), "frac_val": round(anyval.mean(), 4),
                 "rows_in_B_train": int((t & (b == "train")).sum()), "rows_in_B_val": int((t & (b == "val")).sum()), "rows_in_B_test": int((t & (b == "test")).sum()), "rows_in_B_excluded": int((t & (b == "excluded")).sum())})
S = pd.DataFrame(summ)
S.to_csv(OUT / "exposure_summary.csv", index=False)
print(S.to_string())

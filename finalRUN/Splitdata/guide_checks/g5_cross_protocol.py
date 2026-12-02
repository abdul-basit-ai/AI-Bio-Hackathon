import numpy as np
import pandas as pd

from gc_common import MANIFESTS, load_manifest

M = {n: load_manifest(n).set_index("row_id")["partition"] for n in MANIFESTS}
short = {n: n.replace("_rna_site", "").replace("_rna_neighbourhood", "").replace("_wt_distance", "").replace("_lopo", "").replace("_dual_cold", "") for n in MANIFESTS}
for target in ["train", "val"]:
    t = pd.DataFrame(index=[short[n] for n in MANIFESTS], columns=[short[n] for n in MANIFESTS], dtype=float)
    for a in MANIFESTS:
        test = M[a] == "test"
        for b in MANIFESTS:
            if a != b:
                t.loc[short[a], short[b]] = round(float((M[b][test] == target).mean()), 3)
    print(f"fraction of TEST rows of row-protocol that are {target.upper()} rows of column-protocol")
    print(t.to_string())
    print()

b_test = set(M["B_rna_neighbourhood"].index[M["B_rna_neighbourhood"] == "test"])
d_union = set()
for p in ["PP7", "MS2", "Qb"]:
    d = M[f"D_dual_cold_{p}"]
    d_union |= set(d.index[d == "test"])
print("B test rows", len(b_test), "union of D test rows", len(d_union), "equal", b_test == d_union)

b = M["B_rna_neighbourhood"]
bval = set(b.index[b == "val"])
for p in ["PP7", "MS2", "Qb"]:
    c = M[f"C_lopo_{p}"]
    cval = set(c.index[c == "val"])
    d = M[f"D_dual_cold_{p}"]
    dval = set(d.index[d == "val"])
    print(f"C_{p} val rows {len(cval)} subset of B val {cval <= bval}; D_{p} val rows {len(dval)} equal C val {cval == dval}")
    ctr = set(c.index[c == "train"])
    print(f"C_{p} train contains B-test rows: {len(ctr & b_test)} of {len(b_test)} B test rows (dev proteins)")
print("B val rows", len(bval), "share of all rows", round(len(bval) / len(b), 4))

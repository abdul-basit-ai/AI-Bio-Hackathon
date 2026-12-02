import pandas as pd

from gc_common import PROTEINS, load_manifest

b = load_manifest("B_rna_neighbourhood").set_index("row_id")
for held in PROTEINS:
    for proto in ["C_lopo", "D_dual_cold"]:
        m = load_manifest(f"{proto}_{held}").set_index("row_id")
        df = pd.DataFrame({"B": b["partition"], "role": (m["protein_id"] == held).map({True: f"{held}(held-out)", False: "dev protein"}), "to": m["partition"]})
        t = df.groupby(["role", "B", "to"]).size().unstack(fill_value=0)
        print(f"{proto} {held}: rows by (protein role, split B partition) -> partition in this protocol")
        print(t.to_string())
        print()
a = load_manifest("A_rna_site").set_index("row_id")["partition"]
e = load_manifest("E_wt_distance").set_index("row_id")["partition"]
print("A partition x B partition (rows)")
print(pd.crosstab(a, b["partition"]).to_string())
print("E partition x B partition (rows)")
print(pd.crosstab(e, b["partition"]).to_string())

import numpy as np

from gc_common import load_manifest, load_seqs, dist_matrix

seqs = load_seqs()
sid = {s: i for i, s in enumerate(seqs["sequence_id"])}
D = dist_matrix(seqs["aptamer_rna"].values)
np.fill_diagonal(D, 255)
for held in ["PP7", "MS2", "Qb"]:
    m = load_manifest(f"C_lopo_{held}")
    k = m[m["partition"].isin(["train", "val"])]
    n = k.groupby("cluster_id")["partition"].nunique()
    bad = n[n > 1].index.tolist()
    print("C", held, "clusters with sequences in both train and val:", bad)
    for c in bad:
        sub = k[k["cluster_id"] == c].drop_duplicates("sequence_id")
        tr = [sid[x] for x in sub.loc[sub["partition"] == "train", "sequence_id"]]
        va = [sid[x] for x in sub.loc[sub["partition"] == "val", "sequence_id"]]
        print("  cluster", c, "train seqs", len(tr), "val seqs", len(va), "min edit train-val inside cluster", int(D[np.ix_(tr, va)].min()), "cluster size in library", int((seqs["cluster_id"] == c).sum()))
b = seqs[seqs["split_B"] == "excluded"]
print("B excluded sequences that belong to a cluster with kept sequences:", int(b["cluster_id"].isin(seqs.loc[seqs["split_B"] != "excluded", "cluster_id"]).sum()), "of", len(b))

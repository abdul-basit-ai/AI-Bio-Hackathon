import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from gc_common import load_manifest, load_seqs, load_raw, dist_matrix

raw = load_raw()
seqs = load_seqs()
n = len(seqs)
print("rows", len(raw), "unique sequences", raw["aptamer_rna"].nunique(), "aptamer_id", raw["aptamer_id"].nunique(), "variant_id", raw["variant_id"].nunique())
print("rows per protein", raw["rbp"].value_counts().to_dict(), "rscore min/max/median", raw["rscore"].min(), raw["rscore"].max(), round(raw["rscore"].median(), 3))
print("unique RNA-protein pairs", len(raw.drop_duplicates(["aptamer_rna", "rbp"])))
sh = raw.groupby("aptamer_rna")["rbp"].transform("size") > 1
print("share of rows sharing sequence with another row", round(float(sh.mean()), 4))
print("sequences measured against 3 proteins", int((seqs["n_proteins"] == 3).sum()), "2", int((seqs["n_proteins"] == 2).sum()), "1", int((seqs["n_proteins"] == 1).sum()))
print("length range", seqs["length"].min(), seqs["length"].max())

D = dist_matrix(seqs["aptamer_rna"].values)
np.fill_diagonal(D, 255)
nn = D.min(axis=1)
print("share of sequences with another sequence within 1 edit", round(float((nn <= 1).mean()), 4), "within 2", round(float((nn <= 2).mean()), 4))
for k in (1, 2, 3):
    i, j = np.nonzero(np.triu(D <= k, 1))
    A = sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)).tocsr()
    nc, lab = connected_components(A, directed=False)
    sz = np.bincount(lab)
    top2 = np.sort(sz)[-2:].sum() / n
    print(f"single-linkage at <={k} edits: clusters {nc}, largest {sz.max()}, share in two largest {top2:.3f}")

print("sequence table units (cluster_id)", seqs["cluster_id"].nunique(), "largest", int(seqs["cluster_id"].value_counts().max()))
print("sequence table communities (community_id)", seqs["community_id"].nunique(), "largest", int(seqs["community_id"].value_counts().max()))
print("communities above 300", int((seqs["community_id"].value_counts() > 300).sum()))
for col in ["split_A", "split_B", "split_E"]:
    print(col, seqs[col].value_counts().to_dict())
for col in ["split_A", "split_B", "split_E"]:
    c = seqs.groupby("community_id")[col].nunique()
    print(col, "communities spread over more than one partition (excluded counted as a partition)", int((c > 1).sum()))
kept = seqs[seqs["split_B"] != "excluded"]
c = kept.groupby("community_id")["split_B"].nunique()
print("split_B communities with kept sequences in more than one partition", int((c > 1).sum()), "of", int(len(c)))
print("kept B shares", (kept["split_B"].value_counts(normalize=True)).round(4).to_dict())
fam = kept.groupby("family")["split_B"].value_counts(normalize=True).round(4)
print(fam.to_string())
ex = seqs[seqs["split_B"] == "excluded"]
print("excluded sequences", len(ex), "rows", int(ex["n_rows"].sum()))
print("E: train max parent_wt_dist", int(seqs.loc[seqs["split_E"] == "train", "parent_wt_dist"].max()), "val range", int(seqs.loc[seqs["split_E"] == "val", "parent_wt_dist"].min()), int(seqs.loc[seqs["split_E"] == "val", "parent_wt_dist"].max()), "test min", int(seqs.loc[seqs["split_E"] == "test", "parent_wt_dist"].min()))
print("E family share of test", seqs.loc[seqs["split_E"] == "test", "family"].value_counts(normalize=True).round(3).to_dict())

import pandas as pd
from gc_common import V1
cs = pd.read_csv(V1 / "stats" / "B_candidate_scores.csv")
print("B candidates", len(cs), "best candidate", int(cs.loc[cs["score"].idxmin(), "candidate"]), "best score", round(float(cs["score"].min()), 4), "median score", round(float(cs["score"].median()), 4), "excluded range", int(cs["removed"].min()), int(cs["removed"].max()))
print(pd.read_csv(V1 / "stats" / "B_parameter_scan.csv").to_string(index=False))

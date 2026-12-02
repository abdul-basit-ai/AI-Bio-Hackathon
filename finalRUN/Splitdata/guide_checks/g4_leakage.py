import numpy as np

from gc_common import MANIFESTS, load_manifest, load_seqs, load_raw

raw = load_raw()
seqs = load_seqs()
print("protocol,fold,parts_checked,seq_straddle,aptamer_id_straddle,variant_id_straddle,replicate_group_straddle,seq_protein_pair_straddle,le1_cluster_straddle,rows_total,rows_missing_or_dup")


def straddle(m, key, parts):
    s = m[m["partition"].isin(parts) & (m[key] != "")]
    return int((s.groupby(key)["partition"].nunique() > 1).sum())


for name in MANIFESTS:
    m = load_manifest(name)
    parts = ["train", "val"] if name.startswith("C_") else ["train", "val", "test"]
    pairs = m[m["partition"].isin(parts)].groupby(["sequence_id", "protein_id"])["partition"].nunique()
    kept = m[m["partition"].isin(parts)]
    cl = int((kept.groupby("cluster_id")["partition"].nunique() > 1).sum())
    bad = len(m) != len(raw) or (not m["row_id"].is_unique) or set(m["row_id"]) != set(raw["row_id"])
    print(f"{name},{m['fold'].iloc[0]},{'/'.join(parts)},{straddle(m,'sequence_id',parts)},{straddle(m,'aptamer_id',parts)},{straddle(m,'variant_id',parts)},{straddle(m,'replicate_group',parts)},{int((pairs>1).sum())},{cl},{len(m)},{int(bad)}")

print()
print("replicate groups: n_groups, n_rows, n_sequences, partition of each group in A,B,E (counts of groups per partition)")
rg = raw[raw["replicate_group"] != ""]
print(rg["replicate_group"].nunique(), len(rg), rg["aptamer_rna"].nunique())
for name in ["A_rna_site", "B_rna_neighbourhood", "E_wt_distance"]:
    m = load_manifest(name)
    g = m[m["replicate_group"] != ""].groupby("replicate_group")["partition"].first().value_counts().to_dict()
    print(name, g)

print()
print("structure (exact dot-bracket) seen in train: share of val/test sequences")
st = seqs.set_index("sequence_id")["structure"]
for name in ["A_rna_site", "B_rna_neighbourhood", "E_wt_distance", "D_dual_cold_PP7", "D_dual_cold_MS2", "D_dual_cold_Qb"]:
    m = load_manifest(name)
    tr = set(st[m.loc[m["partition"] == "train", "sequence_id"].unique()])
    for p in ["val", "test"]:
        q = m.loc[m["partition"] == p, "sequence_id"].unique()
        print(name, p, len(q), round(float(np.mean([st[x] in tr for x in q])), 4))

print()
print("same RNA in other partitions through other proteins (sequence-level, any protein), share of sequences of partition X also present in partition Y")
for name in MANIFESTS:
    m = load_manifest(name)
    S = {p: set(m.loc[m["partition"] == p, "sequence_id"]) for p in ["train", "val", "test"]}
    out = []
    for a, b in [("test", "train"), ("test", "val"), ("val", "train")]:
        out.append(f"{a}_in_{b}={len(S[a] & S[b]) / max(len(S[a]), 1):.4f}")
    print(name, m["fold"].iloc[0], " ".join(out))

print()
print("excluded rows: reasons")
for name in MANIFESTS:
    m = load_manifest(name)
    print(name, m.loc[m["partition"] == "excluded", "exclusion_reason"].value_counts().to_dict())

print()
print("label column present in any manifest:", any("rscore" in load_manifest(n).columns for n in MANIFESTS))

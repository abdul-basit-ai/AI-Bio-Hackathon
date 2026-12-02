import numpy as np

from gc_common import MANIFESTS, PARTS, PROTEINS, load_manifest, load_seqs, dist_matrix

seqs = load_seqs()
sid = {s: i for i, s in enumerate(seqs["sequence_id"])}
D = dist_matrix(seqs["aptamer_rna"].values)
np.fill_diagonal(D, 255)

print("protocol,fold,partition,rows,PP7,MS2,Qb,unique_sequences,unique_aptamer_id")
for name in MANIFESTS:
    m = load_manifest(name)
    for p in PARTS:
        s = m[m["partition"] == p]
        if len(s) == 0:
            continue
        pr = s["protein_id"].value_counts()
        print(",".join(map(str, [name, m["fold"].iloc[0], p, len(s), pr.get("PP7", 0), pr.get("MS2", 0), pr.get("Qb", 0), s["sequence_id"].nunique(), s["aptamer_id"].nunique()])))

print()
print("protocol,fold,pair,min_edit_distance")
for name in MANIFESTS:
    m = load_manifest(name)
    sets = {p: np.array(sorted({sid[x] for x in m.loc[m["partition"] == p, "sequence_id"]})) for p in ["train", "val", "test"]}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        if len(sets[a]) and len(sets[b]):
            d = int(D[np.ix_(sets[a], sets[b])].min())
            n_shared = len(set(sets[a]) & set(sets[b]))
            print(f"{name},{m['fold'].iloc[0]},{a}->{b},{0 if n_shared else d},shared_sequences={n_shared}")

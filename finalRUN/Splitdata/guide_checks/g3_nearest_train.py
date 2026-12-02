import numpy as np

from gc_common import load_manifest, load_seqs, dist_matrix, py_lev

seqs = load_seqs()
sid = {s: i for i, s in enumerate(seqs["sequence_id"])}
S = seqs["aptamer_rna"].values
D = dist_matrix(S)
np.fill_diagonal(D, 255)


def nn(m, part):
    tr = np.array(sorted({sid[x] for x in m.loc[m["partition"] == "train", "sequence_id"]}))
    q = np.array(sorted({sid[x] for x in m.loc[m["partition"] == part, "sequence_id"]}))
    sub = D[np.ix_(q, tr)].astype(int)
    return q, tr, sub.min(axis=1), sub.argmin(axis=1)


print("split,partition,n_seq,min,p1,p5,p25,median,p75,max,share_le2,share_eq3,share_ge4,hist_3,hist_4,hist_5,hist_6plus")
for name, part in [("B_rna_neighbourhood", "val"), ("B_rna_neighbourhood", "test"), ("A_rna_site", "val"), ("A_rna_site", "test"),
                   ("E_wt_distance", "val"), ("E_wt_distance", "test"),
                   ("D_dual_cold_PP7", "test"), ("D_dual_cold_MS2", "test"), ("D_dual_cold_Qb", "test"),
                   ("C_lopo_PP7", "val"), ("C_lopo_MS2", "val"), ("C_lopo_Qb", "val"),
                   ("C_lopo_PP7", "test"), ("C_lopo_MS2", "test"), ("C_lopo_Qb", "test")]:
    m = load_manifest(name)
    q, tr, d, _ = nn(m, part)
    pc = np.percentile(d, [1, 5, 25, 50, 75])
    h = [int((d == k).sum()) for k in (3, 4, 5)] + [int((d >= 6).sum())]
    print(f"{name},{part},{len(q)},{d.min()},{pc[0]:.0f},{pc[1]:.0f},{pc[2]:.0f},{pc[3]:.0f},{pc[4]:.0f},{d.max()},{(d <= 2).mean():.4f},{(d == 3).mean():.4f},{(d >= 4).mean():.4f},{h[0]},{h[1]},{h[2]},{h[3]}")

print()
print("pure python Levenshtein cross-check of the 300 closest B val/test -> train pairs")
m = load_manifest("B_rna_neighbourhood")
bad = 0
n = 0
for part in ["val", "test"]:
    q, tr, d, arg = nn(m, part)
    order = np.argsort(d, kind="stable")[:150]
    for k in order:
        a, b = S[q[k]], S[tr[arg[k]]]
        full = min(py_lev(a, S[t]) for t in tr[np.argsort(D[q[k], tr])[:25]])
        n += 1
        if py_lev(a, b) != d[k] or full != d[k]:
            bad += 1
print("pairs_checked", n, "disagreements", bad)

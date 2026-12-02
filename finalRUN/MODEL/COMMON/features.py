import itertools

import numpy as np

from .data import MAXLEN, NT, PROTEINS

KMERS = {k: ["".join(p) for p in itertools.product(NT, repeat=k)] for k in (1, 2, 3)}
WT_COL = {"PP7": "edit_dist_pp7", "MS2": "edit_dist_ms2", "Qb": "edit_dist_qb"}


def kmer_counts(seq, k):
    idx = {m: i for i, m in enumerate(KMERS[k])}
    v = np.zeros(len(idx), dtype=np.float32)
    for i in range(len(seq) - k + 1):
        v[idx[seq[i : i + k]]] += 1
    return v / max(1, len(seq) - k + 1)


def struct_desc(st):
    n = len(st)
    paired = st.count("(") + st.count(")")
    runs = []
    cur = 0
    for c in st:
        if c == "(":
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)
    loops = []
    cur = 0
    inside = False
    for c in st:
        if c == ".":
            cur += 1
        else:
            if cur:
                loops.append(cur)
            cur = 0
    if cur:
        loops.append(cur)
    hp = 0
    i = st.find("(")
    j = st.rfind(")")
    if i >= 0 and j >= 0:
        last_open = st.rfind("(")
        first_close = st.find(")")
        hp = first_close - last_open - 1
    return [
        n, paired / n, st.count("(") , len(runs), max(runs) if runs else 0,
        sum(loops), max(loops) if loops else 0, len(loops), hp,
        st.count("."), int(st.startswith(".")), int(st.endswith(".")),
    ]


def build_features(df, use_protein_identity=True, held_out=None):
    seqs = df["seq"].tolist()
    sts = df["struct"].tolist()
    rows = []
    for s, st in zip(seqs, sts):
        oh = np.zeros((MAXLEN, 4), dtype=np.float32)
        for i, c in enumerate(s):
            oh[i, NT.index(c)] = 1
        f = [oh.ravel(), kmer_counts(s, 1), kmer_counts(s, 2), kmer_counts(s, 3), np.array(struct_desc(st), dtype=np.float32)]
        rows.append(np.concatenate(f))
    X = np.vstack(rows)
    gc = np.array([(s.count("G") + s.count("C")) / len(s) for s in seqs], dtype=np.float32)[:, None]
    mfe = df["mfe"].to_numpy(np.float32)[:, None]
    wt = df[["edit_dist_pp7", "edit_dist_ms2", "edit_dist_qb"]].to_numpy(np.float32)
    own = np.array([df[WT_COL[p]].iloc[i] for i, p in enumerate(df["rbp"])], dtype=np.float32)[:, None]
    ohp = np.stack([(df["rbp"] == p).to_numpy(np.float32) for p in PROTEINS], axis=1)
    if held_out is not None:
        ohp[:, PROTEINS.index(held_out)] = 0
    parts = [X, gc, mfe, wt, own]
    if use_protein_identity:
        parts.append(ohp)
    return np.hstack(parts)

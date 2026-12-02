import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from MODEL.COMMON import data as D

L = 27
CACHE = HERE / "cache" / "features_v3.npz"
SUF = {"T": 0, "CT": 1}
BUCKETS = [(0, 18), (19, 20), (21, 24), (25, 25), (26, 99)]


def pairs_of(st):
    stack, out = [], []
    for i, c in enumerate(st):
        if c == "(":
            stack.append(i)
        elif c == ")":
            out.append((stack.pop(), i))
    return out


def roles(st):
    n = len(st)
    pr = {}
    for i, j in pairs_of(st):
        pr[i] = j
        pr[j] = i
    out = np.zeros((n, 9), dtype=np.float32)
    opens = [i for i, c in enumerate(st) if c == "("]
    first = min(opens) if opens else n
    closes = [i for i, c in enumerate(st) if c == ")"]
    last = max(closes) if closes else -1
    parent = [-1] * n
    stack = []
    children = {}
    for i, c in enumerate(st):
        if c == "(":
            if stack:
                children.setdefault(stack[-1], []).append(i)
            stack.append(i)
        elif c == ")":
            stack.pop()
        else:
            parent[i] = stack[-1] if stack else -1
    apexes = []
    for i, c in enumerate(st):
        if c == "(" and not children.get(i):
            apexes.append((i + pr[i]) / 2.0)
    for i, c in enumerate(st):
        if c in "()":
            out[i, 0] = 1
        elif parent[i] == -1:
            if i < first:
                out[i, 4] = 1
            elif i > last:
                out[i, 5] = 1
            else:
                out[i, 3] = 1
        else:
            a = parent[i]
            ch = children.get(a, [])
            if not ch:
                out[i, 1] = 1
            elif len(ch) == 1:
                cc = ch[0]
                left = cc - a - 1
                right = pr[a] - pr[cc] - 1
                if left == 0 or right == 0:
                    out[i, 2] = 1
                else:
                    out[i, 3] = 1
            else:
                out[i, 3] = 1
        out[i, 6] = (min(abs(i - a) for a in apexes) / L) if apexes else 1.0
        out[i, 7] = (n - 1 - i) / L
        out[i, 8] = i / max(n - 1, 1)
    return out


def struct_stats(st):
    ps = sorted(pairs_of(st))
    pset = set(ps)
    nbp = len(ps)
    best = 0
    for (i, j) in ps:
        if (i - 1, j + 1) in pset:
            continue
        k = 0
        while (i + k, j - k) in pset:
            k += 1
        best = max(best, k)
    loop = 0
    for (i, j) in ps:
        if all(st[k] == "." for k in range(i + 1, j)):
            loop = max(loop, j - i - 1)
    return nbp, best, loop, pset


def align_map(a, b):
    n, m = len(a), len(b)
    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    dp[:, 0] = np.arange(n + 1)
    dp[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i, j] = min(dp[i - 1, j - 1] + (a[i - 1] != b[j - 1]), dp[i - 1, j] + 1, dp[i, j - 1] + 1)
    mp = [-1] * n
    i, j = n, m
    while i > 0 and j > 0:
        if dp[i, j] == dp[i - 1, j - 1] + (a[i - 1] != b[j - 1]):
            mp[i - 1] = j - 1
            i -= 1
            j -= 1
        elif dp[i, j] == dp[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return mp, int(dp[n, m])


def wt_feats(seq, st, wt_seq, wt_st):
    nb, sl, lp, _ = struct_stats(st)
    wb, ws, wl, wset = struct_stats(wt_st)
    mp, ed = align_map(seq, wt_seq)
    shared = 0
    for i, j in pairs_of(st):
        if mp[i] >= 0 and mp[j] >= 0 and (min(mp[i], mp[j]), max(mp[i], mp[j])) in wset:
            shared += 1
    return [nb - wb, sl - ws, lp - wl, shared, ed]


def build():
    import RNA

    d = D.load_table()
    n = len(d)
    rb = pd.read_csv(D.RAW / "RBPs.csv").set_index("name")
    nodex_roles = np.zeros((n, L, 9), dtype=np.float32)
    psoft = np.zeros((n, L, L), dtype=np.float32)
    punp = np.zeros((n, L), dtype=np.float32)
    typed = np.zeros((n, 5, L, L), dtype=np.uint8)
    wt = np.zeros((n, 5), dtype=np.float32)
    cat = np.zeros((n, 2), dtype=np.int64)
    pf_cache = {}
    for r, (s, t, p, suf, sl) in enumerate(zip(d.seq.values, d.struct.values, d.rbp.values, d.suffix.values, d.site_length.values)):
        k = len(s)
        nodex_roles[r, :k] = roles(t)
        if s not in pf_cache:
            fc = RNA.fold_compound(s)
            _, mfe = fc.mfe()
            fc.exp_params_rescale(mfe)
            fc.pf()
            bp = np.array(fc.bpp())[1:k + 1, 1:k + 1]
            bp = bp + bp.T
            pf_cache[s] = (bp.astype(np.float32), (1 - bp.sum(1)).clip(0, 1).astype(np.float32))
        bp, pu = pf_cache[s]
        psoft[r, :k, :k] = np.where(bp > 0.05, bp, 0)
        punp[r, :k] = pu
        ps = pairs_of(t)
        pset = set(ps)
        for i, j in ps:
            a, b = s[i], s[j]
            pr_ = {a, b}
            ty = 0 if pr_ == {"G", "C"} else 1 if pr_ == {"A", "U"} else 2 if pr_ == {"G", "U"} else 3
            typed[r, ty, i, j] = 1
            typed[r, ty, j, i] = 1
            if (i + 1, j - 1) in pset:
                for x, y in [(i, i + 1), (j, j - 1), (i, j - 1), (j, i + 1)]:
                    typed[r, 4, x, y] = 1
                    typed[r, 4, y, x] = 1
        wt[r] = wt_feats(s, t, rb.loc[p, "wt_binding_site_rna"], rb.loc[p, "wt_binding_site_structure"])
        cat[r, 0] = SUF.get(suf, 2)
        cat[r, 1] = next(i for i, (lo, hi) in enumerate(BUCKETS) if lo <= sl <= hi)
    np.savez_compressed(CACHE, roles=nodex_roles, psoft=psoft, punp=punp, typed=typed, wt=wt, cat=cat)


def load():
    if not CACHE.exists():
        build()
    return dict(np.load(CACHE))


if __name__ == "__main__":
    f = load()
    for k, v in f.items():
        print(k, v.shape, v.dtype, float(v.mean()))

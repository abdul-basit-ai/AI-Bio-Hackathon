import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.model_selection import GroupKFold

from fcommon import *

d = table()
m = split().reset_index(drop=True)
tr = m[m.partition == "train"].row_id.to_numpy()
va = m[m.partition == "val"].row_id.to_numpy()
cl = m.set_index("row_id").cluster_id
y = d.rscore.to_numpy()
prot = d.rbp.to_numpy()
rg = np.zeros(len(d))
for p in PROTS:
    s = np.sort(y[tr[prot[tr] == p]])
    mk = prot == p
    rg[mk] = norm.ppf(np.clip((np.searchsorted(s, y[mk]) + 0.5) / (len(s) + 1), 1e-4, 1 - 1e-4))
zg = (y - y[tr].mean()) / y[tr].std()
pid = np.array([PROTS.index(p) for p in prot])

b10 = np.load(MODEL / "OMNI/cache/block10.npy", mmap_mode="r")
G = np.load(RES / "qc_gnn_pooled_B.npz")
gid = G["row_id"]
pos = {r: i for i, r in enumerate(gid)}
oh = np.stack([data.onehot(s).reshape(-1) for s in d.seq.to_numpy()]).astype(np.float32)


def omni(sel):
    ids = np.concatenate([tr, va])
    x = np.asarray(b10[ids][:, sel, :], dtype=np.float32).reshape(len(ids), -1)
    full = np.zeros((len(d), x.shape[1]), np.float32)
    full[ids] = x
    return full


def gnn(s):
    ids = np.concatenate([tr, va])
    x = G[f"gnn_s{s}"]
    full = np.zeros((len(d), x.shape[1]), np.float32)
    full[gid] = x
    return full


SETS = {
    "Omni block10 RNA-mean (3072)": omni([2]),
    "Omni block10 first-token (3072)": omni([0]),
    "Omni block10 first+protein+RNA (9216)": omni([0, 1, 2]),
    "GNN pooled vector, locked recipe seed 42 (128)": gnn(42),
    "GNN pooled vector, locked recipe seed 123 (128)": gnn(123),
    "GNN pooled vector, locked recipe seed 2026 (128)": gnn(2026),
    "one-hot sequence (108), reference": oh,
}
ncomp = 128


def prep(X, demean):
    Xt, Xv = X[tr].copy(), X[va].copy()
    if demean:
        for k in range(3):
            mu = Xt[pid[tr] == k].mean(0)
            Xt[pid[tr] == k] -= mu
            Xv[pid[va] == k] -= mu
    mu, sd = Xt.mean(0), Xt.std(0) + 1e-6
    Xt, Xv = (Xt - mu) / sd, (Xv - mu) / sd
    n = min(ncomp, Xt.shape[1])
    pca = PCA(n, random_state=0, svd_solver="randomized")
    Zt = pca.fit_transform(Xt)
    Zv = pca.transform(Xv)
    return Zt, Zv, Xt, Xv


def ridge_cv(Zt, yt, groups):
    best, ba = -9, None
    for a in [1, 10, 100, 1e3, 1e4, 1e5]:
        sc = []
        for a_i, b_i in GroupKFold(4).split(Zt, yt, groups):
            r = Ridge(alpha=a).fit(Zt[a_i], yt[a_i])
            p = r.predict(Zt[b_i])
            pp = pid[tr][b_i]
            sc.append(np.mean([spearmanr(yt[b_i][pp == k], p[pp == k])[0] for k in range(3)]))
        if np.mean(sc) > best:
            best, ba = np.mean(sc), a
    return ba, best


rows = []
grp = cl.loc[tr].to_numpy()
for name, X in SETS.items():
    Zt, Zv, Xt, Xv = prep(X, False)
    lr = LogisticRegression(max_iter=300, C=1.0).fit(Zt, pid[tr])
    acc = lr.score(Zv, pid[va])
    Xc = np.vstack([Xt, Xv])
    pc = np.concatenate([pid[tr], pid[va]])
    tot = ((Xc - Xc.mean(0)) ** 2).sum()
    wit = sum(((Xc[pc == k] - Xc[pc == k].mean(0)) ** 2).sum() for k in range(3))
    eta2 = 1 - wit / tot
    r = {"features": name, "protein_id_accuracy_val_logreg_pca128": acc, "chance": 1 / 3, "variance_share_explained_by_protein_id": eta2}
    a1, cv1 = ridge_cv(Zt, rg[tr], grp)
    rr = Ridge(alpha=a1).fit(Zt, rg[tr])
    pv = rr.predict(Zv)
    r["ridge_rankgauss_alpha"] = a1
    r["within_protein_macro_spearman_val"] = np.mean([spearmanr(y[va][pid[va] == k], pv[pid[va] == k])[0] for k in range(3)])
    a2, _ = ridge_cv(Zt, zg[tr], grp)
    r2 = Ridge(alpha=a2).fit(Zt, zg[tr])
    pz = r2.predict(Zv)
    r["globalz_pooled_spearman_val"] = spearmanr(y[va], pz)[0]
    r["globalz_macro_spearman_val"] = np.mean([spearmanr(y[va][pid[va] == k], pz[pid[va] == k])[0] for k in range(3)])
    Zt2, Zv2, _, _ = prep(X, True)
    a3, _ = ridge_cv(Zt2, rg[tr], grp)
    pv2 = Ridge(alpha=a3).fit(Zt2, rg[tr]).predict(Zv2)
    r["protein_demeaned_features_within_macro_spearman_val"] = np.mean([spearmanr(y[va][pid[va] == k], pv2[pid[va] == k])[0] for k in range(3)])
    lr2 = LogisticRegression(max_iter=300).fit(Zt2, pid[tr])
    r["protein_id_accuracy_after_demeaning"] = lr2.score(Zv2, pid[va])
    rows.append(r)
    print(r, flush=True)
pm = np.array([np.mean(y[tr][pid[tr] == k]) for k in range(3)])[pid[va]]
ref = {"features": "protein-id mean only (offset-only reference)", "globalz_pooled_spearman_val": spearmanr(y[va], pm)[0], "globalz_macro_spearman_val": 0.0}
rows.append(ref)
out = pd.DataFrame(rows)
out.to_csv(RES / "qc_probe_offset_vs_within.csv", index=False)
print(out.round(3).T.to_string())

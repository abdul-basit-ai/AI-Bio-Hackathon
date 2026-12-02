"""Data-only baselines (no outside information). Same fit_predict API as the structure-aware models.

wtdist    score = - edit distance to the target protein's wild-type site (no fitting; the wild-type sites come with the data set)
gbm_seq   gradient boosting on k-mers (k=1..3) + hairpin anatomy (length, pairs, loop, flanks, GC, MFE)
gbm_wt    gbm_seq + edit distance to the target protein's wild-type site and to the nearest other wild-type site
cnn       Katz-style one-hot 1-D CNN (sequence only)
In regimes where all three proteins are in training, one model per protein; in the new-protein regimes one pooled model without
protein identity (it cannot know the held-out protein).
"""
from __future__ import annotations

import itertools
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingRegressor

from .assay import PROTEINS

NT = "ACGU"
KMERS = {k: ["".join(p) for p in itertools.product(NT, repeat=k)] for k in (1, 2, 3)}
ED_COL = {"PP7": "edit_dist_pp7", "MS2": "edit_dist_ms2", "Qb": "edit_dist_qb"}


def anatomy(row_seq, st, mfe):
    n = len(row_seq)
    pairs = st.count("(")
    loop = 0
    cur = 0
    for c in st:
        cur = cur + 1 if c == "." else 0
        loop = max(loop, cur)
    first = len(st) - len(st.lstrip(".")); last = len(st) - len(st.rstrip("."))
    gc = sum(c in "GC" for c in row_seq) / n
    return [n, pairs, n - 2 * pairs, loop, first, last, gc, mfe]


_MFE_CACHE = {}
_WT_SITES = None


def wt_sites(data_dir="data"):
    global _WT_SITES
    if _WT_SITES is None:
        import csv
        _WT_SITES = {r["name"]: r["wt_binding_site_rna"] for r in csv.DictReader(open(f"{data_dir}/assay/RBPs.csv"))}
    return _WT_SITES


def site_mfe(seq):
    if seq not in _MFE_CACHE:
        import RNA
        _MFE_CACHE[seq] = RNA.fold(seq)[1]
    return _MFE_CACHE[seq]


def feature_table(df, data_dir="data"):
    """Features that can be computed for ANY (site sequence, designed structure, protein): used for the assay table and for designs."""
    from rapidfuzz.distance import Levenshtein
    seqs = df.aptamer_rna.values
    mfe = np.array([site_mfe(s) for s in seqs], np.float32)
    A = np.array([anatomy(s, st, m) for s, st, m in zip(seqs, df.structure.values, mfe)], np.float32)
    K = []
    for k in (1, 2, 3):
        km = KMERS[k]; idx = {x: i for i, x in enumerate(km)}
        M = np.zeros((len(seqs), len(km)), np.float32)
        for r, s in enumerate(seqs):
            for i in range(len(s) - k + 1):
                j = idx.get(s[i:i + k])
                if j is not None: M[r, j] += 1
        K.append(M / np.maximum(M.sum(1, keepdims=True), 1))
    wt = wt_sites(data_dir)
    ed = np.array([[Levenshtein.distance(s, wt[p]) for p in PROTEINS] for s in seqs], np.float32)       # [n,3]
    pidx = df.protein.map({p: i for i, p in enumerate(PROTEINS)}).values
    ed_t = ed[np.arange(len(df)), pidx]
    other = np.where(np.eye(3, dtype=bool)[pidx], np.inf, ed).min(1)
    return dict(A=A, K=np.concatenate(K, 1), ed_t=ed_t, ed_o=other.astype(np.float32), pidx=pidx)


def _gbm(seed=0):
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0,
                                         random_state=seed)


def _per_protein_or_pooled(ctx, fold, X, y, fit_fn):
    """Apply fit_fn(Xtr, ytr, Xte) per protein if all proteins are in training, else pooled."""
    tr, te = fold["train"], fold["test"]
    pred = np.zeros(len(te))
    if "held" in fold:
        return fit_fn(X[tr], y[tr], X[te])
    for p in range(3):
        mt, ms = ctx["pidx"][tr] == p, ctx["pidx"][te] == p
        if ms.any():
            pred[ms] = fit_fn(X[tr][mt], y[tr][mt], X[te][ms])
    return pred


def fit_predict_wtdist(ctx, fold):
    return -ctx["ed_t"][fold["test"]].astype(float)


def fit_predict_gbm_seq(ctx, fold):
    X = np.concatenate([ctx["A"], ctx["K"]], 1)
    return _per_protein_or_pooled(ctx, fold, X, ctx["y"], lambda a, b, c: _gbm().fit(a, b).predict(c))


def fit_predict_gbm_wt(ctx, fold):
    X = np.concatenate([ctx["A"], ctx["K"], ctx["ed_t"][:, None], ctx["ed_o"][:, None]], 1)
    return _per_protein_or_pooled(ctx, fold, X, ctx["y"], lambda a, b, c: _gbm().fit(a, b).predict(c))


class _CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1, self.c2 = nn.Conv1d(4, 64, 5, padding=2), nn.Conv1d(64, 64, 3, padding=1)
        self.fc = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1))

    def forward(self, x):
        h = torch.relu(self.c2(torch.relu(self.c1(x))))
        return self.fc(torch.cat([h.max(-1).values, h.mean(-1)], -1)).squeeze(-1)


def onehot(seqs, L=27):
    X = np.zeros((len(seqs), 4, L), np.float32)
    for r, s in enumerate(seqs):
        for i, c in enumerate(s[:L]):
            j = NT.find(c)
            if j >= 0: X[r, j, i] = 1
    return X


def _fit_cnn(Xtr, ytr, Xte, epochs=25, seed=0):
    torch.manual_seed(seed)
    mu, sd = ytr.mean(), ytr.std() + 1e-6
    net = _CNN(); opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    X = torch.from_numpy(Xtr); y = torch.from_numpy(((ytr - mu) / sd).astype(np.float32))
    for _ in range(epochs):
        perm = torch.randperm(len(X)); net.train()
        for i in range(0, len(X), 128):
            b = perm[i:i + 128]
            loss = ((net(X[b]) - y[b]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        return net(torch.from_numpy(Xte)).numpy()


def fit_predict_cnn(ctx, fold):
    return _per_protein_or_pooled(ctx, fold, ctx["onehot"], ctx["y"], _fit_cnn)


def zscore_by_protein(F, pidx):
    """label-free per-protein standardisation of a feature block (each protein has its own scale)."""
    Z = np.zeros_like(F)
    for p in range(3):
        m = pidx == p
        Z[m] = (F[m] - F[m].mean(0)) / (F[m].std(0) + 1e-6)
    return Z


def fit_predict_with_features(ctx, fold, base, tag):
    """base 'gbm_seq' = k-mers + anatomy + features[tag];  base 'only' = features[tag] alone."""
    Fz = np.concatenate([ctx["feat"][t] for t in tag.split("+")], 1)
    X = np.concatenate([ctx["A"], ctx["K"], Fz], 1) if base == "gbm_seq" else Fz
    return _per_protein_or_pooled(ctx, fold, X, ctx["y"], lambda a, b, c: _gbm().fit(a, b).predict(c))


def get_model(name):
    if "@" in name:
        base, tag = name.split("@")
        return lambda ctx, fold: fit_predict_with_features(ctx, fold, base, tag)
    return MODELS[name]


MODELS = {"wtdist": fit_predict_wtdist, "gbm_seq": fit_predict_gbm_seq, "gbm_wt": fit_predict_gbm_wt, "cnn": fit_predict_cnn}


# ---------------------------------------------------------------- neural head on frozen contact-model embeddings
class _EHead(nn.Module):
    """Katz-style CNN whose input channels are the one-hot sequence plus a projection of the frozen RNA-node embedding
    (taken after the cross-attention with the protein, so it is protein-specific)."""

    def __init__(self, d_e):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(d_e), nn.Dropout(0.1), nn.Linear(d_e, 32))
        self.c1, self.c2 = nn.Conv1d(4 + 32, 64, 5, padding=2), nn.Conv1d(64, 64, 3, padding=1)
        self.fc = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1))

    def forward(self, oh, e):
        x = torch.cat([oh, self.proj(e).transpose(1, 2)], 1)
        h = torch.relu(self.c2(torch.relu(self.c1(x))))
        return self.fc(torch.cat([h.max(-1).values, h.mean(-1)], -1)).squeeze(-1)


def _fit_ehead(oh, E, yfull, tr, te, epochs=25, seed=0, dev="cuda"):
    """oh [n,4,27], E [n,27,d] fp16 (GPU tensors, all rows); yfull [n] labels (only rows in tr are used); returns predictions for te."""
    torch.manual_seed(seed)
    ytr = yfull[tr]; mu, sd = float(ytr.mean()), float(ytr.std()) + 1e-6
    net = _EHead(E.shape[-1]).to(dev); opt = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=1e-4)
    y = torch.from_numpy(((yfull - mu) / sd).astype(np.float32)).to(dev)
    tr_t = torch.from_numpy(tr).to(dev)
    for _ in range(epochs):
        perm = tr_t[torch.randperm(len(tr_t), device=dev)]; net.train()
        for i in range(0, len(perm), 128):
            b = perm[i:i + 128]
            loss = ((net(oh[b], E[b].float()) - y[b]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    net.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(te), 512):
            b = torch.from_numpy(te[i:i + 512]).to(dev)
            out.append(net(oh[b], E[b].float()).cpu().numpy())
    return np.concatenate(out)


def fit_predict_ehead(ctx, fold, tag):
    E, oh, y = ctx["emb"][tag], ctx["oh_t"], ctx["y"]
    tr, te = fold["train"], fold["test"]
    if "held" in fold:
        return _fit_ehead(oh, E, y, tr, te)
    pred = np.zeros(len(te))
    for p in range(3):
        mt, ms = ctx["pidx"][tr] == p, ctx["pidx"][te] == p
        if ms.any():
            pred[ms] = _fit_ehead(oh, E, y, tr[mt], te[ms])
    return pred


_get_model_old = get_model


def get_model(name):
    if name.startswith("ehead@"):
        tag = name.split("@")[1]
        return lambda ctx, fold: fit_predict_ehead(ctx, fold, tag)
    return _get_model_old(name)


# ---------------------------------------------------------------- faithful Katz-style CNN (+ optional outside channels)
KATZ_L, KATZ_OFF = 50, 10          # 50 positions; hairpin starts after 10 (absent) upstream positions + the 1-nt prefix


def _roles(structure):
    """5 structure roles: 0 outside, 1 lower stem, 2 bulge / internal loop, 3 upper stem, 4 hairpin loop.
    A base pair is 'upper' when an internal unpaired nucleotide separates it from the outer stem (bulge on either strand)."""
    from .transfer import region_labels
    lab = region_labels(structure); n = len(structure); role = np.zeros(n, int)
    stack, partner = [], -np.ones(n, int)
    for i, c in enumerate(structure):
        if c == "(": stack.append(i)
        elif c == ")": j = stack.pop(); partner[i], partner[j] = j, i
    loop = np.where(lab == 3)[0]; loop_start = loop.min() if len(loop) else n
    internal = np.where(lab == 2)[0]
    for i in range(n):
        if lab[i] in (0, 5): role[i] = 0
        elif lab[i] == 2: role[i] = 2
        elif lab[i] == 3: role[i] = 4
        else:
            a, b = (i, partner[i]) if structure[i] == "(" else (partner[i], i)
            upper = any((k < loop_start and k < a) or (k >= loop_start and k > b) for k in internal)
            role[i] = 3 if upper else 1
    return role


def katz_inputs(df):
    """[n, 9, 50]: 4 one-hot letters (C prefix + hairpin + suffix, T read as U) + 5 structure-role channels."""
    n = len(df); X = np.zeros((n, 9, KATZ_L), np.float32)
    for r, (pre, s, suf, st) in enumerate(zip(df.prefix.values, df.aptamer_rna.values, df.suffix.values, df.structure.values)):
        full = (pre + s + suf).replace("T", "U"); roles = np.concatenate([np.zeros(len(pre), int), _roles(st), np.zeros(len(suf), int)])
        for i, c in enumerate(full[: KATZ_L - KATZ_OFF]):
            j = NT.find(c)
            if j >= 0: X[r, j, KATZ_OFF + i] = 1
            X[r, 4 + roles[i], KATZ_OFF + i] = 1
    return X


class _KatzNet(nn.Module):
    def __init__(self, d_e=0, k_e=8, n_extra=0):
        super().__init__()
        self.d_e, self.n_extra = d_e, n_extra
        if d_e:
            self.proj = nn.Sequential(nn.LayerNorm(d_e), nn.Linear(d_e, k_e))
        self.conv = nn.Conv1d(9 + (k_e if d_e else 0), 24, 5)
        self.flat = nn.Flatten()
        self.fc = nn.Sequential(nn.Linear(24 * (KATZ_L - 4) + n_extra, 45), nn.ReLU(), nn.Dropout(0.2), nn.Linear(45, 1))

    def forward(self, x, e=None, extra=None):
        if self.d_e:
            z = self.proj(e.float()).transpose(1, 2)                                   # [B,k,27]
            full = torch.zeros(x.shape[0], z.shape[1], KATZ_L, device=x.device)
            full[:, :, KATZ_OFF + 1:KATZ_OFF + 1 + z.shape[2]] = z
            x = torch.cat([x, full], 1)
        h = self.flat(torch.relu(self.conv(x)))
        if self.n_extra:
            h = torch.cat([h, extra], 1)
        return self.fc(h).squeeze(-1)


def _fit_katz(X, E, yfull, tr, te, epochs=30, seed=0, extra=None):
    torch.set_num_threads(1); torch.manual_seed(seed); np.random.seed(seed)
    ytr = yfull[tr]; mu, sd = float(ytr.mean()), float(ytr.std()) + 1e-6
    net = _KatzNet(E.shape[-1] if E is not None else 0, n_extra=0 if extra is None else extra.shape[1]); opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    Xt = torch.from_numpy(np.array(X)); yt = torch.from_numpy(((yfull - mu) / sd).astype(np.float32))
    Et = torch.from_numpy(np.array(E)) if E is not None else None
    Xe = torch.from_numpy(np.array(extra, dtype=np.float32)) if extra is not None else None
    for _ in range(epochs):
        perm = torch.from_numpy(np.random.permutation(tr)); net.train()
        for i in range(0, len(perm), 16):
            b = perm[i:i + 16]
            loss = ((net(Xt[b], Et[b] if Et is not None else None, Xe[b] if Xe is not None else None) - yt[b]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    net.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(te), 1024):
            b = torch.from_numpy(te[i:i + 1024])
            out.append(net(Xt[b], Et[b] if Et is not None else None, Xe[b] if Xe is not None else None).numpy())
    return np.concatenate(out)


def fit_predict_katz(ctx, fold, tag=None, ftag=None, seed=0):
    E = ctx["emb_np"][tag] if tag else None
    extra = np.concatenate([ctx["feat"][t] for t in ftag.split("+")], 1) if ftag else None
    tr, te = fold["train"], fold["test"]
    if "held" in fold:
        return _fit_katz(ctx["katz_x"], E, ctx["y"], tr, te, extra=extra, seed=seed)
    pred = np.zeros(len(te))
    for p in range(3):
        mt, ms = ctx["pidx"][tr] == p, ctx["pidx"][te] == p
        if ms.any():
            pred[ms] = _fit_katz(ctx["katz_x"], E, ctx["y"], tr[mt], te[ms], extra=extra, seed=seed)
    return pred


_get_model_old2 = get_model


def get_model(name):
    if name.startswith("katz") and "~s" in name:          # extra random seeds, e.g. katz~s1, katz#tmpl~s2
        base, sd = name.split("~s"); tag = base.split("@")[1] if "@" in base else None; ft = base.split("#")[1] if "#" in base else None
        return lambda ctx, fold: fit_predict_katz(ctx, fold, tag, ft, seed=int(sd))
    if name == "katz":
        return lambda ctx, fold: fit_predict_katz(ctx, fold)
    if name.startswith("katz@"):
        tag = name.split("@")[1]
        return lambda ctx, fold: fit_predict_katz(ctx, fold, tag)
    if name.startswith("katz#"):          # Katz CNN + scalar outside features concatenated into the dense layer
        return lambda ctx, fold: fit_predict_katz(ctx, fold, None, name.split("#")[1])
    return _get_model_old2(name)

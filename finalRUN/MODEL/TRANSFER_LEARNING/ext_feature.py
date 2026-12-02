import sys
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from rapidfuzz.process import cdist
from rapidfuzz.distance import Levenshtein
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
WT = "ACAUGAGGAUCACCCAUGU"
NT = "ACGU"


def onehot_win(seqs):
    X = np.zeros((len(seqs), 19 * 4), dtype=np.float32)
    for i, s in enumerate(seqs):
        for j, c in enumerate(s):
            X[i, j * 4 + NT.index(c)] = 1
    ham = np.array([sum(a != b for a, b in zip(s, WT)) for s in seqs], dtype=np.float32)[:, None]
    return np.hstack([X, ham])


def best_window(s):
    if len(s) < 19:
        return None, 99, -1
    best = (99, -1)
    for i in range(len(s) - 18):
        h = sum(a != b for a, b in zip(s[i:i + 19], WT))
        if h < best[0]:
            best = (h, i)
    return s[best[1]:best[1] + 19], best[0], best[1]


def heldout_mask(ext_seqs, held_seqs, mode):
    if mode == "none":
        return np.zeros(len(ext_seqs), bool)
    hs = sorted(set(held_seqs))
    if mode == "exact":
        hset = set(hs)
        return np.array([s in hset for s in ext_seqs])
    hs = [s for s in hs if 17 <= len(s) <= 21]
    bad = np.zeros(len(ext_seqs), bool)
    for i in range(0, len(hs), 400):
        D = cdist(hs[i:i + 400], ext_seqs, scorer=Levenshtein.distance, dtype=np.uint8, workers=2, score_cutoff=2)
        bad |= (D <= 2).any(0)
    return bad


def affinity_feature(ours_seqs, held_seqs, mode="strict", nfold=5, seed=42, log=None):
    ext = pd.read_csv(HERE / "data/ms2_ext.csv")
    es = ext.seq.tolist()
    bad = heldout_mask(es, held_seqs, mode)
    keep = np.where(~bad)[0]
    E = ext.iloc[keep].reset_index(drop=True)
    X = onehot_win(E.seq.tolist())
    y = E.neg_dG.to_numpy()
    rng = np.random.RandomState(seed)
    fold = rng.randint(0, nfold, len(E))
    models = []
    cv = np.zeros(len(E))
    for k in range(nfold):
        m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, n_jobs=2, random_state=seed, verbose=-1)
        m.fit(X[fold != k], y[fold != k])
        cv[fold == k] = m.predict(X[fold == k])
        models.append(m)
    info = {"mode": mode, "ext_total": len(es), "ext_removed": int(bad.sum()), "ext_used": len(E), "affinity_cv_spearman": float(spearmanr(cv, y)[0])}
    pos = {s: i for i, s in enumerate(E.seq)}
    uniq = sorted(set(ours_seqs))
    out = {}
    wins = []
    for s in uniq:
        w, h, p = best_window(s)
        wins.append((w, h, p))
    W = [w for w, _, _ in wins if w is not None]
    Xw = onehot_win(W)
    allp = np.vstack([m.predict(Xw) for m in models])
    mean = allp.mean(0)
    wi = 0
    for s, (w, h, p) in zip(uniq, wins):
        if w is None:
            out[s] = (np.nan, 99, -1, 0)
            continue
        if w in pos:
            v = allp[fold[pos[w]], wi]
            ex = 1
        else:
            v = mean[wi]
            ex = 0
        out[s] = (v, h, p, ex)
        wi += 1
    F = np.array([out[s] for s in ours_seqs], dtype=np.float32)
    return F, info

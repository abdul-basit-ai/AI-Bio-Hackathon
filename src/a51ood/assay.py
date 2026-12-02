"""Assay table, out-of-distribution split families and evaluation metrics.

Regimes (every one is defined by what the TEST rows have never seen; see README):
  random      reference only, leaky: random hairpins held out (all three proteins stay in training)
  A  newseq   NEW SEQUENCE NEIGHBOURHOODS: leader clusters (radius 9 edits) held out, training hairpins within 3 edits of any
              test hairpin removed  -> every test hairpin is >= 4 edits from all training hairpins (the Katz 'strict' tier)
  B  newshape NEW DESIGN CLASSES: whole design classes (the organisers' design logics: loop/bulge/stem variants) held out, plus the
              same 3-edit gap
  C  lopo     NEW PROTEIN: train on two proteins, test on the third (all hairpins; hairpin sequences may be shared)
  D  lopo_strict NEW PROTEIN AND NEW SEQUENCE NEIGHBOURHOODS: both of the above at once (the hardest case)
A fold = dict(name, train=row indices, test=row indices, group=cluster id per test row).
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import cdist
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

PROTEINS = ["PP7", "MS2", "Qb"]
BINDER = 3.5
CLIP = -20.0


def load_table(data_dir):
    df = pd.read_csv(f"{data_dir}/assay/assay_table.csv").reset_index(drop=True)
    df["prefix"], df["suffix"] = df["prefix"].fillna(""), df["suffix"].fillna("")
    df["y"] = df.rscore.clip(lower=CLIP)
    df["binder"] = (df.rscore > BINDER).astype(int)
    return df


def hairpin_edit_matrix(seqs, cache=None):
    if cache and os.path.exists(cache):
        return np.load(cache)
    D = cdist(seqs, seqs, scorer=Levenshtein.distance, dtype=np.int16, workers=-1)
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True); np.save(cache, D)
    return D


def leader_clusters(D, radius, rng):
    """leader clustering: random leader, everything unassigned within `radius` edits joins it."""
    n = len(D); cl = -np.ones(n, int); k = 0
    for i in rng.permutation(n):
        if cl[i] >= 0:
            continue
        m = (D[i] <= radius) & (cl < 0)
        cl[m] = k; k += 1
    return cl


def _folds_from_groups(groups, n_folds, rng):
    """assign group ids to folds, balancing the number of members (largest first)."""
    ids, counts = np.unique(groups, return_counts=True)
    order = np.lexsort((rng.rand(len(ids)), -counts))
    load = np.zeros(n_folds); fold_of = {}
    for j in order:
        f = int(np.argmin(load)); fold_of[ids[j]] = f; load[f] += counts[j]
    return np.array([fold_of[g] for g in groups])


class Splitter:
    def __init__(self, df, D, hp_index):
        """df: assay table; D: hairpin x hairpin edit distances; hp_index: aptamer_id -> row of D."""
        self.df, self.D = df, D
        self.h = df.aptamer_id.map(hp_index).values          # hairpin index per row
        self.prot = df.protein.values
        self.cls = df.design_class.values

    def _gap_mask(self, test_h, train_h, gap):
        """True for train hairpins that are farther than `gap` edits from every test hairpin."""
        sub = self.D[np.ix_(train_h, test_h)]
        return sub.min(1) > gap

    def random(self, shuffle, n_folds=5):
        rng = np.random.RandomState(1000 + shuffle)
        hs = np.unique(self.h); f = dict(zip(hs, rng.randint(0, n_folds, len(hs)))); fold = np.array([f[x] for x in self.h])
        for k in range(n_folds):
            yield dict(name=f"random_s{shuffle}_f{k}", train=np.where(fold != k)[0], test=np.where(fold == k)[0], group=self.h[fold == k])

    def newseq(self, shuffle, n_folds=5, radius=9, gap=3):
        rng = np.random.RandomState(2000 + shuffle)
        hs = np.unique(self.h)
        cl_h = leader_clusters(self.D[np.ix_(hs, hs)], radius, rng)
        cl = dict(zip(hs, cl_h)); groups = np.array([cl[x] for x in self.h])
        fold = _folds_from_groups(groups, n_folds, rng)
        for k in range(n_folds):
            te = np.where(fold == k)[0]; tr = np.where(fold != k)[0]
            keep = self._gap_mask(np.unique(self.h[te]), np.unique(self.h[tr]), gap)
            ok = set(np.unique(self.h[tr])[keep]); tr = tr[[x in ok for x in self.h[tr]]]
            yield dict(name=f"newseq_s{shuffle}_f{k}", train=tr, test=te, group=groups[te])

    def newshape(self, shuffle, n_folds=5, gap=3):
        rng = np.random.RandomState(3000 + shuffle)
        fold = _folds_from_groups(self.cls, n_folds, rng)
        for k in range(n_folds):
            te = np.where(fold == k)[0]; tr = np.where(fold != k)[0]
            keep = self._gap_mask(np.unique(self.h[te]), np.unique(self.h[tr]), gap)
            ok = set(np.unique(self.h[tr])[keep]); tr = tr[[x in ok for x in self.h[tr]]]
            yield dict(name=f"newshape_s{shuffle}_f{k}", train=tr, test=te, group=pd.factorize(self.cls[te])[0])

    def lopo(self):
        for p in PROTEINS:
            te = np.where(self.prot == p)[0]; tr = np.where(self.prot != p)[0]
            yield dict(name=f"lopo_{p}", train=tr, test=te, group=self.h[te], held=p)

    def lopo_strict(self, shuffle, n_folds=5, radius=9, gap=3):
        rng = np.random.RandomState(4000 + shuffle)
        hs = np.unique(self.h)
        cl_h = leader_clusters(self.D[np.ix_(hs, hs)], radius, rng)
        cl = dict(zip(hs, cl_h)); groups = np.array([cl[x] for x in self.h])
        fold = _folds_from_groups(groups, n_folds, rng)
        for p in PROTEINS:
            for k in range(n_folds):
                te = np.where((self.prot == p) & (fold == k))[0]
                tr = np.where((self.prot != p) & (fold != k))[0]
                keep = self._gap_mask(np.unique(self.h[te]), np.unique(self.h[tr]), gap)
                ok = set(np.unique(self.h[tr])[keep]); tr = tr[[x in ok for x in self.h[tr]]]
                yield dict(name=f"lopostrict_{p}_s{shuffle}_f{k}", train=tr, test=te, group=groups[te], held=p)


REGIMES = {"random": lambda sp, s: sp.random(s), "newseq": lambda sp, s: sp.newseq(s), "newshape": lambda sp, s: sp.newshape(s),
           "lopo": lambda sp, s: sp.lopo(), "lopo_strict": lambda sp, s: sp.lopo_strict(s)}
N_SHUFFLES = {"random": 1, "newseq": 3, "newshape": 3, "lopo": 1, "lopo_strict": 2}


def min_train_distance(D, h_train, h_test):
    return D[np.ix_(h_test, h_train)].min(1)


# ---------------------------------------------------------------- metrics
def metrics(y, binder, pred):
    out = {}
    out["spearman"] = float(spearmanr(pred, y)[0]) if np.std(pred) > 0 else 0.0
    out["auroc"] = float(roc_auc_score(binder, pred)) if 0 < binder.sum() < len(binder) and np.std(pred) > 0 else 0.5
    k = max(1, int(round(0.1 * len(y))))
    top = np.argsort(-pred)[:k]
    out["enrich10"] = float(binder[top].mean() / max(binder.mean(), 1e-9)) if binder.sum() else np.nan
    return out


def group_bootstrap(frames, fn, n_boot=500, seed=0):
    """frames: dict name -> DataFrame with columns [protein, group, y, binder, pred]; every frame has the SAME rows (paired).
    fn(frame) -> float. Returns per-name point estimate and, for every pair, the paired-difference interval is computed by the caller
    through the shared resamples returned here."""
    names = list(frames); base = frames[names[0]]
    groups = base.group.values; ug = np.unique(groups)
    idx_of = {g: np.where(groups == g)[0] for g in ug}
    rng = np.random.RandomState(seed)
    res = {n: [] for n in names}
    for _ in range(n_boot):
        pick = rng.choice(ug, len(ug), replace=True)
        rows = np.concatenate([idx_of[g] for g in pick])
        for n in names:
            res[n].append(fn(frames[n].iloc[rows]))
    return {n: np.array(v) for n, v in res.items()}


def ci(a, lo=2.5, hi=97.5):
    a = a[~np.isnan(a)]
    return float(np.percentile(a, lo)), float(np.percentile(a, hi))

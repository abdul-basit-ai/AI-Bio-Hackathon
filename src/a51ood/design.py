"""Orthogonal hairpin design: search with model A, judge with an independent model B trained on DISJOINT hairpins.

model A (the search model)  per-protein gradient boosting on k-mers + anatomy + crystal-template features + folding physics
model B (the oracle)        Katz-style CNN per protein, trained on the other half of the library (different family, different data)
objective for target protein T:  S(seq) = f_T(seq) - max_{Q != T} f_Q(seq)   (predicted rscore on the target minus the best off-target)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein

from . import assay, baselines, outside
from .assay import PROTEINS


class ModelA:
    def __init__(self, data_dir, df, rows_train, outside_npz):
        self.templates = outside.build_templates(data_dir)
        self.data_dir = data_dir
        feats = baselines.feature_table(df, data_dir)
        self.cols = np.concatenate([outside_npz["tmpl"], outside_npz["phys"]], 1).astype(np.float32)       # per-row extra blocks
        self.const, self.models = {}, {}
        from sklearn.ensemble import HistGradientBoostingRegressor
        for pi, p in enumerate(PROTEINS):
            m = rows_train[feats["pidx"][rows_train] == pi]
            mu, sd = self.cols[m].mean(0), self.cols[m].std(0) + 1e-6
            self.const[p] = (mu, sd)
            X = np.concatenate([feats["A"][m], feats["K"][m], (self.cols[m] - mu) / sd], 1)
            self.models[p] = baselines._gbm().fit(X, df.y.values[m])

    def features(self, seqs, struct, protein):
        d = pd.DataFrame(dict(aptamer_rna=seqs, structure=struct, protein=protein))
        f = baselines.feature_table(d, self.data_dir)
        wt, wst, wm = self.templates[protein]
        T = np.array([outside.template_features(s, struct, wt, wst, wm) for s in seqs], np.float32)
        P = np.array([outside.phys_features(s, struct) for s in seqs], np.float32)
        mu, sd = self.const[protein]
        return np.concatenate([f["A"], f["K"], (np.concatenate([T, P], 1) - mu) / sd], 1)

    def predict(self, seqs, struct):
        """predicted rscore of every sequence for each protein -> dict protein -> array"""
        return {p: self.models[p].predict(self.features(seqs, struct, p)) for p in PROTEINS}

    def specificity(self, seqs, struct, target):
        pr = self.predict(seqs, struct)
        other = np.max([pr[p] for p in PROTEINS if p != target], 0)
        return pr[target] - other, pr


def wt_structure(df, protein):
    col = {"PP7": "edit_dist_pp7", "MS2": "edit_dist_ms2", "Qb": "edit_dist_qb"}[protein]
    r = df[(df.protein == protein) & (df[col] == 0)].iloc[0]
    return r.aptamer_rna, r.structure


def nearest_library(seqs, library):
    """edit distance of every design to its nearest measured hairpin, and that hairpin's index."""
    from rapidfuzz.process import cdist
    D = cdist(list(seqs), list(library), scorer=Levenshtein.distance, dtype=np.int16, workers=-1)
    return D.min(1), D.argmin(1)

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def contact_metrics(logits_list, dmin_list, cut=6.0):
    """logits_list / dmin_list: lists of [Np,Nr] arrays (one per sample). Pooled AUPRC / AUROC and mean R-precision
    (precision among the top-k pairs, k = number of true contacts of the sample)."""
    y = np.concatenate([(d < cut).ravel() for d in dmin_list]); s = np.concatenate([l.ravel() for l in logits_list])
    out = dict(n_pairs=int(len(y)), prevalence=float(y.mean()), auprc=float(average_precision_score(y, s)), auroc=float(roc_auc_score(y, s)))
    rp = []
    for l, d in zip(logits_list, dmin_list):
        t = (d < cut).ravel(); k = int(t.sum())
        if k == 0: continue
        top = np.argsort(-l.ravel())[:k]
        rp.append(t[top].mean())
    out["r_precision"] = float(np.mean(rp)); out["n_samples"] = len(rp)
    return out

import numpy as np
from scipy.stats import norm


def fit_rg(y, prot, tr):
    stats = {}
    pooled = np.sort(y[tr])
    for k in np.unique(prot[tr]):
        stats[k] = np.sort(y[tr][prot[tr] == k])
    out = np.zeros(len(y))
    for k in np.unique(prot):
        m = prot == k
        srt = stats.get(k, pooled)
        q = (np.searchsorted(srt, y[m]) + 0.5) / (len(srt) + 1)
        out[m] = norm.ppf(np.clip(q, 1e-4, 1 - 1e-4))

    def inv(p, q):
        r = np.zeros(len(p))
        for k in np.unique(q):
            m = np.asarray(q) == k
            srt = stats.get(k, pooled)
            r[m] = np.quantile(srt, norm.cdf(np.clip(p[m], -4, 4)))
        return r

    return out, inv

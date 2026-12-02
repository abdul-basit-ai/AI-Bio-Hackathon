import itertools

import numpy as np
from scipy.stats import spearmanr, pearsonr

from gc_common import load_raw

raw = load_raw()
rg = raw[raw["replicate_group"] != ""]
g = rg.groupby("replicate_group")
print("groups", g.ngroups, "rows", len(rg), "sizes", g.size().value_counts().sort_index().to_dict())
a, b = [], []
for _, s in g:
    v = s.sort_values("row_id")["rscore"].values
    a.append(v[0])
    b.append(v[1])
a, b = np.array(a), np.array(b)
print("first two measurements per group: spearman", round(spearmanr(a, b)[0], 3), "pearson", round(pearsonr(a, b)[0], 3))
ac, bc = np.clip(a, -20, 50), np.clip(b, -20, 50)
print("same, clipped to [-20,50]: spearman", round(spearmanr(ac, bc)[0], 3), "pearson", round(pearsonr(ac, bc)[0], 3))
x, y = [], []
for _, s in g:
    for u, v in itertools.permutations(s["rscore"].values, 2):
        x.append(u)
        y.append(v)
print("all ordered pairs inside groups: spearman", round(spearmanr(x, y)[0], 3), "pairs", len(x))
bin_a = (a > 3.5)
bin_b = (b > 3.5)
print("first-two pairs disagreeing on binder call at 3.5:", int((bin_a != bin_b).sum()), "of", len(a))

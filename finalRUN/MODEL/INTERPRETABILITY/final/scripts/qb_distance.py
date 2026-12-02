import numpy as np
import pandas as pd
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
from scipy.stats import spearmanr

from fcommon import *

d = table()
m = split()
tr = m[m.partition == "train"].row_id.to_numpy()
va = m[m.partition == "val"].row_id.to_numpy()
seq = d.seq.to_numpy()
prot = d.rbp.to_numpy()
cl = m.set_index("row_id").loc[va, "cluster_id"].to_numpy()

trs = np.unique(seq[tr])
vas = np.unique(seq[va])
D = process.cdist(vas, trs, scorer=Levenshtein.distance, workers=2, dtype=np.int16)
nn = dict(zip(vas, D.min(1)))
dist_any = np.array([nn[s] for s in seq[va]])
dist_same = np.zeros(len(va), int)
for k in PROTS:
    ts = np.unique(seq[tr[prot[tr] == k]])
    vs = np.unique(seq[va[prot[va] == k]])
    Dk = process.cdist(vs, ts, scorer=Levenshtein.distance, workers=2, dtype=np.int16)
    mp = dict(zip(vs, Dk.min(1)))
    mk = prot[va] == k
    dist_same[mk] = [mp[s] for s in seq[va][mk]]

REL = "ensemble_diversity/sage_big_rg_scal"
P = [load_pred(REL, "B", s).loc[va] for s in SEEDS]
yt = P[0].y_true.to_numpy()
pr = P[0].protein.to_numpy()
pm = np.mean([p.y_pred.to_numpy() for p in P], 0)
assert (prot[va] == pr).all()

df = pd.DataFrame({"row_id": va, "protein": pr, "cluster": cl, "nn_dist_any_protein_train": dist_any, "nn_dist_same_protein_train": dist_same, "len": [len(s) for s in seq[va]], "wt_dist_own": np.where(pr == "PP7", d.edit_dist_pp7.to_numpy()[va], np.where(pr == "MS2", d.edit_dist_ms2.to_numpy()[va], d.edit_dist_qb.to_numpy()[va])), "mfe": d.mfe.to_numpy()[va], "y": yt, "pred_ens": pm})
for i, s in enumerate(SEEDS):
    df[f"pred_s{s}"] = P[i].y_pred.to_numpy()
df.to_csv(RES / "qb_val_nn_distance_rows.csv", index=False)
print(df.nn_dist_any_protein_train.describe(), df.nn_dist_same_protein_train.describe())
print(df.nn_dist_any_protein_train.value_counts().sort_index())

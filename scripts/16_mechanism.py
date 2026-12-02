"""Mechanism check: among close variants of each wild type, does a feature track rscore the way the assay does?
Spearman(feature, rscore) for variants within d edits of the protein's wild-type site. usage: 16_mechanism.py DATA_DIR OUT_CSV [cprof_npz ...]"""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from a51ood import assay
D, OUT = sys.argv[1], sys.argv[2]
df = assay.load_table(D); col = {"PP7": "edit_dist_pp7", "MS2": "edit_dist_ms2", "Qb": "edit_dist_qb"}
ed = np.array([df[col[p]].values[i] for i, p in enumerate(df.protein)])
ot = np.load(f"{D}/cache/outside.npz"); cf = np.load(f"{D}/cache/cf_main_v1.npz"); cp = np.load(f"{D}/cache/cprof_main.npz")
F = {"edit distance to wild type (closer = better)": -ed,
     "crystal template: base-contact identity kept": ot["tmpl"][:, 0],
     "crystal template: 6 strongest contacts kept": ot["tmpl"][:, 4],
     "contact model: total predicted contact": cf["feats"][:, 0],
     "contact model: contact at crystal base-contact sites (vs wt)": cp["cprof"][:, 0],
     "contact model: contact profile similar to wt (cosine)": cp["cprof"][:, 6]}
for extra in sys.argv[3:]:   # e.g. base-readout head of the 4-output model
    z = np.load(extra); F[f"contact model ({os.path.basename(extra)}): base-readout at crystal sites (vs wt)"] = z["cprof"][:, 0]
rows = []
for maxd in (1, 3, 6):
    for name, f in F.items():
        for p in assay.PROTEINS:
            m = ((df.protein == p) & (ed <= maxd)).values
            rows.append(dict(max_edits=maxd, feature=name, protein=p, n=int(m.sum()), spearman=float(spearmanr(f[m], df.rscore.values[m])[0])))
pd.DataFrame(rows).to_csv(OUT, index=False); print("saved", OUT)

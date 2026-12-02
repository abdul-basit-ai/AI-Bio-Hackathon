from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
R = HERE.parents[1]
t = pd.read_csv(R / "rawdata" / "interactions.csv")
f = pd.read_csv(HERE / "template_features_aligned.csv")
t["own"] = np.where(t.rbp == "PP7", t.edit_dist_pp7, np.where(t.rbp == "MS2", t.edit_dist_ms2, t.edit_dist_qb))
S = np.column_stack([t.mfe, t.edit_dist_pp7, t.edit_dist_ms2, t.edit_dist_qb, t.own]).astype(float)
cols = [c for c in f.columns if c.startswith("tmpl_")]
X = f[cols].to_numpy(float)
tr = pd.read_csv(R / "Splitdata" / "v1" / "manifests" / "B_rna_neighbourhood.csv")
tri = tr.loc[tr.partition == "train", "row_id"].to_numpy()
rows = []
for p in ["all", "PP7", "MS2", "Qb"]:
    idx = tri if p == "all" else tri[t.rbp.to_numpy()[tri] == p]
    A = np.column_stack([np.ones(len(idx)), S[idx]])
    if p == "all":
        for q in ["PP7", "MS2", "Qb"]:
            A = np.column_stack([A, (t.rbp.to_numpy()[idx] == q).astype(float)])
    for j, c in enumerate(cols):
        y = X[idx, j]
        b, *_ = np.linalg.lstsq(A, y, rcond=None)
        r2 = 1 - ((y - A @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        rows.append({"protein": p, "feature": c, "r2_from_5_scalars": r2, "spearman_with_own_wt_dist": pd.Series(y).corr(pd.Series(S[idx, 4]), method="spearman")})
d = pd.DataFrame(rows)
d.to_csv(HERE / "results" / "feature_overlap_with_scalars.csv", index=False)
print(d.pivot(index="feature", columns="protein", values="r2_from_5_scalars").round(2))
print(d.pivot(index="feature", columns="protein", values="spearman_with_own_wt_dist").round(2))

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm, spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from COMMON import data
from COMMON.features import build_features
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler

split = "B"
df = data.load_table()
tr, va = data.train_val(split)
X = build_features(df, use_protein_identity=False)
nf = X.shape[1]
y = df["rscore"].to_numpy()
prot = df["rbp"].to_numpy()
variants = {"with_own_wt": np.arange(nf), "no_own_wt": np.arange(nf - 1)}
res = {}
for vname, cols in variants.items():
    Xv = X[:, cols]
    if vname == "no_own_wt":
        Xv = np.delete(X, [nf - 1, nf - 2, nf - 3, nf - 4], axis=1)
    sc = StandardScaler().fit(Xv[tr])
    Xs = sc.transform(Xv)
    mat = {}
    for src in data.PROTEINS:
        itr = tr[prot[tr] == src]
        srt = np.sort(y[itr])
        t = norm.ppf(np.clip((np.searchsorted(srt, y[itr]) + 0.5) / (len(srt) + 1), 1e-4, 1 - 1e-4))
        m = ExtraTreesRegressor(n_estimators=300, min_samples_leaf=2, max_features=0.5, n_jobs=3, random_state=42).fit(Xs[itr], t)
        for dst in data.PROTEINS:
            iva = va[prot[va] == dst]
            mat[f"{src}->{dst}"] = float(spearmanr(m.predict(Xs[iva]), y[iva])[0])
    res[vname] = mat
    print(vname)
    for src in data.PROTEINS:
        print(src, [round(mat[f"{src}->{d}"], 3) for d in data.PROTEINS])
json.dump(res, open(Path(__file__).parent / "transfer_matrix_B.json", "w"), indent=1)

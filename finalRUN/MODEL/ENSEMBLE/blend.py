import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from COMMON import data, metrics, registry

SPLIT = sys.argv[1] if len(sys.argv) > 1 else "B"
reg = pd.read_csv(ROOT / "RESULTS" / "experiment_registry.csv")
reg = reg[(reg.split == SPLIT) & (reg.status == "Completed") & (reg.family != "ENSEMBLE")]
df = data.load_table()
tr, va = data.train_val(SPLIT)
y = df["rscore"].to_numpy()[va]
prot = df["rbp"].to_numpy()[va]
groups = pd.read_csv(data.MANIFESTS / data.PROTOCOLS[SPLIT]).set_index("row_id").loc[va, "cluster_id"].to_numpy()


def load_pred(path):
    p = Path(path)
    f = None
    for base in ([p] if p.is_absolute() else [ROOT / p, ROOT / "OMNI" / p, ROOT / "CORAL" / p]):
        if (base / "predictions_val.csv").exists():
            f = base / "predictions_val.csv"
    if f is None:
        return None
    d = pd.read_csv(f)
    cols = [c for c in d.columns if "pred" in c]
    if not cols or "row_id" not in d:
        return None
    pc = cols[0]
    s = d.set_index("row_id")[pc]
    if not set(va).issubset(s.index):
        return None
    return s.loc[va].to_numpy()


cands = {}
for (fam, eid), g in reg.groupby(["family", "exp_id"]):
    preds = [load_pred(p) for p in g.local_path.dropna().unique()]
    preds = [x for x in preds if x is not None]
    if not preds:
        continue
    m = np.mean(preds, axis=0)
    cands[(fam, eid)] = (metrics.full(y, m, prot)["macro_spearman"], m, len(preds))
best = {}
for (fam, eid), (sc, m, n) in cands.items():
    if fam not in best or sc > best[fam][0]:
        best[fam] = (sc, m, eid, n)
names = sorted(best)
M = np.stack([best[f][1] for f in names], axis=1)
for f in names:
    print(f, best[f][2], round(best[f][0], 4), "seeds", best[f][3])


def zscore_by_protein(M):
    Z = np.zeros_like(M)
    for p in np.unique(prot):
        i = prot == p
        Z[i] = (M[i] - M[i].mean(0)) / (M[i].std(0) + 1e-9)
    return Z


Z = zscore_by_protein(M)
yz = np.zeros_like(y)
for p in np.unique(prot):
    i = prot == p
    yz[i] = (y[i] - y[i].mean()) / y[i].std()
res = {}
avg = Z.mean(1)
res["mean_all_families"] = metrics.full(yz, avg, prot)
gkf = GroupKFold(5)
oof = np.zeros_like(yz)
for a, b in gkf.split(Z, yz, groups):
    r = Ridge(alpha=10.0, positive=True).fit(Z[a], yz[a])
    oof[b] = r.predict(Z[b])
res["ridge_stack_groupcv"] = metrics.full(yz, oof, prot)
for name in names:
    res["single_" + name] = metrics.full(yz, Z[:, names.index(name)], prot)
for k, v in res.items():
    print(f"{k:28s} macro={v['macro_spearman']:.4f} pooled={v['overall']['spearman']:.4f}")
out = ROOT / "ENSEMBLE" / "results"
out.mkdir(exist_ok=True)
json.dump({"split": SPLIT, "members": {f: best[f][2] for f in names}, "metrics": res}, open(out / f"blend_{SPLIT}.json", "w"), indent=1)
w = Ridge(alpha=10.0, positive=True).fit(Z, yz).coef_
print("weights", dict(zip(names, np.round(w, 3))))
registry.from_metrics("ENS_mean_families", "ENSEMBLE", "mean of z-scored best per family", "complementary errors across families", SPLIT, 0, res["mean_all_families"], None, {"local_path": str(out), "notes": json.dumps({f: best[f][2] for f in names})})
registry.from_metrics("ENS_ridge_stack", "ENSEMBLE", "positive ridge stack, grouped CV on val", "validation-selected weights", SPLIT, 0, res["ridge_stack_groupcv"], None, {"local_path": str(out)})

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from COMMON import data, metrics

reg = pd.read_csv(ROOT / "RESULTS" / "experiment_registry.csv")
sel = reg[(reg.split == "B") & (reg.status == "Completed") & (reg.exp_id.str.contains("sage_big_rg_scal"))]
paths = sel.local_path.dropna().unique()
df = data.load_table()
tr, va = data.train_val("B")
preds = []
for p in paths:
    f = Path(p) / "predictions_val.csv"
    if f.exists():
        d = pd.read_csv(f).set_index("row_id")
        col = [c for c in d.columns if "pred" in c][0]
        preds.append(d.loc[va, col].to_numpy())
pred = np.mean(preds, axis=0)
y = df["rscore"].to_numpy()[va]
prot = df["rbp"].to_numpy()[va]
train_folds = set(df["struct"].to_numpy()[tr])
train_folds_prot = set(zip(df["rbp"].to_numpy()[tr], df["struct"].to_numpy()[tr]))
seen = np.array([s in train_folds for s in df["struct"].to_numpy()[va]])
mfe = df["mfe"].to_numpy()[va]
out = {"n_runs": len(preds), "n_val": int(len(va)), "frac_val_fold_seen_in_train": float(seen.mean())}
for name, m in [("fold_seen", seen), ("fold_unseen", ~seen), ("all", np.ones_like(seen))]:
    r = metrics.full(y[m], pred[m], prot[m])
    out[name] = {"n": int(m.sum()), "macro_spearman": r["macro_spearman"], "pooled_spearman": r["overall"]["spearman"], "per_protein": {k: v["spearman"] for k, v in r["per_protein"].items()}}
    print(name, m.sum(), round(r["macro_spearman"], 4), round(r["overall"]["spearman"], 4), {k: round(v["spearman"], 3) for k, v in r["per_protein"].items()})
json.dump(out, open(Path(__file__).parent / "fold_novelty_B.json", "w"), indent=1)

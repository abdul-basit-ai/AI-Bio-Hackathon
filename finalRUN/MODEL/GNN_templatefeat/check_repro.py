import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
G = HERE.parent / "GNN"
rows = []
refs = {
    ("sage_big_rg_scal_v1twin", "id"): lambda sp, s: G / "ensemble_diversity" / "sage_big_rg_scal" / f"{sp}_seed{s}",
    ("agnostic_scal_v1twin", "agn"): lambda sp, s: G / "protein_holdout_proxy" / "agnostic_scal" / f"{sp}_seed{s}",
    ("agnostic_cd_v1twin", "cd"): lambda sp, s: G / "protein_agnostic_cd" / "agnostic_rg_unseen_pooled" / f"{sp}_seed{s}",
}
for (name, kind), ref in refs.items():
    for d in sorted((HERE / "runs" / name).glob("*_seed*")):
        sp, s = d.name.rsplit("_seed", 1)
        if int(s) not in (42, 123, 2026):
            continue
        r = ref(sp, s) / "results" / "metrics.json"
        m = d / "results" / "metrics.json"
        if not (r.exists() and m.exists()):
            continue
        a, b = json.load(open(m)), json.load(open(r))
        rows.append({"model": name, "split": sp, "seed": int(s), "macro_twin": a["macro_spearman"], "macro_orig": b["macro_spearman"],
                     "diff": a["macro_spearman"] - b["macro_spearman"], "best_epoch_twin": a["best_epoch"], "best_epoch_orig": b["best_epoch"]})
df = pd.DataFrame(rows)
df.to_csv(HERE / "results" / "v1twin_reproduction.csv", index=False)
print(df.round(5).to_string())
print("max abs diff", df["diff"].abs().max(), "n", len(df))

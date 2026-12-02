import json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "check8"
reg = pd.read_csv(ROOT / "MODEL/RESULTS/experiment_registry.csv")
reg = reg[reg.status == "Completed"].copy()
def metrics_path(p):
    p = Path(p)
    for c in [p / "results" / "metrics.json", p / "metrics.json"]:
        if c.exists():
            return c
    return None
reg["on_disk"] = reg.local_path.map(lambda p: isinstance(p, str) and metrics_path(p) is not None)
reg["seed"] = reg.seed.astype(int)
tab = reg.groupby(["exp_id", "split"]).agg(n_seeds=("seed", "nunique"), seeds=("seed", lambda s: ",".join(map(str, sorted(set(s))))), n_on_disk=("on_disk", "sum"),
    macro_mean=("val_macro_spearman", "mean"), macro_sd_ddof1=("val_macro_spearman", lambda s: s.std(ddof=1)), macro_sd_ddof0=("val_macro_spearman", lambda s: s.std(ddof=0))).reset_index()
tab.to_csv(OUT / "seeds_per_model_split.csv", index=False)
multi = tab[tab.n_seeds > 1]
print("exp_id/split combos:", len(tab), "with >1 seed:", len(multi))
print(multi.groupby("exp_id").agg(splits=("split", lambda s: ",".join(sorted(s))), seeds=("seeds", "first")).to_string())
lock = tab[tab.exp_id == "GNN_ensemble_diversity_sage_big_rg_scal"]
print(lock.to_string())
chk = {}
for _, r in reg[reg.exp_id == "GNN_ensemble_diversity_sage_big_rg_scal"].iterrows():
    m = json.load(open(metrics_path(r.local_path)))
    chk[(r.split, r.seed)] = (m["macro_spearman"], Path(r.local_path, "best.pt").exists(), Path(r.local_path, "predictions_val.csv").exists())
rows = [{"split": k[0], "seed": k[1], "macro_from_file": v[0], "best_pt": v[1], "pred_csv": v[2]} for k, v in chk.items()]
pd.DataFrame(rows).sort_values(["split", "seed"]).to_csv(OUT / "locked_recipe_files.csv", index=False)
pd.DataFrame(rows).sort_values(["split", "seed"]).pipe(print)
single = tab[tab.n_seeds == 1].groupby("exp_id").size()
tab.pivot_table(index="exp_id", columns="split", values="n_seeds").to_csv(OUT / "n_seeds_matrix.csv")

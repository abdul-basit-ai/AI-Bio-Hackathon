import json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "check5"
reg = pd.read_csv(ROOT / "MODEL/RESULTS/experiment_registry.csv")
reg = reg[reg.status == "Completed"]
cols = ["exp_id", "split", "seed", "val_macro_spearman", "val_spearman", "val_pearson", "val_r2", "val_mae", "val_rmse", "trainable_params", "local_path"]
new = reg[reg.exp_id.str.startswith("GNN_protein_agnostic_cd")][cols].sort_values(["exp_id", "split", "seed"])
new.to_csv(OUT / "agnostic_cd_val_and_proxy_metrics.csv", index=False)
refs = reg[reg.exp_id.isin(["GNN_ensemble_diversity_sage_big_rg_scal", "GNN_protein_conditioned_rel_bbbp_none_head", "GNN_protein_holdout_proxy_agnostic_scal"]) & reg.split.str.match(r"^(C_|D_|Bproxy_)")][cols]
allr = pd.concat([new, refs]).drop_duplicates(["exp_id", "split", "seed"])
sm = allr.groupby(["exp_id", "split"]).agg(n_seeds=("seed", "nunique"), macro_mean=("val_macro_spearman", "mean"), macro_sd=("val_macro_spearman", lambda s: s.std(ddof=1) if len(s) > 1 else np.nan),
                                          pooled=("val_spearman", "mean"), r2=("val_r2", "mean"), mae=("val_mae", "mean")).reset_index()
sm.to_csv(OUT / "agnostic_cd_summary.csv", index=False)
pd.set_option("display.width", 250, "display.max_rows", 200)
print(sm.round(4).to_string())
prox = []
for pr in ["PP7", "MS2", "Qb"]:
    for e in ["GNN_protein_holdout_proxy_agnostic_scal", "GNN_protein_agnostic_cd_agnostic_rg_global", "GNN_protein_agnostic_cd_agnostic_rg_unseen_pooled"]:
        r = reg[(reg.exp_id == e) & (reg.split == f"Bproxy_{pr}")]
        for _, x in r.iterrows():
            m = json.load(open(Path(x.local_path) / "results" / "metrics.json"))
            h = m["per_protein"].get(pr, {})
            prox.append({"exp_id": e, "heldout": pr, "seed": x.seed, "heldout_spearman": h.get("spearman"), "heldout_pearson": h.get("pearson"), "heldout_r2": h.get("r2"), "heldout_mae": h.get("mae"), "heldout_rmse": h.get("rmse"), "n": h.get("n")})
P = pd.DataFrame(prox)
P.to_csv(OUT / "bproxy_heldout_protein_metrics.csv", index=False)
print(P.groupby(["exp_id", "heldout"]).agg(n=("seed", "count"), sp=("heldout_spearman", "mean"), r2=("heldout_r2", "mean"), mae=("heldout_mae", "mean")).round(4))

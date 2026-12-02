import sys, json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "check8"
sys.path.insert(0, str(ROOT))
from MODEL.COMMON import metrics as M
base = {"sage": "GNN/ensemble_diversity/sage_big_rg_scal", "gat": "GNN/ensemble_diversity/gat_big_rg_scal", "gine": "GNN/ensemble_diversity/gine_big_rg_scal", "rel": "GNN/protein_conditioned/rel_bbbp_id_head_big_rg_scal"}
P = {}
for k, v in base.items():
    for s in [42, 123, 2026]:
        P[(k, s)] = pd.read_csv(ROOT / "MODEL" / v / f"B_seed{s}" / "predictions_val.csv").set_index("row_id")
ref = P[("sage", 42)]
idx = ref.index
y = ref.y_true.to_numpy()
pr = ref.protein.to_numpy()
rows = []
for k in base:
    ms = [M.full(y, P[(k, s)].loc[idx].y_pred.to_numpy(), pr)["macro_spearman"] for s in [42, 123, 2026]]
    ens = np.mean([P[(k, s)].loc[idx].y_pred.to_numpy() for s in [42, 123, 2026]], 0)
    rows.append({"member": k, "single_seed_macros": [round(x, 4) for x in ms], "mean": round(float(np.mean(ms)), 4), "sd_ddof1": round(float(np.std(ms, ddof=1)), 4), "3seed_ensemble_macro": round(M.full(y, ens, pr)["macro_spearman"], 4)})
allp = np.mean([P[(k, s)].loc[idx].y_pred.to_numpy() for k in base for s in [42, 123, 2026]], 0)
rows.append({"member": "4-architecture x 3-seed mean ensemble", "3seed_ensemble_macro": round(M.full(y, allp, pr)["macro_spearman"], 4)})
R = pd.DataFrame(rows)
R.to_csv(OUT / "ensemble_recompute_B_val.csv", index=False)
print(R.to_string())

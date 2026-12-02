import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from final_lib import *

for en in ENSEMBLES:
    for split in en["splits"]:
        for part in ["val", "test"]:
            fr = [pd.read_csv(pred_path(m, split, s, part)).set_index("row_id") for m in en["members"] for s in en["seeds"]]
            base = fr[0]
            for f in fr[1:]:
                assert (f.index == base.index).all() and (f.y_true.values == base.y_true.values).all()
            mean = np.mean([f.y_pred.to_numpy() for f in fr], 0)
            out = base.copy()
            out["y_pred"] = mean
            p = pred_path(en["name"], split, "ens", part)
            p.parent.mkdir(parents=True, exist_ok=True)
            out.reset_index().to_csv(p, index=False)
        v = pd.read_csv(pred_path(en["name"], split, "ens", "val"))
        mv = M.full(v.y_true.to_numpy(), v.y_pred.to_numpy(), v.protein.to_numpy())
        log_run(en["name"], split, "ens", "mean of %d member predictions" % len(fr), None, {"val_macro_spearman_rerun": mv["macro_spearman"], "members": [f"{m}:{s}" for m in en["members"] for s in en["seeds"]]})
        print(en["name"], split, "val_macro", round(mv["macro_spearman"], 4))

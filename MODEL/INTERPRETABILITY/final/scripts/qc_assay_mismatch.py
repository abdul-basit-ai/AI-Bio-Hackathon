import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from fcommon import *

d = table()
m = split()
tv = m.row_id.to_numpy()
ext = pd.read_csv(MODEL / "TRANSFER_LEARNING/data/ms2_ext.csv")
floor = float(ext.neg_dG.round(2).mode().iloc[0])
share_floor = float((ext.neg_dG.round(2) == round(floor, 2)).mean())
mp = dict(zip(ext.seq, ext.neg_dG))
sub = d.loc[d.row_id.isin(tv)].copy()
sub["ext_dG"] = sub.seq.map(mp)
hit = sub[sub.ext_dG.notna()]
out = {"ext_n": int(len(ext)), "ext_share_at_detection_floor": share_floor, "floor_value": float(floor)}
for p in PROTS:
    h = hit[hit.rbp == p]
    out[f"exact_match_rows_train_val_{p}"] = int(len(h))
    if len(h) > 5:
        out[f"spearman_extdG_vs_rscore_{p}"] = float(spearmanr(h.ext_dG, h.rscore)[0])
        rng = np.random.default_rng(0)
        bs = [spearmanr(h.iloc[i].ext_dG, h.iloc[i].rscore)[0] for i in (rng.integers(0, len(h), len(h)) for _ in range(1000))]
        out[f"spearman_ci_{p}"] = [float(np.nanquantile(bs, .025)), float(np.nanquantile(bs, .975))]
        out[f"mean_ext_dG_{p}"] = float(h.ext_dG.mean())
        out[f"share_ext_dG_at_floor_{p}"] = float((h.ext_dG.round(2) == round(floor, 2)).mean())
    hn = h[h.ext_dG.round(2) != round(floor, 2)]
    out[f"exact_match_rows_above_floor_{p}"] = int(len(hn))
    if len(hn) > 5:
        out[f"spearman_extdG_vs_rscore_above_floor_{p}"] = float(spearmanr(hn.ext_dG, hn.rscore)[0])
ms = d[(d.rbp == "MS2") & d.row_id.isin(tv)]
out["ms2_train_val_share_19nt"] = float((ms.site_length == 19).mean())
out["ms2_train_val_share_wt_dist_ge8"] = float((ms.edit_dist_ms2 >= 8).mean())
json.dump(out, open(RES / "qc_assay_mismatch.json", "w"), indent=1)
print(json.dumps(out, indent=1))

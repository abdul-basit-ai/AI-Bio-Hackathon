import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "TRANSFER_LEARNING"))
from COMMON import data
from ext_feature import affinity_feature
df = data.load_table()
parts = data.load_split("B")
held = df["seq"].iloc[np.concatenate([parts["val"], parts["test"]])].tolist()
F, info = affinity_feature(df["seq"].tolist(), held, mode="strict")
out = {"info": info}
for pn in ["train", "val"]:
    ix = parts[pn]
    for p in data.PROTEINS:
        s = ix[(df.rbp.values[ix] == p) & ~np.isnan(F[ix, 0])]
        for lab, cond in [("win_ham<=6", F[s, 1] <= 6), ("win_ham<=9", F[s, 1] <= 9), ("all_windowed", F[s, 1] <= 99)]:
            q = s[cond]
            if len(q) > 20:
                out[f"{pn}/{p}/{lab}"] = {"n": int(len(q)), "spearman": float(spearmanr(F[q, 0], df.rscore.values[q])[0])}
json.dump(out, open(ROOT / "TRANSFER_LEARNING/audit/affinity_vs_rscore.json", "w"), indent=1)
for k, v in out.items():
    print(k, v)

import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from rapidfuzz.process import cdist
from rapidfuzz.distance import Levenshtein
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from COMMON import data
ext = pd.read_csv(ROOT / "TRANSFER_LEARNING/data/ms2_ext.csv")
df = data.load_table()
es = ext.seq.unique().tolist()
eset = set(es)
useqs = df.seq.unique().tolist()
mind = {}
for i in range(0, len(useqs), 500):
    ch = useqs[i:i + 500]
    D = cdist(ch, es, scorer=Levenshtein.distance, dtype=np.uint8, workers=2)
    for s, m in zip(ch, D.min(1)):
        mind[s] = int(m)
df["ext_exact"] = df.seq.isin(eset)
df["ext_min_lev"] = df.seq.map(mind)
df[["row_id", "rbp", "ext_exact", "ext_min_lev"]].to_csv(ROOT / "TRANSFER_LEARNING/audit/row_overlap.csv", index=False)
out = {"ext_n": len(ext), "ext_unique_seqs": len(es)}
for rbp in data.PROTEINS:
    s = df[df.rbp == rbp]
    out[f"all_{rbp}"] = {"n": len(s), "exact": int(s.ext_exact.sum()), "lev<=2": int((s.ext_min_lev <= 2).sum()), "lev<=1": int((s.ext_min_lev <= 1).sum())}
for k in data.PROTOCOLS:
    parts = data.load_split(k)
    for pn in ["train", "val", "test"]:
        ix = parts[pn]
        s = df.iloc[ix]
        ms = s[s.rbp == "MS2"]
        out[f"{k}/{pn}"] = {"n": len(s), "n_ms2": len(ms), "ms2_exact": int(ms.ext_exact.sum()), "ms2_lev<=2": int((ms.ext_min_lev <= 2).sum()), "all_exact": int(s.ext_exact.sum()), "all_lev<=2": int((s.ext_min_lev <= 2).sum())}
json.dump(out, open(ROOT / "TRANSFER_LEARNING/audit/overlap_audit.json", "w"), indent=1)
for k, v in out.items():
    print(k, v)

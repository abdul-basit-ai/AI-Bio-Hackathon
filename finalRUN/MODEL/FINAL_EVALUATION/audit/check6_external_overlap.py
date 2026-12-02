import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import cdist
ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "check6"
sys.path.insert(0, str(ROOT / "MODEL"))
sys.path.insert(0, str(ROOT / "MODEL" / "TRANSFER_LEARNING"))
from COMMON import data
from ext_feature import heldout_mask, best_window
ext = pd.read_csv(ROOT / "MODEL/TRANSFER_LEARNING/data/ms2_ext.csv")
es = ext.seq.tolist()
df = data.load_table()
res = {"ext_total": len(es), "ext_length_counts": ext.seq.str.len().value_counts().to_dict()}
for sp in ["B", "A", "E", "D_PP7", "C_PP7"]:
    parts = data.load_split(sp)
    held = df.seq.iloc[np.concatenate([parts["val"], parts["test"]])].tolist()
    bad = heldout_mask(es, held, "strict")
    kept = np.array(es)[~bad]
    ks = sorted(set(kept))
    hs = sorted(set(held))
    r = {"n_removed_by_strict": int(bad.sum()), "n_val_test_seqs": len(hs)}
    mind = np.full(len(hs), 99)
    for i in range(0, len(hs), 500):
        D = cdist(hs[i:i + 500], ks, scorer=Levenshtein.distance, dtype=np.uint8, workers=2)
        mind[i:i + 500] = D.min(1)
    r["val_test_seqs_with_kept_ext_within_2_edits_whole_sequence"] = int((mind <= 2).sum())
    kset = set(ks)
    nex = nham = 0
    for s in hs:
        if len(s) < 19:
            continue
        w, h, p = best_window(s)
        if w in kset:
            nex += 1
        elif min(sum(a != b for a, b in zip(w, k)) for k in ()) if False else False:
            nham += 1
    r["val_test_seqs_whose_best_19nt_window_is_an_exact_kept_external_sequence"] = nex
    allex = 0
    for s in hs:
        for i in range(0, len(s) - 18):
            if s[i:i + 19] in kset:
                allex += 1
                break
    r["val_test_seqs_containing_any_19nt_window_equal_to_kept_external_sequence"] = allex
    r["val_test_seqs_longer_than_19"] = int(sum(len(s) > 19 for s in hs))
    pa = parts["val"].tolist() + parts["test"].tolist()
    res[sp] = r
    print(sp, r, flush=True)
res["run_for_splits"] = "only B (registry TL_* rows have split B); removal list built from B val+test sequences"
res["validity"] = "strict removal valid for B val/test sequences at whole-sequence level; not run, hence not valid, for A, C, D, E"
json.dump(res, open(OUT / "external_overlap_audit.json", "w"), indent=1)

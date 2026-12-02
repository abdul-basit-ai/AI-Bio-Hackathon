"""Post-hoc ensembles of out-of-fold predictions (all models share identical folds, so rows align exactly).
Member predictions are standardised within protein and shuffle, then averaged.
usage: 17_ensembles.py DATA_DIR OOF_DIRS(comma) OUT_DIR name=member1+member2 [...]"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from a51ood import assay, evalu
D, DIRS, OUT = sys.argv[1:4]; specs = [x.split("=") for x in sys.argv[4:]]
df = assay.load_table(D); os.makedirs(OUT, exist_ok=True)
for regime in assay.REGIMES:
    for name, members in specs:
        mem = members.split("+")
        fr = evalu.load_oof(DIRS, df, mem, regime)
        if fr is None or any(f"pred_{m}" not in fr for m in mem):
            continue
        Z = []
        for m in mem:
            z = fr.groupby(["shuffle", "protein"])[f"pred_{m}"].transform(lambda x: (x - x.mean()) / (x.std() + 1e-9)); Z.append(z.values)
        out = fr[["row", "shuffle", "fold", "group", "mind"]].copy(); out["pred"] = np.mean(Z, 0)
        out.to_csv(f"{OUT}/{name}__{regime}.csv.gz", index=False); print("wrote", name, regime)

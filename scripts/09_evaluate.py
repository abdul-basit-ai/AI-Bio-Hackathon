"""Metrics + paired bootstrap intervals for all models found in results/oof. usage: 09_evaluate.py DATA_DIR OOF_DIR OUT_DIR [--models a,b,c]"""
import argparse, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from a51ood import assay, evalu
ap = argparse.ArgumentParser()
ap.add_argument("data"); ap.add_argument("oof"); ap.add_argument("out")
ap.add_argument("--models", default=None); ap.add_argument("--regimes", default="random,newseq,newshape,lopo,lopo_strict")
ap.add_argument("--pairs", default="")        # a:b,c:d
ap.add_argument("--n_boot", type=int, default=300); ap.add_argument("--tag", default="all")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
df = assay.load_table(a.data)
models = a.models.split(",") if a.models else sorted({f.split("__")[0] for d in a.oof.split(",") for f in os.listdir(d)})
pairs = [tuple(x.split(":")) for x in a.pairs.split(",") if x]
from joblib import Parallel, delayed


def one(regime):
    fr = evalu.load_oof(a.oof, df, models, regime)
    if fr is None:
        return None
    ms = [m for m in models if f"pred_{m}" in fr]
    fr = fr.dropna(subset=[f"pred_{m}" for m in ms])
    r, d = evalu.summarise(fr, ms, regime, n_boot=a.n_boot, pairs=pairs)
    dd = evalu.by_distance(fr, ms); dd["regime"] = regime
    return r, d, dd


res = [x for x in Parallel(n_jobs=min(5, len(a.regimes.split(","))))(delayed(one)(r) for r in a.regimes.split(",")) if x is not None]
R, Dl, Dist = [x[0] for x in res], [x[1] for x in res], [x[2] for x in res]
for r in R:
    m = r[(r.protein == "macro") & (r.metric == "spearman")].sort_values("est", ascending=False)
    print(f"== {r.regime.iloc[0]} (macro Spearman, 95% CI)\n" + "\n".join(f"  {x.model:28s} {x.est:+.3f} [{x.lo:+.3f}, {x.hi:+.3f}]" for x in m.itertuples()), flush=True)
pd.concat(R).to_csv(f"{a.out}/metrics_{a.tag}.csv", index=False)
if Dl and any(len(x) for x in Dl): pd.concat(Dl).to_csv(f"{a.out}/deltas_{a.tag}.csv", index=False)
pd.concat(Dist).to_csv(f"{a.out}/by_distance_{a.tag}.csv", index=False)

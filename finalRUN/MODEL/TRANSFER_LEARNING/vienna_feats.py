import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pandas as pd
import RNA

L = 27


def one(s):
    fc = RNA.fold_compound(s)
    st, mfe = fc.mfe()
    fc.exp_params_rescale(mfe)
    _, g = fc.pf()
    bpp = np.array(fc.bpp())[1:, 1:]
    n = len(s)
    P = bpp + bpp.T
    unp = 1.0 - P.sum(1)
    pad = np.ones(L)
    pad[:n] = unp[:n]
    maxp = P.max(1)
    mp = np.ones(L) * 0
    mp[:n] = maxp
    div = fc.mean_bp_distance()
    pf = fc.pr_structure(st)
    return np.concatenate([[mfe, g, g - mfe, div, pf, unp.mean(), (P.sum() / 2)], pad, mp])


def run(seqs, workers=2):
    with Pool(workers) as p:
        out = p.map(one, seqs, chunksize=500)
    return np.vstack(out).astype(np.float32)


if __name__ == "__main__":
    src, col, dst = sys.argv[1:4]
    d = pd.read_csv(src)
    u = d[col].unique().tolist()
    f = run(u)
    names = ["v_mfe", "v_ens", "v_gap", "v_div", "v_pmfe", "v_unp_mean", "v_nbp"] + [f"v_unp{i}" for i in range(L)] + [f"v_maxp{i}" for i in range(L)]
    o = pd.DataFrame(f, columns=names)
    o.insert(0, "seq", u)
    o.to_parquet(dst) if dst.endswith("parquet") else o.to_csv(dst, index=False)
    print(o.shape)

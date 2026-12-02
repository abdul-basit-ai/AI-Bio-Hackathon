import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import core
from configs import GNN_BIG, make_cfg
from MODEL.COMMON import data as D

_orig_make_target = core.make_target
HELD = {"C_PP7": "PP7", "C_MS2": "MS2", "C_Qb": "Qb", "D_PP7": "PP7", "D_MS2": "MS2", "D_Qb": "Qb"}


def _gauss(srt, v):
    q = (np.searchsorted(srt, v) + 0.5) / (len(srt) + 1)
    return norm.ppf(np.clip(q, 1e-4, 1 - 1e-4))


def make_target(T, tr, mode):
    if mode not in ("rg_unseen_pooled", "rg_global"):
        return _orig_make_target(T, tr, mode)
    y = T["y"].numpy().astype(np.float64)
    pr = T["prot"].numpy()
    trn = tr.numpy()
    pooled = np.sort(y[trn])
    stats = {}
    out = np.zeros(len(y))
    if mode == "rg_unseen_pooled":
        for k in np.unique(pr[trn]):
            i = trn[pr[trn] == k]
            stats[k] = np.sort(y[i])
            out[i] = _gauss(stats[k], y[i])
    else:
        out[trn] = _gauss(pooled, y[trn])

    def inv(p, q):
        p = np.asarray(p, dtype=np.float64)
        q = np.asarray(q)
        r = np.quantile(pooled, norm.cdf(np.clip(p, -4, 4)))
        for k, st in stats.items():
            m = q == k
            r[m] = np.quantile(st, norm.cdf(np.clip(p[m], -4, 4)))
        return r

    return torch.from_numpy(out.astype(np.float32)), inv


core.make_target = make_target

AGN = dict(GNN_BIG, cond="none", scalars=True, n_extra=11)
CFGS = {
    "agnostic_rg_unseen_pooled_prior": make_cfg("gnn_prior", "agnostic_rg_unseen_pooled_prior", "GNN_PRIOR", dict(AGN), train={"target": "rg_unseen_pooled"},
                                          hypothesis="GNN_prior (v2-prior) protein-agnostic GNN with 11 template features, per-protein rank-gauss on training proteins, pooled train quantiles for any protein without train rows"),
}


def guard(split):
    tr, va = D.train_val(split)
    d, T = core.get_tensors()
    pr = d.rbp.to_numpy()
    if split in HELD:
        h = HELD[split]
        assert not (pr[tr] == h).any() and not (pr[va] == h).any()
    parts = D.load_split(split)
    assert not (set(tr) & set(parts["test"])) and not (set(va) & set(parts["test"]))
    return tr, va


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="agnostic_rg_unseen_pooled_prior")
    ap.add_argument("--split", nargs="+", default=["C_PP7", "C_MS2", "C_Qb", "D_PP7", "D_MS2", "D_Qb"])
    ap.add_argument("--seed", nargs="+", type=int, default=[42])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no_archive", action="store_true")
    a = ap.parse_args()
    cfg = CFGS[a.name]
    root = HERE.parent / "runs" / a.name
    for sp in a.split:
        if sp in HELD:
            guard(sp)
        for sd in a.seed:
            m = core.run(cfg, sp, sd, root, archive=False, force=a.force)
            rp = root / f"{sp}_seed{sd}" / "repro.sh"
            if rp.parent.exists():
                rp.write_text(f"{core.PY} {HERE}/agnostic_cd.py --name {a.name} --split {sp} --seed {sd} --force\n")
            print(a.name, sp, sd, None if m is None else (round(m["overall"]["spearman"], 4), round(m["macro_spearman"], 4)), flush=True)


if __name__ == "__main__":
    main()

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/home/ec2-user/SageMaker/finalRUN/MODEL/OMNI/common")
import head_runner as HR
from final_lib import *

import numpy as np
import torch

BASE = {"hidden": 256, "p_in": 0.1, "p_h": 0.1, "wd": 0.01, "lr": 3e-4, "epochs": 60, "patience": 10, "loss": "huber", "wsum": False, "bs": 128}
PID = {"PP7": 0, "MS2": 1, "Qb": 2}
NAMES = np.array(["PP7", "MS2", "Qb"])


def one(spec, split, seed, arrs):
    cfg = dict(BASE)
    if spec["target"] == "rg":
        cfg["target"] = "rg"
    d = table()
    pt = parts(split)
    tr, va, te = pt["train"], pt["val"], pt["test"]
    y = d["rscore"].to_numpy(np.float64)
    prot = d["rbp"].to_numpy()
    pid = np.array([PID[x] for x in prot])
    if cfg.get("target") == "rg":
        tfull, inv = HR.make_rg(y, prot, tr)
        yt = tfull[tr]
        invf = lambda p, q: inv(p, NAMES[q])
    else:
        mu, sdv = y[tr].mean(), y[tr].std()
        yt = (y[tr] - mu) / sdv
        invf = None
    Xt, Xv = HR.build_X(arrs, tr, va, False)
    pv, ptr, rows, bep, nparam, lw = HR.fit_head(Xt, yt, Xv, y[va], cfg, seed, ptr=pid[tr], pva=pid[va], inv=invf)
    state = HR.fit_head.last_state
    _, Xe = HR.build_X(arrs, tr, te, False)
    nl, P = len(arrs), arrs[0].shape[1]
    net = HR.Head(nl, P, HR.D, cfg["hidden"], cfg["p_in"], cfg["p_h"], cfg["wsum"], 1).cuda()
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        pe = net(Xe.cuda()).float().cpu().numpy()
        pv2 = net(Xv.cuda()).float().cpu().numpy()
    assert np.abs(pv2 - pv).max() < 1e-2
    if invf:
        return {"val": invf(pv2, pid[va]), "test": invf(pe, pid[te])}, nparam
    return {"val": pv2 * sdv + mu, "test": pe * sdv + mu}, nparam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", nargs="+", default=["omni_b10_z", "omni_b10_rg"])
    ap.add_argument("--split", nargs="*")
    ap.add_argument("--seed", nargs="*", type=int)
    ap.add_argument("--partitions", default="val,test")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    pts = a.partitions.split(",")
    require_lock(pts)
    torch.set_num_threads(1)
    models, _ = resolved_models()
    byname = {m["name"]: m for m in models}
    arrs = HR.load_feats(["b10"], ["first", "prot", "rna"])
    for n in a.model:
        spec = byname[n]
        for s, seeds in spec["splits"].items():
            if a.split and s not in a.split:
                continue
            for sd in seeds:
                if a.seed and sd not in a.seed:
                    continue
                if not a.force and all(pred_path(n, s, sd, p).exists() for p in pts):
                    continue
                preds, npar = one(spec, s, sd, arrs)
                pt = parts(s)
                rv = registry_val(spec["exp_id"], s, sd)
                out = emit(n, s, sd, pts, {"val": pt["val"], "test": pt["test"]}, {p: preds[p] for p in pts}, "retrain", npar, {"mode": "retrain", "registry_val_macro": rv})
                print(n, s, sd, "val_macro", round(val_macro(out["val"])["macro_spearman"], 4), "registry", rv, flush=True)


if __name__ == "__main__":
    main()

import copy
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

sys.path.insert(0, "/home/ec2-user/SageMaker/finalRUN/MODEL/OMNI/common")
from omni_lib import *

KIND_IDX = {"first": 0, "prot": 1, "rna": 2}
LAYER_FILES = {f"b{L}": f"block{L}.npy" for L in [1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24]}
LAYER_FILES["fin"] = "final_ln.npy"


class Head(nn.Module):
    def __init__(self, n_layers, n_parts, d, hidden, p_in, p_h, wsum, n_out=1):
        super().__init__()
        self.n_out = n_out
        self.wsum = wsum
        self.n_layers, self.n_parts, self.d = n_layers, n_parts, d
        if wsum:
            self.lw = nn.Parameter(torch.zeros(n_parts, n_layers))
            din = n_parts * d
        else:
            din = n_layers * n_parts * d
        self.net = nn.Sequential(
            nn.Dropout(p_in), nn.Linear(din, hidden), nn.GELU(), nn.Dropout(p_h),
            nn.Linear(hidden, hidden // 4), nn.GELU(), nn.Dropout(p_h), nn.Linear(hidden // 4, n_out),
        )

    def forward(self, x, pid=None):
        x = x.float()
        if self.wsum:
            w = torch.softmax(self.lw, dim=-1)
            x = torch.einsum("bpld,pl->bpd", x, w).reshape(x.shape[0], -1)
        else:
            x = x.reshape(x.shape[0], -1)
        o = self.net(x)
        if self.n_out > 1:
            return o.gather(1, pid[:, None]).squeeze(1)
        return o.squeeze(-1)


def load_feats(layers, parts):
    arrs = []
    for L in layers:
        a = np.load(CACHE / LAYER_FILES[L], mmap_mode="r")
        arrs.append(a[:, [KIND_IDX[p] for p in parts], :])
    return arrs


def build_X(arrs, tr, va, wsum):
    P, nl = arrs[0].shape[1], len(arrs)
    Xt = torch.empty((len(tr), P, nl, D), dtype=torch.float16)
    Xv = torch.empty((len(va), P, nl, D), dtype=torch.float16)
    for j, a in enumerate(arrs):
        xt = torch.tensor(np.asarray(a[tr], dtype=np.float32))
        xv = torch.tensor(np.asarray(a[va], dtype=np.float32))
        mu = xt.mean(0, keepdim=True)
        sd = xt.std(0, keepdim=True) + 1e-4
        Xt[:, :, j] = ((xt - mu) / sd).half()
        Xv[:, :, j] = ((xv - mu) / sd).half()
        del xt, xv
    return Xt, Xv


def fit_head(Xt, yt, Xv, yv_raw, cfg, seed, device="cuda", log=None, ptr=None, pva=None, inv=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n, P, nl, d = Xt.shape
    Xt = Xt.to(device)
    Xv = Xv.to(device)
    n_out = 3 if cfg.get("phead") else 1
    net = Head(nl, P, d, cfg["hidden"], cfg["p_in"], cfg["p_h"], cfg["wsum"], n_out).to(device)
    pt_t = torch.tensor(ptr, device=device) if ptr is not None else None
    pv_t = torch.tensor(pva, device=device) if pva is not None else None
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    ytt = torch.tensor(yt, dtype=torch.float32, device=device)
    best, bp, bep, bstate = -9, None, -1, None
    rows = []
    bs = cfg.get("bs", 128)
    for ep in range(cfg["epochs"]):
        net.train()
        perm = rng.permutation(n)
        tl = 0.0
        for s in range(0, n, bs):
            b = torch.tensor(perm[s : s + bs], device=device)
            o = net(Xt[b], pt_t[b] if pt_t is not None else None)
            loss = F.huber_loss(o, ytt[b]) if cfg["loss"] == "huber" else F.mse_loss(o, ytt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl += loss.item() * len(b)
        net.eval()
        with torch.no_grad():
            pv = net(Xv, pv_t).float().cpu().numpy()
        sp = spearmanr(yv_raw, inv(pv, pva) if inv else pv)[0]
        rows.append({"epoch": ep, "train_loss": tl / n, "val_spearman": sp})
        if sp > best:
            best, bp, bep = sp, pv.copy(), ep
            bstate = copy.deepcopy(net.state_dict())
        if ep - bep >= cfg.get("patience", 12):
            break
    net.load_state_dict(bstate)
    net.eval()
    with torch.no_grad():
        ptr_pred = net(Xt, pt_t).float().cpu().numpy()
    lw = torch.softmax(net.lw, -1).detach().cpu().numpy().tolist() if cfg["wsum"] else None
    nparam = sum(p.numel() for p in net.parameters() if p.requires_grad)
    fit_head.last_state = bstate
    return bp, ptr_pred, rows, bep, nparam, lw


def make_rg(y, prot, tr):
    from scipy.stats import norm
    out = np.zeros(len(y))
    stats = {}
    for k in np.unique(prot[tr]):
        i = tr[prot[tr] == k]
        srt = np.sort(y[i])
        m = prot == k
        q = (np.searchsorted(srt, y[m]) + 0.5) / (len(srt) + 1)
        out[m] = norm.ppf(np.clip(q, 1e-4, 1 - 1e-4))
        stats[k] = srt

    def inv(p, q):
        r = np.zeros(len(p))
        for k, st in stats.items():
            m = np.asarray(q) == k
            r[m] = np.quantile(st, norm.cdf(np.clip(p[m], -4, 4)))
        return r

    return out, inv


PID = {"PP7": 0, "MS2": 1, "Qb": 2}


def run(split, spec, cfg, seed=42, out=None, arrs=None):
    t0 = time.time()
    d = data.load_table()
    tr, va = data.train_val(split)
    y = d["rscore"].values.astype(np.float64)
    prot = d["rbp"].values
    pid = np.array([PID[x] for x in prot])
    if cfg.get("target") == "rg":
        tfull, inv = make_rg(y, prot, tr)
        yt = tfull[tr]
        invf = lambda p, q: inv(p, prot_of[q])
        prot_of = np.array(["PP7", "MS2", "Qb"])
    else:
        mu, sd = y[tr].mean(), y[tr].std()
        yt = (y[tr] - mu) / sd
        inv = None
        invf = None
    if arrs is None:
        arrs = load_feats(spec["layers"], spec["parts"])
    Xt, Xv = build_X(arrs, tr, va, cfg["wsum"])
    pv, ptr, rows, bep, nparam, lw = fit_head(Xt, yt, Xv, y[va], cfg, seed, ptr=pid[tr], pva=pid[va], inv=invf)
    if invf:
        pv_raw = invf(pv, pid[va])
        ptr_raw = invf(ptr, pid[tr])
    else:
        pv_raw = pv * sd + mu
        ptr_raw = ptr * sd + mu
    m = metrics.full(y[va], pv_raw, prot[va])
    mt = metrics.full(y[tr], ptr_raw, prot[tr])
    secs = time.time() - t0
    res = {"val": m, "train": mt, "best_epoch": bep, "trainable_params": nparam, "train_seconds": secs,
           "layers": spec["layers"], "parts": spec["parts"], "layer_weights": lw, "cfg": cfg, "seed": seed,
           "split": data.split_fingerprint(split)}
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "metrics.json").write_text(json.dumps(res, indent=1))
        pd.DataFrame({"row_id": va, "y": y[va], "pred": pv_raw, "protein": prot[va]}).to_csv(out / "predictions_val.csv", index=False)
        pd.DataFrame(rows).to_csv(out / "training_log.csv", index=False)
    return res

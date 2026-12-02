import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from COMMON import data, metrics
from COMMON.features import WT_COL, struct_desc
from model import M3

torch.set_num_threads(1)
CACHE = HERE / "cache"
dev = "cuda"


def bio_features(d):
    rows = []
    for s, st, m, own_p in zip(d["seq"], d["struct"], d["mfe"], d["rbp"]):
        gc = (s.count("G") + s.count("C")) / len(s)
        rows.append([m, gc] + struct_desc(st))
    X = np.array(rows, np.float32)
    wt = d[["edit_dist_pp7", "edit_dist_ms2", "edit_dist_qb"]].to_numpy(np.float32)
    own = np.array([d[WT_COL[p]].iloc[i] for i, p in enumerate(d["rbp"])], np.float32)[:, None]
    return np.hstack([X, wt, own])


def rg_target(y, prot, tr):
    out = np.zeros(len(y))
    stats = {}
    pooled = np.sort(y[tr])
    for k in np.unique(prot[tr]):
        i = tr[prot[tr] == k]
        stats[k] = np.sort(y[i])
    allm = np.ones(len(y), bool)
    for k in np.unique(prot):
        m = prot == k
        srt = stats.get(k, pooled)
        q = (np.searchsorted(srt, y[m]) + 0.5) / (len(srt) + 1)
        out[m] = norm.ppf(np.clip(q, 1e-4, 1 - 1e-4))

    def inv(p, q):
        r = np.zeros(len(p))
        for k in np.unique(q):
            m = q == k
            r[m] = np.quantile(stats.get(k, pooled), norm.cdf(np.clip(p[m], -4, 4)))
        return r

    return out.astype(np.float32), inv


class Store:
    def __init__(self, a):
        d = data.load_table()
        self.d = d
        self.N = len(d)
        self.prot_names = d["rbp"].to_numpy()
        self.pid = torch.tensor(d["rbp"].map({p: i for i, p in enumerate(data.PROTEINS)}).to_numpy(), device=dev)
        self.seq_ids = torch.tensor(np.stack([data.seq_ids(s) for s in d["seq"]]), device=dev)
        self.st_ids = torch.tensor(np.stack([data.struct_ids(s) for s in d["struct"]]), device=dev)
        self.rmask = self.seq_ids > 0
        self.feats_raw = bio_features(d)
        mp = np.load(CACHE / "omni_map.npz")
        self.n2t = torch.tensor(mp["nuc2tok"].astype(np.int64), device=dev).clamp(min=0)
        self.rna = torch.from_numpy(np.load(CACHE / f"omni_rna_b{a.block}.npy")).to(dev)
        if a.prot == "esm":
            z = np.load(CACHE / "esm2.npz")
        else:
            z = np.load(CACHE / f"omni_prot_b{a.block}.npz")
        self.pemb = torch.from_numpy(z["emb"]).to(dev)
        self.plens = torch.tensor(z["lens"], device=dev)
        self.pmask_all = torch.arange(self.pemb.shape[1], device=dev)[None] < self.plens[:, None]
        self.y = d["rscore"].to_numpy(np.float64)

    def batch(self, idx, feats):
        i = torch.as_tensor(idx, device=dev)
        tok = self.rna[i]
        g = self.n2t[i].unsqueeze(-1).expand(-1, -1, tok.shape[-1])
        rna = torch.gather(tok, 1, g) * self.rmask[i].unsqueeze(-1)
        pid = self.pid[i]
        return rna.float(), self.seq_ids[i], self.st_ids[i], self.rmask[i], self.pemb[pid].float(), self.pmask_all[pid], feats[i], pid


def predict(model, S, feats, idx, bs=512):
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(idx), bs):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out.append(model(*S.batch(idx[s : s + bs], feats)).float().cpu())
    return torch.cat(out).numpy()


def macro_sp(y, p, prot):
    v = []
    for k in np.unique(prot):
        m = prot == k
        v.append(metrics.basic(y[m], p[m])["spearman"])
    return float(np.nanmean(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="B")
    ap.add_argument("--held", default="")
    ap.add_argument("--block", type=int, default=8)
    ap.add_argument("--prot", default="esm")
    ap.add_argument("--cross", type=int, default=1)
    ap.add_argument("--bio", type=int, default=1)
    ap.add_argument("--struct", type=int, default=1)
    ap.add_argument("--useprot", type=int, default=1)
    ap.add_argument("--pidemb", type=int, default=0)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--drop", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    t0 = time.time()
    S = Store(a)
    tr, va = data.train_val(a.split)
    pr = S.prot_names
    if a.held:
        tr_sel = tr[pr[tr] != a.held]
        va_sel = va[pr[va] != a.held]
        va_rep = va[pr[va] == a.held]
    else:
        tr_sel, va_sel, va_rep = tr, va, va
    yt, inv = rg_target(S.y, pr, tr_sel)
    mu = S.feats_raw[tr_sel].mean(0)
    sd = S.feats_raw[tr_sel].std(0) + 1e-6
    feats = torch.tensor((S.feats_raw - mu) / sd, device=dev)
    ytt = torch.tensor(yt, device=dev)
    model = M3(S.rna.shape[-1], S.pemb.shape[-1], feats.shape[1], heads=a.heads, layers=a.layers, drop=a.drop, cross=bool(a.cross), use_struct=bool(a.struct), use_bio=bool(a.bio), use_prot=bool(a.useprot), n_prot_ids=3 if a.pidemb else 0).to(dev)
    npar = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps = a.epochs * ((len(tr_sel) + a.bs - 1) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1)
    best, best_ep, best_state, bad = -9, -1, None, 0
    log = []
    for ep in range(a.epochs):
        model.train()
        perm = np.random.permutation(tr_sel)
        tl = 0
        for s in range(0, len(perm), a.bs):
            b = perm[s : s + a.bs]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(*S.batch(b, feats))
            loss = F.huber_loss(out.float(), ytt[torch.as_tensor(b, device=dev)], delta=1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tl += loss.item() * len(b)
        pv = predict(model, S, feats, va_sel)
        v = macro_sp(yt[va_sel], pv, pr[va_sel])
        log.append((ep, tl / len(perm), v))
        if v > best:
            best, best_ep, bad = v, ep, 0
            best_state = {k: x.detach().clone() for k, x in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    model.load_state_dict(best_state)
    pz = predict(model, S, feats, va_rep)
    po = inv(pz, pr[va_rep])
    yo = S.y[va_rep]
    m = metrics.full(yo, po, pr[va_rep])
    sel = None
    if a.held:
        ps = predict(model, S, feats, va_sel)
        sel = metrics.full(S.y[va_sel], inv(ps, pr[va_sel]), pr[va_sel])["macro_spearman"]
    rt = time.time() - t0
    res = dict(tag=a.tag, split=a.split, held=a.held, block=a.block, prot=a.prot, cross=a.cross, bio=a.bio, struct=a.struct, useprot=a.useprot, pidemb=a.pidemb, layers=a.layers, seed=a.seed, best_epoch=best_ep, epochs_run=len(log), macro_spearman=m["macro_spearman"], pooled_spearman=m["overall"]["spearman"], pearson=m["overall"]["pearson"], macro_pearson=m["macro_pearson"], r2=m["overall"]["r2"], mae=m["overall"]["mae"], rmse=m["overall"]["rmse"], seen_val_macro_spearman=sel, params=npar, runtime_s=round(rt, 1), n_val=len(va_rep))
    for k, v in m["per_protein"].items():
        res["sp_" + k] = v["spearman"]
    (HERE / "results" / "preds").mkdir(exist_ok=True)
    np.savez(HERE / "results" / "preds" / f"{a.tag}.npz", row_id=va_rep, pred_z=pz, pred=po, y=yo, prot=pr[va_rep])
    torch.save(best_state, HERE / "checkpoints" / f"{a.tag}.pt")
    f = HERE / "results" / "results.csv"
    df = pd.DataFrame([res])
    df.to_csv(f, mode="a", header=not f.exists(), index=False)
    (HERE / "results" / f"{a.tag}.json").write_text(json.dumps(dict(args=vars(a), curve=log, result=res), indent=1))
    print(a.tag, "macro", round(res["macro_spearman"], 4), "pooled", round(res["pooled_spearman"], 4), "ep", best_ep, "params", npar, "t", round(rt), flush=True)


main()

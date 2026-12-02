import copy
import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from scipy.stats import spearmanr

MODEL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODEL_DIR.parent))
sys.path.insert(0, str(MODEL_DIR / "GNN_prior"))
sys.path.insert(0, str(MODEL_DIR / "DEEP_LEARNING"))

from MODEL.COMMON import data as D
from MODEL.COMMON import metrics as M
from MODEL.COMMON import registry
from MODEL.COMMON import s3util

TCOLS = ["tmpl_base_id_w", "tmpl_bb_kept_w", "tmpl_n_sub_base", "tmpl_n_del_base", "tmpl_strong_kept", "tmpl_strong_lost",
         "tmpl_n_insert", "tmpl_n_changed_span", "tmpl_pair_state_w", "tmpl_transversion_w", "tmpl_len_diff"]
FEAT_CSV = Path(__file__).resolve().parent / "data" / "template_features_aligned.csv"
PY = "/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python"
PROT = {"PP7": 0, "MS2": 1, "Qb": 2}
DIST_COL = {"PP7": "edit_dist_pp7", "MS2": "edit_dist_ms2", "Qb": "edit_dist_qb"}
L = D.MAXLEN


def pairs_from_structure(st):
    stack, out = [], []
    for i, c in enumerate(st):
        if c == "(":
            stack.append(i)
        elif c == ")":
            if not stack:
                raise ValueError("unbalanced")
            out.append((stack.pop(), i))
    if stack:
        raise ValueError("unbalanced")
    return out


_CACHE = {}


def load_tmpl(d):
    f = __import__("pandas").read_csv(FEAT_CSV)
    assert len(f) == len(d)
    assert (f.variant_id.values == d.variant_id.values).all()
    assert (f.aptamer_id.values == d.aptamer_id.values).all()
    assert (f.protein.values == d.rbp.values).all()
    x = f[TCOLS].to_numpy(np.float32)
    assert np.isfinite(x).all()
    return x


def get_tensors():
    if "t" in _CACHE:
        return _CACHE["t"]
    d = D.load_table()
    n = len(d)
    assert (d.seq.str.len() == d.struct.str.len()).all()
    seq = np.zeros((n, L), dtype=np.int64)
    st = np.zeros((n, L), dtype=np.int64)
    mask = np.zeros((n, L), dtype=np.float32)
    abb = np.zeros((n, L, L), dtype=np.float32)
    abp = np.zeros((n, L, L), dtype=np.float32)
    for r, (s, t) in enumerate(zip(d.seq.values, d.struct.values)):
        k = len(s)
        seq[r, :k] = [D.NT_IDX[c] + 1 for c in s]
        st[r, :k] = [1 if c == "(" else 2 if c == ")" else 3 for c in t]
        mask[r, :k] = 1
        for i in range(k - 1):
            abb[r, i, i + 1] = 1
            abb[r, i + 1, i] = 1
        for i, j in pairs_from_structure(t):
            abp[r, i, j] = 1
            abp[r, j, i] = 1
    prot = d.rbp.map(PROT).to_numpy()
    dist = np.stack([d[DIST_COL[p]].to_numpy() for p in ["PP7", "MS2", "Qb"]], 1)
    dist_own = dist[np.arange(n), prot].astype(np.float32)
    rbps = D.load_proteins()
    aas = "ACDEFGHIKLMNPQRSTVWY"
    comp = np.zeros((3, 20), dtype=np.float32)
    for p, i in PROT.items():
        s = rbps[p]
        for c in s:
            if c in aas:
                comp[i, aas.index(c)] += 1
        comp[i] /= comp[i].sum()
    scal = np.stack([d["mfe"].to_numpy(), d["edit_dist_pp7"].to_numpy(), d["edit_dist_ms2"].to_numpy(), d["edit_dist_qb"].to_numpy(), dist_own], 1).astype(np.float32)
    scal = np.concatenate([scal, load_tmpl(d)], 1).astype(np.float32)
    T = {
        "scal": torch.from_numpy(scal),
        "seq": torch.from_numpy(seq), "st": torch.from_numpy(st), "mask": torch.from_numpy(mask),
        "abb": torch.from_numpy(abb), "abp": torch.from_numpy(abp), "prot": torch.from_numpy(prot),
        "dist": torch.from_numpy(dist_own), "comp": torch.from_numpy(comp),
        "y": torch.from_numpy(d.rscore.to_numpy().astype(np.float32)),
    }
    _CACHE["t"] = (d, T)
    return d, T


FEAT_CACHE = {}


def get_feat(name, dev):
    if name in FEAT_CACHE:
        return FEAT_CACHE[name]
    base = MODEL_DIR
    if name == "omni_b10":
        a = np.load(base / "OMNI" / "cache" / "block10.npy", mmap_mode="r")
        a = np.ascontiguousarray(a.reshape(a.shape[0], -1))
    elif name == "omni_b10_prot":
        a = np.load(base / "OMNI" / "cache" / "block10.npy", mmap_mode="r")
        a = np.ascontiguousarray(a[:, 1, :])
    elif name == "coral_s1":
        z = np.load(base / "CORAL" / "cache" / "frozen_all_rows.npz")
        a = np.concatenate([z[k] for k in ["s1_rna_mean", "s1_rna_cls", "s1_rna_max", "s1_prot_mean"]], 1)
    FEAT_CACHE.clear()
    FEAT_CACHE[name] = torch.from_numpy(a).to(dev)
    return FEAT_CACHE[name]


def build_model(cfg):
    fam = cfg["family"]
    if fam in ("GNN", "GNN_PRIOR"):
        import models_gnn
        return models_gnn.build(cfg["model"])
    import models_dl
    return models_dl.build(cfg["model"])


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def make_batch(T, idx, dev, dist_stats):
    b = {k: T[k][idx].to(dev, non_blocking=True) for k in ["seq", "st", "mask", "abb", "abp", "prot"]}
    b["dist"] = ((T["dist"][idx] - dist_stats[0]) / dist_stats[1]).to(dev)
    b["comp"] = T["comp"].to(dev)
    b["scal"] = T["scal_n"][idx].to(dev)
    if "feat" in T:
        b["feat"] = T["feat"][idx.to(dev)].float()
    return b


def predict(model, T, idx, dev, dist_stats, bs=1024, fn=None):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            b = make_batch(T, idx[i:i + bs], dev, dist_stats)
            out.append((fn(model, b) if fn else model(b)).float().cpu())
    return torch.cat(out).numpy()


def make_target(T, tr, mode):
    y = T["y"].numpy().astype(np.float64)
    pr = T["prot"].numpy()
    trn = tr.numpy()
    if mode == "z":
        mu, sd = float(y[trn].mean()), float(y[trn].std())
        return torch.from_numpy(((y - mu) / sd).astype(np.float32)), (lambda p, q: p * sd + mu)
    from scipy.stats import norm
    out = np.zeros(len(y))
    stats = {}
    for k in np.unique(pr[trn]):
        i = trn[pr[trn] == k]
        m = pr == k
        if mode == "pz":
            mu, sd = y[i].mean(), y[i].std()
            out[m] = (y[m] - mu) / sd
            stats[k] = (mu, sd)
        else:
            srt = np.sort(y[i])
            q = (np.searchsorted(srt, y[m]) + 0.5) / (len(srt) + 1)
            out[m] = norm.ppf(np.clip(q, 1e-4, 1 - 1e-4))
            stats[k] = srt

    def inv(p, q):
        r = np.array(p, dtype=np.float64)
        for k, st in stats.items():
            m = np.asarray(q) == k
            if mode == "pz":
                r[m] = p[m] * st[1] + st[0]
            else:
                r[m] = np.quantile(st, norm.cdf(np.clip(p[m], -4, 4)))
        return r

    return torch.from_numpy(out.astype(np.float32)), inv


def rank_loss(pred, y, prot):
    same = (prot.unsqueeze(0) == prot.unsqueeze(1)).float()
    dy = y.unsqueeze(1) - y.unsqueeze(0)
    ds = pred.unsqueeze(1) - pred.unsqueeze(0)
    w = same * (dy > 0).float()
    return (nn.functional.softplus(-ds) * w).sum() / w.sum().clamp(min=1)


def split_ids(split):
    if split.startswith("Bproxy_") or split.startswith("Binprot_"):
        held = split.split("_", 1)[1]
        d, T = get_tensors()
        tr, va = D.train_val("B")
        pr = d.rbp.to_numpy()
        if split.startswith("Bproxy_"):
            return tr[pr[tr] != held], va[pr[va] == held], va[pr[va] != held]
        return tr[pr[tr] == held], va[pr[va] == held], None
    tr, va = D.train_val(split)
    return tr, va, None


def fit_one(cfg, tr, va, seed, dev, T, log_rows, tag="", va_sel=None, tr_full=None):
    tc = cfg["train"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = torch.Generator().manual_seed(seed)
    ytr = T["y"][tr]
    mu, sd = float(ytr.mean()), float(ytr.std())
    dtr = T["dist"][tr]
    dist_stats = (float(dtr.mean()), float(dtr.std()) + 1e-6)
    sc = T["scal"]
    T["scal_n"] = (sc - sc[tr].mean(0)) / (sc[tr].std(0) + 1e-6)
    model = build_model(cfg).to(dev)
    if cfg.get("feat"):
        T["feat"] = get_feat(cfg["feat"], dev)
        f = T["feat"][tr.to(dev)]
        fm = f.float().mean(0)
        fs = f.float().std(0) + 1e-3
        model.set_feat_stats(fm, fs, f[:8000])
        del f
    else:
        T.pop("feat", None)
    npar = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["wd"])
    epochs = tc["epochs"]
    steps_per = int(np.ceil(len(tr) / tc["bs"]))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=tc["lr"], total_steps=epochs * steps_per, pct_start=0.1)
    lossf = nn.HuberLoss(delta=tc.get("delta", 1.0), reduction="none") if tc.get("loss", "huber") == "huber" else nn.MSELoss(reduction="none")
    ysv, inv = make_target(T, tr if tr_full is None else tr_full, tc.get("target", "z"))
    tw = tc.get("tail_weight", 0.0)
    aw = tc.get("aux_weight", 0.0)
    sub_mask = None
    if tc.get("select_top"):
        yy = T["y"].numpy()
        pp = T["prot"].numpy()
        trn_ = (tr if tr_full is None else tr_full).numpy()
        thr = {k: np.quantile(yy[trn_[pp[trn_] == k]], 1 - tc["select_top"]) for k in np.unique(pp[trn_])}
        yv_ = yy[va.numpy()]
        pv_ = pp[va.numpy()]
        sub_mask = np.array([yv_[i] >= thr.get(pv_[i], np.inf) for i in range(len(yv_))])
    rw = tc.get("rank_weight", 0.0)
    prot_va = T["prot"][va].numpy()
    best, best_state, bad, best_ep = -9, None, 0, 0
    swa_state, swa_n = None, 0
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = tr[torch.randperm(len(tr), generator=gen)]
        tot = 0.0
        for i in range(0, len(perm), tc["bs"]):
            idx = perm[i:i + tc["bs"]]
            if len(idx) < 2:
                continue
            b = make_batch(T, idx, dev, dist_stats)
            y = ysv[idx].to(dev)
            out_ = model(b)
            lv = lossf(out_, y)
            if tw > 0:
                w = 1 + tw * y.clamp(min=0)
                loss = (lv * w).sum() / w.sum()
            else:
                loss = lv.mean()
            if aw > 0:
                loss = loss + aw * nn.functional.binary_cross_entropy_with_logits(model.aux_logit, (y > 0.8416).float())
            if rw > 0:
                loss = loss + rw * rank_loss(out_, y, b["prot"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(loss.detach()) * len(idx)
        p = inv(predict(model, T, va, dev, dist_stats), T["prot"][va].numpy())
        yv = T["y"][va].numpy()
        m = M.full(yv, p, prot_va)
        sel = m["macro_spearman"] if tc.get("select", "macro") == "macro" else m["overall"]["spearman"]
        if sub_mask is not None:
            sel = M.full(yv[sub_mask], p[sub_mask], prot_va[sub_mask])["macro_spearman"]
        log_rows.append({"tag": tag, "epoch": ep + 1, "train_loss": tot / len(tr),
                         "val_pearson": m["overall"]["pearson"], "val_spearman": m["overall"]["spearman"],
                         "val_macro_spearman": m["macro_spearman"], "val_rmse": m["overall"]["rmse"],
                         "lr": sched.get_last_lr()[0], "seconds": time.time() - t0})
        if va_sel is not None:
            ps = inv(predict(model, T, va_sel, dev, dist_stats), T["prot"][va_sel].numpy())
            ms = M.full(T["y"][va_sel].numpy(), ps, T["prot"][va_sel].numpy())
            sel = ms["macro_spearman"]
            log_rows[-1]["sel_macro_spearman"] = sel
        if tc.get("swa", 0) > 0 and ep + 1 >= int(epochs * tc["swa"]):
            sdict = model.state_dict()
            if swa_state is None:
                swa_state = {k: v.detach().clone().float() for k, v in sdict.items()}
                swa_n = 1
            else:
                swa_n += 1
                for k, v in sdict.items():
                    if v.dtype.is_floating_point:
                        swa_state[k] += (v.float() - swa_state[k]) / swa_n
            live = copy.deepcopy(model.state_dict())
            model.load_state_dict({k: swa_state[k].to(live[k].dtype) for k in live})
            p = inv(predict(model, T, va, dev, dist_stats), T["prot"][va].numpy())
            m = M.full(yv, p, prot_va)
            sel = m["macro_spearman"] if tc.get("select", "macro") == "macro" else m["overall"]["spearman"]
            if sel > best:
                best, best_ep, bad = sel, ep + 1, 0
                best_state = copy.deepcopy(model.state_dict())
            model.load_state_dict(live)
            log_rows[-1]["val_macro_spearman"] = m["macro_spearman"]
            log_rows[-1]["val_spearman"] = m["overall"]["spearman"]
            continue
        if tc.get("swa", 0) > 0:
            continue
        if sel > best:
            best, best_ep, bad = sel, ep + 1, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= tc["patience"]:
                break
    model.load_state_dict(best_state)
    return model, {"mu": mu, "sd": sd, "inv": inv, "dist_mean": dist_stats[0], "dist_std": dist_stats[1], "best_epoch": best_ep,
                   "params": npar, "seconds": time.time() - t0}


def run(cfg, split, seed, out_root, archive=True, hypothesis="", force=False):
    out = Path(out_root) / f"{split}_seed{seed}"
    if (out / "results" / "metrics.json").exists() and not force:
        return json.load(open(out / "results" / "metrics.json"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "results").mkdir(exist_ok=True)
    exp_id = f"{cfg['family']}_{cfg['group']}_{cfg['name']}"
    dev = torch.device("cuda")
    torch.set_num_threads(1)
    torch.cuda.reset_peak_memory_stats()
    d, T = get_tensors()
    tr_ids, va_ids, sel_ids = split_ids(split)
    tr = torch.from_numpy(tr_ids)
    va = torch.from_numpy(va_ids)
    with open(out / "config.yaml", "w") as f:
        yaml.safe_dump({**cfg, "split": split, "seed": seed}, f, sort_keys=False)
    cmd = f"{PY} {MODEL_DIR}/GNN_prior/sweep.py --name {cfg['name']} --split {split} --seed {seed}"
    (out / "repro.sh").write_text(cmd + "\n")
    log_rows = []
    t0 = time.time()
    try:
        preds = np.zeros(len(va))
        pred_tr = np.zeros(len(tr))
        infos = {}
        if cfg.get("per_protein"):
            for pn, pi in PROT.items():
                trp = tr[T["prot"][tr] == pi]
                vap_mask = (T["prot"][va] == pi).numpy()
                if len(trp) == 0 or vap_mask.sum() == 0:
                    continue
                vap = va[torch.from_numpy(vap_mask)]
                model, info = fit_one(cfg, trp, vap, seed, dev, T, log_rows, tag=pn)
                ds = (info["dist_mean"], info["dist_std"])
                preds[vap_mask] = info["inv"](predict(model, T, vap, dev, ds), T["prot"][vap].numpy())
                trm = (T["prot"][tr] == pi).numpy()
                pred_tr[trm] = info["inv"](predict(model, T, trp, dev, ds), T["prot"][trp].numpy())
                infos[pn] = info
                torch.save(model.state_dict(), out / f"best_{pn}.pt")
            npar = sum(i["params"] for i in infos.values())
            secs = sum(i["seconds"] for i in infos.values())
            best_ep = {k: v["best_epoch"] for k, v in infos.items()}
        else:
            tr_full = None
            if cfg["train"].get("train_top"):
                yy = T["y"].numpy()
                pp = T["prot"].numpy()
                trn_ = tr.numpy()
                keep = np.zeros(len(trn_), dtype=bool)
                for k in np.unique(pp[trn_]):
                    mk = pp[trn_] == k
                    keep |= mk & (yy[trn_] >= np.quantile(yy[trn_[mk]], 1 - cfg["train"]["train_top"]))
                tr_full, tr = tr, torch.from_numpy(trn_[keep])
            model, info = fit_one(cfg, tr, va, seed, dev, T, log_rows, tr_full=tr_full, va_sel=None if sel_ids is None else torch.from_numpy(sel_ids))
            ds = (info["dist_mean"], info["dist_std"])
            preds = info["inv"](predict(model, T, va, dev, ds), T["prot"][va].numpy())
            pred_tr = info["inv"](predict(model, T, tr, dev, ds), T["prot"][tr].numpy())
            torch.save(model.state_dict(), out / "best.pt")
            infos = {"all": info}
            npar, secs, best_ep = info["params"], info["seconds"], info["best_epoch"]
        yv = T["y"][va].numpy()
        pv = T["prot"][va].numpy()
        inv = {v: k for k, v in PROT.items()}
        pnames = np.array([inv[i] for i in pv])
        m = M.full(yv, preds, pnames)
        ytr = T["y"][tr].numpy()
        trn = np.array([inv[i] for i in T["prot"][tr].numpy()])
        tm = M.full(ytr, pred_tr, trn)
        gb = d.loc[va_ids, "aptamer_id"].to_numpy()
        m["bootstrap_spearman_by_aptamer"] = M.grouped_bootstrap(yv, preds, gb, n=200)
        m.update({"train_spearman": tm["overall"]["spearman"], "best_epoch": best_ep, "trainable_params": npar,
                  "train_seconds": secs, "peak_gpu_mb": torch.cuda.max_memory_allocated() / 2**20,
                  "dist_stats": {k: {"mean": v["dist_mean"], "std": v["dist_std"], "mu": v["mu"], "sd": v["sd"]} for k, v in infos.items()}})
        with open(out / "results" / "metrics.json", "w") as f:
            json.dump(m, f, indent=1)
        with open(out / "predictions_val.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["row_id", "protein", "y_true", "y_pred"])
            for r, p_, y_, q in zip(va_ids, pnames, yv, preds):
                w.writerow([int(r), p_, float(y_), float(q)])
        with open(out / "training_log.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(log_rows[0].keys()))
            w.writeheader()
            w.writerows(log_rows)
        status = "Completed"
        notes = f"best_epoch={best_ep}"
    except Exception as e:
        import traceback
        m = None
        status = "Failed"
        notes = "".join(traceback.format_exception_only(type(e), e))[:300]
        (out / "results" / "error.txt").write_text(traceback.format_exc())
    manifest = {"exp_id": exp_id, "split": split, "seed": seed, "status": status,
                "split_fingerprint": D.split_fingerprint("B" if split[:1] == "B" else split),
                "files": sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()),
                "s3_uri": None, "archive_ok": None}
    (out / "artifacts_manifest.json").write_text(json.dumps(manifest, indent=1))
    row = {"exp_id": exp_id, "family": cfg["family"], "arch": cfg["model"].get("arch", cfg["model"].get("type", "")),
           "hypothesis": hypothesis or cfg.get("hypothesis", ""), "split": split, "seed": seed, "status": status,
           "archive_status": "Upload pending", "config": json.dumps(cfg["model"], sort_keys=True)[:300],
           "local_path": str(out), "notes": notes}
    if m is not None:
        row.update({"val_pearson": round(m["overall"]["pearson"], 4), "val_spearman": round(m["overall"]["spearman"], 4),
                    "val_r2": round(m["overall"]["r2"], 4), "val_rmse": round(m["overall"]["rmse"], 4),
                    "val_mae": round(m["overall"]["mae"], 4), "val_macro_spearman": round(m["macro_spearman"], 4),
                    "train_spearman": round(m["train_spearman"], 4), "trainable_params": m["trainable_params"],
                    "train_seconds": round(m["train_seconds"], 1), "peak_gpu_mb": round(m["peak_gpu_mb"], 1)})
    registry.log(row)
    if archive and status == "Completed":
        rel = f"GNN_prior/runs/{cfg['name']}/{split}_seed{seed}"
        res = s3util.archive(out, rel)
        manifest["s3_uri"] = res["uri"]
        manifest["archive_ok"] = res["ok"]
        (out / "artifacts_manifest.json").write_text(json.dumps(manifest, indent=1))
        res2 = s3util.archive(out, rel)
        row["s3_uri"] = res["uri"]
        row["archive_status"] = "Archived to S3" if res2["ok"] else "Upload failed"
        registry.log(row)
    return m

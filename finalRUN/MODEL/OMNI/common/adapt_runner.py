import argparse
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
import head_runner as hr


class LoRALinear(nn.Module):
    def __init__(self, base, r, alpha, p):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.randn(r, base.in_features) / np.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r
        self.drop = nn.Dropout(p)

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(self.drop(x), self.A.to(x.dtype)), self.B.to(x.dtype)) * self.scale


def add_lora(block, r, alpha, p, targets):
    for name in targets:
        if name == "c_attn":
            block.attn.c_attn = LoRALinear(block.attn.c_attn, r, alpha, p)
        if name == "attn_proj":
            block.attn.c_proj = LoRALinear(block.attn.c_proj, r, alpha, p)
        if name == "c_fc":
            block.mlp.c_fc = LoRALinear(block.mlp.c_fc, r, alpha, p)
        if name == "mlp_proj":
            block.mlp.c_proj = LoRALinear(block.mlp.c_proj, r, alpha, p)


class AdaptNet(nn.Module):
    def __init__(self, extract, adapt, mode, lora_cfg, head_cfg, mu, sd, parts, hid_layer=0):
        super().__init__()
        full = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
        self.enc = full.omnibiota
        del full
        self.extract = extract
        self.adapt = sorted(adapt)
        self.mode = mode
        self.parts = parts
        self.hid_layer = hid_layer
        assert hid_layer < min(adapt)
        assert max(adapt) <= extract and extract <= N_LAYER
        for p in self.enc.parameters():
            p.requires_grad_(False)
        adapted_idx = {a - 1 for a in adapt}
        for i, blk in enumerate(self.enc.transformer.h):
            if i + 1 > extract:
                continue
            if i in adapted_idx:
                if mode == "lora":
                    for p in blk.parameters():
                        p.data = p.data.to(torch.bfloat16)
                    add_lora(blk, lora_cfg["r"], lora_cfg["alpha"], lora_cfg["dropout"], lora_cfg["targets"])
                    for n, p in blk.named_parameters():
                        p.requires_grad_(n.split(".")[-1] in ("A", "B"))
                else:
                    for p in blk.parameters():
                        p.data = p.data.float()
                        p.requires_grad_(True)
            else:
                for p in blk.parameters():
                    p.data = p.data.to(torch.bfloat16)
        self.enc.transformer.wte.weight.data = self.enc.transformer.wte.weight.data.to(torch.bfloat16)
        self.enc.transformer.ln_f.to(torch.bfloat16)
        self.enc.lm_head = nn.Identity()
        self.enc.transformer.h = nn.ModuleList([nn.Identity() if i < hid_layer else b for i, b in enumerate(list(self.enc.transformer.h)[:extract])])
        self.head = hr.Head(1, len(parts), D, head_cfg["hidden"], head_cfg["p_in"], head_cfg["p_h"], False)
        self.register_buffer("mu", torch.tensor(mu, dtype=torch.float32))
        self.register_buffer("sd", torch.tensor(sd, dtype=torch.float32))

    def features(self, ids, mask, pm, rm, hid=None):
        enc = self.enc
        x = embed(enc, ids) if hid is None else hid
        am = mask[:, None, None, :]
        first_ad = min(self.adapt) - 1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            with torch.no_grad():
                for i in range(self.hid_layer, first_ad):
                    x = enc.transformer.h[i](x, attn_mask=am)
            x = x.detach()
            for i in range(first_ad, self.extract):
                x = enc.transformer.h[i](x, attn_mask=am)
            if self.extract == N_LAYER:
                x = enc.transformer.ln_f(x)
        feats = torch.stack([pool(x, mask, pm, rm, k) for k in self.parts], 1)
        return feats

    def forward(self, ids, mask, pm, rm, hid=None):
        f = self.features(ids, mask, pm, rm, hid)
        f = (f - self.mu) / self.sd
        return self.head(f.unsqueeze(2))


def cache_name(extract):
    return "fin" if extract == N_LAYER else f"b{extract}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="B")
    ap.add_argument("--extract", type=int, required=True)
    ap.add_argument("--adapt", type=int, nargs="+", required=True)
    ap.add_argument("--mode", default="full")
    ap.add_argument("--parts", nargs="+", default=["first", "prot", "rna"])
    ap.add_argument("--lr_pre", type=float, default=2e-5)
    ap.add_argument("--lr_head", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--targets", nargs="+", default=["c_attn", "attn_proj", "c_fc", "mlp_proj"])
    ap.add_argument("--warm", type=int, default=1)
    ap.add_argument("--max_train", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--target", default="z")
    ap.add_argument("--hid_layer", type=int, default=0)
    ap.add_argument("--block_train", type=int, default=0)
    ap.add_argument("--eval_frac", type=float, default=0.25)
    ap.add_argument("--patience", type=int, default=3)
    a = ap.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = setup_logger(out / "run.log")
    t0 = time.time()
    d, seqs, lp, ln = build_tokens()
    tr, va = data.train_val(a.split)
    if a.max_train:
        tr = rng.permutation(tr)[: a.max_train]
    y = d["rscore"].values.astype(np.float64)
    prot = d["rbp"].values
    ymu, ysd = y[tr].mean(), y[tr].std()
    if a.target == "rg":
        tfull, rg_inv = hr.make_rg(y, prot, np.sort(tr))
        yt = torch.tensor(tfull, dtype=torch.float32)
    else:
        yt = torch.tensor((y - ymu) / ysd, dtype=torch.float32)
    cn = cache_name(a.extract)
    arr = np.load(CACHE / hr.LAYER_FILES[cn], mmap_mode="r")[:, [hr.KIND_IDX[p] for p in a.parts], :]
    ftr = np.asarray(arr[np.sort(tr)], dtype=np.float32)
    mu = ftr.mean(0)
    sd = ftr.std(0) + 1e-4
    head_cfg = {"hidden": 256, "p_in": 0.3, "p_h": 0.3}
    lora_cfg = {"r": a.rank, "alpha": a.alpha, "dropout": 0.05, "targets": a.targets}
    net = AdaptNet(a.extract, a.adapt, a.mode, lora_cfg, head_cfg, mu, sd, a.parts, a.hid_layer)
    hid_mm = np.load(CACHE / f"hid_b{a.hid_layer}.npy", mmap_mode="r") if a.hid_layer else None
    hid_off = np.load(CACHE / "hid_offsets.npy") if a.hid_layer else None

    def get_hid(idx, T):
        if hid_mm is None:
            return None
        h = np.zeros((len(idx), T, D), np.float16)
        for j, r in enumerate(idx):
            h[j, : hid_off[r + 1] - hid_off[r]] = hid_mm[hid_off[r] : hid_off[r + 1]]
        return torch.from_numpy(h).to("cuda").to(torch.bfloat16)

    net.enc.transformer.h.to("cuda")
    net.enc.transformer.wte.to("cuda")
    net.enc.transformer.ln_f.to("cuda")
    net.enc.transformer.drop.to("cuda")
    net.head.to("cuda")
    net.mu = net.mu.to("cuda")
    net.sd = net.sd.to("cuda")
    net.enc.eval()
    adapted_blocks = [net.enc.transformer.h[i - 1] for i in a.adapt]
    for b in adapted_blocks:
        b.train(bool(a.block_train))
    trainable_pre = [(n, p) for n, p in net.enc.named_parameters() if p.requires_grad]
    n_pre = sum(p.numel() for _, p in trainable_pre)
    n_head = sum(p.numel() for p in net.head.parameters())
    n_total = sum(p.numel() for p in net.enc.parameters())
    log(f"tag={a.tag} extract_block={a.extract} adapted_blocks={a.adapt} mode={a.mode} trainable_pretrained={n_pre} head={n_head} total_enc={n_total}")
    assert all(any(f"transformer.h.{i - 1}." in n for i in a.adapt) for n, _ in trainable_pre[:1])
    assert all(int(n.split("transformer.h.")[1].split(".")[0]) + 1 <= a.extract for n, _ in trainable_pre)
    init = {n: p.detach().clone().float().cpu() for n, p in trainable_pre}
    if a.warm:
        wa = hr.load_feats([cn], a.parts)
        Xt, Xv = hr.build_X(wa, np.sort(tr), va, False)
        wcfg = {"hidden": 256, "p_in": 0.3, "p_h": 0.3, "wd": 0.05, "lr": 3e-4, "epochs": 40, "patience": 8, "loss": "huber", "wsum": False, "bs": 128}
        ytr_sorted = yt[np.sort(tr)].numpy()
        pv, ptr, rows, bep, nparam, lw = hr.fit_head(Xt, ytr_sorted, Xv, y[va], wcfg, a.seed)
        log("warm start head best_epoch", bep, "val_sp", spearmanr(y[va], pv)[0])
        net.head.load_state_dict({k: v.to("cuda") for k, v in hr.fit_head.last_state.items()})
        del Xt, Xv
    groups = [{"params": [p for _, p in trainable_pre], "lr": a.lr_pre, "weight_decay": a.wd},
              {"params": list(net.head.parameters()), "lr": a.lr_head, "weight_decay": 0.05}]
    opt = torch.optim.AdamW(groups)
    steps_total = a.epochs * ((len(tr) + a.bs - 1) // a.bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * max(0.1, 1 - s / steps_total))

    def predict(idx_all):
        net.eval()
        for b in adapted_blocks:
            b.eval()
        order = np.argsort([len(seqs[i]) for i in idx_all])
        res = np.zeros(len(idx_all))
        with torch.no_grad():
            for s in range(0, len(idx_all), 64):
                ii = order[s : s + 64]
                ids, mask, pm, rm = collate(seqs, lp, ln, idx_all[ii])
                res[ii] = net(ids, mask, pm, rm, get_hid(idx_all[ii], ids.shape[1])).float().cpu().numpy()
        net.enc.eval()
        net.head.train()
        for b in adapted_blocks:
            b.train(bool(a.block_train))
        if a.target == "rg":
            return rg_inv(res, prot[idx_all])
        return res * ysd + ymu

    log_rows = []
    best, best_ep = -9, -1
    best_state = None
    grad_checked = False
    spe = (len(tr) + a.bs - 1) // a.bs
    eval_every = max(1, int(spe * a.eval_frac))
    pv0 = predict(va)
    sp0 = spearmanr(y[va], pv0)[0]
    log(f"reference before adaptation: val_spearman {sp0:.4f}")
    log_rows.append({"step": 0, "epoch": 0.0, "train_loss": float("nan"), "val_spearman": sp0})
    net.head.train()
    step = 0
    tl, nb = 0.0, 0
    stop = False
    n_eval = 0
    n_since = 0
    for ep in range(a.epochs):
        perm = rng.permutation(tr)
        for s in range(0, len(perm), a.bs):
            idx = perm[s : s + a.bs]
            ids, mask, pm, rm = collate(seqs, lp, ln, idx)
            loss = F.huber_loss(net(ids, mask, pm, rm, get_hid(idx, ids.shape[1])).float(), yt[idx].cuda())
            opt.zero_grad()
            loss.backward()
            if not grad_checked:
                gn = {n: (p.grad.float().norm().item() if p.grad is not None else None) for n, p in trainable_pre}
                nz = sum(1 for v in gn.values() if v is not None and v > 0)
                frozen_with_grad = [n for n, p in net.enc.named_parameters() if (not p.requires_grad) and p.grad is not None]
                log(f"grad check: trainable_pretrained_tensors={len(gn)} with_nonzero_grad={nz} frozen_with_grad={len(frozen_with_grad)} head_grad={sum(p.grad.norm().item() for p in net.head.parameters() if p.grad is not None):.4f}")
                assert nz > 0
                assert not frozen_with_grad
                grad_checked = True
            torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
            opt.step()
            sched.step()
            tl += loss.item()
            nb += 1
            step += 1
            if step % eval_every == 0 or (ep == a.epochs - 1 and s + a.bs >= len(perm)):
                te = time.time()
                pv = predict(va)
                sp = spearmanr(y[va], pv)[0]
                n_eval += 1
                log_rows.append({"step": step, "epoch": step / spe, "train_loss": tl / nb, "val_spearman": sp})
                log(f"step {step} epoch {step / spe:.2f} train_loss {tl / nb:.4f} val_spearman {sp:.4f} eval_secs {time.time() - te:.0f}")
                tl, nb = 0.0, 0
                if sp > best:
                    best, best_ep, bp = sp, step / spe, pv.copy()
                    best_state = {n: p.detach().clone() for n, p in trainable_pre}
                    n_since = 0
                else:
                    n_since += 1
                if n_since >= a.patience:
                    stop = True
                    break
        if stop:
            break
    delta = {}
    for n, p in trainable_pre:
        delta[n] = float((best_state[n].float().cpu() - init[n]).norm())
    changed = sum(1 for v in delta.values() if v > 0)
    log(f"weights changed: {changed}/{len(delta)} tensors, mean absolute change (L2) {np.mean(list(delta.values())):.3e}")
    m = metrics.full(y[va], bp, prot[va])
    peak = torch.cuda.max_memory_allocated() / 2**20
    secs = time.time() - t0
    res = {"val": m, "best_epoch": best_ep, "trainable_pretrained_params": n_pre, "head_params": n_head, "trainable_params": n_pre + n_head,
           "adapted_blocks": a.adapt, "extract_block": a.extract, "mode": a.mode, "parts": a.parts, "args": vars(a), "train_seconds": secs,
           "peak_gpu_mb": peak, "weights_changed_tensors": changed, "n_trainable_tensors": len(delta),
           "mean_abs_weight_change_l2": float(np.mean(list(delta.values()))), "split": data.split_fingerprint(a.split), "seed": a.seed,
           "verification": {"adapted_at_or_before_extract": True, "grad_checked": grad_checked}}
    (out / "metrics.json").write_text(json.dumps(res, indent=1))
    pd.DataFrame({"row_id": va, "y": y[va], "pred": bp, "protein": prot[va]}).to_csv(out / "predictions_val.csv", index=False)
    pd.DataFrame(log_rows).to_csv(out / "training_log.csv", index=False)
    log("done", a.tag, "val_spearman", round(m["overall"]["spearman"], 4), "macro", round(m["macro_spearman"], 4), "secs", round(secs))


if __name__ == "__main__":
    main()

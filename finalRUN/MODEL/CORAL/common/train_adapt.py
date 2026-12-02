import argparse, time, sys, json, copy
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr
sys.path.insert(0, "/home/ec2-user/SageMaker/finalRUN/MODEL/CORAL/common")
from coral_lib import *
from model import CoralRegressor
from exp_io import finish, BASE
from MODEL.COMMON import data, metrics

ap = argparse.ArgumentParser()
ap.add_argument("--exp", required=True)
ap.add_argument("--folder", required=True)
ap.add_argument("--split", default="B")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--cross", default="")
ap.add_argument("--rna_blocks", type=int, default=0)
ap.add_argument("--prot_blocks", type=int, default=0)
ap.add_argument("--lora_rna", type=int, default=0)
ap.add_argument("--lora_prot", type=int, default=0)
ap.add_argument("--lora_cross", action="store_true")
ap.add_argument("--lora_r", type=int, default=8)
ap.add_argument("--feat", default="final")
ap.add_argument("--n_layers", type=int, default=2)
ap.add_argument("--lr_pre", type=float, default=2e-5)
ap.add_argument("--lr_lora", type=float, default=2e-4)
ap.add_argument("--lr_head", type=float, default=3e-4)
ap.add_argument("--wd", type=float, default=0.1)
ap.add_argument("--head_h", type=int, default=1024)
ap.add_argument("--head_dropout", type=float, default=0.6)
ap.add_argument("--epochs", type=int, default=12)
ap.add_argument("--patience", type=int, default=4)
ap.add_argument("--bs", type=int, default=64)
ap.add_argument("--max_steps", type=int, default=0)
ap.add_argument("--loss", default="huber")
ap.add_argument("--hyp", default="")
ap.add_argument("--target", default="z")
ap.add_argument("--no_archive", action="store_true")
a = ap.parse_args()

torch.set_num_threads(1)
torch.manual_seed(a.seed)
np.random.seed(a.seed)
dev = "cuda"
df = data.load_table()
prots = data.load_proteins()
y = df["rscore"].to_numpy(float)
tr, va = data.train_val(a.split)
rbp = df["rbp"].to_numpy()
names = sorted(prots)
pix = np.array([names.index(r) for r in rbp])
rt, pt, rid, pid = tokenize_all(df, prots)
pi, pm = pad(pt, [pid[n] for n in names], dev)
ym, ys = y[tr].mean(), y[tr].std()
if a.target == "rg":
    from target_rg import fit_rg
    yz, inv_rg = fit_rg(y, rbp, tr)
else:
    yz = (y - ym) / ys


def back(p, idx):
    return inv_rg(p, rbp[idx]) if a.target == "rg" else p * ys + ym

cross = [int(c) for c in a.cross.split(",") if c != ""]
model = CoralRegressor({"input_ids": pi.cpu(), "attention_mask": pm.cpu()}, cross_train=cross, rna_blocks=a.rna_blocks,
                       prot_blocks=a.prot_blocks, lora_rna=a.lora_rna, lora_prot=a.lora_prot, lora_cross=a.lora_cross,
                       lora_r=a.lora_r, lora_alpha=2 * a.lora_r, feat=a.feat, n_layers=a.n_layers, head_h=a.head_h, head_dropout=a.head_dropout).to(dev)
lora_ps = [p for n, p in model.named_parameters() if p.requires_grad and (n.endswith(".A") or n.endswith(".B"))]
lora_ids = {id(p) for p in lora_ps}
pre_ps = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("head") and id(p) not in lora_ids]
groups = [{"params": list(model.head.parameters()), "lr": a.lr_head, "weight_decay": a.wd}]
if pre_ps:
    groups.append({"params": pre_ps, "lr": a.lr_pre, "weight_decay": 0.01})
if lora_ps:
    groups.append({"params": lora_ps, "lr": a.lr_lora, "weight_decay": 0.0})
opt = torch.optim.AdamW(groups)
steps_total = a.epochs * ((len(tr) + a.bs - 1) // a.bs)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100) * max(0.05, 1 - s / steps_total))
lf = nn.HuberLoss(delta=1.0) if a.loss == "huber" else nn.MSELoss()
trainable_named = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
frozen_probe = {n: p.detach().clone() for n, p in list(model.named_parameters()) if not p.requires_grad and p.numel() < 5e6}
n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print("trainable pretrained:", model.n_pre_trainable, "head:", model.n_head, flush=True)


def batch(idx):
    ri, rm = pad(rt, [rid[i] for i in idx], dev)
    return ri, rm, torch.tensor(pix[idx], device=dev)


def predict(idx):
    model.eval()
    out = np.zeros(len(idx), np.float32)
    order = np.argsort([len(rid[i]) for i in idx])
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, len(idx), 256):
            o = order[s:s + 256]
            ri, rm, pp = batch(idx[o])
            out[o] = model(ri, rm, pp).float().cpu().numpy()
    return back(out, idx)


best, best_state, bad, rows, step = -9, None, 0, [], 0
grad_report = {}
t0 = time.time()
torch.cuda.reset_peak_memory_stats()
rng = np.random.default_rng(a.seed)
for ep in range(a.epochs):
    model.set_modes()
    perm = rng.permutation(tr)
    tl, nb = 0.0, 0
    for s in range(0, len(perm), a.bs):
        idx = perm[s:s + a.bs]
        ri, rm, pp = batch(idx)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(ri, rm, pp)
        loss = lf(out.float(), torch.tensor(yz[idx], dtype=torch.float32, device=dev))
        loss.backward()
        if step == 5:
            for n, p in model.named_parameters():
                if p.requires_grad:
                    g = 0.0 if p.grad is None else float(p.grad.float().norm())
                    grad_report[n] = g
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        sched.step()
        tl += loss.item()
        nb += 1
        step += 1
        if a.max_steps and step >= a.max_steps:
            break
    pv = predict(va)
    sp = spearmanr(y[va], pv)[0]
    mm = metrics.full(y[va], pv, rbp[va])
    rows.append({"epoch": ep, "train_loss": tl / nb, "val_spearman": sp, "val_macro_spearman": mm["macro_spearman"],
                 "seconds": time.time() - t0})
    print(rows[-1], flush=True)
    if sp > best:
        best, bad = sp, 0
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items() if k in trainable_named or k.startswith("head")}
    else:
        bad += 1
    if bad >= a.patience or (a.max_steps and step >= a.max_steps):
        break
sec = time.time() - t0
peak = torch.cuda.max_memory_allocated() / 2**20
model.load_state_dict(best_state, strict=False)
changed = {n: float((p.detach() - trainable_named[n].to(p.device)).abs().max()) for n, p in model.named_parameters() if n in trainable_named and not n.startswith("head")}
frozen_changed = max([float((p.detach() - frozen_probe[n].to(p.device)).abs().max()) for n, p in model.named_parameters() if n in frozen_probe] or [0.0])
pv = predict(va)
trs = tr[np.random.default_rng(0).permutation(len(tr))[:4000]]
ptr = predict(trs)
m = metrics.full(y[va], pv, rbp[va])
mtr = metrics.full(y[trs], ptr, rbp[trs])
zero_grad = [n for n, g in grad_report.items() if g == 0.0]
check = {"n_trainable_params": n_trainable, "n_pretrained_trainable": model.n_pre_trainable, "n_head": model.n_head,
         "tensors_with_grad": len(grad_report) - len(zero_grad), "tensors_zero_grad": zero_grad[:20],
         "n_pretrained_tensors_changed": sum(1 for v in changed.values() if v > 0), "n_pretrained_tensors_trainable": len(changed),
         "max_change_frozen_probe": frozen_changed}
print(check, flush=True)
cfg = vars(a).copy()
cfg["trainable_cross_layers"] = cross
cfg["grad_check"] = check
cmd = "python MODEL/CORAL/common/train_adapt.py " + " ".join(sys.argv[1:])
adapted = f"cross layers {cross}; rna blocks last {a.rna_blocks}; prot blocks last {a.prot_blocks}; lora rna/prot/cross {a.lora_rna}/{a.lora_prot}/{a.lora_cross}"
finish(BASE / a.folder, a.exp, "coral_adapt_regressor", a.hyp, a.split, a.seed, df, va, pv, m, mtr, rows, cfg, n_trainable, sec,
       round(peak), cmd, f"feat={a.feat}", f"RNA encoder, protein encoder, cross layers 0-1 pooled: {a.feat}", adapted,
       archive=not a.no_archive)
print(a.exp, a.split, round(m["overall"]["spearman"], 4), round(m["macro_spearman"], 4))

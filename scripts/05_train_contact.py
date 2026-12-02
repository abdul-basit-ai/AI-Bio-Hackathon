"""Train the frame-averaging contact model on PDB protein-RNA complexes (grouped split, see 02_split_pdb.py).
Model selection and early stopping use the VAL split only; TEST and COAT (held-out coat-protein complexes) are evaluated once
with the best checkpoint.
"""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from a51ood import model as M, dataset as DS
from a51ood.contact_metrics import contact_metrics

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--out", required=True); ap.add_argument("--name", default="run")
ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--bs", type=int, default=12); ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--wd", type=float, default=0.05); ap.add_argument("--pos_weight", type=float, default=8.0)
ap.add_argument("--patience", type=int, default=10); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--d", type=int, default=192); ap.add_argument("--layers_p", type=int, default=4); ap.add_argument("--layers_r", type=int, default=3)
ap.add_argument("--n_cross", type=int, default=2); ap.add_argument("--drop", type=float, default=0.1)
ap.add_argument("--no_fa", action="store_true"); ap.add_argument("--no_geo", action="store_true")
ap.add_argument("--no_esm", action="store_true"); ap.add_argument("--no_cross", action="store_true")
ap.add_argument("--max_p", type=int, default=256); ap.add_argument("--max_r", type=int, default=64)
ap.add_argument("--max_steps", type=int, default=0); ap.add_argument("--n_out", type=int, default=2, help="4 = also base-contact and backbone-contact heads")
a = ap.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = "cuda"
os.makedirs(a.out, exist_ok=True)
tr = DS.PdbSamples(a.data, ("train",), a.max_p, a.max_r, seed=a.seed)
va = DS.PdbSamples(a.data, ("val",), a.max_p, a.max_r)
print(f"train {len(tr)} val {len(va)}", flush=True)
net = M.ContactModel(d=a.d, layers_p=a.layers_p, layers_r=a.layers_r, n_cross=a.n_cross, drop=a.drop, use_fa=not a.no_fa,
                     use_geo=not a.no_geo, use_esm=not a.no_esm, use_cross=not a.no_cross, n_out=a.n_out).to(dev)
print(a.name, "params %.2f M" % (M.n_params(net) / 1e6), net.cfg, flush=True)
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
steps_per_epoch = len(tr) // a.bs
total = a.epochs * steps_per_epoch
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 200) * (0.5 * (1 + np.cos(np.pi * min(1.0, s / total)))))
pw = torch.tensor(a.pos_weight, device=dev)


def loss_fn(logits, b):
    m = (b["p_mask"][:, :, None] & b["r_mask"][:, None, :]).float()
    l6 = F.binary_cross_entropy_with_logits(logits[..., 0].float(), (b["dmin"] < 6.0).float(), pos_weight=pw, reduction="none")
    l45 = F.binary_cross_entropy_with_logits(logits[..., 1].float(), (b["dmin"] < 4.5).float(), pos_weight=pw, reduction="none")
    tot = l6 + 0.5 * l45
    if logits.shape[-1] > 2:
        tot = tot + 0.5 * F.binary_cross_entropy_with_logits(logits[..., 2].float(), (b["dmin_base"] < 4.5).float(), pos_weight=pw, reduction="none") \
                  + 0.5 * F.binary_cross_entropy_with_logits(logits[..., 3].float(), (b["dmin_bb"] < 4.5).float(), pos_weight=pw, reduction="none")
    return (tot * m).sum() / m.sum()


@torch.no_grad()
def evaluate(ds, bs=16):
    net.eval(); L6, L45, D, LB, DB = [], [], [], [], []
    for i in range(0, len(ds), bs):
        items = [ds.get(j, False) for j in range(i, min(len(ds), i + bs))]
        b = DS.collate(items, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = net(b).float().cpu().numpy()
        for k, x in enumerate(items):
            n, r = len(x["aa"]), len(x["nt"])
            L6.append(lg[k, :n, :r, 0]); L45.append(lg[k, :n, :r, 1]); D.append(x["dmin"])
            if lg.shape[-1] > 2: LB.append(lg[k, :n, :r, 2]); DB.append(x["dmin_base"])
    net.train()
    out = dict(c6=contact_metrics(L6, D, 6.0), c45=contact_metrics(L45, D, 4.5))
    if LB: out["cbase"] = contact_metrics(LB, DB, 4.5)
    return out


best, bad, hist, step = -1, 0, [], 0
t0 = time.time(); net.train()
for ep in range(a.epochs):
    idx = tr.rng.choice(len(tr), steps_per_epoch * a.bs, p=tr.weights / tr.weights.sum())
    tl = 0
    for s in range(steps_per_epoch):
        b = DS.collate([tr.get(int(j), True) for j in idx[s * a.bs:(s + 1) * a.bs]], dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = net(b)
        loss = loss_fn(logits, b)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step(); step += 1; tl += loss.item()
        if a.max_steps and step >= a.max_steps: break
    ev = evaluate(va)
    row = dict(epoch=ep, train_loss=tl / max(1, s + 1), val=ev, minutes=(time.time() - t0) / 60)
    hist.append(row)
    sc = ev["c6"]["auprc"]
    print(f"ep {ep:3d} loss {row['train_loss']:.4f} | val 6A AUPRC {sc:.4f} (prev {ev['c6']['prevalence']:.4f}) AUROC {ev['c6']['auroc']:.3f} "
          f"R-prec {ev['c6']['r_precision']:.3f} | 4.5A AUPRC {ev['c45']['auprc']:.4f} | {row['minutes']:.1f} min", flush=True)
    if sc > best:
        best, bad = sc, 0
        torch.save(dict(state=net.state_dict(), cfg=net.cfg, args=vars(a), epoch=ep), f"{a.out}/{a.name}.pt")
    else:
        bad += 1
    if bad >= a.patience or (a.max_steps and step >= a.max_steps):
        break
ck = torch.load(f"{a.out}/{a.name}.pt"); net.load_state_dict(ck["state"])
final = dict(name=a.name, args=vars(a), best_epoch=ck["epoch"], params=M.n_params(net), history=hist, val=evaluate(va))
final["test"] = evaluate(DS.PdbSamples(a.data, ("test",), a.max_p, a.max_r))
final["coat"] = evaluate(DS.PdbSamples(a.data, ("coat",), a.max_p, a.max_r))
json.dump(final, open(f"{a.out}/{a.name}_results.json", "w"), indent=1)
for k in ("val", "test", "coat"):
    print(k, {c: {m: round(v, 4) for m, v in final[k][c].items() if m in ("auprc", "auroc", "r_precision", "prevalence")} for c in ("c6", "c45")}, flush=True)

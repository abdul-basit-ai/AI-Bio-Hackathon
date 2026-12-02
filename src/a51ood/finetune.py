"""End-to-end fine-tuning of the contact model on the assay (rscore regression), pretrained vs random-init.

Architecture = the contact model up to and including the cross-attention (protein encoder run once per distinct protein per step),
then a pooled head on the RNA-node states: [mean, max over nucleotides] -> MLP -> rscore. Protein identity enters ONLY through its
3D structure + ESM features, so a held-out protein is handled the same way as a training protein.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from . import dataset as DS, model as M, transfer
from .assay import PROTEINS


class FT(nn.Module):
    def __init__(self, base: M.ContactModel):
        super().__init__()
        self.base, d = base, base.cfg["d"]
        self.head = nn.Sequential(nn.Linear(2 * d, 128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, 1))

    def forward(self, pb, pid, rb):
        b = self.base
        hp = b.aa_emb(pb["aa"])
        if b.use_esm:
            hp = hp + b.esm_in(pb["esm"].to(hp.dtype))
        hp = b.enc_p(hp, pb["p_pos"], pb["p_vec"], pb["p_resnum"], pb["p_chain"], pb["p_mask"])
        hr = b.nt_emb(rb["nt"]) + b.bp_in(rb["bp"])
        hr = b.enc_r(hr, rb["r_pos"], rb["r_vec"], rb["r_resnum"], torch.zeros_like(rb["r_resnum"]), rb["r_mask"])
        hp, mp = hp[pid], pb["p_mask"][pid]
        for blk in b.cross:
            hp, hr = blk(hp, hr, mp, rb["r_mask"])
        hr = b.ln_r(hr)
        m = rb["r_mask"].unsqueeze(-1)
        mean = (hr * m).sum(1) / m.sum(1)
        mx = hr.masked_fill(~m, -1e4).max(1).values
        return self.head(torch.cat([mean, mx], -1)).squeeze(-1)


def protein_batch(dimers, esm_dir, device):
    items = [transfer.dimer_items(dimers, p, esm_dir) for p in PROTEINS]
    Np = max(len(x["aa"]) for x in items)
    def pad(key, shape=(), dtype=np.float32, fill=0):
        a = np.full((len(items), Np) + shape, fill, dtype)
        for i, x in enumerate(items): a[i, :len(x[key])] = x[key]
        return torch.from_numpy(a).to(device)
    pm = np.zeros((len(items), Np), bool)
    for i, x in enumerate(items): pm[i, :len(x["aa"])] = True
    return dict(aa=pad("aa", (), np.int64, 20), esm=pad("esm", (1280,), np.float16), p_pos=pad("p_pos", (3,)), p_vec=pad("p_vec", (4, 3)),
                p_resnum=pad("p_resnum", (), np.int64), p_chain=pad("p_chain", (), np.int64, -1), p_mask=torch.from_numpy(pm).to(device))


def rna_batch(hp, hidx, device, Nr=27):
    items = [transfer.hairpin_item(hp, i) for i in hidx]
    B = len(items)
    def pad(key, shape=(), dtype=np.float32, fill=0):
        a = np.full((B, Nr) + shape, fill, dtype)
        for i, x in enumerate(items): a[i, :len(x[key])] = x[key]
        return torch.from_numpy(a).to(device)
    rm = np.zeros((B, Nr), bool)
    for i, x in enumerate(items): rm[i, :len(x["nt"])] = True
    return dict(nt=pad("nt", (), np.int64, 4), bp=pad("bp", (3,)), r_pos=pad("r_pos", (3,)), r_vec=pad("r_vec", (4, 3)),
                r_resnum=pad("r_resnum", (), np.int64), r_mask=torch.from_numpy(rm).to(device))


def fit_predict(init_ckpt, hp, dimers, esm_dir, hrow, pidx, y, train, test, epochs=4, bs=64, seed=0, device="cuda", lr_base=5e-5, lr_head=1e-3, log=None):
    torch.manual_seed(seed); rng = np.random.RandomState(seed)
    if init_ckpt:
        net, _ = transfer.load_model(init_ckpt, device)
    else:   # random init with the same architecture
        net = M.ContactModel().to(device)
    ft = FT(net).to(device)
    base_lr = lr_base if init_ckpt else 3e-4
    opt = torch.optim.AdamW([{"params": ft.base.parameters(), "lr": base_lr}, {"params": ft.head.parameters(), "lr": lr_head}], weight_decay=0.01)
    pb = protein_batch(dimers, esm_dir, device)
    ytr = y[train]; mu, sd = float(ytr.mean()), float(ytr.std()) + 1e-6
    yt = torch.from_numpy(((y - mu) / sd).astype(np.float32)).to(device)
    steps = epochs * (len(train) // bs); step = 0
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 50) * 0.5 * (1 + np.cos(np.pi * min(1.0, s / steps))))
    ft.train()
    for ep in range(epochs):
        perm = rng.permutation(train); tl = 0; n = 0
        for i in range(0, len(perm) - bs + 1, bs):
            idx = perm[i:i + bs]
            rb = rna_batch(hp, hrow[idx], device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = ft(pb, torch.from_numpy(pidx[idx]).to(device), rb)
            loss = ((pred.float() - yt[idx]) ** 2).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(ft.parameters(), 1.0); opt.step(); sched.step()
            tl += loss.item(); n += 1
        if log: log(f"    ep {ep} train loss {tl / max(n, 1):.4f}")
    ft.eval(); out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(test), 256):
            idx = test[i:i + 256]
            out.append(ft(pb, torch.from_numpy(pidx[idx]).to(device), rna_batch(hp, hrow[idx], device)).float().cpu().numpy())
    return np.concatenate(out)

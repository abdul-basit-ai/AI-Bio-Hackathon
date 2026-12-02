import sys, time, json
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr
sys.path.insert(0, "/home/ec2-user/SageMaker/finalRUN")
from MODEL.COMMON import data, metrics
sys.path.insert(0, '/home/ec2-user/SageMaker/finalRUN/MODEL/CORAL/common')
from target_rg import fit_rg

CACHE = "/home/ec2-user/SageMaker/finalRUN/MODEL/CORAL/cache/frozen_all_rows.npz"


def load_feats(spec):
    z = np.load(CACHE)
    cols = []
    for k in spec:
        if k == "margin":
            cols.append(z["margin"][:, None].astype(np.float32))
        else:
            cols.append(z[k].astype(np.float32))
    return np.concatenate(cols, 1)


class MLP(nn.Module):
    def __init__(self, d, h=512, dropout=0.2, layers=2):
        super().__init__()
        mods = []
        din = d
        for _ in range(layers):
            mods += [nn.Linear(din, h), nn.GELU(), nn.Dropout(dropout)]
            din = h
        mods += [nn.Linear(din, 1)]
        self.net = nn.Sequential(*mods)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_head(X, y, tr, va, proteins, seed=42, h=512, dropout=0.2, layers=2, lr=1e-3, wd=1e-2, epochs=80,
               patience=12, bs=256, loss="huber", device="cuda", log=None, target="z", prot=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    ym, ys = y[tr].mean(), y[tr].std()
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32, device=device)
    if target == "rg":
        tz, inv = fit_rg(y, prot, tr)
        yt = torch.tensor(tz, dtype=torch.float32, device=device)
        back = lambda p, idx: inv(p, prot[idx])
    else:
        yt = torch.tensor((y - ym) / ys, dtype=torch.float32, device=device)
        back = lambda p, idx: p * ys + ym
    model = MLP(X.shape[1], h, dropout, layers).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    lf = nn.HuberLoss(delta=1.0) if loss == "huber" else nn.MSELoss()
    tr_t = torch.tensor(tr, device=device)
    best, best_state, bad, rows = -9, None, 0, []
    for ep in range(epochs):
        model.train()
        perm = tr_t[torch.randperm(len(tr_t), device=device)]
        tl = 0
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            l = lf(model(Xt[b]), yt[b])
            l.backward()
            opt.step()
            tl += l.item() * len(b)
        model.eval()
        with torch.no_grad():
            pv = back(model(Xt[torch.tensor(va, device=device)]).cpu().numpy(), va)
        sp = spearmanr(y[va], pv)[0]
        rows.append({"epoch": ep, "train_loss": tl / len(tr), "val_spearman": sp})
        if sp > best:
            best, bad = sp, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pv = back(model(Xt[torch.tensor(va, device=device)]).cpu().numpy(), va)
        ptr = back(model(Xt[tr_t]).cpu().numpy(), tr)
    return pv, ptr, rows, sum(p.numel() for p in model.parameters())

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "GNN"))
import models_gnn as G
from models_gnn import RNAGNN, LAYERS, norm_adj

NTYPED = 5


class ExtraLayer(nn.Module):
    def __init__(self, arch, d, soft, typed):
        super().__init__()
        self.base = LAYERS[arch](d)
        self.soft, self.typed = soft, typed
        if soft:
            self.wsoft = nn.Linear(d, d, bias=False)
        if typed:
            self.e = nn.Parameter(torch.randn(NTYPED, d) * 0.1)
            self.wt = nn.Linear(d, d, bias=False)

    def forward(self, h, A, mask):
        o = self.base(h, A, mask)
        if self.soft:
            o = o + self.wsoft(A["soft"] @ h)
        if self.typed:
            t = A["typed"]
            m = norm_adj(t) @ h.unsqueeze(1)
            o = o + self.wt((m * self.e.view(1, NTYPED, 1, -1)).sum(1))
        return o


class V3GNN(RNAGNN):
    def __init__(self, arch="sage", node_extra=0, soft=False, typed=False, scal_extra=0, cat=False, **kw):
        super().__init__(arch=arch, **kw)
        hidden = kw.get("hidden", 64)
        self.soft, self.typed, self.use_cat = soft, typed, cat
        self.node_extra = node_extra
        if node_extra:
            old = self.inp.in_features
            self.inp = nn.Linear(old + node_extra, hidden)
        if soft or typed:
            for blk in self.blocks:
                blk.layer = ExtraLayer(arch, hidden, soft, typed)
        if cat:
            self.semb = nn.Embedding(3, 4)
            self.lemb = nn.Embedding(5, 4)
        extra = scal_extra + (8 if cat else 0)
        if extra:
            old = self.head[0].in_features
            hh = kw.get("head_hidden", 128)
            dr = kw.get("dropout", 0.1)
            self.head = nn.Sequential(nn.Linear(old + extra, hh), nn.GELU(), nn.Dropout(dr), nn.Linear(hh, 1))

    def encode(self, b):
        mask = b["mask"]
        pos = torch.arange(G.L, device=mask.device)
        x = [self.nt(b["seq"]), self.pos(pos).unsqueeze(0).expand(mask.shape[0], -1, -1)]
        if self.node_extra:
            x.append(b["nodex"])
        cv = self.cond_vec(b) if self.cd else None
        if cv is not None and self.cond_where in ("node", "both"):
            x.append(cv.unsqueeze(1).expand(-1, G.L, -1))
        h = F.gelu(self.inp(torch.cat(x, -1))) * mask.unsqueeze(-1)
        A = self.adj(b)
        if self.soft:
            A["soft"] = b["psoft"]
        if self.typed:
            A["typed"] = b["typed"]
        for blk in self.blocks:
            h = blk(h, A, mask)
        return self.pool(h, mask), cv

    def forward(self, b):
        g, cv = self.encode(b)
        if cv is not None and self.cond_where in ("head", "both"):
            g = torch.cat([g, cv], -1)
        if self.scalars:
            g = torch.cat([g, b["scal"]], -1)
        if self.use_cat:
            g = torch.cat([g, self.semb(b["cat"][:, 0]), self.lemb(b["cat"][:, 1])], -1)
        return self.head(g).squeeze(-1)

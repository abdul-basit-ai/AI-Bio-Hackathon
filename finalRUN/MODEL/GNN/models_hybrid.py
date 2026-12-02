import torch
import torch.nn as nn
import torch.nn.functional as F

from models_gnn import RNAGNN


class Hybrid(nn.Module):
    def __init__(self, mode, feat_dim=9216, proj=128, feat_drop=0.3, head_hidden=256, dropout=0.2, cond_dim=16, use_id=True, scalars=False, pca=0, **gnn_kw):
        super().__init__()
        self.mode = mode
        gnn_kw.update({"cond": "none"})
        self.gnn = RNAGNN(**gnn_kw) if mode != "pre" else None
        gd = self.gnn.pool.out if self.gnn is not None else 0
        self.register_buffer("fmu", torch.zeros(feat_dim))
        self.register_buffer("fsd", torch.ones(feat_dim))
        self.fdrop = nn.Dropout(feat_drop)
        self.pca = pca
        self.use_id = use_id
        self.scalars = scalars
        self.register_buffer("pcav", torch.zeros(feat_dim, max(pca, 1)))
        self.fproj = nn.Linear(pca if pca else feat_dim, proj)
        self.pemb = nn.Embedding(3, cond_dim)
        extra = (cond_dim if use_id else 0) + (5 if scalars else 0)
        if mode == "gated":
            self.gp = nn.Linear(gd, proj)
            self.gate = nn.Linear(gd + proj, proj)
            hin = proj
        elif mode == "concat":
            hin = gd + proj
        else:
            hin = proj
        self.head = nn.Sequential(nn.Linear(hin + extra, head_hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(head_hidden, 1))

    def set_feat_stats(self, mu, sd, ftrain=None):
        self.fmu.copy_(mu)
        self.fsd.copy_(sd)
        if self.pca:
            x = (ftrain.float() - mu) / sd
            _, _, v = torch.linalg.svd(x - x.mean(0), full_matrices=False)
            self.pcav.copy_(v[: self.pca].T)

    def encode(self, b):
        x = (b["feat"] - self.fmu) / self.fsd
        if self.pca:
            x = x @ self.pcav
        f = F.gelu(self.fproj(self.fdrop(x)))
        if self.mode == "pre":
            return f
        g, _ = self.gnn.encode(b)
        if self.mode == "concat":
            return torch.cat([g, f], -1)
        gp = F.gelu(self.gp(g))
        a = torch.sigmoid(self.gate(torch.cat([g, f], -1)))
        return a * gp + (1 - a) * f

    def forward(self, b):
        parts = [self.encode(b)]
        if self.use_id:
            parts.append(self.pemb(b["prot"]))
        if self.scalars:
            parts.append(b["scal"])
        z = torch.cat(parts, -1)
        return self.head(z).squeeze(-1)

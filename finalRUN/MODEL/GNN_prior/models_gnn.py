import torch
import torch.nn as nn
import torch.nn.functional as F

L = 27


def norm_adj(a):
    deg = a.sum(-1).clamp(min=1)
    return a / deg.unsqueeze(-1)


class GCNLayer(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w = nn.Linear(d, d)

    def forward(self, h, A, mask):
        a = A["all"] + torch.eye(L, device=h.device) * mask.unsqueeze(-1)
        dg = a.sum(-1).clamp(min=1).pow(-0.5)
        a = dg.unsqueeze(-1) * a * dg.unsqueeze(-2)
        return self.w(a @ h)


class SAGELayer(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.ws = nn.Linear(d, d)
        self.wn = nn.Linear(d, d, bias=False)

    def forward(self, h, A, mask):
        return self.ws(h) + self.wn(norm_adj(A["all"]) @ h)


class GATLayer(nn.Module):
    def __init__(self, d, heads=4):
        super().__init__()
        self.h = heads
        self.w = nn.Linear(d, d, bias=False)
        self.asrc = nn.Parameter(torch.randn(heads, d // heads) * 0.1)
        self.adst = nn.Parameter(torch.randn(heads, d // heads) * 0.1)

    def forward(self, h, A, mask):
        B = h.shape[0]
        z = self.w(h).view(B, L, self.h, -1)
        es = (z * self.asrc).sum(-1)
        ed = (z * self.adst).sum(-1)
        e = F.leaky_relu(es.unsqueeze(2) + ed.unsqueeze(1), 0.2)
        a = A["all"] + torch.eye(L, device=h.device) * mask.unsqueeze(-1)
        e = e.masked_fill(a.unsqueeze(-1) == 0, -1e9)
        att = torch.softmax(e, dim=2)
        out = torch.einsum("bijh,bjhd->bihd", att, z)
        return out.reshape(B, L, -1)


class GINLayer(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.mlp = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))

    def forward(self, h, A, mask):
        return self.mlp((1 + self.eps) * h + A["all"] @ h)


class RelLayer(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w0 = nn.Linear(d, d)
        self.wbb = nn.Linear(d, d, bias=False)
        self.wbp = nn.Linear(d, d, bias=False)

    def forward(self, h, A, mask):
        return self.w0(h) + self.wbb(norm_adj(A["bb"]) @ h) + self.wbp(norm_adj(A["bp"]) @ h)


class GINELayer(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.e = nn.Parameter(torch.randn(2, d) * 0.1)
        self.mlp = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))

    def forward(self, h, A, mask):
        agg = 0
        for r, k in enumerate(["bb", "bp"]):
            m = F.relu(h.unsqueeze(1) + self.e[r])
            agg = agg + (A[k].unsqueeze(-1) * m).sum(2)
        return self.mlp((1 + self.eps) * h + agg)


LAYERS = {"gcn": GCNLayer, "sage": SAGELayer, "gat": GATLayer, "gin": GINLayer, "rel": RelLayer, "gine": GINELayer}


class Block(nn.Module):
    def __init__(self, arch, d, dropout, residual):
        super().__init__()
        self.layer = LAYERS[arch](d)
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)
        self.res = residual

    def forward(self, h, A, mask):
        o = F.gelu(self.norm(self.layer(h, A, mask)))
        o = self.drop(o)
        h = h + o if self.res else o
        return h * mask.unsqueeze(-1)


class Pool(nn.Module):
    def __init__(self, kind, d):
        super().__init__()
        self.kind = kind
        if kind == "attn":
            self.v = nn.Linear(d, d)
            self.w = nn.Linear(d, 1)
        self.out = d * 2 if kind == "meanmax" else d

    def forward(self, h, mask):
        m = mask.unsqueeze(-1)
        if self.kind == "mean":
            return (h * m).sum(1) / m.sum(1).clamp(min=1)
        if self.kind == "sum":
            return (h * m).sum(1)
        if self.kind == "max":
            return h.masked_fill(m == 0, -1e9).max(1).values
        if self.kind == "meanmax":
            return torch.cat([(h * m).sum(1) / m.sum(1).clamp(min=1), h.masked_fill(m == 0, -1e9).max(1).values], -1)
        s = self.w(torch.tanh(self.v(h))).masked_fill(m == 0, -1e9)
        a = torch.softmax(s, dim=1)
        return (a * h).sum(1)


class RNAGNN(nn.Module):
    def __init__(self, arch="rel", hidden=64, layers=3, edges="bbbp", pool="mean", cond="none", cond_where="head",
                 dropout=0.1, residual=True, head_hidden=128, pos_dim=8, cond_dim=16, struct_feat=False, scalars=False, aux=False, n_extra=0):
        super().__init__()
        self.edges, self.cond, self.cond_where, self.struct_feat = edges, cond, cond_where, struct_feat
        self.scalars = scalars
        self.nt = nn.Embedding(5, hidden // 2, padding_idx=0)
        self.pos = nn.Embedding(L, pos_dim)
        self.st = nn.Embedding(4, 4, padding_idx=0) if struct_feat else None
        cd = 0
        if cond in ("id", "id+dist"):
            self.pemb = nn.Embedding(3, cond_dim)
            cd += cond_dim
        if cond in ("aa", "aa+dist"):
            self.aap = nn.Linear(20, cond_dim)
            cd += cond_dim
        if cond in ("dist", "id+dist", "aa+dist"):
            cd += 1
        self.cd = cd
        node_in = hidden // 2 + pos_dim + (4 if struct_feat else 0) + (cd if cond_where in ("node", "both") else 0)
        self.inp = nn.Linear(node_in, hidden)
        self.blocks = nn.ModuleList([Block(arch, hidden, dropout, residual) for _ in range(layers)])
        self.pool = Pool(pool, hidden)
        head_in = self.pool.out + (cd if cond_where in ("head", "both") else 0) + (5 if scalars else 0)
        nh = 3 if cond == "idhead" else (2 if aux else 1)
        self.aux = aux
        self.head = nn.Sequential(nn.Linear(head_in, head_hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(head_hidden, nh))
        self.idhead = cond == "idhead"
        if n_extra:
            old = self.head[0]
            new = nn.Linear(old.in_features + n_extra, old.out_features)
            with torch.no_grad():
                new.weight[:, :old.in_features] = old.weight
                new.bias.copy_(old.bias)
            self.head[0] = new

    def cond_vec(self, b):
        parts = []
        if self.cond in ("id", "id+dist"):
            parts.append(self.pemb(b["prot"]))
        if self.cond in ("aa", "aa+dist"):
            parts.append(self.aap(b["comp"][b["prot"]]))
        if self.cond in ("dist", "id+dist", "aa+dist"):
            parts.append(b["dist"].unsqueeze(-1))
        return torch.cat(parts, -1) if parts else None

    def adj(self, b):
        z = torch.zeros_like(b["abb"])
        if self.edges == "none":
            bb, bp = z, z
        elif self.edges == "bb":
            bb, bp = b["abb"], z
        else:
            bb, bp = b["abb"], b["abp"]
        return {"bb": bb, "bp": bp, "all": (bb + bp).clamp(max=1)}

    def encode(self, b):
        mask = b["mask"]
        pos = torch.arange(L, device=mask.device)
        x = [self.nt(b["seq"]), self.pos(pos).unsqueeze(0).expand(mask.shape[0], -1, -1)]
        if self.st is not None:
            x.append(self.st(b["st"]))
        cv = self.cond_vec(b) if self.cd else None
        if cv is not None and self.cond_where in ("node", "both"):
            x.append(cv.unsqueeze(1).expand(-1, L, -1))
        h = F.gelu(self.inp(torch.cat(x, -1))) * mask.unsqueeze(-1)
        A = self.adj(b)
        for blk in self.blocks:
            h = blk(h, A, mask)
        return self.pool(h, mask), cv

    def forward(self, b):
        g, cv = self.encode(b)
        if cv is not None and self.cond_where in ("head", "both"):
            g = torch.cat([g, cv], -1)
        if self.scalars:
            g = torch.cat([g, b["scal"]], -1)
        o = self.head(g)
        if self.aux:
            self.aux_logit = o[:, 1]
            return o[:, 0]
        if self.idhead:
            return o.gather(1, b["prot"].unsqueeze(1)).squeeze(1)
        return o.squeeze(-1)


def set_feat_stats_noop(self, mu, sd, ftrain=None):
    return None


RNAGNN.set_feat_stats = set_feat_stats_noop


def build(p):
    p = dict(p)
    mode = p.pop("hybrid", None)
    if mode:
        import models_hybrid
        return models_hybrid.Hybrid(mode, **p)
    return RNAGNN(**p)

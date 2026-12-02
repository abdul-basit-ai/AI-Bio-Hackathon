import torch
import torch.nn as nn
import torch.nn.functional as F

L = 27


class Cond(nn.Module):
    def __init__(self, cond, cond_dim=16):
        super().__init__()
        self.cond = cond
        self.cd = 0
        if cond in ("id", "id+dist"):
            self.pemb = nn.Embedding(3, cond_dim)
            self.cd += cond_dim
        if cond in ("dist", "id+dist"):
            self.cd += 1

    def forward(self, b):
        parts = []
        if self.cond in ("id", "id+dist"):
            parts.append(self.pemb(b["prot"]))
        if self.cond in ("dist", "id+dist"):
            parts.append(b["dist"].unsqueeze(-1))
        return torch.cat(parts, -1) if parts else None


class Base(nn.Module):
    def __init__(self, enc_out, cond, dropout, head_hidden, scalars=False):
        super().__init__()
        self.scalars = scalars
        self.c = Cond(cond)
        self.idhead = cond == "idhead"
        self.head = nn.Sequential(nn.Linear(enc_out + self.c.cd + (5 if scalars else 0), head_hidden), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(head_hidden, 3 if self.idhead else 1))

    def tokens(self, b):
        x = F.one_hot(b["seq"], 5)[..., 1:].float()
        if self.use_struct:
            x = torch.cat([x, F.one_hot(b["st"], 4)[..., 1:].float()], -1)
        return x * b["mask"].unsqueeze(-1)

    def finish(self, z, b):
        cv = self.c(b)
        if cv is not None:
            z = torch.cat([z, cv], -1)
        if self.scalars:
            z = torch.cat([z, b["scal"]], -1)
        o = self.head(z)
        if self.idhead:
            return o.gather(1, b["prot"].unsqueeze(1)).squeeze(1)
        return o.squeeze(-1)

    def encode(self, b):
        raise NotImplementedError

    def forward(self, b):
        return self.finish(self.encode(b), b)


class ResConv(nn.Module):
    def __init__(self, d, k, dropout):
        super().__init__()
        self.c1 = nn.Conv1d(d, d, k, padding=k // 2)
        self.c2 = nn.Conv1d(d, d, k, padding=k // 2)
        self.n = nn.BatchNorm1d(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        o = self.c2(self.drop(F.gelu(self.c1(x))))
        return F.gelu(self.n(x + o))


class CNN(Base):
    def __init__(self, struct=False, hidden=64, layers=2, kernel=5, residual=True, cond="none", dropout=0.1, head_hidden=128, scalars=False, **_):
        super().__init__(hidden * 2, cond, dropout, head_hidden, scalars)
        self.use_struct = struct
        self.residual = residual
        self.inp = nn.Conv1d(7 if struct else 4, hidden, kernel, padding=kernel // 2)
        if residual:
            self.blocks = nn.ModuleList([ResConv(hidden, kernel, dropout) for _ in range(layers)])
        else:
            self.blocks = nn.ModuleList([nn.Sequential(nn.Conv1d(hidden, hidden, kernel, padding=kernel // 2), nn.BatchNorm1d(hidden), nn.GELU(), nn.Dropout(dropout)) for _ in range(layers)])

    def encode(self, b):
        m = b["mask"].unsqueeze(1)
        x = self.tokens(b).transpose(1, 2)
        h = F.gelu(self.inp(x)) * m
        for blk in self.blocks:
            h = blk(h) * m
        mean = h.sum(2) / m.sum(2).clamp(min=1)
        mx = h.masked_fill(m == 0, -1e9).max(2).values
        return torch.cat([mean, mx], -1)


class Transformer(Base):
    def __init__(self, struct=False, hidden=64, layers=2, heads=4, cond="none", dropout=0.1, head_hidden=128, **_):
        super().__init__(hidden, cond, dropout, head_hidden)
        self.use_struct = struct
        self.inp = nn.Linear(7 if struct else 4, hidden)
        self.pos = nn.Embedding(L, hidden)
        layer = nn.TransformerEncoderLayer(hidden, heads, hidden * 2, dropout, batch_first=True, activation="gelu", norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)

    def encode(self, b):
        m = b["mask"]
        h = self.inp(self.tokens(b)) + self.pos(torch.arange(L, device=m.device)).unsqueeze(0)
        h = self.enc(h, src_key_padding_mask=(m == 0))
        return (h * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp(min=1)


class GRU(Base):
    def __init__(self, struct=False, hidden=64, layers=1, cond="none", dropout=0.1, head_hidden=128, scalars=False, **_):
        super().__init__(hidden * 2, cond, dropout, head_hidden, scalars)
        self.use_struct = struct
        self.rnn = nn.GRU(7 if struct else 4, hidden // 2 * 1, num_layers=layers, batch_first=True, bidirectional=True)
        self.proj = nn.Linear(hidden, hidden * 2)

    def encode(self, b):
        m = b["mask"].unsqueeze(-1)
        h, _ = self.rnn(self.tokens(b))
        h = h * m
        return self.proj(h.sum(1) / m.sum(1).clamp(min=1))


def build(p):
    p = dict(p)
    t = p.pop("type")
    return {"cnn": CNN, "transformer": Transformer, "gru": GRU}[t](**p)

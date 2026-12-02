import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttnPool(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.score = nn.Linear(d, 1)

    def forward(self, x, mask):
        s = self.score(x).squeeze(-1).masked_fill(~mask, -1e4)
        w = torch.softmax(s, dim=-1).unsqueeze(-1)
        return (w * x).sum(1)


class CrossBlock(nn.Module):
    def __init__(self, d, heads, drop):
        super().__init__()
        self.att = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(drop)

    def forward(self, q, kv, kv_mask):
        o, _ = self.att(q, kv, kv, key_padding_mask=~kv_mask, need_weights=False)
        return self.norm(q + self.drop(o))


def sinusoid(n, d):
    pos = torch.arange(n).float()[:, None]
    i = torch.arange(0, d, 2).float()[None]
    ang = pos / (10000 ** (i / d))
    pe = torch.zeros(n, d)
    pe[:, 0::2] = torch.sin(ang)
    pe[:, 1::2] = torch.cos(ang)
    return pe


class M3(nn.Module):
    def __init__(self, d_rna, d_prot, n_feat, d=128, heads=4, layers=1, drop=0.1, cross=True, use_struct=True, use_bio=True, use_prot=True, n_prot_ids=0, maxlen=27, maxprot=400, d_struct=32):
        super().__init__()
        self.cross, self.use_struct, self.use_bio, self.use_prot = cross, use_struct, use_bio, use_prot
        self.use_id = n_prot_ids > 0
        self.struct_sym = nn.Embedding(4, d_struct, padding_idx=0)
        self.nuc_id = nn.Embedding(5, d_struct, padding_idx=0)
        self.register_buffer("rna_pos", sinusoid(maxlen, d_struct), persistent=False)
        r_in = d_rna + (3 * d_struct if use_struct else 0)
        self.rna_ln = nn.LayerNorm(r_in)
        self.rna_proj = nn.Linear(r_in, d)
        self.rna_drop = nn.Dropout(drop)
        if use_prot:
            self.prot_ln = nn.LayerNorm(d_prot)
            self.prot_proj = nn.Linear(d_prot, d)
            self.register_buffer("prot_pos", sinusoid(maxprot, d), persistent=False)
            self.pool_p = AttnPool(d)
            if cross:
                self.r2p = nn.ModuleList([CrossBlock(d, heads, drop) for _ in range(layers)])
                self.p2r = nn.ModuleList([CrossBlock(d, heads, drop) for _ in range(layers)])
        if self.use_id:
            self.id_emb = nn.Embedding(n_prot_ids, d)
        self.pool_r = AttnPool(d)
        if use_bio:
            self.feat = nn.Sequential(nn.Linear(n_feat, 64), nn.GELU(), nn.Dropout(drop), nn.Linear(64, 64), nn.GELU())
        n_cat = 2 * d + (64 if use_bio else 0)
        self.head = nn.Sequential(nn.Linear(n_cat, 128), nn.GELU(), nn.Dropout(2 * drop), nn.Linear(128, 1))

    def forward(self, rna, seq_ids, st_ids, rmask, prot, pmask, feats, pid):
        parts = [rna]
        if self.use_struct:
            parts += [self.nuc_id(seq_ids), self.struct_sym(st_ids), self.rna_pos[None, : rna.shape[1]].expand(rna.shape[0], -1, -1)]
        x = torch.cat(parts, -1)
        r = self.rna_drop(F.gelu(self.rna_proj(self.rna_ln(x))))
        vecs = []
        if self.use_prot:
            p = self.prot_proj(self.prot_ln(prot)) + self.prot_pos[None, : prot.shape[1]]
            p = self.rna_drop(F.gelu(p))
            if self.cross:
                r2, p2 = r, p
                for a, b in zip(self.r2p, self.p2r):
                    r2, p2 = a(r2, p2, pmask), b(p2, r2, rmask)
                r, p = r2, p2
            vecs = [self.pool_r(r, rmask), self.pool_p(p, pmask)]
        elif self.use_id:
            vecs = [self.pool_r(r, rmask), self.id_emb(pid)]
        else:
            vecs = [self.pool_r(r, rmask), torch.zeros_like(r[:, 0])]
        if self.use_bio:
            vecs.append(self.feat(feats))
        return self.head(torch.cat(vecs, -1)).squeeze(-1)

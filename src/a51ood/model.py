"""Frame-averaging protein-RNA contact transformer (own implementation, inspired by the FAFormer idea; no code or weights
from the authors are used).

Per molecule (protein: C-alpha nodes, RNA: C4' nodes) a stack of FA blocks:
    1. frame averaging: PCA frames of the node cloud; sign ambiguities give 8 candidates, of which the 4 PROPER rotations
       are kept (SO(3), so chirality is preserved - unlike E(3) averaging with reflections).
       Per frame the node coordinates and orientation vectors, expressed in that frame, are injected into the features,
       attention runs in every frame and the outputs are averaged over frames -> the block output is rotation invariant.
    2. attention logits get an invariant pair bias (distance RBFs, angles between the nodes' orientation vectors and the
       connecting direction, sequence offset inside a chain).
Then two cross-attention blocks let the two molecules exchange information WITHOUT any docking pose, and a pair head
predicts contacts at 6 A and 4.5 A (minimum heavy-atom distance).
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

M_VEC = 4
N_RBF = 16
N_INV = N_RBF + 3 * M_VEC       # 28 invariant pair features


def make_frames(pos, mask):
    """pos [B,N,3], mask [B,N] -> centred positions [B,N,3] and rotations R [B,4,3,3] (proper rotations from PCA)."""
    m = mask.unsqueeze(-1).to(pos.dtype)
    n = m.sum(1, keepdim=True).clamp(min=1)
    mu = (pos * m).sum(1, keepdim=True) / n
    x = (pos - mu) * m
    cov = torch.einsum("bni,bnj->bij", x, x) / n
    eye = torch.eye(3, device=pos.device, dtype=pos.dtype)
    _, U = torch.linalg.eigh(cov.float() + 1e-4 * eye)          # columns = axes, ascending eigenvalue
    U = U.flip(-1).to(pos.dtype)                                 # largest variance first
    det = torch.det(U.float()).sign().to(pos.dtype)              # +-1
    s = torch.tensor([[1, 1], [1, -1], [-1, 1], [-1, -1]], device=pos.device, dtype=pos.dtype)  # [4,2]
    s3 = det[:, None] * s[None, :, 0] * s[None, :, 1]            # [B,4] keeps det(R)=+1
    signs = torch.stack([s[None].expand(pos.shape[0], -1, -1)[..., 0], s[None].expand(pos.shape[0], -1, -1)[..., 1], s3], -1)  # [B,4,3]
    R = U[:, None] * signs[:, :, None, :]                        # [B,4,3,3]  (columns scaled)
    return x, R


def pair_invariants(pos, vec, mask):
    """pos [B,N,3], vec [B,N,M,3] -> [B,N,N,28] frame-independent pair features."""
    diff = pos[:, None, :, :] - pos[:, :, None, :]               # j - i
    d = diff.norm(dim=-1).clamp(min=1e-3)                        # [B,N,N]
    u = diff / d.unsqueeze(-1)
    centers = torch.linspace(2.0, 22.0, N_RBF, device=pos.device, dtype=pos.dtype)
    rbf = torch.exp(-((d.unsqueeze(-1) - centers) / 1.5) ** 2)
    a = torch.einsum("bimc,bijc->bijm", vec, u)                  # vec_i . u_ij
    b = torch.einsum("bjmc,bijc->bijm", vec, -u)                 # vec_j . u_ji
    c = torch.einsum("bimc,bjmc->bijm", vec, vec)                # vec_i . vec_j
    return torch.cat([rbf, a, b, c], -1)


def rel_bucket(resnum, chain, mask):
    """sequence-offset bucket [B,N,N]: same chain -> clip(j-i,-16,16)+16, other chain -> 33."""
    off = (resnum[:, None, :] - resnum[:, :, None]).clamp(-16, 16) + 16
    same = chain[:, None, :] == chain[:, :, None]
    return torch.where(same, off, torch.full_like(off, 33)).long()


class FABlock(nn.Module):
    def __init__(self, d, heads, drop, use_fa=True, use_geo=True):
        super().__init__()
        self.h, self.dh, self.use_fa, self.use_geo = heads, d // heads, use_fa, use_geo
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.pbias = nn.Linear(N_INV, heads)
        self.rel = nn.Embedding(34, heads)
        self.inj = nn.Sequential(nn.Linear(3 + 3 * M_VEC, 64), nn.GELU(), nn.Linear(64, d)) if use_fa else None
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(drop)

    def forward(self, h, geo, pinv, rel, mask):
        B, N, d = h.shape
        z = self.ln1(h).unsqueeze(1)                              # [B,1,N,d]
        if self.use_fa:
            z = z + self.inj(geo)                                 # [B,Fr,N,d] frame-specific input
        Fr = z.shape[1]
        q, k, v = self.qkv(z).view(B, Fr, N, 3, self.h, self.dh).permute(3, 0, 1, 4, 2, 5)   # each [B,Fr,H,N,dh]
        bias = self.rel(rel).permute(0, 3, 1, 2)                  # [B,H,N,N]
        if self.use_geo:
            bias = bias + self.pbias(pinv).permute(0, 3, 1, 2)
        bias = bias.masked_fill(~mask[:, None, None, :], -1e4).unsqueeze(1)   # [B,1,H,N,N]
        att = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))  # [B,Fr,H,N,dh]
        out = att.mean(1).transpose(1, 2).reshape(B, N, d)        # frame averaging
        h = h + self.drop(self.o(out))
        return h + self.drop(self.ff(self.ln2(h)))


class Encoder(nn.Module):
    def __init__(self, d, heads, layers, drop, use_fa, use_geo):
        super().__init__()
        self.blocks = nn.ModuleList([FABlock(d, heads, drop, use_fa, use_geo) for _ in range(layers)])
        self.use_fa, self.use_geo = use_fa, use_geo

    def forward(self, h, pos, vec, resnum, chain, mask):
        pinv = pair_invariants(pos, vec, mask) if self.use_geo else None
        rel = rel_bucket(resnum, chain, mask)
        geo = None
        if self.use_fa:
            x, R = make_frames(pos, mask)                         # x [B,N,3], R [B,Fr,3,3]
            xf = torch.einsum("bni,bfij->bfnj", x, R) / 10.0
            vf = torch.einsum("bnmi,bfij->bfnmj", vec, R).flatten(-2)
            geo = torch.cat([xf, vf], -1)                         # [B,Fr,N,15]
        for blk in self.blocks:
            h = blk(h, geo, pinv, rel, mask)
        return h


class CrossBlock(nn.Module):
    def __init__(self, d, heads, drop):
        super().__init__()
        self.ln_p, self.ln_r = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att_r = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)   # RNA queries protein
        self.att_p = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)   # protein queries RNA
        self.ff_p = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.ff_r = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, hp, hr, mp, mr):
        p, r = self.ln_p(hp), self.ln_r(hr)
        dr, _ = self.att_r(r, p, p, key_padding_mask=~mp)
        dp, _ = self.att_p(p, r, r, key_padding_mask=~mr)
        hr, hp = hr + dr, hp + dp
        return hp + self.ff_p(hp), hr + self.ff_r(hr)


class ContactModel(nn.Module):
    def __init__(self, d=192, heads=8, layers_p=4, layers_r=3, n_cross=2, drop=0.1, esm_dim=1280,
                 use_fa=True, use_geo=True, use_esm=True, use_cross=True, n_out=2):
        super().__init__()
        self.use_esm, self.use_cross = use_esm, use_cross
        self.cfg = dict(d=d, heads=heads, layers_p=layers_p, layers_r=layers_r, n_cross=n_cross, drop=drop, esm_dim=esm_dim,
                        use_fa=use_fa, use_geo=use_geo, use_esm=use_esm, use_cross=use_cross, n_out=n_out)
        self.aa_emb = nn.Embedding(21, d)
        self.esm_in = nn.Sequential(nn.LayerNorm(esm_dim), nn.Dropout(drop), nn.Linear(esm_dim, d))
        self.nt_emb = nn.Embedding(5, d)
        self.bp_in = nn.Linear(3, d)
        self.enc_p = Encoder(d, heads, layers_p, drop, use_fa, use_geo)
        self.enc_r = Encoder(d, heads, layers_r, drop, use_fa, use_geo)
        self.cross = nn.ModuleList([CrossBlock(d, heads, drop) for _ in range(n_cross)]) if use_cross else nn.ModuleList()
        self.ln_p, self.ln_r = nn.LayerNorm(d), nn.LayerNorm(d)
        dp = 96
        self.pa, self.pb = nn.Linear(d, dp), nn.Linear(d, dp)
        self.head = nn.Sequential(nn.Linear(2 * dp, dp), nn.GELU(), nn.Linear(dp, n_out))   # channels: 6 A any atom, 4.5 A any atom, [4.5 A base atoms, 4.5 A sugar-phosphate]

    def encode(self, b):
        hp = self.aa_emb(b["aa"])
        if self.use_esm:
            hp = hp + self.esm_in(b["esm"].to(hp.dtype))
        hr = self.nt_emb(b["nt"]) + self.bp_in(b["bp"])
        hp = self.enc_p(hp, b["p_pos"], b["p_vec"], b["p_resnum"], b["p_chain"], b["p_mask"])
        hr = self.enc_r(hr, b["r_pos"], b["r_vec"], b["r_resnum"], torch.zeros_like(b["r_resnum"]), b["r_mask"])
        for blk in self.cross:
            hp, hr = blk(hp, hr, b["p_mask"], b["r_mask"])
        return self.ln_p(hp), self.ln_r(hr)

    def forward(self, b, return_emb=False):
        hp, hr = self.encode(b)
        a, c = self.pa(hp).unsqueeze(2), self.pb(hr).unsqueeze(1)
        logits = self.head(torch.cat([a * c, a + c], -1))        # [B,Np,Nr,2]
        return (logits, hp, hr) if return_emb else logits


def n_params(m):
    return sum(p.numel() for p in m.parameters())

"""Datasets and batching for the contact model (PDB samples) and for assay pairs (hairpin x protein dimer)."""
from __future__ import annotations

import json
import os
import numpy as np
import torch

from . import geom
from .esm_embed import seq_hash

AA_IDX, NT_IDX = geom.AA_IDX, geom.NT_IDX


def enc_seq(s, idx, unk):
    return np.array([idx.get(c, unk) for c in s], np.int64)


def load_esm(esm_dir, chain_seqs):
    return np.concatenate([np.load(os.path.join(esm_dir, seq_hash(s) + ".npy")) for s in chain_seqs], 0)


class PdbSamples:
    """All PDB protein-RNA samples of the requested splits, held in memory."""

    def __init__(self, data_dir, splits=("train",), max_p=256, max_r=64, sigma_p=0.3, sigma_r=0.6, seed=0):
        rows = [r for r in json.load(open(f"{data_dir}/pdb_samples/split.json")) if r["split"] in splits]
        comp_n = {}
        for r in rows:
            comp_n[r["component"]] = comp_n.get(r["component"], 0) + 1
        self.items, self.weights = [], []
        for r in rows:
            z = np.load(f"{data_dir}/pdb_samples/{r['id']}.npz")
            it = {k: z[k] for k in z.files if k not in ("p_seq", "r_seq")}
            it["p_seq"], it["r_seq"] = str(z["p_seq"]), str(z["r_seq"])
            it["esm"] = load_esm(f"{data_dir}/esm", r["chain_seqs"])
            it["id"], it["split"] = r["id"], r["split"]
            assert len(it["esm"]) == len(it["p_seq"]), r["id"]
            it["dmin"] = it["dmin"].astype(np.float32)
            for k in ("dmin_base", "dmin_bb"):
                it[k] = it[k].astype(np.float32) if k in it else np.full_like(it["dmin"], 30.0)
            self.items.append(it)
            self.weights.append(1.0 / np.sqrt(comp_n.get(r["component"], 1)))
        self.weights = np.array(self.weights)
        self.max_p, self.max_r, self.sigma_p, self.sigma_r = max_p, max_r, sigma_p, sigma_r
        self.rng = np.random.RandomState(seed)

    def __len__(self):
        return len(self.items)

    def crop(self, it, train):
        dm, Np, Nr = it["dmin"], len(it["p_seq"]), len(it["r_seq"])
        contact = dm < 6.0
        if Nr > self.max_r:
            cnt = contact.sum(0)
            c = self.rng.choice(np.where(cnt > 0)[0]) if train and cnt.sum() else int(np.argmax(cnt))
            idx_r = np.sort(np.argsort(np.linalg.norm(it["r_pos"] - it["r_pos"][c], axis=1))[: self.max_r])
        else:
            idx_r = np.arange(Nr)
        sub = contact[:, idx_r].any(1)
        if sub.any():
            ctr_ids = np.where(sub)[0]
            ctr = it["p_pos"][self.rng.choice(ctr_ids)] if (train and self.rng.rand() < 0.5) else it["p_pos"][ctr_ids].mean(0)
        else:
            ctr = it["p_pos"].mean(0)
        if Np > self.max_p:
            idx_p = np.sort(np.argsort(np.linalg.norm(it["p_pos"] - ctr, axis=1))[: self.max_p])
        else:
            idx_p = np.arange(Np)
        return idx_p, idx_r

    def get(self, i, train):
        it = self.items[i]
        ip, ir = self.crop(it, train)
        p_pos, r_pos = it["p_pos"][ip].copy(), it["r_pos"][ir].copy()
        if train:
            p_pos += self.rng.randn(*p_pos.shape).astype(np.float32) * self.sigma_p
            r_pos += self.rng.randn(*r_pos.shape).astype(np.float32) * self.sigma_r
        return dict(aa=enc_seq(it["p_seq"], AA_IDX, 20)[ip], esm=it["esm"][ip], p_pos=p_pos, p_vec=it["p_vec"][ip],
                    p_resnum=it["p_resnum"][ip].astype(np.int64), p_chain=it["p_chain"][ip].astype(np.int64),
                    nt=enc_seq(it["r_seq"], NT_IDX, 4)[ir], bp=it["r_bp"][ir], r_pos=r_pos, r_vec=it["r_vec"][ir],
                    r_resnum=it["r_resnum"][ir].astype(np.int64), dmin=it["dmin"][np.ix_(ip, ir)],
                    dmin_base=it["dmin_base"][np.ix_(ip, ir)], dmin_bb=it["dmin_bb"][np.ix_(ip, ir)], id=it["id"])


def collate(items, device):
    B = len(items)
    Np, Nr = max(len(x["aa"]) for x in items), max(len(x["nt"]) for x in items)
    def pad(key, N, shape=(), dtype=np.float32, fill=0):
        a = np.full((B, N) + shape, fill, dtype)
        for i, x in enumerate(items):
            v = x[key]; a[i, : len(v)] = v
        return torch.from_numpy(a)
    out = dict(aa=pad("aa", Np, (), np.int64, 20), esm=pad("esm", Np, (items[0]["esm"].shape[1],), np.float16),
               p_pos=pad("p_pos", Np, (3,)), p_vec=pad("p_vec", Np, (4, 3)), p_resnum=pad("p_resnum", Np, (), np.int64),
               p_chain=pad("p_chain", Np, (), np.int64, -1),
               nt=pad("nt", Nr, (), np.int64, 4), bp=pad("bp", Nr, (3,)), r_pos=pad("r_pos", Nr, (3,)),
               r_vec=pad("r_vec", Nr, (4, 3)), r_resnum=pad("r_resnum", Nr, (), np.int64))
    pm = np.zeros((B, Np), bool); rm = np.zeros((B, Nr), bool)
    d = np.full((B, Np, Nr), 30.0, np.float32); db = d.copy(); dbb = d.copy()
    for i, x in enumerate(items):
        pm[i, : len(x["aa"])] = True; rm[i, : len(x["nt"])] = True
        if "dmin" in x and x["dmin"] is not None:
            d[i, : len(x["aa"]), : len(x["nt"])] = x["dmin"]
            if x.get("dmin_base") is not None:
                db[i, : len(x["aa"]), : len(x["nt"])] = x["dmin_base"]; dbb[i, : len(x["aa"]), : len(x["nt"])] = x["dmin_bb"]
    out["p_mask"], out["r_mask"], out["dmin"] = torch.from_numpy(pm), torch.from_numpy(rm), torch.from_numpy(d)
    out["dmin_base"], out["dmin_bb"] = torch.from_numpy(db), torch.from_numpy(dbb)
    out["ids"] = [x.get("id") for x in items]
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in out.items()}

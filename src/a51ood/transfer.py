"""Apply a frozen contact model to the assay: every hairpin x each protein dimer -> contact maps -> summary features."""
from __future__ import annotations

import numpy as np
import torch

from . import dataset as DS, model as M
from .assay import PROTEINS
from .esm_embed import seq_hash

REGIONS = ["flank5", "stem5", "internal", "loop", "stem3", "flank3"]


def load_model(ckpt, device="cuda"):
    ck = torch.load(ckpt, map_location="cpu")
    net = M.ContactModel(**ck["cfg"]); net.load_state_dict(ck["state"])
    return net.to(device).eval(), ck


def region_labels(st: str) -> np.ndarray:
    """0 5' flank, 1 5' stem, 2 internal unpaired (bulge / internal loop), 3 hairpin loop, 4 3' stem, 5 3' flank."""
    n = len(st); lab = np.full(n, 2, int)
    first, last = st.find("("), st.rfind(")")
    if first < 0:
        return np.full(n, 0)
    stack = []
    for i, c in enumerate(st):
        if i < first: lab[i] = 0
        elif i > last: lab[i] = 5
        elif c == "(": lab[i] = 1; stack.append(i)
        elif c == ")":
            lab[i] = 4; j = stack.pop()
            if all(ch == "." for ch in st[j + 1:i]):
                lab[j + 1:i] = 3
    return lab


def dimer_items(dimers, name, esm_dir):
    seqs = list(dimers[f"{name}_chain_seqs"])
    esm = np.concatenate([np.load(f"{esm_dir}/{seq_hash(s)}.npy") for s in seqs], 0)
    p_seq = str(dimers[f"{name}_p_seq"])
    return dict(aa=DS.enc_seq(p_seq, DS.AA_IDX, 20), esm=esm, p_pos=dimers[f"{name}_p_pos"], p_vec=dimers[f"{name}_p_vec"],
                p_resnum=dimers[f"{name}_p_resnum"].astype(np.int64), p_chain=dimers[f"{name}_p_chain"].astype(np.int64))


def hairpin_item(hp, i):
    a, b = hp["offset"][i], hp["offset"][i + 1]
    s = str(hp["seq"][i])
    return dict(nt=DS.enc_seq(s, DS.NT_IDX, 4), bp=hp["bp"][a:b], r_pos=hp["pos"][a:b], r_vec=hp["vec"][a:b],
                r_resnum=np.arange(b - a, dtype=np.int64))


@torch.no_grad()
def predict_maps(net, dimers, hp, esm_dir, protein, hp_idx, device="cuda", bs=64, shuffle_structure=None, with_emb=False):
    """returns list of float16 arrays [Np, Nr, 2] of logits for hairpins hp_idx and one protein.
    shuffle_structure: optional array mapping each hairpin index to the index whose 3D structure is used instead (control)."""
    pitem = dimer_items(dimers, protein, esm_dir)
    out = []
    for s in range(0, len(hp_idx), bs):
        items = []
        for i in hp_idx[s:s + bs]:
            r = hairpin_item(hp, i)
            if shuffle_structure is not None:     # keep sequence and pairing of hairpin i, swap in the coordinates of another hairpin
                j = shuffle_structure[i]; q = hairpin_item(hp, j)
                n = min(len(r["nt"]), len(q["nt"]))
                r["r_pos"], r["r_vec"] = q["r_pos"][:n], q["r_vec"][:n]
                r = {**r, "nt": r["nt"][:n], "bp": r["bp"][:n], "r_resnum": r["r_resnum"][:n]}
            items.append({**pitem, **r, "dmin": None})
        b = DS.collate(items, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg, _, hr = net(b, return_emb=True)
            lg = lg.float().cpu().numpy(); hr = hr.float().cpu().numpy()
        for k, x in enumerate(items):
            m = lg[k, :len(x["aa"]), :len(x["nt"])].astype(np.float16)
            out.append((m, hr[k, :len(x["nt"])].astype(np.float16)) if with_emb else m)
    return out


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x.astype(np.float32)))


def map_features(L, regions, interface_mask):
    """L: [Np,Nr,2] logits; regions [Nr] int; interface_mask [Np] bool (crystal interface residues of the protein)."""
    p, q = _sig(L[..., 0]), _sig(L[..., 1])
    m6, m45 = p.sum(0), q.sum(0)                        # per-nucleotide contact mass
    flat = np.sort(p.ravel())[::-1]
    pi = p[interface_mask] if interface_mask.any() else p
    fi = np.sort(pi.ravel())[::-1]
    f = [p.sum(), q.sum(), p.max(), q.max(), flat[:10].mean(), flat[:30].mean(), (m6 > 0.5).sum(), (m6 > 0.5).mean(),
         pi.sum(), fi[:10].mean(), fi[:30].mean(), m6.max(), m6.std(), np.log(p.sum() + 1e-3)]
    for r in range(6):
        sel = regions == r
        f += [m6[sel].sum() if sel.any() else 0.0, m6[sel].mean() if sel.any() else 0.0]
    pr = m6 / max(m6.sum(), 1e-6)
    f.append(float(-(pr * np.log(pr + 1e-9)).sum()))
    return np.array(f, np.float32)


FEATURE_NAMES = (["tot6", "tot45", "max6", "max45", "top10", "top30", "n_nt_contact", "frac_nt_contact", "tot6_iface", "top10_iface",
                  "top30_iface", "ntmass_max", "ntmass_std", "log_tot6"]
                 + [f"{r}_{k}" for r in REGIONS for k in ("sum", "mean")] + ["mass_entropy"])

import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from common import *
import core

DEV = torch.device("cuda")
RUN = MODEL / "GNN/protein_conditioned/rel_bbbp_id_head_big_rg_rank"
PROTI = {"PP7": 0, "MS2": 1, "Qb": 2}


def regions(st):
    n = len(st)
    lab = ["5' overhang"] * n
    a, b = st.find("("), st.rfind(")")
    last_open, first_close = st.rfind("("), st.find(")")
    pairs, stack = [], []
    for i, c in enumerate(st):
        if c == "(":
            stack.append(i)
        elif c == ")":
            pairs.append((stack.pop(), i))
    bul = [i for i in range(a, b + 1) if st[i] == "." and not (last_open < i < first_close)]
    for i in range(n):
        if i > b:
            lab[i] = "3' overhang"
        elif i < a:
            lab[i] = "5' overhang"
        elif last_open < i < first_close:
            lab[i] = "hairpin loop"
        elif st[i] == ".":
            lab[i] = "bulge/internal loop"
    for i, j in pairs:
        if not bul:
            r = "stem (no bulge)"
        elif any(i < k < j for k in bul):
            r = "outer stem (closes bulge)"
        else:
            r = "inner stem (loop side)"
        lab[i] = r
        lab[j] = r
    return lab, pairs


REGIONS = ["5' overhang", "outer stem (closes bulge)", "stem (no bulge)", "bulge/internal loop", "inner stem (loop side)", "hairpin loop", "3' overhang"]


def load_model(seed):
    rd = RUN / f"B_seed{seed}"
    cfg = yaml.safe_load(open(rd / "config.yaml"))
    m = core.build_model(cfg).to(DEV)
    m.load_state_dict(torch.load(rd / "best.pt", map_location=DEV))
    m.eval()
    st = json.load(open(rd / "results" / "metrics.json"))["dist_stats"]["all"]
    return m, (st["mean"], st["std"])


def setup(tr):
    d, T = core.get_tensors()
    sc = T["scal"]
    T["scal_n"] = (sc - sc[tr].mean(0)) / (sc[tr].std(0) + 1e-6)
    return d, T


@torch.no_grad()
def run(model, b, bs=1024):
    out = []
    for i in range(0, b["seq"].shape[0], bs):
        sub = {k: (v[i:i + bs] if (hasattr(v, "shape") and v.shape[0] == b["seq"].shape[0]) else v) for k, v in b.items()}
        out.append(model(sub).float().cpu())
    return torch.cat(out).numpy()

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

OMNI_REPO = "/home/ec2-user/SageMaker/cml_work/work/dl_coral_repo/OmniBioTE_dl/OmniBioTE"
WEIGHTS = "/home/ec2-user/SageMaker/cml_work/work/omni_w/omnibinder-XL.pt"
HERE = Path(__file__).resolve().parent
OMNI_DIR = HERE.parent
MODEL_DIR = OMNI_DIR.parent
sys.path.insert(0, OMNI_REPO + "/src")
sys.path.insert(0, str(MODEL_DIR.parent))
sys.path.insert(0, str(MODEL_DIR))

from OmniTokenizer import OmniTokenizer
from COMMON import data, metrics, registry, s3util

CACHE = OMNI_DIR / "cache"
N_LAYER = 24
D = 3072


def load_model(dtype=torch.bfloat16, device="cuda"):
    m = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
    for p in m.parameters():
        p.data = p.data.to(dtype)
    return m.to(device).eval()


def build_tokens():
    tok = OmniTokenizer(tokenizer_dir=OMNI_REPO + "/tokenizers", single_char=False)
    d = data.load_table()
    prot = data.load_proteins()
    pids = {k: tok.Encode(f"<protein>{v}<EOS>", seq_type="prot") for k, v in prot.items()}
    rids = [tok.Encode(f"<RNA>{s.replace('U', 'T')}<EOS>", seq_type="nuc") for s in d["seq"]]
    seqs = [pids[r] + n for r, n in zip(d["rbp"], rids)]
    lp = np.array([len(pids[r]) for r in d["rbp"]])
    ln = np.array([len(n) for n in rids])
    return d, seqs, lp, ln


def collate(seqs, lp, ln, idx, device="cuda"):
    T = max(len(seqs[i]) for i in idx)
    ids = torch.zeros(len(idx), T, dtype=torch.long)
    mask = torch.zeros(len(idx), T, dtype=torch.bool)
    for j, i in enumerate(idx):
        ids[j, : len(seqs[i])] = torch.tensor(seqs[i])
        mask[j, : len(seqs[i])] = True
    pos = torch.arange(T)[None]
    a = torch.tensor(lp[idx])[:, None]
    b = torch.tensor(ln[idx])[:, None]
    pm = (pos < a)
    rm = (pos >= a) & (pos < a + b)
    return ids.to(device), mask.to(device), pm.to(device), rm.to(device)


def embed(enc, ids):
    return enc.transformer.drop(enc.transformer.wte(ids))


def pool(h, mask, pm, rm, kind):
    h = h.float()
    if kind == "first":
        return h[:, 0]
    w = (pm if kind == "prot" else rm).float().unsqueeze(-1)
    return (h * w).sum(1) / w.sum(1)


def setup_logger(path):
    f = open(path, "a")

    def log(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        f.write(s + "\n")
        f.flush()

    return log

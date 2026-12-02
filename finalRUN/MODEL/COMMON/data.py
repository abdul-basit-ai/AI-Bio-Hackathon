import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "rawdata"
MANIFESTS = ROOT / "Splitdata" / "v1" / "manifests"
PROTEINS = ["PP7", "MS2", "Qb"]
PROTOCOLS = {
    "B": "B_rna_neighbourhood.csv",
    "A": "A_rna_site.csv",
    "D_PP7": "D_dual_cold_PP7.csv",
    "D_MS2": "D_dual_cold_MS2.csv",
    "D_Qb": "D_dual_cold_Qb.csv",
    "C_PP7": "C_lopo_PP7.csv",
    "C_MS2": "C_lopo_MS2.csv",
    "C_Qb": "C_lopo_Qb.csv",
    "E": "E_wt_distance.csv",
}
NT = "ACGU"
NT_IDX = {c: i for i, c in enumerate(NT)}
MAXLEN = 27


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_table():
    d = pd.read_csv(RAW / "interactions.csv")
    d["row_id"] = np.arange(len(d))
    d["seq"] = d["aptamer_rna"]
    d["struct"] = d["structure"]
    return d


def load_proteins():
    p = pd.read_csv(RAW / "RBPs.csv")
    out = {}
    for _, r in p.iterrows():
        out[r["name"]] = r["aa_seq"]
    return out


def load_split(key):
    m = pd.read_csv(MANIFESTS / PROTOCOLS[key])
    parts = {}
    for name in ["train", "val", "test"]:
        parts[name] = m.loc[m["partition"] == name, "row_id"].to_numpy()
    return parts


def split_fingerprint(key):
    return {"manifest": PROTOCOLS[key], "sha256": file_sha(MANIFESTS / PROTOCOLS[key]), "version": "v1"}


def train_val(key):
    parts = load_split(key)
    return parts["train"], parts["val"]


def onehot(seq):
    x = np.zeros((MAXLEN, 4), dtype=np.float32)
    for i, c in enumerate(seq):
        x[i, NT_IDX[c]] = 1.0
    return x


def struct_ids(st):
    x = np.zeros(MAXLEN, dtype=np.int64)
    for i, c in enumerate(st):
        x[i] = 1 if c == "(" else 2 if c == ")" else 3
    return x


def seq_ids(seq):
    x = np.zeros(MAXLEN, dtype=np.int64)
    for i, c in enumerate(seq):
        x[i] = NT_IDX[c] + 1
    return x


def is_assay_protein_allowed(key, protein):
    return True

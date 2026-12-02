import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import cdist
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "rawdata"
SPLITDATA = ROOT / "Splitdata"
VERSION = "v1"
SEED = 42
PROTEINS = ["PP7", "MS2", "Qb"]
PARTS = ["train", "val", "test"]
TARGET = {"train": 0.70, "val": 0.15, "test": 0.15}
UNIT_MAX_EDIT = 1
SEPARATION_MIN_EDIT = 3
FAMILY_WT_COLUMN = {"pp7": "edit_dist_pp7", "ms2": "edit_dist_ms2", "qb": "edit_dist_qb"}


def out_dir(version=VERSION, base=None):
    return Path(base or SPLITDATA) / version


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprints():
    return {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size} for p in sorted(RAW.glob("*.csv"))}


def load_rows():
    d = pd.read_csv(RAW / "interactions.csv", dtype={"suffix": str, "replicate_group": str}, keep_default_na=False)
    d["mfe"] = d["mfe"].astype(float)
    d.insert(0, "row_id", np.arange(len(d)))
    d["family"] = d["design_class"].str.split("_").str[0].str.lower()
    return d


def sequence_table(rows):
    seqs = np.array(sorted(rows["aptamer_rna"].unique()))
    s = pd.DataFrame({"aptamer_rna": seqs})
    s["sequence_id"] = [f"S{i:05d}" for i in range(len(s))]
    g = rows.groupby("aptamer_rna")
    fam = g["family"].agg(lambda x: x.value_counts().sort_index().idxmax())
    s["family"] = s["aptamer_rna"].map(fam)
    s["n_families"] = s["aptamer_rna"].map(g["family"].nunique())
    s["length"] = s["aptamer_rna"].str.len()
    s["gc"] = s["aptamer_rna"].map(lambda x: (x.count("G") + x.count("C")) / len(x))
    first = g.first()
    for c in ["structure", "mfe", "edit_dist_pp7", "edit_dist_ms2", "edit_dist_qb"]:
        s[c] = s["aptamer_rna"].map(first[c])
    s["min_wt_dist"] = s[["edit_dist_pp7", "edit_dist_ms2", "edit_dist_qb"]].min(axis=1)
    s["parent_wt_dist"] = s["min_wt_dist"]
    for fam, col in FAMILY_WT_COLUMN.items():
        m = s["family"] == fam
        s.loc[m, "parent_wt_dist"] = s.loc[m, col]
    prot = g["rbp"].agg(lambda x: "+".join(p for p in PROTEINS if p in set(x)))
    s["proteins_measured"] = s["aptamer_rna"].map(prot)
    s["n_proteins"] = s["proteins_measured"].str.count(r"\+") + 1
    s["n_rows"] = s["aptamer_rna"].map(g.size())
    s["has_replicate"] = s["aptamer_rna"].map(g["replicate_group"].agg(lambda x: (x != "").any()))
    return s


def distance_matrix(seqs):
    return cdist(list(seqs), list(seqs), scorer=Levenshtein.distance, dtype=np.uint8, workers=-1)


def close_pairs(D, max_edit):
    i, j = np.nonzero(np.triu(D <= max_edit, k=1))
    return i, j, D[i, j]


def components(n, i, j):
    A = sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)).tocsr()
    return connected_components(A, directed=False)[1]


def nearest_distance(D, query_mask, ref_mask):
    if not query_mask.any() or not ref_mask.any():
        return np.full(int(query_mask.sum()), np.nan)
    sub = D[np.ix_(query_mask, ref_mask)].astype(np.int16)
    return sub.min(axis=1)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def read_json(path):
    return json.loads(Path(path).read_text())

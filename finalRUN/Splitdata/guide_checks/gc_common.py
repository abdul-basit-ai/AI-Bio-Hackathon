import os
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import cdist

ROOT = Path(os.environ.get("FINALRUN", "/home/ec2-user/SageMaker/finalRUN"))
V1 = ROOT / "Splitdata" / "v1"
RAW = ROOT / "rawdata"
PROTEINS = ["PP7", "MS2", "Qb"]
PARTS = ["train", "val", "test", "excluded"]
MANIFESTS = ["A_rna_site", "B_rna_neighbourhood", "C_lopo_PP7", "C_lopo_MS2", "C_lopo_Qb",
             "D_dual_cold_PP7", "D_dual_cold_MS2", "D_dual_cold_Qb", "E_wt_distance"]


def load_manifest(name):
    return pd.read_csv(V1 / "manifests" / f"{name}.csv", keep_default_na=False, dtype={"replicate_group": str})


def load_seqs():
    return pd.read_csv(V1 / "sequence_table.csv", keep_default_na=False)


def load_raw():
    d = pd.read_csv(RAW / "interactions.csv", dtype={"suffix": str, "replicate_group": str}, keep_default_na=False)
    d.insert(0, "row_id", np.arange(len(d)))
    return d


def dist_matrix(seqs):
    s = list(seqs)
    return cdist(s, s, scorer=Levenshtein.distance, dtype=np.uint8, workers=2)


def py_lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]

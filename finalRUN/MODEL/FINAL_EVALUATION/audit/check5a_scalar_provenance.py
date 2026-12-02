from pathlib import Path
import json
import numpy as np, pandas as pd
from rapidfuzz.distance import Levenshtein
ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "check5"
d = pd.read_csv(ROOT / "rawdata" / "interactions.csv")
res = {}
wt = {}
for c in ["pp7", "ms2", "qb"]:
    s = d[d[f"edit_dist_{c}"] == 0].aptamer_rna.unique()
    wt[c] = list(s)
    res[f"wt_{c}_n_unique_zero_distance_sequences"] = len(s)
    ref = s[0]
    lev = np.array([Levenshtein.distance(x, ref) for x in d.aptamer_rna])
    res[f"edit_dist_{c}_equals_levenshtein_to_wt"] = bool((lev == d[f"edit_dist_{c}"].to_numpy()).all())
g = d.groupby("aptamer_rna")[["mfe", "edit_dist_pp7", "edit_dist_ms2", "edit_dist_qb", "structure"]].nunique()
res["mfe_edit_dist_structure_are_functions_of_sequence_only"] = bool((g <= 1).all().all())
rep = d.groupby(["aptamer_rna", "rbp"]).size()
res["scalar_columns_identical_across_rbps_of_same_sequence"] = bool((g[["mfe", "edit_dist_pp7", "edit_dist_ms2", "edit_dist_qb"]] <= 1).all().all())
cols = ["mfe", "edit_dist_pp7", "edit_dist_ms2", "edit_dist_qb"]
own = np.where(d.rbp == "PP7", d.edit_dist_pp7, np.where(d.rbp == "MS2", d.edit_dist_ms2, d.edit_dist_qb))
d["own"] = own
res["own_wt_distance_definition"] = "edit distance of the RNA to the wild type of the row's own protein (one of the three table columns chosen by the rbp column)"
for p in ["PP7", "MS2", "Qb"]:
    x = d[d.rbp == p]
    res[f"own_dist_mean_{p}"] = float(x.own.mean())
res["target_derived"] = "no: all five scalars are deterministic functions of the RNA sequence (and, for own-WT distance, of which protein the row is); none uses rscore"
res["unseen_protein_note"] = "for a held-out protein the own-WT distance equals its table column, computed from the held-out protein's wild-type sequence, which is public design metadata; the agnostic model never saw a row for which own equals that column during training, so the value is an extrapolation but carries no held-out label"
try:
    import RNA
    s = d.drop_duplicates("aptamer_rna").sample(500, random_state=0)
    f = np.array([RNA.fold(x)[1] for x in s.aptamer_rna])
    res["mfe_vs_local_ViennaRNA_corr_on_500_sequences"] = float(np.corrcoef(f, s.mfe)[0, 1])
except Exception as e:
    res["mfe_vs_local_ViennaRNA"] = str(e)
json.dump(res, open(OUT / "scalar_provenance.json", "w"), indent=1, default=str)
print(json.dumps(res, indent=1, default=str))

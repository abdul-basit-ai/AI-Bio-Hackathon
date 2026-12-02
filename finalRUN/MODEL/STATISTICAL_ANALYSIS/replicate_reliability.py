import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from COMMON import data

N_BOOT = 2000
N_RANDOM_PAIR = 200
rng = np.random.default_rng(2026)

d = data.load_table()[["row_id", "aptamer_rna", "rbp", "replicate_group", "rscore", "variant_id"]]
key = d.groupby(["aptamer_rna", "rbp"]).ngroup()
d["grp"] = key
sizes = d.groupby("grp").size()
rep = d[d["grp"].isin(sizes[sizes > 1].index)].copy()
rep = rep.sort_values(["grp", "row_id"])
consistent = bool(set(rep["replicate_group"].dropna().unique()) and rep["replicate_group"].notna().all()
                  and rep.groupby("grp")["replicate_group"].nunique().max() == 1
                  and rep["replicate_group"].nunique() == rep["grp"].nunique())
members = {g: s["rscore"].to_numpy() for g, s in rep.groupby("grp")}
prot_of = {g: s["rbp"].iloc[0] for g, s in rep.groupby("grp")}
gids = np.array(sorted(members))


def rho(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(spearmanr(a, b)[0])


def pairs_single(gl, r):
    x, y = [], []
    for g in gl:
        v = members[g]
        i, j = r.choice(len(v), 2, replace=False)
        x.append(v[i])
        y.append(v[j])
    return x, y


def pairs_first_two(gl, r=None):
    return [members[g][0] for g in gl], [members[g][1] for g in gl]


def pairs_all(gl, r=None):
    x, y = [], []
    for g in gl:
        for i, j in itertools.combinations(range(len(members[g])), 2):
            x += [members[g][i], members[g][j]]
            y += [members[g][j], members[g][i]]
    return x, y


def pairs_loo(gl, r=None):
    x, y = [], []
    for g in gl:
        v = members[g]
        s = v.sum()
        for i in range(len(v)):
            x.append(v[i])
            y.append((s - v[i]) / (len(v) - 1))
    return x, y


METHODS = {
    "first_two_measurements": (pairs_first_two, False),
    "random_single_pair": (pairs_single, True),
    "all_within_group_pairs": (pairs_all, False),
    "group_mean_leave_one_out": (pairs_loo, False),
}


def estimate(gl, fn, stochastic, r):
    if not stochastic:
        return rho(*fn(gl, r))
    return float(np.nanmean([rho(*fn(gl, r)) for _ in range(N_RANDOM_PAIR)]))


def run(gl, label):
    out = []
    gl = np.asarray(gl)
    for mname, (fn, stoch) in METHODS.items():
        est = estimate(gl, fn, stoch, np.random.default_rng(1))
        r = np.random.default_rng(7)
        bs = []
        for _ in range(N_BOOT):
            pick = gl[r.integers(0, len(gl), len(gl))]
            bs.append(rho(*fn(pick, r)) if not stoch else rho(*fn(pick, r)))
        bs = np.array(bs)
        bs = bs[~np.isnan(bs)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        nm = int(sum(len(members[g]) for g in gl))
        out.append({"subset": label, "method": mname, "n_groups": len(gl), "n_measurements": nm,
                    "n_groups_size2": int(sum(len(members[g]) == 2 for g in gl)), "n_groups_size_gt2": int(sum(len(members[g]) > 2 for g in gl)),
                    "spearman": est, "ci_lo": lo, "ci_hi": hi, "boot_sd": float(np.std(bs, ddof=1))})
    return out


rows = []
rows += run(gids, "all")
for p in ["PP7", "MS2", "Qb"]:
    rows += run([g for g in gids if prot_of[g] == p], p)
rows += run([g for g in gids if len(members[g]) == 2], "size2_only")
rows += run([g for g in gids if len(members[g]) > 2], "size_gt2_only")
res = pd.DataFrame(rows)

macro = []
for mname in METHODS:
    v = res[(res["method"] == mname) & res["subset"].isin(["PP7", "MS2", "Qb"])]["spearman"].mean()
    macro.append({"subset": "macro_over_proteins", "method": mname, "spearman": v})
res = pd.concat([res, pd.DataFrame(macro)], ignore_index=True)

summary = pd.DataFrame({
    "n_groups": [len(gids)], "n_measurements": [int(sum(len(members[g]) for g in gids))],
    "size_distribution": [str(pd.Series([len(members[g]) for g in gids]).value_counts().sort_index().to_dict())],
    "replicate_group_column_identical_to_aptamer_rna_rbp_grouping": [consistent],
    "n_rows_total": [len(d)],
})
(HERE / "results").mkdir(exist_ok=True)
res.to_csv(HERE / "results" / "replicate_reliability.csv", index=False)
summary.to_csv(HERE / "results" / "replicate_reliability_groups.csv", index=False)
pd.set_option("display.width", 220)
print(summary.to_string(index=False))
print(res.round(3).to_string(index=False))

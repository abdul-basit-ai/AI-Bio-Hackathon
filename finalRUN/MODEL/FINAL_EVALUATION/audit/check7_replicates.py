import itertools, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr, pearsonr
ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "check7"
d = pd.read_csv(ROOT / "rawdata" / "interactions.csv", keep_default_na=False)
d["rscore"] = pd.to_numeric(d.rscore)
d["row_id"] = np.arange(len(d))
g = d.groupby(["aptamer_rna", "rbp"])
sz = g.size()
multi = sz[sz >= 2]
rg = d[d.replicate_group != ""]
rgs = rg.groupby("replicate_group").size()
info = {"groups_by_sequence_protein_ge2": int(len(multi)), "measurements_in_those_groups": int(multi.sum()), "group_size_distribution": multi.value_counts().sort_index().to_dict(),
        "groups_by_replicate_group_column": int(len(rgs)), "measurements_with_replicate_group": int(rgs.sum()),
        "same_set_of_groups": bool(set(multi.index) == set(map(tuple, rg.groupby("replicate_group")[["aptamer_rna", "rbp"]].first().to_numpy().tolist()))),
        "distinct_sequences": int(multi.index.get_level_values(0).nunique())}
groups = []
for (s, p), sub in g:
    if len(sub) >= 2:
        groups.append({"seq": s, "rbp": p, "y": sub.rscore.to_numpy()})

def pairs_first_two(gr):
    return np.array([[x["y"][0], x["y"][1]] for x in gr])

def pairs_all(gr):
    out = []
    for x in gr:
        for a, b in itertools.combinations(range(len(x["y"])), 2):
            out.append([x["y"][a], x["y"][b]])
            out.append([x["y"][b], x["y"][a]])
    return np.array(out)

def pairs_each_vs_mean_others(gr):
    out = []
    for x in gr:
        y = x["y"]
        for i in range(len(y)):
            out.append([y[i], np.delete(y, i).mean()])
    return np.array(out)

def sp(a):
    return float(spearmanr(a[:, 0], a[:, 1])[0]) if len(a) >= 3 else float("nan")

rng = np.random.default_rng(0)
rows = []
for prot in ["ALL", "PP7", "MS2", "Qb"]:
    gr = [x for x in groups if prot == "ALL" or x["rbp"] == prot]
    r = {"protein": prot, "n_groups": len(gr), "n_measurements": int(sum(len(x["y"]) for x in gr)), "n_groups_gt2": int(sum(len(x["y"]) > 2 for x in gr)), "n_distinct_sequences": len({x["seq"] for x in gr})}
    for nm, fn in [("first_two", pairs_first_two), ("all_pairs_symmetrised", pairs_all), ("each_vs_mean_of_others", pairs_each_vs_mean_others)]:
        r[f"spearman_{nm}"] = sp(fn(gr))
        bs = []
        for _ in range(2000):
            pick = rng.integers(0, len(gr), len(gr))
            bs.append(sp(fn([gr[i] for i in pick])))
        bs = np.array(bs)
        r[f"{nm}_ci_lo"] = float(np.nanpercentile(bs, 2.5))
        r[f"{nm}_ci_hi"] = float(np.nanpercentile(bs, 97.5))
    a = pairs_first_two(gr)
    r["pearson_first_two"] = float(pearsonr(a[:, 0], a[:, 1])[0]) if len(a) >= 3 else float("nan")
    r["median_abs_diff_first_two"] = float(np.median(np.abs(a[:, 0] - a[:, 1])))
    r["rscore_sd_all_rows_of_protein"] = float(d.rscore.std() if prot == "ALL" else d[d.rbp == prot].rscore.std())
    r["sd_of_group_means"] = float(np.std([x["y"].mean() for x in gr]))
    rows.append(r)
R = pd.DataFrame(rows)
R.to_csv(OUT / "replicate_agreement.csv", index=False)
json.dump(info, open(OUT / "replicate_group_info.json", "w"), indent=1)
print(json.dumps(info, indent=1))
pd.set_option("display.width", 250, "display.max_columns", 40)
print(R.T)

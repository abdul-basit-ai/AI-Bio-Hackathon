import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MODEL = HERE.parent
sys.path.insert(0, str(MODEL / "STATISTICAL_ANALYSIS"))
sys.path.insert(0, str(MODEL))
import paired_bootstrap as pb

SEEDS = [42, 123, 2026, 7, 11]
RES = HERE / "results"
RES.mkdir(exist_ok=True)
PROTS = ["PP7", "MS2", "Qb"]
V1, V2, SH = "v1twin", "tmplv2", "shuf_tmplv2"


def pth(name, split, seed):
    return HERE / "runs" / name / f"{split}_seed{seed}" / "predictions_val.csv"


def files(name, split, seeds):
    return {str(s): str(pth(name, split, s)) for s in seeds}


def stack_proxy(name, seeds):
    out = {}
    d = RES / "stacked" / name
    d.mkdir(parents=True, exist_ok=True)
    for s in seeds:
        parts = [pd.read_csv(pth(name, f"Bproxy_{p}", s)) for p in PROTS]
        x = pd.concat(parts, ignore_index=True)
        f = d / f"seed{s}.csv"
        x.to_csv(f, index=False)
        out[str(s)] = str(f)
    return out


def verdict(lo, hi, diff, seed_diffs):
    if not (lo > 0 or hi < 0):
        return "not supported"
    sd = np.array(seed_diffs)
    agree = (sd > 0).all() if diff > 0 else (sd < 0).all()
    side = "" if diff > 0 else " (v2 worse)"
    return ("supported" if agree else "suggestive") + side


def per_seed(long, metric):
    g = long[(long.metric == metric) & (~long.level.isin(["ensemble", "seedmean"]))]
    return g.set_index("level")[["A", "B", "diff"]]


def summarize(setting, fa, fb, split, label_a, label_b, nb=2000, metrics_main=("macro_spearman",), within=()):
    long, summ = pb.compare(fa, fb, split, "val", "cluster_id", nb, 0, "seeds", False, False, bool(within))
    long.insert(0, "setting", setting)
    long.to_csv(RES / f"long_{setting}_{label_a}_vs_{label_b}.csv", index=False)
    rows = []
    sm = summ.set_index("metric")
    for m in list(metrics_main) + [x for x in ["pooled_spearman", "pearson", "r2", "rmse", "mae"] if x in sm.index and not np.isnan(sm.loc[x, "diff_ens"])] + list(within):
        r = sm.loc[m]
        ps = per_seed(long, m)
        v = verdict(r.ens_ci_lo, r.ens_ci_hi, r.diff_ens, ps["diff"].to_numpy()) if m in metrics_main or m in within else ""
        rows.append({"setting": setting, "A": label_a, "B": label_b, "metric": m, "A_ens": r.A_ens, "B_ens": r.B_ens, "diff_ens": r.diff_ens,
                     "ci_lo": r.ens_ci_lo, "ci_hi": r.ens_ci_hi, "A_seedmean": r.A_seed_mean, "B_seedmean": r.B_seed_mean,
                     "seed_diff_mean": r.seed_diff_mean, "seed_diff_sd": r.seed_diff_sd, "n_seeds_pos": r.n_seeds_diff_positive,
                     "n_seeds": r.n_seed_pairs, "per_seed_A": ";".join(f"{x:.4f}" for x in ps["A"]), "per_seed_B": ";".join(f"{x:.4f}" for x in ps["B"]),
                     "per_seed_diff": ";".join(f"{x:.4f}" for x in ps["diff"]), "seedmean_ci_lo": r.seedmean_ci_lo, "seedmean_ci_hi": r.seedmean_ci_hi,
                     "verdict": v, "n_rows": int(long.n_rows.iloc[0]), "n_groups": int(long.n_groups.iloc[0])})
    return rows


def main():
    seeds = SEEDS
    allrows = []
    for nm, (a, b) in {"v2_vs_v1": (V2, V1), "v2_vs_shuf": (V2, SH), "shuf_vs_v1": (SH, V1)}.items():
        for ss, tag in [(seeds, "5seeds"), (seeds[:3], "3seeds")]:
            if nm != "v2_vs_v1" and tag == "3seeds":
                continue
            allrows += summarize(f"B_id_{tag}", files(f"sage_big_rg_scal_{a}", "B", ss), files(f"sage_big_rg_scal_{b}", "B", ss), "B", nm.split("_vs_")[0], nm.split("_vs_")[1], within=[f"within_{p}_spearman" for p in PROTS])
    prox = {v: stack_proxy(f"agnostic_scal_{v}", seeds) for v in [V1, V2, SH]}
    for nm, (a, b) in {"v2_vs_v1": (V2, V1), "v2_vs_shuf": (V2, SH), "shuf_vs_v1": (SH, V1)}.items():
        allrows += summarize("Bproxy_unseen_5seeds", prox[a], prox[b], "B", nm.split("_vs_")[0], nm.split("_vs_")[1],
                             metrics_main=("macro_spearman",), within=[f"within_{p}_spearman" for p in PROTS])
    allrows += summarize("Bproxy_unseen_3seeds", {k: v for k, v in prox[V2].items() if int(k) in seeds[:3]}, {k: v for k, v in prox[V1].items() if int(k) in seeds[:3]}, "B", "v2", "v1",
                         within=[f"within_{p}_spearman" for p in PROTS])
    for sp in ["A", "E"]:
        allrows += summarize(f"{sp}_id", files(f"sage_big_rg_scal_{V2}", sp, seeds), files(f"sage_big_rg_scal_{V1}", sp, seeds), sp, "v2", "v1")
    for sp in ["D_PP7", "D_MS2", "D_Qb", "C_PP7", "C_MS2", "C_Qb"]:
        allrows += summarize(f"{sp}_agnostic", files(f"agnostic_cd_{V2}", sp, seeds), files(f"agnostic_cd_{V1}", sp, seeds), sp, "v2", "v1")
        allrows += summarize(f"{sp}_agnostic", files(f"agnostic_cd_{V2}", sp, seeds), files(f"agnostic_cd_{SH}", sp, seeds), sp, "v2", "shuf")
        allrows += summarize(f"{sp}_agnostic", files(f"agnostic_cd_{SH}", sp, seeds), files(f"agnostic_cd_{V1}", sp, seeds), sp, "shuf", "v1")
    df = pd.DataFrame(allrows)
    df.to_csv(RES / "summary_all.csv", index=False)
    print(df[df.metric.isin(["macro_spearman"]) | df.metric.str.startswith("within_")][["setting", "A", "B", "metric", "A_ens", "B_ens", "diff_ens", "ci_lo", "ci_hi", "n_seeds_pos", "verdict"]].round(4).to_string())


if __name__ == "__main__":
    main()

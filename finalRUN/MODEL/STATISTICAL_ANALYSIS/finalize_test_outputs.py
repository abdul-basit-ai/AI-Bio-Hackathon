from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "RESULTS"
R = HERE / "results_test"


def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for rank, i in zip(range(n, 0, -1), order[::-1]):
        prev = min(prev, p[i] * n / rank)
        q[i] = prev
    return q


def main():
    d = pd.read_csv(R / "test_comparisons_all.csv")
    prim = (d["group"] == "cluster_id") & (d["metric"] == "macro_spearman")
    n_primary = int(prim.sum())
    d["bh_q_primary"] = np.nan
    d.loc[prim, "bh_q_primary"] = bh(d.loc[prim, "boot_p_two_sided"].to_numpy())
    d["n_primary_tests"] = n_primary
    d["bonferroni_alpha"] = 0.05 / n_primary
    d["bonferroni_note"] = "bootstrap p resolution is 2/(n_boot+1); p at the floor means p<=0.001, Bonferroni alpha is below the floor"
    d["is_primary_metric"] = d["metric"] == "macro_spearman"
    cols = ["comparison_id", "split", "heldout_protein", "metric", "model_A", "model_B", "A_value", "B_value", "diff", "ci_lo", "ci_hi", "includes_zero",
            "ci_level", "seedmean_ci_lo", "seedmean_ci_hi", "seed_mean", "seed_sd", "n_seeds_positive", "n_seeds", "per_seed_diffs", "favours", "verdict",
            "boot_p_two_sided", "bh_q_primary", "n_primary_tests", "bonferroni_alpha", "is_primary_metric", "group", "n_boot", "n_rows", "n_groups", "matched_unmatched", "notes", "bonferroni_note"]
    d[cols].to_csv(RES / "statistical_uncertainty.csv", index=False)
    pd.read_csv(R / "model_ci_test_cluster_id.csv").to_csv(RES / "statistical_model_ci_test.csv", index=False)
    pd.read_csv(R / "val_test_gap.csv").to_csv(RES / "val_test_gap.csv", index=False)
    print(n_primary, len(d))
    p = d[prim]
    print(p["verdict"].value_counts().to_string())
    print("BH q<0.05:", int((p["bh_q_primary"] < 0.05).sum()), "of", n_primary)
    print(p[(p["verdict"] != "not supported") & (p["bh_q_primary"] >= 0.05)][["comparison_id", "split", "bh_q_primary"]])


main()

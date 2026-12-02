from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
df = pd.read_csv(HERE / "results" / "summary_all.csv")
out = []


def f(x, n=4):
    return "" if pd.isna(x) else f"{x:.{n}f}"


def reorder(v, n):
    p = v.split(";")
    if len(p) == 5:
        return ";".join(p[i] for i in [3, 1, 2, 4, 0])
    if len(p) == 3:
        return ";".join(p[i] for i in [2, 0, 1])
    return v


def sgn(x):
    return "" if pd.isna(x) else f"{x:+.4f}"


def main_table(settings, title):
    out.append(f"\n### {title}\n")
    out.append("| setting | A vs B | metric | A (seed-avg) | B (seed-avg) | diff | 95% CI | per-seed A | per-seed B | per-seed diff | seeds A>B | verdict |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for s in settings:
        g = df[(df.setting == s) & ((df.metric == "macro_spearman") | df.metric.str.startswith("within_"))]
        for _, r in g.iterrows():
            out.append(f"| {s} | {r.A} vs {r.B} | {r.metric} | {f(r.A_ens)} | {f(r.B_ens)} | {sgn(r.diff_ens)} | {f(r.ci_lo)} to {f(r.ci_hi)} | {reorder(r.per_seed_A, 0)} | {reorder(r.per_seed_B, 0)} | {reorder(r.per_seed_diff, 0)} | {int(r.n_seeds_pos)}/{int(r.n_seeds)} | {r.verdict} |")


def pooled_table(settings, title):
    out.append(f"\n### {title}\n")
    out.append("| setting | metric | v2 (seed-avg) | v1 (seed-avg) | diff | 95% CI |")
    out.append("|---|---|---|---|---|---|")
    for s in settings:
        g = df[(df.setting == s) & (df.A == "v2") & (df.B == "v1") & df.metric.isin(["pooled_spearman", "pearson", "r2", "rmse", "mae"])]
        for _, r in g.iterrows():
            out.append(f"| {s} | {r.metric} | {f(r.A_ens)} | {f(r.B_ens)} | {sgn(r.diff_ens)} | {f(r.ci_lo)} to {f(r.ci_hi)} |")


main_table(["B_id_5seeds", "B_id_3seeds"], "Split B, id-embedding GNN (v2 vs v1 twin, then controls)")
pooled_table(["B_id_5seeds", "A_id", "E_id", "D_PP7_agnostic", "D_MS2_agnostic", "D_Qb_agnostic", "C_PP7_agnostic", "C_MS2_agnostic", "C_Qb_agnostic"], "Pooled metrics (v2 vs v1, seed-averaged predictions, 5 seeds)")
main_table(["Bproxy_unseen_5seeds", "Bproxy_unseen_3seeds"], "Unseen-protein stand-in on B (agnostic GNN)")
main_table(["A_id", "E_id", "D_PP7_agnostic", "D_MS2_agnostic", "D_Qb_agnostic", "C_PP7_agnostic", "C_MS2_agnostic", "C_Qb_agnostic"], "A, E (id GNN) and D, C folds (agnostic GNN), validation, seen proteins only")
(HERE / "results" / "tables.md").write_text("\n".join(out))
print("\n".join(out))

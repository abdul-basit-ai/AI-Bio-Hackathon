import shutil
import textwrap
import numpy as np
import pandas as pd
from style import *

RES = ROOT / "MODEL/RESULTS"
INT = ROOT / "MODEL/INTERPRETABILITY"
M = pd.read_csv(RES / "final_test_metrics.csv")
CI = pd.read_csv(RES / "statistical_model_ci_test.csv")
U = pd.read_csv(RES / "statistical_uncertainty.csv")
U = U[U.group == "cluster_id"]
GAP = pd.read_csv(RES / "val_test_gap.csv")

COL = {"gnn": BLUE, "trees": ORANGE, "cnn": AQUA, "omni": VIOLET, "coral": MAGENTA, "ridge": "#8a8a8a"}
NAMES = {
    "ridge_baseline": ("Ridge, assay-only descriptors", "ridge"),
    "extra_trees_rankgauss": ("ExtraTrees, rank-gauss", "trees"),
    "cnn_ss_separate_rankgauss": ("CNN, rank-gauss", "cnn"),
    "omni_b10_rg": ("OmniBinder frozen block 10", "omni"),
    "coral_a4_rna4_cross0_rg": ("CORAL adapted (4 RNA blocks)", "coral"),
    "gnn_sage_big_rg_scal": ("Locked GNN (sage), 3-seed mean prediction", "gnn"),
    "gnn_ensemble_4arch_x3seed": ("GNN ensemble, 4 architectures x 3 seeds", "gnn"),
}
AG = {
    "gnn_agnostic_rg_unseen_pooled": ("Agnostic GNN", "gnn"),
    "extra_trees_agnostic_z": ("Agnostic ExtraTrees", "trees"),
    "cnn_ss_agnostic": ("Agnostic CNN", "cnn"),
    "omni_b10_z": ("Omni frozen (z)", "omni"),
    "coral_a4_rna4_cross0_rg": ("CORAL adapted", "coral"),
    "ridge_baseline": ("Ridge, assay-only", "ridge"),
}


def title(fig, t, sub, y=1.0):
    w = int(fig.get_figwidth() * 9.5)
    sub = textwrap.fill(sub, w)
    fig.text(0.01, y, t, fontsize=14, fontweight="bold", ha="left", va="bottom")
    fig.text(0.01, y - 0.005, sub, fontsize=9.5, color=INK2, ha="left", va="top")


def foot(fig, t, y=-0.005):
    t = textwrap.fill(t, int(fig.get_figwidth() * 9.5))
    fig.text(0.01, y, t, fontsize=9, color=INK2, ha="left", va="top")


def ci_row(model, split):
    d = CI[(CI.model == model) & (CI.split == split) & (CI.metric == "macro_spearman")]
    for lv in ("ens", "seedavg", "42"):
        r = d[d.level == lv]
        if len(r):
            return r.iloc[0], lv
    return None, None


def seed_vals(model, split):
    d = CI[(CI.model == model) & (CI.split == split) & (CI.metric == "macro_spearman") & (CI.level.isin(["42", "123", "2026"]))]
    return d.value.values


def urow(cid, split, metric="macro_spearman"):
    d = U[(U.comparison_id.str.startswith(cid)) & (U.split == split) & (U.metric == metric)]
    return d.iloc[0]


def seed_list(s):
    return [float(x.split(":")[1]) for x in s.split(";")]


def vlabel(r):
    q = r.bh_q_primary
    return f"{r.verdict}" + (f", BH q={q:.3f}" if not np.isnan(q) else "")


def fig3():
    order = ["ridge_baseline", "omni_b10_rg", "coral_a4_rna4_cross0_rg", "cnn_ss_separate_rankgauss",
             "extra_trees_rankgauss", "gnn_sage_big_rg_scal", "gnn_ensemble_4arch_x3seed"]
    fig = plt.figure(figsize=(16, 9.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.85], hspace=0.48, wspace=0.08)
    for j, sp in enumerate(["A", "B", "E"]):
        ax = fig.add_subplot(gs[0, j])
        for k, mod in enumerate(order):
            r, lv = ci_row(mod, sp)
            if r is None:
                continue
            nm, fam = NAMES[mod]
            hollow = lv == "42"
            ax.errorbar(r.value, k, xerr=[[r.value - r.ci_lo], [r.ci_hi - r.value]], fmt="D" if "ensemble_4arch" in mod else "o",
                        color=COL[fam], mfc="white" if hollow else COL[fam], ms=8, capsize=3, lw=2, mew=2)
            if lv in ("seedavg", "ens") and "ensemble" not in mod:
                sv = seed_vals(mod, sp)
                ax.scatter(sv, [k + 0.28] * len(sv), s=14, color=COL[fam], alpha=0.55, zorder=3)
            ax.text(r.ci_hi + 0.006, k, f"{r.value:.3f}", va="center", fontsize=9, color=INK)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([NAMES[m][0] for m in order] if j == 0 else [], fontsize=9.5)
        ax.invert_yaxis()
        ax.set_xlim(0.2, 0.56)
        ax.set_ylim(len(order) - 0.4, -0.6)
        ax.grid(axis="x", color=GRID)
        n = int(CI[(CI.split == sp) & (CI.model == "extra_trees_rankgauss")].n_rows.iloc[0])
        ng = int(CI[(CI.split == sp) & (CI.model == "extra_trees_rankgauss")].n_groups.iloc[0])
        ax.set_title(f"Split {sp}{' (primary)' if sp == 'B' else ''}: TEST, n={n:,} rows, {ng:,} clusters" + ("\npartly near-duplicate extrapolation (no buffer)" if sp == "E" else ""), fontsize=11, loc="left")
        ax.set_xlabel("macro per-protein Spearman, TEST")
    axd = fig.add_subplot(gs[1, :])
    folds = ["C_PP7", "C_MS2", "C_Qb", "D_PP7", "D_MS2", "D_Qb"]
    xs = np.array([0, 1, 2, 3.6, 4.6, 5.6])
    mods = list(AG)
    off = np.linspace(-0.3, 0.3, len(mods))
    for mi, mod in enumerate(mods):
        nm, fam = AG[mod]
        for fi, f in enumerate(folds):
            r, lv = ci_row(mod, f)
            if r is None:
                continue
            hollow = lv == "42"
            axd.errorbar(xs[fi] + off[mi], r.value, yerr=[[r.value - r.ci_lo], [r.ci_hi - r.value]], fmt="o", color=COL[fam],
                         mfc="white" if hollow else COL[fam], ms=7, capsize=2.5, lw=1.6, mew=1.8, label=nm if fi == 0 else None)
    axd.set_xticks(xs)
    axd.set_xticklabels([f"{f.replace('_', ' hold out ')}" for f in folds])
    axd.set_ylabel("within-held-out-protein Spearman, TEST")
    axd.set_ylim(0.15, 0.48)
    axd.grid(axis="y", color=GRID)
    axd.legend(ncol=6, frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(0.5, 1.2))
    axd.text(1, 0.165, "C: unseen protein, seen RNAs (n=7,995 to 8,542 rows per fold)", ha="center", fontsize=9, color=INK2)
    axd.text(4.6, 0.165, "D: unseen protein and neighbourhood (n=1,101 to 1,174)", ha="center", fontsize=9, color=INK2)
    title(fig, "Fig 3  Overall model comparison on the locked held-out TEST partitions",
          "Top: protein-aware models, macro per-protein Spearman, 3-seed mean prediction with 95% cluster-bootstrap CI (small dots: single seeds; hollow = single seed 42 only). "
          "Bottom: protein-agnostic models only, Spearman within the held-out protein (hollow = seed 42 only).", y=0.985)
    foot(fig, "Protocols and metrics are not interchangeable: A, B, E macro over three proteins; C, D one held-out protein per fold. Ensemble members and recipe were selected on split B validation. "
         "Source: MODEL/RESULTS/statistical_model_ci_test.csv.", y=0.04)
    save(fig, "fig03_model_comparison_test")


def fig6():
    fig = plt.figure(figsize=(16, 8.2))
    gs = fig.add_gridspec(2, 3, hspace=0.5, wspace=0.42, width_ratios=[1, 1, 0.75])
    axa = fig.add_subplot(gs[0, 0])
    axb = fig.add_subplot(gs[0, 1])
    axc = fig.add_subplot(gs[1, 0])
    axd = fig.add_subplot(gs[1, 1])
    axe = fig.add_subplot(gs[:, 2])
    xs = {"A": 0, "B": 1, "E": 2}
    for sp in ["A", "B", "E"]:
        z = M[(M.model == "gnn_rel_big_z") & (M.split == sp) & (M.partition == "test") & (M.kind == "single_seed")].set_index("seed").macro_spearman
        rg = M[(M.model == "gnn_rel_big_rankgauss") & (M.split == sp) & (M.partition == "test") & (M.kind == "single_seed")].set_index("seed").macro_spearman
        for s in z.index:
            axa.plot([xs[sp] - 0.15, xs[sp] + 0.15], [z[s], rg[s]], color=GREY, lw=1.2, zorder=1)
        axa.scatter([xs[sp] - 0.15] * len(z), z.values, s=45, facecolor="white", edgecolor=BLUE, lw=1.8, zorder=3)
        axa.scatter([xs[sp] + 0.15] * len(rg), rg.values, s=45, color=BLUE, zorder=3)
    axa.set_xticks([0, 1, 2])
    axa.set_xticklabels(["A", "B", "E"])
    axa.set_xlim(-0.6, 2.6)
    axa.set_ylabel("macro Spearman, TEST")
    axa.grid(axis="y", color=GRID)
    axa.set_title("(a) matched pairs by seed (3 seeds)", fontsize=11, loc="left")
    axa.set_ylim(0.32, 0.46)
    axa.text(-0.55, 0.455, "open = original-scale z target, filled = per-protein rank-gauss", fontsize=8.5, color=INK2, va="top")

    def diffpanel(ax, metric, ttl, xl, scale=1.0):
        labs = []
        for i, sp in enumerate(["A", "B", "E"]):
            r = urow("T1", sp, metric)
            sd = seed_list(r.per_seed_diffs)
            ax.errorbar(r["diff"], i, xerr=[[r["diff"] - r.ci_lo], [r.ci_hi - r["diff"]]], fmt="o", color=BLUE, ms=9, capsize=3, lw=2, mec="white", zorder=3)
            ax.scatter(sd, [i + 0.25] * len(sd), s=14, color=BLUE, alpha=0.5, zorder=3)
            labs.append(f"{sp}\n{r['diff']:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]\n{r.verdict}")
        ax.axvline(0, color=INK2, lw=1)
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels(labs, fontsize=8.5)
        ax.set_ylim(2.6, -0.5)
        ax.grid(axis="x", color=GRID)
        ax.set_xlabel(xl)
        ax.set_title(ttl, fontsize=11, loc="left")

    diffpanel(axb, "macro_spearman", "(b) ranking: change in macro Spearman", "rank-gauss minus original target (higher is better)")
    diffpanel(axc, "rmse", "(c) absolute error: change in RMSE", "rank-gauss minus original target (lower is better)")
    diffpanel(axd, "r2", "(d) absolute error: change in R2", "rank-gauss minus original target (higher is better)")
    axe.axis("off")
    lines = ["Reading the panels", "",
             "Ranking improves on A and B",
             "(paired CI excludes zero) and",
             "is positive but not supported",
             "on E.", "",
             "RMSE and R2 do not improve:",
             "RMSE is higher on E (CI excludes",
             "zero), R2 lower on E; A and B are",
             "within noise. Rank-gauss helps",
             "ranking, not absolute error.", "",
             "BH q (macro Spearman, primary):"]
    for sp in ["A", "B", "E"]:
        lines.append(f"  {sp}: q={urow('T1', sp).bh_q_primary:.3f}")
    lines += ["", "Matched pair: same GNN (rel big,", "id head), same seeds; only the", "target differs. This is the rel", "architecture, not the locked sage."]
    axe.text(0, 1, "\n".join(lines), va="top", fontsize=10)
    title(fig, "Fig 6  Per-protein rank-gauss target versus original-scale target: matched pair on TEST",
          "GNN rel big id-head, 3 seeds (42, 123, 2026), TEST splits A, B, E. Differences on 3-seed mean predictions with paired 95% cluster-bootstrap CI (2,000 draws); small dots = per-seed differences.", y=0.985)
    foot(fig, "Source: MODEL/RESULTS/statistical_uncertainty.csv (T1, group cluster_id) and final_test_metrics.csv. Verdict labels as written in the file.", y=0.04)
    save(fig, "fig06_rankgauss_ablation")


def fig7():
    fig = plt.figure(figsize=(16, 7.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.8, 1.35, 1.25], wspace=0.55)
    ax1 = fig.add_subplot(gs[0])
    P = pd.read_csv(INT / "final/results/qb_independent_ablation_pairs.csv")
    e = P[P.group == "edges"].iloc[0]
    ax1.bar([0, 1], [e.baseline_mean, e.variant_mean], color=["white", BLUE], edgecolor=BLUE, lw=2, width=0.55)
    for x, v in zip([0, 1], [e.baseline_mean, e.variant_mean]):
        ax1.text(x, v + 0.008, f"{v:.3f}", ha="center", fontsize=10)
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(["no edges", "backbone\nedges"])
    ax1.set_ylim(0, 0.5)
    ax1.set_ylabel("macro Spearman, VALIDATION split B")
    ax1.set_title("(a) no-edge control\nVALIDATION, single seed 42, no CI", fontsize=11, loc="left")
    ax1.text(0.5, 0.45, f"+{e.paired_diff_mean:.3f}", ha="center", fontsize=11, color=INK)
    ax2 = fig.add_subplot(gs[1])
    B = P[P.group == "basepair"].reset_index(drop=True)
    for i, r in B.iterrows():
        sd = seed_list("x:" + ";x:".join(r.per_seed_diffs.replace("+", "").split(";")))
        ax2.scatter(sd, [i] * 3, s=28, color=BLUE, alpha=0.55, zorder=3)
        ax2.scatter([r.paired_diff_mean], [i], s=70, color=BLUE, zorder=4, edgecolor="white")
    ax2.axvline(0, color=INK2, lw=1)
    ax2.set_yticks(range(len(B)))
    ax2.set_yticklabels(B.config.str.replace(", z target", "").str.replace(", z", "").str.replace("own-WT distance at node", "own-WT dist. node"), fontsize=8.5)
    ax2.invert_yaxis()
    ax2.grid(axis="x", color=GRID)
    ax2.set_xlabel("backbone+base-pair minus backbone-only, macro Spearman")
    ax2.set_title("(b) base-pair gain by configuration\nVALIDATION split B, 3 seeds (dots), mean (large)", fontsize=11, loc="left")
    ax3 = fig.add_subplot(gs[2])
    l7 = []
    for i, sp in enumerate(["A", "B", "E"]):
        r = urow("T4", sp)
        sd = seed_list(r.per_seed_diffs)
        ax3.errorbar(r["diff"], i, xerr=[[r["diff"] - r.ci_lo], [r.ci_hi - r["diff"]]], fmt="o", color=BLUE, ms=9, capsize=3, lw=2, mec="white", zorder=3)
        ax3.scatter(sd, [i + 0.25] * len(sd), s=14, color=BLUE, alpha=0.5, zorder=3)
        l7.append(f"{sp}\n{r['diff']:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]\n{vlabel(r)}")
    ax3.axvline(0, color=INK2, lw=1)
    ax3.set_yticks([0, 1, 2])
    ax3.set_yticklabels(l7, fontsize=8.5)
    ax3.set_ylim(2.6, -0.5)
    ax3.set_xlim(-0.03, 0.09)
    ax3.grid(axis="x", color=GRID)
    ax3.set_xlabel("backbone+base-pair minus backbone-only, macro Spearman")
    ax3.set_title("(c) TEST matched pair, 3 seeds\npaired 95% cluster-bootstrap CI", fontsize=11, loc="left")
    title(fig, "Fig 7  Structural ablation: backbone context matters; base-pair edges add little and the gain depends on configuration",
          "GNN rel mean-pool, z target, id at node and head. (a), (b) are VALIDATION; (c) is TEST for splits A, B, E (small dots: per-seed differences).", y=0.985)
    foot(fig, "Verdict: base-pair gain is small and configuration dependent (supported on A and E, not on B; -0.000 to +0.028 on validation). Inference-time edge zeroing measures reliance, not necessity. "
         "Sources: INTERPRETABILITY/final/results/qb_independent_ablation_pairs.csv, RESULTS/statistical_uncertainty.csv (T4).", y=0.02)
    save(fig, "fig07_structural_ablation")


def fig8():
    fig = plt.figure(figsize=(16, 7.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.3, 1], wspace=0.5)
    ax = fig.add_subplot(gs[0])
    rows = [("T5_", "GNN + CORAL features vs GNN (rel big)", "coral"), ("T5b", "GNN + CORAL vs locked GNN", "coral"),
            ("T6_", "GNN + Omni features vs GNN (rel big)", "omni"), ("T6b", "GNN + Omni vs locked GNN", "omni"),
            ("T7_ext_affinity_vs_data_only", "ext. MS2 affinity vs data-only (val-selected)", "trees"),
            ("T7_ext_affinity_vs_data_only_extratrees", "ext. affinity, ExtraTrees only", "trees"),
            ("T7_ext_affinity_vs_data_only_lightgbm", "ext. affinity, LightGBM only", "trees")]
    l8 = []
    for i, (cid, lab, fam) in enumerate(rows):
        d = U[(U.comparison_id == cid) & (U.split == "B") & (U.metric == "macro_spearman")]
        if not len(d):
            d = U[(U.comparison_id.str.startswith(cid)) & (U.split == "B") & (U.metric == "macro_spearman")]
        r = d.iloc[0]
        sd = seed_list(r.per_seed_diffs)
        ax.errorbar(r["diff"], i, xerr=[[r["diff"] - r.ci_lo], [r.ci_hi - r["diff"]]], fmt="o", color=COL[fam], ms=9, capsize=3, lw=2, mec="white", zorder=3)
        ax.scatter(sd, [i + 0.28] * len(sd), s=14, color=COL[fam], alpha=0.5, zorder=3)
        l8.append(f"{lab}\n{r['diff']:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]  {vlabel(r)}")
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(l8, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(-0.11, 0.03)
    ax.grid(axis="x", color=GRID)
    ax.set_xlabel("difference in macro Spearman (first minus second)")
    ax.set_title("(a) TEST split B, paired 95% cluster-bootstrap CI\n3 seeds (affinity pair: seeds 42, 123, 7)", fontsize=11, loc="left")
    Q = pd.read_csv(INT / "final/results/qc_evidence_table.csv")
    sel = [("GNN + CORAL (concat)", "GNN_hybrid_coral_coral_s1_concat", "coral"), ("GNN + Omni (concat)", "GNN_hybrid_omni_omni_b10_concat", "omni"),
           ("Omni PCA-16 in ExtraTrees", "extra_trees_pca16", "omni"), ("Omni PCA-64 in LightGBM", "lightgbm_pca64", "omni"),
           ("external MS2 affinity feature", "TL_X1_ext_affinity", "trees"), ("ViennaRNA features", "TL_V1_vienna", "trees")]
    ax2 = fig.add_subplot(gs[1])
    for i, (lab, key, fam) in enumerate(sel):
        r = Q[Q.experiment == key].iloc[0]
        ax2.scatter(r.delta_vs_reference, i, s=80, color=COL[fam], zorder=3)
        ax2.text(r.delta_vs_reference + 0.004, i, f"{r.delta_vs_reference:+.3f}, {int(r.n_seeds)} seed{'s' if r.n_seeds > 1 else ''}", fontsize=8.5, va="center")
    ax2.axvline(0, color=INK2, lw=1)
    ax2.set_yticks(range(len(sel)))
    ax2.set_yticklabels([s[0] for s in sel], fontsize=9.5)
    ax2.invert_yaxis()
    ax2.set_xlim(-0.11, 0.065)
    ax2.grid(axis="x", color=GRID)
    ax2.set_xlabel("change vs matched control, macro Spearman")
    ax2.set_title("(b) VALIDATION split B only, no CI\n(ViennaRNA +0.005, 2 of 3 seeds positive)", fontsize=11, loc="left")
    title(fig, "Fig 8  External information: none of the tested sources gave a reliable improvement",
          "Matched controls on identical splits: GNN with frozen CORAL or OmniBinder features, and tree models with the external Buenrostro MS2 affinity feature (data-only control).", y=0.985)
    foot(fig, "Scope: only the tested variants (frozen and adapted CORAL and OmniBinder, one MS2 affinity library, ViennaRNA features). Colour = source of external information. "
         "Sources: RESULTS/statistical_uncertainty.csv (T5-T7), INTERPRETABILITY/final/results/qc_evidence_table.csv.", y=0.02)
    save(fig, "fig08_external_information")


def fig9():
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(16, 6.6), gridspec_kw={"width_ratios": [0.9, 1.5], "wspace": 0.12}, sharey=True)
    mods = ["gnn_sage_big_rg_scal", "extra_trees_rankgauss", "cnn_ss_separate_rankgauss", "ridge_baseline"]
    lab = {"gnn_sage_big_rg_scal": "Locked GNN (3-seed mean prediction)", "extra_trees_rankgauss": "ExtraTrees", "cnn_ss_separate_rankgauss": "CNN", "ridge_baseline": "Ridge, assay-only"}
    fam = {"gnn_sage_big_rg_scal": "gnn", "extra_trees_rankgauss": "trees", "cnn_ss_separate_rankgauss": "cnn", "ridge_baseline": "ridge"}
    off = np.linspace(-0.27, 0.27, 4)
    for mi, mod in enumerate(mods):
        for xi, sp in enumerate(["A", "B", "E"]):
            r, lv = ci_row(mod, sp)
            axl.errorbar(xi + off[mi], r.value, yerr=[[r.value - r.ci_lo], [r.ci_hi - r.value]], fmt="o", color=COL[fam[mod]],
                         mfc="white" if lv == "42" else COL[fam[mod]], ms=8, capsize=3, lw=2, mew=1.8, label=lab[mod] if xi == 0 else None)
    for xi, sp in enumerate(["A", "B", "E"]):
        g = GAP[(GAP.model == "gnn_sage_big_rg_scal") & (GAP.split == sp) & (GAP.level == "seedavg")].iloc[0]
        x = xi + off[0]
        axl.scatter([x + 0.07], [g.val], marker="D", s=50, facecolor="white", edgecolor=INK, lw=1.5, zorder=4, label="Locked GNN, VALIDATION" if xi == 0 else None)
        axl.annotate("", xy=(x + 0.07, g.test), xytext=(x + 0.07, g.val), arrowprops=dict(arrowstyle="->", color=INK, lw=1.2))
        axl.text(xi, 0.58, f"val to test {g.gap_test_minus_val:+.3f}\n[{g.gap_ci_lo:+.3f}, {g.gap_ci_hi:+.3f}]", ha="center", fontsize=8.5)
    axl.set_xticks([0, 1, 2])
    axl.set_xticklabels(["A\nunseen RNA", "B (primary)\nunseen\nneighbourhood", "E\nfar from wild type;\npartly near-duplicate\nextrapolation"])
    axl.set_ylabel("Spearman, TEST (macro over proteins in A, B, E)")
    axl.set_ylim(0.15, 0.66)
    axl.grid(axis="y", color=GRID)
    axl.set_title("Protein-aware models: macro over PP7, MS2, Qb", fontsize=11, loc="left")
    axl.legend(frameon=False, fontsize=8.5, loc="lower left")
    xs = np.array([0, 1, 2, 3.6, 4.6, 5.6])
    folds = ["C_PP7", "C_MS2", "C_Qb", "D_PP7", "D_MS2", "D_Qb"]
    amods = ["gnn_agnostic_rg_unseen_pooled", "extra_trees_agnostic_z", "cnn_ss_agnostic", "ridge_baseline"]
    for mi, mod in enumerate(amods):
        nm, f = AG[mod]
        for fi, fo in enumerate(folds):
            r, lv = ci_row(mod, fo)
            axr.errorbar(xs[fi] + off[mi], r.value, yerr=[[r.value - r.ci_lo], [r.ci_hi - r.value]], fmt="o", color=COL[f], mfc="white" if lv == "42" else COL[f],
                         ms=8, capsize=3, lw=2, mew=1.8, label=nm if fi == 0 else None)
    axr.set_xticks(xs)
    axr.set_xticklabels([f.replace("_", "\nhold out ") for f in folds])
    axr.grid(axis="y", color=GRID)
    axr.set_title("Protein-agnostic models only: Spearman within the held-out protein", fontsize=11, loc="left")
    axr.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=4)
    axr.text(1, 0.17, "C: unseen protein, seen RNAs", ha="center", fontsize=9, color=INK2)
    axr.text(4.6, 0.17, "D: unseen protein and neighbourhood", ha="center", fontsize=9, color=INK2)
    axr.text(5.9, 0.56, "no validation marker: C and D validation\ncontains development proteins only", ha="right", fontsize=8.5, color=INK2)
    title(fig, "Fig 9  Generalisation across protocols A to E on TEST: modest, and below validation on A and B",
          "Spearman with 95% cluster-bootstrap CI on 3-seed mean predictions (hollow = seed 42 only). Diamonds and arrows: locked GNN validation to test with CI of the gap. Protocols are not interchangeable.", y=0.985)
    foot(fig, "Agnostic GNN fold-mean over 3 seeds: C 0.361, D 0.323 (final_test_metrics.csv). Advantage over ExtraTrees is established only for C_Qb (BH q=0.009). E: 30.9% of test and 32.6% of validation sequences lie within 2 edits of train, so the E validation-to-test rise is not clean generalisation. "
         "Sources: statistical_model_ci_test.csv, val_test_gap.csv, statistical_uncertainty.csv.", y=-0.1)
    save(fig, "fig09_generalisation_test")


def fig12():
    fig = plt.figure(figsize=(16, 6.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.1, 1.0], wspace=0.35)
    ax1 = fig.add_subplot(gs[0])
    R = pd.read_csv(INT / "results/gnn_region_nt_sensitivity.csv")
    order = R.groupby("region").mean_abs_mask.mean().sort_values().index.tolist()
    for p, c in PROT.items():
        d = R[R.protein == p].set_index("region").reindex(order)
        ax1.scatter(d.mean_abs_mask, range(len(order)), s=60, color=c, label=p, zorder=3)
    ax1.set_yticks(range(len(order)))
    ax1.set_yticklabels(order, fontsize=9.5)
    ax1.grid(axis="x", color=GRID)
    ax1.set_xlabel("mean absolute change in prediction\nwhen one nucleotide is masked")
    ax1.set_title("(a) region importance (GNN single-nucleotide masking)", fontsize=11, loc="left")
    ax1.legend(frameon=False, fontsize=9, loc="lower right")
    ax2 = fig.add_subplot(gs[1])
    S = pd.read_csv(INT / "results/gnn_position_sensitivity.csv")
    for p, c in PROT.items():
        d = S[(S.protein == p) & (S.n >= 300)]
        ax2.plot(d.position, d.mask_abs_delta, "o-", color=c, ms=4, lw=1.8, label=p)
    ax2.grid(axis="y", color=GRID)
    ax2.set_xlabel("position from the 5' end\n(positions with at least 300 validation rows)")
    ax2.set_ylabel("mean absolute change when masked")
    ax2.set_title("(b) nucleotide importance by position", fontsize=11, loc="left")
    ax2.legend(frameon=False, fontsize=9, ncol=3)
    ax3 = fig.add_subplot(gs[2])
    l7 = []
    T = pd.read_csv(INT / "final/results/qb_performance_by_nn_distance.csv")
    T = T[T.binning == "bin"].reset_index(drop=True)
    ax3.errorbar(range(len(T)), T.macro_spearman_ens, yerr=[T.macro_spearman_ens - T.ci_lo, T.ci_hi - T.macro_spearman_ens], fmt="o-", color=BLUE, ms=8, capsize=4, lw=2, mec="white")
    for i, r in T.iterrows():
        ax3.text(i + 0.1, r.macro_spearman_ens + 0.012, f"{r.macro_spearman_ens:.3f}, n={int(r.n_rows):,}", ha="left", va="bottom", fontsize=8.5)
    ax3.set_xticks(range(len(T)))
    ax3.set_xticklabels([f"{b} edits" if b != ">=6" else "6+ edits" for b in T.bin.astype(str)])
    ax3.set_ylim(0.0, 0.65)
    ax3.grid(axis="y", color=GRID)
    ax3.set_xlabel("edit distance to nearest training sequence")
    ax3.set_ylabel("macro Spearman, VALIDATION")
    ax3.set_title("(c) error vs distance to training set", fontsize=11, loc="left")
    title(fig, "Fig 12  Interpretability and distance to the training set (VALIDATION-based analysis, split B, not test)",
          "(a), (b): existing GNN masking results (INTERPRETABILITY/results), split B validation. (c): locked sage GNN, 3-seed mean prediction, 95% cluster-bootstrap CI; split B guarantees at least 3 edits.", y=0.985)
    foot(fig, "Importance is not causality. Distance is confounded with length and mfe; Qb drops most. 97.76% of B validation and 96.31% of B test sequences share an exact dot-bracket with a training sequence, so novel folds were not independently evaluated. "
         "Sources: gnn_region_nt_sensitivity.csv, gnn_position_sensitivity.csv, qb_performance_by_nn_distance.csv.", y=-0.04)
    save(fig, "fig12_interpretability")


def fig5():
    for ext in ("png", "svg"):
        shutil.copy(INT / f"final/figures/fig_a_rscore_distributions_rankgauss.{ext}", OUT / f"fig05_target_transformation.{ext}")


if __name__ == "__main__":
    fig3()
    fig6()
    fig7()
    fig8()
    fig9()
    fig12()
    fig5()

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import PROTEINS, VERSION, load_rows, out_dir, read_json

INK = "#191919"
INK2 = "#666666"
GRID = "#e6e6e6"
SURFACE = "#ffffff"
PROT = {"PP7": "#257de0", "MS2": "#f47230", "Qb": "#00b894"}
PART = {"train": "#257de0", "val": "#f47230", "test": "#00b894", "excluded": "#b8b8b8"}
FAM = {"pp7": "#257de0", "ms2": "#f47230", "qb": "#00b894"}
RAMP = ["#ec4647", "#f2a600", "#84b9f3", "#338ced", "#1757ac"]
PROT_LABEL = {"PP7": "PP7", "MS2": "MS2", "Qb": "Qβ"}

plt.rcParams.update({
    "font.size": 12, "axes.titlesize": 14, "axes.titleweight": "semibold", "axes.titlelocation": "left",
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "text.color": INK, "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def save(fig, od, name):
    p = od / "figures" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p)
    plt.close(fig)
    return p


def bar_labels(ax, bars, fmt="{:,.0f}", inside=False):
    for b in bars:
        v = b.get_height()
        ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, v), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=11, color=INK)


def fig_overview(od, rows, seqs):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1, 1.6]})
    ax = axes[0]
    c = rows["rbp"].value_counts().reindex(PROTEINS)
    b = ax.bar([PROT_LABEL[p] for p in PROTEINS], c.values, color=[PROT[p] for p in PROTEINS], width=0.6, edgecolor=SURFACE, linewidth=2)
    bar_labels(ax, b)
    ax.set_title("Measurements per coat protein")
    ax.set_ylabel("rows (RNA–protein measurements)")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, c.max() * 1.15)
    ax = axes[1]
    pm = seqs["proteins_measured"].str.replace("Qb", "Qβ").value_counts().sort_values()
    b = ax.barh(pm.index, pm.values, color=INK2, height=0.6, edgecolor=SURFACE, linewidth=2)
    for bar in b:
        ax.annotate(f"{bar.get_width():,.0f}", (bar.get_width(), bar.get_y() + bar.get_height() / 2), xytext=(4, 0), textcoords="offset points", va="center", fontsize=11, color=INK)
    ax.set_title("RNA sites by which proteins they were measured against")
    ax.set_xlabel("unique RNA sequences")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, pm.max() * 1.15)
    fig.suptitle(f"{len(rows):,} measurements · {len(seqs):,} unique RNA hairpins (14–27 nt) · 3 proteins · 97% of rows share their RNA with another row", x=0.01, ha="left", fontsize=12, color=INK2, y=1.02)
    return save(fig, od, "fig01_dataset_overview.png")


def fig_rscore(od, rows):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True)
    bins = np.arange(-20, 51, 2)
    for ax, p in zip(axes, PROTEINS):
        y = rows.loc[rows["rbp"] == p, "rscore"]
        ax.hist(y.clip(-20, 50), bins=bins, color=PROT[p], edgecolor=SURFACE, linewidth=1)
        ax.axvline(3.5, color=INK, linewidth=1.2, linestyle=(0, (4, 3)))
        nb = int((y > 3.5).sum())
        ax.text(5, ax.get_ylim()[1] * 0.9 if ax.get_ylim()[1] > 1 else 1, f"binders (>3.5): {nb:,}\n{nb / len(y):.1%} of {len(y):,}", fontsize=11, color=INK, va="top")
        ax.set_title(PROT_LABEL[p])
        ax.set_xlabel("rscore (clipped to [−20, 50])")
        ax.grid(axis="x", visible=False)
    for ax in axes:
        ax.set_ylim(0, max(a.get_ylim()[1] for a in axes))
    for ax, p in zip(axes, PROTEINS):
        for t in ax.texts:
            t.set_y(ax.get_ylim()[1] * 0.92)
    axes[0].set_ylabel("measurements")
    fig.suptitle("Label distribution: rscore per protein. Dashed line = published binder threshold 3.5; values below −20 piled at −20", x=0.01, ha="left", fontsize=12, color=INK2, y=1.03)
    return save(fig, od, "fig02_rscore_distribution.png")


def fig_sequence(od, seqs, cfg):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    ax = axes[0]
    L = np.arange(14, 28)
    w = 0.27
    for k, f in enumerate(["pp7", "ms2", "qb"]):
        c = seqs.loc[seqs["family"] == f, "length"].value_counts().reindex(L, fill_value=0)
        ax.bar(L + (k - 1) * w, c.values, width=w, color=FAM[f], label=f"{PROT_LABEL[f.upper() if f != 'qb' else 'Qb']} designs", edgecolor=SURFACE, linewidth=0.5)
    ax.set_title("Site length by design family")
    ax.set_xlabel("RNA site length (nt)")
    ax.set_ylabel("unique sequences")
    ax.set_xticks(L)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    ax = axes[1]
    e = cfg["protocols"]["E_wt_distance"]
    a, b = e["train_max_parent_wt_dist"], e["val_max_parent_wt_dist"]
    c = seqs["parent_wt_dist"].value_counts().sort_index()
    col = [PART["train"] if d <= a else PART["val"] if d <= b else PART["test"] for d in c.index]
    bars = ax.bar(c.index, c.values, color=col, width=0.75, edgecolor=SURFACE, linewidth=2)
    ax.set_title("Edit distance to the wild type each variant was designed from")
    ax.set_xlabel("edits from parent wild type")
    ax.set_ylabel("unique sequences")
    ax.grid(axis="x", visible=False)
    ax.set_xticks(c.index)
    tot = c.sum()
    for lab, lo, hi in [("train", -1, a), ("val", a, b), ("test", b, 99)]:
        share = c[(c.index > lo) & (c.index <= hi)].sum() / tot
        xs = c.index[(c.index > lo) & (c.index <= hi)]
        ax.annotate(f"Split E {lab}\n{share:.0%}", (xs.values.mean(), c.max() * 1.02), ha="center", fontsize=11, color=INK)
    ax.set_ylim(0, c.max() * 1.22)
    return save(fig, od, "fig03_sequence_properties.png")


def fig_neighbourhood(od, audit):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    ax = axes[0]
    nn = pd.Series(audit["nearest_neighbour_edit_counts"]).rename(index=int).sort_index()
    nn.index = nn.index.astype(int)
    b = ax.bar(nn.index, nn.values, color=[PART["val"] if i <= 2 else INK2 for i in nn.index], width=0.75, edgecolor=SURFACE, linewidth=2)
    bar_labels(ax, b)
    ax.set_title("Nearest other sequence in the library")
    ax.set_xlabel("edit distance to closest other RNA")
    ax.set_ylabel("unique sequences")
    ax.set_xticks(nn.index)
    ax.grid(axis="x", visible=False)
    ax.text(0.98, 0.95, f"{audit['share_sequences_with_neighbour_le2']:.1%} have a neighbour within 2 edits", transform=ax.transAxes, ha="right", va="top", fontsize=12, color=INK)
    ax.set_ylim(0, nn.max() * 1.15)
    ax = axes[1]
    t = pd.DataFrame(audit["cluster_threshold_scan"])
    x = np.arange(len(t))
    b1 = ax.bar(x, t["largest_share"] * 100, color=INK2, width=0.55, edgecolor=SURFACE, linewidth=2)
    for i, r in t.iterrows():
        ax.annotate(f"{r['largest_share']:.1%}\n({int(r['largest']):,} seqs)", (i, r["largest_share"] * 100), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=11, color=INK)
    ax.set_xticks(x, [f"≤{k} edit{'s' if k > 1 else ''}" for k in t["max_edit"]])
    ax.set_ylabel("% of sequences in largest cluster")
    ax.set_title("Single-linkage clusters collapse above 1 edit")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 100)
    return save(fig, od, "fig04_neighbourhood_density.png")


def fig_partitions(od):
    t = pd.read_csv(od / "stats" / "partition_sizes.csv")
    order = ["A_rna_site", "B_rna_neighbourhood", "C_lopo_PP7", "C_lopo_MS2", "C_lopo_Qb", "D_dual_cold_PP7", "D_dual_cold_MS2", "D_dual_cold_Qb", "E_wt_distance"]
    nice = {"A_rna_site": "A  RNA site", "B_rna_neighbourhood": "B  RNA neighbourhood (primary)", "C_lopo_PP7": "C  leave-out PP7", "C_lopo_MS2": "C  leave-out MS2", "C_lopo_Qb": "C  leave-out Qβ", "D_dual_cold_PP7": "D  dual-cold PP7", "D_dual_cold_MS2": "D  dual-cold MS2", "D_dual_cold_Qb": "D  dual-cold Qβ", "E_wt_distance": "E  WT distance"}
    fig, ax = plt.subplots(figsize=(14, 6))
    for yi, name in enumerate(order[::-1]):
        sub = t[t["split"] == name].set_index("partition")
        left = 0.0
        for p in ["train", "val", "test", "excluded"]:
            if p not in sub.index:
                continue
            v = sub.loc[p, "row_share"] * 100
            ax.barh(yi, v, left=left, color=PART[p], height=0.62, edgecolor=SURFACE, linewidth=2)
            if v >= 4:
                ax.text(left + v / 2, yi, f"{v:.0f}%", ha="center", va="center", fontsize=10.5, color=SURFACE if p in ("train",) else INK)
            left += v
    ax.set_yticks(range(len(order)), [nice[n] for n in order[::-1]])
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of all 25,063 measurements")
    ax.grid(axis="y", visible=False)
    ax.set_title("Partition sizes for every protocol and fold")
    handles = [plt.Rectangle((0, 0), 1, 1, color=PART[p]) for p in PART]
    ax.legend(handles, ["train", "validation", "test", "excluded"], ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.04))
    return save(fig, od, "fig05_partition_sizes.png")


def fig_comparison(od):
    c = pd.read_csv(od / "stats" / "comparison_with_previous_splits.csv")
    pick = [
        ("prev_Qb_heldout", "test_new_rna", "Previous: Qβ-held-out split, new-RNA test"),
        ("prev_EDA_A_exact", "test", "Previous: EDA exact-sequence (A)"),
        ("prev_EDA_D_fold", "test", "Previous: EDA fold candidate (D)"),
        ("prev_EDA_C_shell", "test", "Previous: EDA WT shell candidate"),
        ("prev_EDA_B_cluster", "test", "Previous: EDA neighbourhood (B)"),
        ("A_rna_site", "test", "New A: RNA site"),
        ("E_wt_distance", "test", "New E: WT distance"),
        ("B_rna_neighbourhood", "test", "New B: RNA neighbourhood"),
        ("D_dual_cold_Qb", "test", "New D: dual-cold (Qβ fold)"),
    ]
    bins = ["nn_bin_0", "nn_bin_1", "nn_bin_2", "nn_bin_3", "nn_bin_4plus"]
    labels = ["identical", "1 edit", "2 edits", "3 edits", "≥4 edits"]
    fig, ax = plt.subplots(figsize=(14, 6.2))
    for yi, (s, part, lab) in enumerate(pick[::-1]):
        r = c[(c["split"] == s) & (c["eval_partition"] == part)].iloc[0]
        left = 0.0
        for k, bcol in enumerate(bins):
            v = r[bcol] * 100
            if v > 0:
                ax.barh(yi, v, left=left, color=RAMP[k], height=0.62, edgecolor=SURFACE, linewidth=2)
                if v >= 5:
                    ax.text(left + v / 2, yi, f"{v:.0f}%", ha="center", va="center", fontsize=10.5, color=SURFACE if k == 4 else INK)
            left += v
    ax.set_yticks(range(len(pick)), [p[2] for p in pick[::-1]])
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of test RNA sequences, by edit distance to the closest training sequence")
    ax.grid(axis="y", visible=False)
    ax.set_title("How far is each test set from its training set?  (red/yellow = near-duplicate leakage)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=x) for x in RAMP]
    ax.legend(handles, labels, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.04))
    return save(fig, od, "fig06_test_similarity_comparison.png")


def fig_family(od):
    t = pd.read_csv(od / "stats" / "family_balance.csv")
    t = t[t["split"] == "B_rna_neighbourhood"].set_index("family").loc[["pp7", "ms2", "qb"]]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for yi, f in enumerate(t.index[::-1]):
        left = 0
        for p in ["train", "val", "test"]:
            v = t.loc[f, p] * 100
            ax.barh(yi, v, left=left, color=PART[p], height=0.6, edgecolor=SURFACE, linewidth=2)
            ax.text(left + v / 2, yi, f"{v:.0f}%", ha="center", va="center", fontsize=11, color=SURFACE if p == "train" else INK)
            left += v
    ax.set_yticks(range(3), [f"{PROT_LABEL[x.upper() if x != 'qb' else 'Qb']} designs" for x in t.index[::-1]])
    ax.set_xlim(0, 100)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("% of kept sequences in the family")
    ax.set_title("Split B keeps every design family near 70 / 15 / 15")
    handles = [plt.Rectangle((0, 0), 1, 1, color=PART[p]) for p in ["train", "val", "test"]]
    ax.legend(handles, ["train", "validation", "test"], ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.08))
    return save(fig, od, "fig07_split_B_family_balance.png")


def main(od):
    rows = load_rows()
    seqs = pd.read_csv(od / "sequence_table.csv", keep_default_na=False)
    cfg = read_json(od / "split_config.json")
    audit = read_json(od / "stats" / "dataset_audit.json")
    out = [fig_overview(od, rows, seqs), fig_rscore(od, rows), fig_sequence(od, seqs, cfg), fig_neighbourhood(od, audit), fig_partitions(od), fig_comparison(od), fig_family(od)]
    for p in out:
        print(p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--version", default=VERSION)
    a = ap.parse_args()
    main(out_dir(a.version, a.out))

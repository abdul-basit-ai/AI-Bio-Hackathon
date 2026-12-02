import pandas as pd
from style import *

r = pd.read_csv(ROOT / "MODEL/STATISTICAL_ANALYSIS/results/replicate_reliability.csv")
r = r[r.subset.isin(["all", "PP7", "MS2", "Qb"])].copy()
r.to_csv(DATA / "fig10_replicate_agreement.csv", index=False)

methods = ["first_two_measurements", "random_single_pair", "all_within_group_pairs", "group_mean_leave_one_out"]
labels = {"first_two_measurements": "first two measurements", "random_single_pair": "random single pair",
          "all_within_group_pairs": "all within-group pairs, both orders", "group_mean_leave_one_out": "group-mean leave-one-out"}
marks = dict(zip(methods, ["o", "s", "D", "^"]))

fig = plt.figure(figsize=(15, 5.8))
gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.45], wspace=0.55)
ax = fig.add_subplot(gs[0])
for i, m in enumerate(methods):
    x = r[(r.subset == "all") & (r.method == m)].iloc[0]
    ax.errorbar(x.spearman, i, xerr=[[x.spearman - x.ci_lo], [x.ci_hi - x.spearman]], fmt=marks[m], color=INK, ms=9, capsize=4, lw=2, mec="white")
    ax.text(0.98, i - 0.3, f"{x.spearman:.3f} [{x.ci_lo:.2f}, {x.ci_hi:.2f}]", fontsize=9, ha="right")
ax.set_yticks(range(4))
ax.set_yticklabels([labels[m] for m in methods], fontsize=9.5)
ax.set_ylim(3.6, -0.6)
ax.set_xlim(-0.2, 1)
ax.axvline(0, color=GREY, lw=1)
ax.grid(axis="x", color=GRID)
ax.set_axisbelow(True)
ax.set_xlabel("Spearman between repeated measurements")
ax.set_title("(a) all 55 groups, four methods\n95% bootstrap CI over groups", fontsize=11, loc="left")

ax2 = fig.add_subplot(gs[1])
y = 0
ticks, tl = [], []
for p in ["PP7", "MS2", "Qb"]:
    n = r[(r.subset == p)].iloc[0]
    ax2.text(-0.48, y - 0.75, f"{p}: {int(n.n_groups)} groups, {int(n.n_measurements)} measurements", fontsize=10, color=PROT[p], fontweight="bold", va="center")
    for m in methods:
        x = r[(r.subset == p) & (r.method == m)].iloc[0]
        ax2.errorbar(x.spearman, y, xerr=[[x.spearman - x.ci_lo], [x.ci_hi - x.spearman]], fmt=marks[m], color=PROT[p], ms=8, capsize=3, lw=2, mec="white")
        ax2.text(1.02, y, f"{x.spearman:.2f} [{x.ci_lo:.2f}, {x.ci_hi:.2f}]", fontsize=8.5, va="center")
        ticks.append(y)
        tl.append(labels[m] if p == "PP7" else labels[m])
        y += 1
    y += 1.1
ax2.set_yticks(ticks)
ax2.set_yticklabels(tl, fontsize=8.5)
ax2.set_ylim(y - 0.6, -1.3)
ax2.set_xlim(-0.5, 1.0)
ax2.axvline(0, color=GREY, lw=1)
ax2.grid(axis="x", color=GRID)
ax2.set_axisbelow(True)
ax2.set_xlabel("Spearman between repeated measurements")
ax2.set_title("(b) per protein, same four methods (colour = protein, marker = method)\n95% bootstrap CI over groups", fontsize=11, loc="left")

fig.text(0.01, 1.02, "Fig 10  Replicate agreement is method dependent: repeated measurements of the same RNA-protein pair (rawdata only, no model)", fontsize=14, fontweight="bold", ha="left", va="bottom")
fig.text(0.01, -0.03,
         "55 (sequence, protein) groups, 155 measurements from 24 sequences; 46 groups have 2 measurements and 9 groups have 6 to 8, and these 9 dominate the all-pairs figure (0.786).\n"
         "Indicative reliability measure, not an upper bound on model performance: few groups, wide intervals (several include zero), repeated RNAs are not a random sample of the library.\n"
         "Source: MODEL/STATISTICAL_ANALYSIS/results/replicate_reliability.csv.",
         fontsize=9.5, color=INK2, va="top")
save(fig, "fig10_replicate_agreement")

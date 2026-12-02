import numpy as np
import pandas as pd

from fcommon import *

plt = setup_style()
t = pd.read_csv(RES / "qb_performance_by_nn_distance.csv")
df = pd.read_csv(RES / "qb_val_nn_distance_rows.csv")
from scipy.stats import spearmanr
overall = np.mean([spearmanr(df[df.protein == k].y, df[df.protein == k].pred_ens)[0] for k in PROTS])
fig, axs = plt.subplots(1, 2, figsize=(17, 7.2), gridspec_kw={"wspace": 0.16})
for ax, bn, xl, ttl in [(axs[0], "bin", "edit distance to nearest training sequence (any protein), edits", "Nearest-neighbour edit distance"), (axs[1], "bin5", "mean edit distance to 5 nearest training sequences (tercile)", "Mean distance to 5 nearest training sequences")]:
    s = t[t.binning == bn].reset_index(drop=True)
    x = np.arange(len(s))
    ax.errorbar(x, s.macro_spearman_ens, yerr=[s.macro_spearman_ens - s.ci_lo, s.ci_hi - s.macro_spearman_ens], fmt="o-", color="k", lw=2, ms=8, capsize=5, label="macro Spearman, 3-seed mean prediction (95% cluster-bootstrap CI)", zorder=4)
    ax.scatter(x + 0.12, s.seed_mean, marker="D", color="#999999", s=40, zorder=3, label="mean of single-seed values (+- sd across seeds)")
    ax.errorbar(x + 0.12, s.seed_mean, yerr=s.seed_sd, fmt="none", color="#999999", capsize=3)
    for k in PROTS:
        ax.plot(x - 0.12, s["spearman_" + k], "s--", color=PCOL[k], ms=5, lw=1, alpha=0.9, label=f"{k} (ensemble)")
    ax.axhline(overall, color="#D55E00", ls=":", lw=1.5)
    ax.text(len(s) - 0.55, overall + 0.006, f"all val rows {overall:.3f}", color="#D55E00", fontsize=9.5, ha="right")
    ax.set_xticks(x)
    lab = []
    for _, r in s.iterrows():
        lab.append(f"{r.bin}\nn={r.n_rows}\n{r.n_clusters} clusters\nlen {r.mean_len:.1f} nt\nmfe {r.mean_mfe:.1f}")
    ax.set_xticklabels(lab, fontsize=9)
    ax.set_xlabel(xl)
    ax.set_ylabel("validation macro Spearman (within-protein)")
    ax.set_ylim(0.1, 0.65)
    ax.set_title(ttl, fontsize=12)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, fontsize=9.5, bbox_to_anchor=(0.5, -0.12))
fig.suptitle("Generalisation versus distance from the training set: locked GNN recipe, split B validation", fontsize=15, fontweight="bold", y=1.03)
fig.text(0.5, 0.965, "Locked recipe sage_big_rg_scal (3 seeds). Split B guarantees at least 3 edits to any training sequence, so only 3 to 7 edits are observed. Distance is confounded with length and mfe; no causal reading.", ha="center", fontsize=10)
save(fig, "fig_b_performance_vs_train_distance")

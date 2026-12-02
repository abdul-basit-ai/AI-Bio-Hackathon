"""Figure 4: does accuracy decay with distance from the training set? usage: 23_fig_distance.py TABLES_DIR OUT_PNG"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import fig_style as S
S.setup()
T, OUT = sys.argv[1:3]
d = pd.read_csv(f"{T}/by_distance_seeds.csv")
models = [("gbm_seq", "k-mer boosting", S.GRAY, "o"), ("katz4", "Katz-style CNN, 4 seeds", S.BLUE, "s"), ("ens4_tmpl", "ensemble + crystal template", S.AQUA, "D")]
regs = [("newseq", "new sequence neighbourhoods"), ("newshape", "new design classes"), ("lopo_strict", "new protein AND neighbourhoods")]
fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
order = ["4-4", "5-5", "6-7", "8+"]; lab = ["4", "5", "6-7", "8+"]
for ax, (r, ttl) in zip(axes, regs):
    g = d[d.regime == r]
    bins = [b for b in order if b in set(g.bin)]
    for m, name, c, mk in models:
        v = [g[(g.model == m) & (g.bin == b)].value.iloc[0] for b in bins]
        ax.plot(range(len(bins)), v, marker=mk, color=c, lw=1.8, ms=6, mec="white", mew=0.8, label=name)
    ax.set_xticks(range(len(bins))); ax.set_xticklabels([lab[order.index(b)] for b in bins]); ax.set_title(ttl, fontsize=10)
    ax.set_xlabel("edits to the nearest training hairpin")
    n = [int(g[(g.model == "katz4") & (g.bin == b)].n.iloc[0]) for b in bins]
    for i, k in enumerate(n): ax.set_xlim(-0.45, len(bins) - 0.55); ax.text(i, 0.012, f"n={k:,}", ha="center", fontsize=7, color=S.INK2)
axes[0].set_ylabel("Spearman with rscore (mean of 3 proteins)"); axes[0].set_ylim(0, 0.45); axes[0].legend(fontsize=8, loc="lower left", bbox_to_anchor=(0.0, 0.08))
fig.suptitle("Accuracy as the test hairpins move away from the training set (right-most bins are small)", x=0.01, ha="left", fontsize=11.5, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(OUT, bbox_inches="tight"); print("saved", OUT)

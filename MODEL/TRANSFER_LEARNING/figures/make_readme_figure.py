import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

data = [("B0_baseline",0.4085),("V1_vienna",0.4164),("X1_ext_affinity",0.4042),("X2_vienna_ext",0.4134),("X3_ext_exactonly",0.4075)]
gray_names = {"B0_baseline"}
title = "Extra features, split B, VAL (seed 42, avg-rank)"
fig_h = 4
out = Path(__file__).with_name("readme_figure.png")

data = sorted(data, key=lambda x: x[1])
names = [d[0] for d in data]
vals = [d[1] for d in data]
colors = ["#9aa0a6" if n in gray_names else "#1f5fa8" for n in names]

fig, ax = plt.subplots(figsize=(9, fig_h), facecolor="white")
bars = ax.barh(names, vals, color=colors)
for b, v in zip(bars, vals):
    ax.text(v + 0.002, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=10)
ax.set_xlabel("macro Spearman (VAL)", fontsize=12)
ax.set_title(title, fontsize=12)
ax.set_xlim(0, max(vals) * 1.16)
ax.tick_params(labelsize=10)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
if gray_names:
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#1f5fa8", label="tested model"), Patch(color="#9aa0a6", label="baseline")], loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=10, frameon=False)
fig.tight_layout()
fig.savefig(out, dpi=160, facecolor="white")

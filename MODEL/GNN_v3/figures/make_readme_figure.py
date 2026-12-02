import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

data = [("v1",0.4581),("v3a_roles",0.4529),("v3b_softpairs",0.4504),("v3c_wtstruct",0.4558),("v3d_typededges",0.4508),("v3e_flank",0.4600)]
gray_names = {"v1"}
title = "GNN v1 vs v3 twins, split B, VAL (3 seeds: 42, 123, 2026)"
fig_h = 4.5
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

data = [("single GNN", 0.456, 0), ("ridge_stack_groupcv", 0.437, 1), ("mean_all_families", 0.424, 1),
        ("single DEEP_LEARNING", 0.420, 0), ("single TRANSFER_LEARNING", 0.406, 0),
        ("single CLASSICAL_ML", 0.384, 0), ("single OMNI", 0.322, 0), ("single CORAL", 0.301, 0)]
data.sort(key=lambda d: d[1])
names = [d[0] for d in data]
vals = [d[1] for d in data]
cols = ["#2a6fb0" if d[2] else "#9a9a9a" for d in data]
fig, ax = plt.subplots(figsize=(8, 4.8), facecolor="white")
bars = ax.barh(names, vals, color=cols)
for b, v in zip(bars, vals):
    ax.text(v + 0.004, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=11)
ax.set_xlim(0, 0.52)
ax.set_xlabel("macro Spearman (VAL)", fontsize=12)
ax.set_title("Family blends vs single families, split B (VAL, one run)", fontsize=13)
ax.tick_params(labelsize=11)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#2a6fb0"), plt.Rectangle((0, 0), 1, 1, color="#9a9a9a")],
          labels=["blend", "single family"], loc="lower right", fontsize=10, frameon=False)
fig.tight_layout()
fig.savefig("ensemble_val_B.png", dpi=160, facecolor="white")

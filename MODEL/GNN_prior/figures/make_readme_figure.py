import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

splits = ["A", "B", "E", "C_PP7", "C_MS2", "C_Qb", "D_PP7", "D_MS2", "D_Qb"]
v1 = [0.4492, 0.4068, 0.4151, 0.3838, 0.3418, 0.3929, 0.2813, 0.3798, 0.3479]
prior = [0.4456, 0.4232, 0.4046, 0.3917, 0.3575, 0.4315, 0.2898, 0.3722, 0.3628]

x = np.arange(len(splits))
w = 0.38
fig, ax = plt.subplots(figsize=(11, 5.2), facecolor="white")
b1 = ax.bar(x - w / 2, v1, w, color="#9a9a9a", label="v1 baseline (GNN)")
b2 = ax.bar(x + w / 2, prior, w, color="#1f6fd0", label="GNN_prior")
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.006,
                f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels(splits, fontsize=12)
ax.set_ylabel("macro Spearman (TEST)", fontsize=13)
ax.set_ylim(0, 0.52)
ax.tick_params(axis="y", labelsize=11)
ax.set_title("3-seed ensemble, locked TEST, seeds 42/123/2026", fontsize=14)
ax.legend(fontsize=11, frameon=False, loc="upper right")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig("/home/ec2-user/SageMaker/finalRUN/MODEL/GNN_prior/figures/gnn_prior_vs_v1_test.png", dpi=160, facecolor="white")

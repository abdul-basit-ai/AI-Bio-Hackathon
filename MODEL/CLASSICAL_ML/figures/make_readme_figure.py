import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

data = [("ridge", 0.366), ("elastic_net", 0.361), ("lightgbm", 0.368), ("xgboost", 0.357),
        ("catboost", 0.374), ("random_forest", 0.380), ("extra_trees", 0.384), ("svr", 0.365)]
linear = {"ridge", "elastic_net"}
data.sort(key=lambda d: d[1])
names = [d[0] for d in data]
vals = [d[1] for d in data]
cols = ["#9a9a9a" if n in linear else "#2a6fb0" for n in names]
fig, ax = plt.subplots(figsize=(7, 4.5), facecolor="white")
bars = ax.barh(names, vals, color=cols)
for b, v in zip(bars, vals):
    ax.text(v + 0.002, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=11)
ax.set_xlim(0.30, 0.41)
ax.set_xlabel("macro Spearman (VAL)", fontsize=12)
ax.set_title("Classical models, split B, seed 42 (VAL)", fontsize=13)
ax.tick_params(labelsize=11)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#2a6fb0"), plt.Rectangle((0, 0), 1, 1, color="#9a9a9a")],
          labels=["non-linear", "linear baseline"], loc="lower right", fontsize=10, frameon=False)
fig.tight_layout()
fig.savefig("classical_val_B.png", dpi=160, facecolor="white")

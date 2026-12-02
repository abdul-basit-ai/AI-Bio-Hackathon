import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

data = [("cnn_onehot_agnostic",0.3361),("cnn_onehot_id",0.3492),("cnn_plain_id",0.3499),("cnn_onehot_separate",0.3448),("cnn_ss_agnostic",0.3662),("cnn_ss_dist",0.3699),("cnn_ss_id",0.3806),("cnn_ss_idhead",0.3798),("cnn_ss_multihead",0.3801),("cnn_ss_separate",0.3818),("tf_seq_id",0.3676),("tf_ss_id",0.3763),("tf_ss_dist",0.3584),("gru_ss_id",0.3376),("cnn_ss_separate_pz",0.3786),("cnn_ss_separate_rankgauss",0.3922),("cnn_ss_separate_rg_mse",0.3846),("cnn_ss_separate_rg_rank",0.3884),("cnn_ss_separate_z_rank",0.3932),("cnn_ss_id_rg_scal",0.3968)]
gray_names = {"cnn_onehot_agnostic","cnn_onehot_id","cnn_plain_id","cnn_onehot_separate","tf_seq_id"}
title = "Deep learning family, split B, VAL (seeds 42, 123, 2026; some 1 seed)"
fig_h = 8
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
    ax.legend(handles=[Patch(color="#1f5fa8", label="tested model"), Patch(color="#9aa0a6", label="no structure input")], loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=10, frameon=False)
fig.tight_layout()
fig.savefig(out, dpi=160, facecolor="white")

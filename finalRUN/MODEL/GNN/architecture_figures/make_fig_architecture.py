import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fig_common import *

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["mathtext.fontset"] = "dejavusans"
fig = plt.figure(figsize=(20, 11.25), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 200)
ax.set_ylim(0, 112.5)
ax.axis("off")

ax.text(2, 109, "GraphSAGE on the RNA graph (recipe sage_big_rg_scal): data flow with tensor shapes", fontsize=22, weight="bold", color=INK, va="center")
ax.text(2, 105.2, "B = batch (128). L = 27 padded positions. Worked example: MS2 wild-type RNA, 19 nt, one bulge, one 4-nt hairpin loop. 181,193 trainable parameters.", fontsize=13.5, color=INK2, va="center")

ax.text(2, 100.2, "1  INPUTS", fontsize=14, weight="bold", color=INK)
cards = [
    (BLUE, "RNA sequence\nACAUGAGGAUUACCCAUGU\ntokens (B,27) int, pad = 0", 89.0, 9.5),
    (BLUE, "dot-bracket structure\n(((((.((....)))))))\n7 base pairs by stack parser", 76.5, 11.5),
    (YELLOW, "protein id: MS2 = 1, (B,) int\nused at the head (step 6)", 65.5, 8.5),
    (YELLOW, "5 row scalars (B,5), z-scored\nmfe, d_PP7, d_MS2, d_Qb, d_own\nused at the head (step 6)", 51.0, 11.5),
]
for c, t, y, h in cards:
    box(ax, 2, y, 33, h, c, t, fs=11.5)

ax.text(41, 100.2, "2  NODE FEATURES", fontsize=14, weight="bold", color=INK)
box(ax, 41, 86.0, 27, 11.5, BLUE, "nucleotide embedding\nEmbedding(5, 64)\n(B,27,64)", fs=11.5)
box(ax, 41, 73.5, 27, 10.5, BLUE, "position embedding\nEmbedding(27, 8)\n(B,27,8)", fs=11.5)
box(ax, 41, 62.0, 27, 9.5, BLUE, "concatenate\n(B,27,72)", fs=11.5)
box(ax, 41, 47.0, 27, 13.0, BLUE, "Linear 72 to 128, GELU\nmultiply by mask\nh0: (B,27,128)", fs=11.5, weight="bold")
arrow(ax, (35.2, 93.7), (40.8, 93.7))
arrow(ax, (54.5, 85.8), (54.5, 84.2), lw=1.8)
arrow(ax, (54.5, 73.3), (54.5, 71.7), lw=1.8)
arrow(ax, (54.5, 61.8), (54.5, 60.2), lw=1.8)
arrow(ax, (35.2, 85.0), (72.8, 85.0), color=ORANGE, lw=2.0, z=1)
arrow(ax, (68.2, 53.5), (72.8, 56.0))

ax.text(73, 100.2, "3  GRAPH", fontsize=14, weight="bold", color=INK)
box(ax, 73, 47.0, 36, 51.0, AQUA, "", a=0.07)
pos = draw_hairpin(ax, 89.5, 54.5, 3.4, fs=10)
ax.text(75, 95.6, "A = clamp(A_bb + A_bp, max 1)", fontsize=11.5, color=INK, va="center", weight="bold")
ax.text(75, 92.8, "(B,27,27), symmetric, no self loops", fontsize=11.5, color=INK, va="center")
ax.text(75, 90.0, "19 real nodes + 8 padded (masked)", fontsize=11.5, color=INK, va="center")
ax.text(75, 86.2, "pair edges: from dot-bracket", fontsize=11, color=ORANGE, va="center", weight="bold")
ax.plot([76, 82], [51.4, 51.4], color=BLUE, lw=2.6)
ax.text(83, 51.4, "backbone i to i+1 (18)", fontsize=11, va="center", color=INK)
ax.plot([76, 82], [49.5, 49.5], color=ORANGE, lw=2.8, ls=(0, (3, 1.6)))
ax.text(83, 49.5, "base pair (7)", fontsize=11, va="center", color=INK)
ax.text(pos[0][0] - 3.2, pos[0][1] - 0.2, "5'", fontsize=12, weight="bold", ha="center", va="center", color=INK)
ax.text(pos[18][0] + 3.2, pos[18][1] - 0.2, "3'", fontsize=12, weight="bold", ha="center", va="center", color=INK)
ax.text(pos[5][0] - 3.4, pos[5][1] + 2.0, "bulge", fontsize=11.5, color=INK, ha="center", va="center", style="italic")
ax.text(pos[13][0] + 4.2, pos[13][1] + 2.0, "hairpin\nloop\n(4 nt)", fontsize=11.5, color=INK, ha="left", va="center", style="italic")

ax.text(114, 100.2, "4  FOUR RESIDUAL SAGE BLOCKS", fontsize=14, weight="bold", color=INK)
box(ax, 114, 47.0, 44, 51.0, VIOLET, "", a=0.06)
ax.text(116, 95.4, "per block: h (B,27,128), 33,152 parameters", fontsize=11.5, color=INK, va="center")
steps = [
    r"$z = W_s\,h_i + W_n\,\frac{1}{\deg i}\sum_{j\in N(i)} h_j$",
    "LayerNorm(128)",
    "GELU",
    "Dropout 0.2",
    r"$h \leftarrow (h + \mathrm{out})\times \mathrm{mask}$",
]
by = [83.0, 75.0, 67.8, 60.6, 51.5]
bh = [8.0, 6.0, 5.2, 5.2, 7.0]
for t, y, h in zip(steps, by, bh):
    box(ax, 122, y, 32, h, VIOLET, t, fs=12.5, a=0.22)
for k in range(4):
    arrow(ax, (138, by[k] - 0.1), (138, by[k + 1] + bh[k + 1] + 0.1), lw=1.8, ms=13)
ax.plot([122, 118.8, 118.8], [87.0, 87.0, 55.0], color=ORANGE, lw=2.2, ls="--", zorder=3)
arrow(ax, (118.8, 55.0), (121.8, 55.0), color=ORANGE, lw=2.2, ms=13)
ax.text(116.6, 71, "skip", fontsize=11.5, color=INK, rotation=90, va="center", ha="center")
ax.text(136, 48.9, "x4 (each node sees 4 hops)", fontsize=11.5, color=INK, ha="center", va="center", weight="bold")
arrow(ax, (109.2, 90), (113.8, 90))
ax.text(111.5, 92.6, "h0, A", fontsize=11, color=INK, ha="center")

ax.text(2, 41.8, "5  POOL", fontsize=14, weight="bold", color=INK)
box(ax, 2, 22.0, 30, 17.0, VIOLET, "masked mean over\nvalid nodes\ng = sum(m_i h_i)/sum(m_i)\ng: (B,128)", fs=11.5, weight="bold")
ax.text(17, 19.0, "padding never enters the mean", fontsize=11, ha="center", color=INK2)
ax.plot([136, 136, 22], [46.8, 44.3, 44.3], color=INK2, lw=2.2, zorder=1)
arrow(ax, (22, 44.3), (22, 39.2), lw=2.2)
ax.text(80, 45.6, "h4: (B,27,128)", fontsize=11.5, color=INK, ha="center", va="center")

ax.text(38, 41.8, "6  CONCATENATE AFTER POOLING  (B,149)", fontsize=14, weight="bold", color=INK)
x0 = 38
W = 46.0
widths = [W * 0.60, W * 0.24, W * 0.16]
cols = [VIOLET, YELLOW, MAGENTA]
labels = ["graph vector\n128 d", "protein\nembed.\n16 d", "scalars\n5 d"]
xx = x0
for c, w, lab in zip(cols, widths, labels):
    box(ax, xx, 26.0, w, 12.0, c, lab, fs=11, a=0.28, pad=0.3)
    xx += w
ax.text(x0 + W / 2, 23.0, "Embedding(3, 16) looked up from the protein id", fontsize=11, ha="center", color=INK2)
ax.text(x0 + W / 2, 19.8, "scalars z-scored on train rows only", fontsize=11, ha="center", color=INK2)
ax.text(x0 + W / 2, 15.0, "the protein enters here, not at the nodes:\nthe graph vector itself stays protein-free", fontsize=11, color=INK, ha="center", va="center", style="italic")
arrow(ax, (32.2, 30.5), (37.8, 30.5))

ax.text(90, 41.8, "7  MLP HEAD", fontsize=14, weight="bold", color=INK)
box(ax, 90, 22.0, 30, 17.0, VIOLET, "Linear 149 to 256\nGELU, Dropout 0.2\nLinear 256 to 1\noutput (B,)", fs=11.5, weight="bold")
arrow(ax, (84.2, 32.0), (89.8, 32.0))
ax.text(105, 19.0, "head: 38,657 parameters", fontsize=11, ha="center", color=INK2)

ax.text(126, 41.8, "8  BACK-MAP TO rscore", fontsize=14, weight="bold", color=INK)
box(ax, 126, 22.0, 32, 17.0, ORANGE, "y_hat in rank-gauss units\nclip to [-4,4], Phi(y_hat)\ninterpolate train quantiles\nof this protein", fs=11.2)
arrow(ax, (120.2, 32.0), (125.8, 32.0))
box(ax, 126, 6.5, 32, 12.0, ORANGE, "example (train row):\ny_hat = 1.454\npredicted rscore = 4.37\ntrue rscore = 36.01", fs=11.5, a=0.30, weight="bold")
arrow(ax, (142, 21.8), (142, 18.7), lw=1.8, ms=13)

ax.text(164, 100.2, "TRAINING TARGET AND LOSS", fontsize=14, weight="bold", color=INK)
box(ax, 162, 3.0, 36, 95.5, ORANGE, "", a=0.06)
ax.text(180, 95.5, "per-protein rank-gauss", fontsize=12.5, weight="bold", ha="center", va="center", color=INK)
ax.text(180, 90.5, "fitted on train rows only\nrscore has a heavy negative tail\n(min -249, skew -4.4 for PP7)", fontsize=11.2, ha="center", va="center", color=INK, linespacing=1.35)
ax.text(180, 82.5, r"$q=\frac{\#\{y_{train}<y\}+0.5}{n_p+1}$", fontsize=16, ha="center", va="center", color=INK)
ax.text(180, 76.5, r"$t=\Phi^{-1}(\mathrm{clip}(q,10^{-4},1-10^{-4}))$", fontsize=13.5, ha="center", va="center", color=INK)
ax.text(180, 72.6, "MS2 example: 36.01, q 0.99900, t 3.09", fontsize=11, ha="center", va="center", color=INK)

import sys
sys.path.insert(0, "/home/ec2-user/SageMaker/finalRUN")
sys.path.insert(0, "/home/ec2-user/SageMaker/finalRUN/MODEL/GNN")
import core
from MODEL.COMMON import data as D
from scipy.stats import norm
d, T = core.get_tensors()
tr, va = D.train_val("B")
y = T["y"].numpy().astype(float)
pr = T["prot"].numpy()
i = tr[pr[tr] == 1]
srt = np.sort(y[i])
q = (np.arange(len(srt)) + 0.5) / (len(srt) + 1)
ia = fig.add_axes([168 / 200, 52.0 / 112.5, 26 / 200, 16.5 / 112.5])
ia.plot(srt, norm.ppf(np.clip(q, 1e-4, 1 - 1e-4)), color=ORANGE, lw=2.6)
ia.scatter([EX["rscore"]], [EX["target_rg"]], s=60, color=INK, zorder=5)
ia.set_ylim(-4, 5.2)
ia.set_xlabel("MS2 train rscore", fontsize=10.5, color=INK, labelpad=1)
ia.set_ylabel("rank-gauss t", fontsize=10.5, color=INK, labelpad=1)
ia.tick_params(labelsize=10, colors=INK)
for s_ in ["top", "right"]:
    ia.spines[s_].set_visible(False)
ia.grid(alpha=0.25)
ia.annotate("36.01 -> 3.09", (EX["rscore"], EX["target_rg"]), (-50, 4.2), fontsize=10.5, color=INK, arrowprops=dict(arrowstyle="-", color=INK2), ha="center", va="center")

ax.text(180, 44.0, "loss and optimiser", fontsize=12.5, weight="bold", ha="center", va="center", color=INK)
ax.text(180, 39.8, r"Huber($\hat t$, t), $\delta=1$", fontsize=14, ha="center", va="center", color=INK)
ax.text(180, 31.5, "AdamW lr 2e-3, wd 1e-2\nOneCycle, batch 128\ngradient clip 1.0\nmax 60 epochs, patience 12\non validation macro Spearman", fontsize=11.2, ha="center", va="center", color=INK, linespacing=1.4)
ax.text(180, 22.0, "seeds 42, 123, 2026\nensemble = mean of seeds", fontsize=11.2, ha="center", va="center", color=INK, linespacing=1.4)
ax.text(180, 14.0, "prediction: Phi(y_hat), then\nthe protein's train quantiles", fontsize=11.2, ha="center", va="center", color=INK, linespacing=1.4)
ax.text(180, 7.0, "VAL macro Spearman (B):\n0.458 +- 0.003, 3 seeds", fontsize=11.5, weight="bold", ha="center", va="center", color=INK, linespacing=1.4)

fig.savefig(HERE / "gnn_architecture_detailed.png", dpi=250)
fig.savefig(HERE / "gnn_architecture_detailed.svg")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from fig_common import *

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["mathtext.fontset"] = "dejavusans"
fig = plt.figure(figsize=(20, 11.25), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 200)
ax.set_ylim(0, 112.5)
ax.axis("off")

ax.text(2, 108.5, "One GraphSAGE layer on the real example: nucleotide 6 (G) gathers its two backbone neighbours and its base-pair partner", fontsize=20, weight="bold", color=INK, va="center")
ax.text(2, 104.3, "MS2 wild-type RNA ACAUGAGGAUUACCCAUGU, block 1, trained locked checkpoint (seed 42, split B), numbers for the first 4 of 128 channels. Training-partition row.", fontsize=13, color=INK2, va="center")

S = 5.0
cx, cy = 45.0, 41.0
fcs = {6: tint(AQUA, 0.85), 5: tint(BLUE, 0.35), 7: tint(BLUE, 0.35), 13: tint(ORANGE, 0.45)}
pos = draw_hairpin(ax, cx, cy, S, node_fcs=fcs, fs=13, r=0.38, lw_bb=2.2, lw_bp=2.4)
for j, col, lab in [(5, BLUE, "h5"), (7, BLUE, "h7"), (13, ORANGE, "h13")]:
    p0 = np.array(pos[j])
    p1 = np.array(pos[6])
    v = p1 - p0
    v = v / np.linalg.norm(v)
    off = 0.0
    arrow(ax, tuple(p0 + v * S * 0.62), tuple(p1 - v * S * 0.62), color=col, lw=3.4, ms=22, z=7)
ax.text(pos[5][0] - 4.5, pos[5][1] + 0.0, "bulge A (5)\nbackbone\nweight 1/3", fontsize=12, ha="right", va="center", color=INK)
ax.text(pos[7][0] - 4.5, pos[7][1] - 0.5, "G (7)\nbackbone\nweight 1/3", fontsize=12, ha="right", va="center", color=INK)
ax.text(pos[13][0] + 4.0, pos[13][1] - 1.0, "C (13)\nbase-pair partner\nweight 1/3", fontsize=12, ha="left", va="center", color=INK)
ax.text(pos[6][0] + 0.0, pos[6][1] - 4.4, "", fontsize=12)
ax.text(2, 96.0, "degree of node 6 is 3, so each neighbour gets 1/3", fontsize=13, weight="bold", color=INK, va="center")
ax.text(2, 92.5, "row 6 of the row-normalised adjacency D^-1 A", fontsize=12, color=INK2, va="center")

box(ax, 70, 38, 128, 62, AQUA, "", a=0.05)
ax.text(73, 96.5, "Step by step for node 6 (first 4 channels, values are real)", fontsize=15, weight="bold", color=INK, va="center")
ax.text(73, 90.0, r"1. neighbour mean:  $\bar h_6=\frac{1}{3}(h_5+h_7+h_{13})$   (a row of the (B,27,27) matrix times H)", fontsize=14.5, color=INK, va="center")
ax.text(73, 83.0, r"2. two linear maps:  $z_6=W_s h_6+b_s\;+\;W_n \bar h_6$      $W_s,W_n\in\mathbb{R}^{128\times128}$, $b_s\in\mathbb{R}^{128}$, $W_n$ has no bias", fontsize=14.5, color=INK, va="center")
cA = EX["central_aggregation"]
rows = [
    (r"$W_s h_6+b_s$  (self part)", cA["self_h"]),
    (r"$W_n \bar h_6$  (neighbour part)", cA["neigh"]),
    (r"$z_6$  (sum)", cA["sum"]),
]
yy = 76.0
for lab, v in rows:
    ax.text(76, yy, lab, fontsize=13.5, color=INK, va="center")
    for k, val in enumerate(v):
        box(ax, 118 + k * 15, yy - 2.1, 13.5, 4.2, AQUA if "sum" in lab else GREY, f"{val:+.3f}", fs=13, a=0.25 if "sum" in lab else 0.12, lw=1.2, pad=0.4)
    ax.text(118 + 4 * 15 + 1, yy, "...", fontsize=14, color=INK, va="center")
    yy -= 6.2
ax.text(73, 57.0, r"3. $o_6=\mathrm{Dropout}_{0.2}(\mathrm{GELU}(\mathrm{LayerNorm}(z_6)))$,    4. $h_6' = h_6+o_6$,    then multiplied by the mask", fontsize=14.5, color=INK, va="center")
ax.text(73, 50.5, "All 19 nodes do this at the same time with the same weights: Z = H W_s^T + b_s + (D^-1 A) H W_n^T.", fontsize=13, color=INK, va="center")
ax.text(73, 46.0, "Same weights for backbone and pair neighbours: the layer cannot tell the edge types apart (only the sum A is used).", fontsize=13, color=INK, va="center")
ax.text(73, 41.5, "The 4 layers use separate weights; each layer has 32,896 parameters, plus LayerNorm 256.", fontsize=13, color=INK, va="center")

ax.text(2, 31.5, "What node 6 can see after k layers (k = 0 to 4); hop distance counted along backbone and pair edges", fontsize=15, weight="bold", color=INK, va="center")
hop = hops_from(6)
counts = EX["receptive_field_counts"]["6"]
shade = {0: 0.95, 1: 0.62, 2: 0.42, 3: 0.28, 4: 0.18}
for k in range(5):
    x0 = 30.0 + k * 36.0
    fcs = {}
    for n, h_ in hop.items():
        if h_ <= k:
            fcs[n] = tint(AQUA, shade[h_])
    draw_hairpin(ax, x0, 8.0, 2.3, node_fcs=fcs, fs=8.5, r=0.40, lw_bb=1.4, lw_bp=1.5, node_lw=0.9)
    ax.text(x0, 3.0, f"k = {k}: {counts[k]} of 19 nodes", fontsize=13, ha="center", va="center", color=INK, weight="bold")
ax.text(2, 19.0, "no single\nnucleotide\nsees all 19:\nthe mean pool\ncombines\nthe nodes", fontsize=11.5, color=INK2, va="center")

fig.savefig(HERE / "gnn_message_passing_example.png", dpi=250)
fig.savefig(HERE / "gnn_message_passing_example.svg")

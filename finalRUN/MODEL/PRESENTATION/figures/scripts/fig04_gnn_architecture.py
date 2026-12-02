import numpy as np
from style import *

fig, ax = plt.subplots(figsize=(15, 7.6))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")
ax.text(0, 0.99, "Locked GNN (sage_big_rg_scal): nucleotides as nodes, backbone and base-pair edges, protein and biological scalars added after pooling",
        fontsize=13, fontweight="bold", va="top")
ax.text(0, 0.955, "Configuration from MODEL/GNN/LOCKED_CONFIG.md, selected on split B validation only. Schematic with a 12-nt example.",
        fontsize=9.5, color=INK2, va="top")

seq = "GCAUGAGGAUCC"
st = "((((....))))"
n = len(seq)
xs = np.linspace(0.025, 0.285, n)
y0 = 0.62
ax.text(0.0, 0.88, "1  RNA graph", fontsize=11.5, fontweight="bold", color=BLUE)
pairs = [(0, 11), (1, 10), (2, 9), (3, 8)]
for i, j in pairs:
    xm = (xs[i] + xs[j]) / 2
    r = (xs[j] - xs[i]) / 2
    th = np.linspace(0, np.pi, 40)
    ax.plot(xm + r * np.cos(th), y0 + 0.03 + 0.85 * r * np.sin(th), color=ORANGE, lw=2)
for i in range(n - 1):
    ax.plot([xs[i], xs[i + 1]], [y0, y0], color=BLUE, lw=2.5)
for i in range(n):
    ax.add_patch(Circle((xs[i], y0), 0.0115, fc="white", ec=INK, lw=1.3, zorder=5))
    ax.text(xs[i], y0, seq[i], ha="center", va="center", fontsize=8.5, zorder=6, fontweight="bold")
    ax.text(xs[i], y0 - 0.032, st[i], ha="center", va="center", fontsize=8.5, color=INK2)
ax.text(0.155, y0 - 0.075, "sequence + dot-bracket structure (supplied, no held-out labels)", ha="center", fontsize=8.5, color=INK2)
ax.plot([0.0, 0.03], [0.485, 0.485], color=BLUE, lw=2.5)
ax.text(0.038, 0.485, "backbone edge", va="center", fontsize=8.5)
ax.plot([0.17, 0.2], [0.485, 0.485], color=ORANGE, lw=2)
ax.text(0.208, 0.485, "base-pair edge\n(from dot-bracket)", va="center", fontsize=8.5)
box(ax, 0.0, 0.36, 0.30, 0.09, "node features: learned nucleotide embedding\n+ learned position embedding", fc="#e8f1fc", ec=BLUE, fs=9)
ax.text(0.0, 0.30, "A backbone-only ablation zeroes the base-pair adjacency (same parameter count);\na no-edge control also exists.", fontsize=8.3, color=INK2, va="top")

arrow(ax, (0.31, 0.62), (0.345, 0.62), lw=2)
ax.text(0.34, 0.88, "2  Graph layers", fontsize=11.5, fontweight="bold", color=BLUE)
for k in range(4):
    box(ax, 0.345, 0.75 - k * 0.115, 0.17, 0.085, f"SAGE block {k + 1}", fc="#e8f1fc", ec=BLUE, fs=9.5, bold=True)
    if k < 3:
        arrow(ax, (0.43, 0.75 - k * 0.115), (0.43, 0.75 - k * 0.115 - 0.03), lw=1.4, ms=9)
ax.text(0.345, 0.20, "dense GraphSAGE: self + mean of neighbours\nresidual, LayerNorm, GELU, dropout 0.2\nhidden size 128", fontsize=8.5, color=INK2, va="top")
arrow(ax, (0.525, 0.55), (0.56, 0.55), lw=2)
ax.text(0.56, 0.88, "3  Pool", fontsize=11.5, fontweight="bold", color=BLUE)
box(ax, 0.56, 0.50, 0.075, 0.1, "mean\npool\n128-d", fc="#e8f1fc", ec=BLUE, fs=9, bold=True)
ax.text(0.5975, 0.45, "one vector per\nRNA, no protein\ninformation yet", ha="center", va="top", fontsize=8.3, color=INK2)

ax.text(0.665, 0.88, "4  After pooling", fontsize=11.5, fontweight="bold", color=BLUE)
box(ax, 0.665, 0.70, 0.14, 0.11, "protein id embedding\n16-d (PP7, MS2, Qb)", fc="#fdebe0", ec=ORANGE, fs=8.8)
box(ax, 0.665, 0.53, 0.14, 0.15, "5 biological scalars:\nmfe, edit distance to\nPP7, MS2, Qb wild types,\nown-WT distance\n(train-standardised)", fc="#e3f6f0", ec=AQUA, fs=8.3)
ax.text(0.665, 0.36, "Unseen proteins (C, D test):\nno id embedding; the protein-\nagnostic variant is used, with no\nheld-out-protein statistics.", fontsize=8.3, color=RED, va="top")
arrow(ax, (0.64, 0.55), (0.665, 0.60), lw=1.6, ms=10)
arrow(ax, (0.81, 0.75), (0.845, 0.62), lw=1.6, ms=10, rad=-0.1)
arrow(ax, (0.81, 0.60), (0.845, 0.60), lw=1.6, ms=10)
arrow(ax, (0.64, 0.52), (0.845, 0.57), lw=1.6, ms=10, rad=0.25)
ax.text(0.845, 0.88, "5  Head", fontsize=11.5, fontweight="bold", color=BLUE)
box(ax, 0.845, 0.50, 0.15, 0.2, "concatenate\n-> MLP (256)\n-> regression\noutput", fc="#e8f1fc", ec=BLUE, fs=9.5, bold=True)
arrow(ax, (0.92, 0.495), (0.92, 0.43), lw=2)
box(ax, 0.845, 0.31, 0.15, 0.115, "per-protein rank-gauss\nscore", fc=BLUE, ec=BLUE, fs=9.5, bold=True, tc="white")
arrow(ax, (0.92, 0.305), (0.92, 0.245), lw=2)
box(ax, 0.845, 0.13, 0.15, 0.11, "mapped back to\nrscore via train\nquantiles", fc=LIGHT, ec=GREY, fs=9)

ax.add_patch(FancyBboxPatch((0.0, 0.0), 0.78, 0.115, boxstyle="round,pad=0.003,rounding_size=0.01", fc="#f3f3f3", ec=GREY))
ax.text(0.01, 0.057, "Target and training: per-protein rank-gauss transform fitted on train rows only; Huber loss (delta 1); AdamW lr 2e-3, weight decay 1e-2,\n"
        "batch 128, OneCycle, up to 60 epochs, early stopping on validation macro Spearman (patience 12); seeds 42, 123, 2026.",
        fontsize=8.8, va="center")
save(fig, "fig04_gnn_architecture")

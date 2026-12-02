import numpy as np
from style import *

W, H = 14.0, 8.2


def hairpin(ax, x0, y0, h, g, rungs=5, labels=False, fs=9, loop_r=None):
    lr = loop_r or g
    ys = np.linspace(y0, y0 + h, rungs)
    ax.plot([x0 - g, x0 - g], [y0, ys[-1]], color=INK, lw=2.4, solid_capstyle="round")
    ax.plot([x0 + g, x0 + g], [y0, ys[-1]], color=INK, lw=2.4, solid_capstyle="round")
    for y in ys:
        ax.plot([x0 - g, x0 + g], [y, y], color=ORANGE, lw=1.4, alpha=0.9)
    th = np.linspace(0, np.pi, 40)
    ax.plot(x0 + g * np.cos(th), ys[-1] + lr * 1.0 * np.sin(th), color=INK, lw=2.4)
    if labels:
        ax.add_patch(Circle((x0 - g - 0.13, ys[1] + (ys[2] - ys[1]) * 0.5), 0.14, fc=YELLOW, ec=INK2, lw=0.8, zorder=5))
        ax.text(x0 + g + 0.3, ys[-1] + lr * 0.6, "loop", fontsize=fs, va="center")
        ax.text(x0 + g + 0.3, ys[3], "upper stem", fontsize=fs, va="center")
        ax.text(x0 - g - 0.4, ys[1] + (ys[2] - ys[1]) * 0.5, "bulge", fontsize=fs, va="center", ha="right")
        ax.text(x0 + g + 0.3, ys[0] + 0.1, "lower stem", fontsize=fs, va="center")


fig, ax = plt.subplots(figsize=(W, H))
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.set_aspect("equal")
ax.axis("off")
ax.text(0, 8.1, "The assay: a coat protein bound to an RNA hairpin after the start codon switches off a fluorescent reporter in living E. coli",
        fontsize=13, fontweight="bold", va="top")
ax.text(0, 7.7, "Katz et al. 2021 screen (CC BY 4.0), 25,063 measurements: 9,850 designed hairpins (14 to 27 nt) x 3 phage coat proteins (PP7, MS2, Qb). Schematic, not to scale.",
        fontsize=9.5, color=INK2, va="top")

ax.text(0, 7.2, "1  Construct", fontsize=11.5, fontweight="bold", color=BLUE)
y = 5.7
ax.add_patch(Rectangle((0, y), 0.9, 0.3, fc=GREY, ec="none"))
ax.text(0.45, y - 0.12, "5' UTR + RBS", ha="center", va="top", fontsize=8, color=INK2)
ax.add_patch(Rectangle((0.9, y - 0.05), 0.7, 0.4, fc=BLUE, ec="none"))
ax.text(1.25, y + 0.15, "AUG", ha="center", va="center", fontsize=8.5, color="white", fontweight="bold")
ax.plot([1.6, 2.9], [y + 0.15, y + 0.15], color=INK, lw=2.4)
hairpin(ax, 2.25, y + 0.15, 0.7, 0.2, rungs=4, loop_r=0.25)
ax.add_patch(Rectangle((2.9, y - 0.05), 3.3, 0.4, fc="#d93a52", ec="none"))
ax.text(4.55, y + 0.15, "mCherry coding sequence", ha="center", va="center", fontsize=9, color="white", fontweight="bold")
ax.text(0, 4.95, "Reporter mRNA: the aptamer (variable part) sits one base past the start\ncodon, inside the ribosome initiation region.", fontsize=9, color=INK2, va="top")
hairpin(ax, 4.0, 3.3, 1.0, 0.4, rungs=5, labels=True, fs=9, loop_r=0.45)
ax.text(4.0, 3.15, "the designed hairpin: lower stem, bulge, upper stem, loop", ha="center", va="top", fontsize=8.5, color=INK2)
ax.add_patch(Circle((0.85, 4.0), 0.55, fc="#6fb7f0", ec=BLUE, lw=1.5))
ax.text(0.85, 4.0, "coat protein\n-GFP", ha="center", va="center", fontsize=8.5)
ax.text(0.85, 3.3, "PP7, MS2 or Qb\ninduced separately", ha="center", va="top", fontsize=8.5, color=INK2)

ax.text(6.9, 7.2, "2  Two outcomes", fontsize=11.5, fontweight="bold", color=BLUE)
ax.add_patch(FancyBboxPatch((6.9, 4.6), 3.4, 2.4, boxstyle="round,pad=0.02,rounding_size=0.1", fc="#fff6e0", ec=GREY))
ax.text(7.05, 6.85, "no protein bound", fontsize=9.5, fontweight="bold", va="top")
ax.plot([7.1, 9.0], [5.7, 5.7], color=INK, lw=2.4)
ax.add_patch(Circle((7.8, 5.7), 0.28, fc="#ffe27a", ec=INK2))
ax.text(7.8, 5.7, "ribo-\nsome", ha="center", va="center", fontsize=6.5)
arrow(ax, (8.15, 5.7), (9.0, 5.7), color=GREEN, lw=2.5)
ax.text(8.6, 4.85, "translation proceeds:\nbright mCherry", ha="center", va="center", fontsize=8.8)
ax.add_patch(FancyBboxPatch((10.5, 4.6), 3.4, 2.4, boxstyle="round,pad=0.02,rounding_size=0.1", fc="#e8f1fc", ec=GREY))
ax.text(10.65, 6.85, "protein bound to the hairpin", fontsize=9.5, fontweight="bold", va="top")
ax.plot([10.7, 12.0], [5.4, 5.4], color=INK, lw=2.4)
hairpin(ax, 12.0, 5.4, 0.6, 0.22, rungs=4, loop_r=0.22)
ax.add_patch(Circle((12.0, 6.0), 0.3, fc="#6fb7f0", ec=BLUE, lw=1.5, zorder=6))
ax.text(12.0, 6.0, "P", ha="center", va="center", fontsize=10, fontweight="bold", zorder=7)
ax.plot([12.2, 13.0], [5.4, 5.4], color=INK, lw=2.4)
for dx, dy in [(1, 1), (1, -1)]:
    ax.plot([13.2 - dx * 0.15, 13.2 + dx * 0.15], [5.4 - dy * 0.15, 5.4 + dy * 0.15], color=RED, lw=3)
ax.text(12.2, 4.85, "protein covers the RBS: translation\nblocked, dim mCherry", ha="center", va="center", fontsize=8.8)
ax.text(6.9, 4.3, "Specificity is structural: loop or bulge mutations abolish binding, stem changes that\nkeep the pairing are largely tolerated. Decisive positions are far apart in sequence\nbut close in the fold.",
        fontsize=8.8, color=INK2, va="top")

ax.text(0, 2.55, "3  Readout: from fluorescence to rscore", fontsize=11.5, fontweight="bold", color=BLUE)
steps = [("6 inducer\nconcentrations", "protein level is varied\non purpose"), ("sort into 8\nmCherry bins", "per library and\nconcentration"),
         ("dose-response\nsummary", "slope, R2, s.d. over the\n3 highest bins"), ("log-likelihood\nratio", "positive-control vs\nnegative-control Gaussian")]
x = 0.0
for a, b in steps:
    box(ax, x, 1.5, 2.5, 0.8, a, fc="#e8f1fc", ec=BLUE, fs=9.5, bold=True)
    ax.text(x + 1.25, 1.4, b, ha="center", va="top", fontsize=8, color=INK2)
    arrow(ax, (x + 2.55, 1.9), (x + 3.0, 1.9), lw=1.8)
    x += 3.05
box(ax, 12.2, 1.5, 1.8, 0.8, "rscore", fc=BLUE, ec=BLUE, fs=14, bold=True, tc="white")
ax.text(13.1, 1.4, "the label; binder threshold 3.5\nrange -249 to 43, median -0.86", ha="center", va="top", fontsize=8, color=INK2)
ax.add_patch(FancyBboxPatch((0, 0.0), 14.0, 0.7, boxstyle="round,pad=0.02,rounding_size=0.1", fc="#fdebe0", ec=ORANGE, lw=1.4))
ax.text(7.0, 0.35, "rscore is NOT a binding affinity or dissociation constant: it measures how well an aptamer responds to induction in a cell, so expression, folding and ribosome\n"
        "accessibility feed into it. A very negative rscore means the reporter went UP with induction, not that binding was merely weak.",
        ha="center", va="center", fontsize=9)
save(fig, "fig01_problem_assay")

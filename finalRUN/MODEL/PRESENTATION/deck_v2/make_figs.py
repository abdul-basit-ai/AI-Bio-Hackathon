import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
from matplotlib import font_manager

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)

for _f in ("/usr/share/fonts/urw-base35/NimbusSans-Regular.otf", "/usr/share/fonts/urw-base35/NimbusSans-Bold.otf"):
    if os.path.exists(_f):
        font_manager.fontManager.addfont(_f)
names = {f.name for f in font_manager.fontManager.ttflist}
FONT = "Nimbus Sans" if "Nimbus Sans" in names else "DejaVu Sans"
plt.rcParams.update({
    "font.family": [FONT, "DejaVu Sans"], "font.size": 12, "axes.edgecolor": "#BBBBBB", "axes.labelcolor": "#444444",
    "xtick.color": "#555555", "ytick.color": "#333333", "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 220, "figure.dpi": 110,
})

TXT = "#191919"
TXT2 = "#666666"
GRID = "#E6E6E6"
C = {
    "classical": "#f47230", "deep": "#00b894", "found": "#6a4ce2", "ext": "#ee7fac",
    "gnn": "#257de0", "gnn2": "#1757ac", "gnn3": "#0e3d7e", "ref": "#9A9A9A",
}
P_TRAIN, P_VAL, P_TEST, P_EXC = "#257de0", "#00b894", "#f47230", "#D9D9D9"


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def split_schematic():
    nrow = 12
    def A(r, p):
        return [0, 0, 1, 0, 0, 2, 0, 0, 1, 0, 2, 0][r]
    def B(r, p):
        return [0, 0, 0, 3, 1, 1, 3, 0, 0, 3, 2, 2][r]
    def Cc(r, p):
        if p == 0:
            return 2
        return [0, 0, 0, 3, 1, 1, 3, 0, 0, 0, 0, 0][r]
    def D(r, p):
        b = B(r, p)
        if p == 0:
            return 2 if b == 2 else 3
        return 3 if b == 2 else b
    def E(r, p):
        return [0, 0, 0, 0, 0, 0, 0, 1, 2, 2, 2, 2][r]
    specs = [
        ("A", "RNA site", "Each RNA site goes to\none partition", A),
        ("B", "Neighbourhood", "Test RNAs are ≥3 edits\nfrom train (buffer)", B),
        ("C", "Protein out", "One protein unseen\nin training", Cc),
        ("D", "Dual cold", "Unseen protein AND\nunseen neighbourhood", D),
        ("E", "WT distance", "Train near wild type,\ntest far from it", E),
    ]
    cols = [P_TRAIN, P_VAL, P_TEST, P_EXC]
    fig, axes = plt.subplots(1, 5, figsize=(13, 4.6))
    for ax, (key, title, desc, f) in zip(axes, specs):
        for r in range(nrow):
            for p in range(3):
                ax.add_patch(FancyBboxPatch((p * 1.0 + 0.06, nrow - 1 - r + 0.08), 0.88, 0.84,
                                            boxstyle="round,pad=0,rounding_size=0.12", lw=0,
                                            color=cols[f(r, p)]))
        ax.set_xlim(-0.05, 3.05)
        ax.set_ylim(-0.1, nrow + 0.1)
        ax.set_xticks([0.5, 1.5, 2.5])
        ax.set_xticklabels(["PP7", "MS2", "Qβ"], fontsize=11)
        ax.set_yticks([])
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.text(0.02, 1.03, key, transform=ax.transAxes, fontsize=24, color=TXT, fontweight="bold", va="bottom")
        ax.text(0.22, 1.035, title, transform=ax.transAxes, fontsize=14, color=TXT, va="bottom")
        ax.text(0.5, -0.1, desc, transform=ax.transAxes, fontsize=11, color=TXT2, ha="center", va="top")
        if key in ("B", "D"):
            ax.annotate("", xy=(3.18, 9.5), xytext=(3.18, 7.5), annotation_clip=False,
                        arrowprops=dict(arrowstyle="<->", color=TXT2, lw=1))
            ax.text(3.28, 8.5, "buffer", rotation=90, va="center", fontsize=9.5, color=TXT2, clip_on=False)
        if key == "E":
            ax.annotate("", xy=(-0.2, 0.2), xytext=(-0.2, nrow - 0.2), annotation_clip=False,
                        arrowprops=dict(arrowstyle="->", color=TXT2, lw=1))
            ax.text(-0.38, nrow / 2, "distance from wild type", rotation=90, va="center", ha="center",
                    fontsize=9.5, color=TXT2, clip_on=False)
    axes[0].text(-0.3, nrow / 2, "RNA neighbourhoods (clusters)", rotation=90, va="center", ha="center",
                 fontsize=10, color=TXT2)
    hs = [Rectangle((0, 0), 1, 1, color=c) for c in cols]
    fig.legend(hs, ["Train", "Validation", "Test (opened once)", "Excluded / buffer"], loc="lower center",
               ncol=4, frameon=False, fontsize=12.5, bbox_to_anchor=(0.5, -0.2), handlelength=1.2, handleheight=1.2)
    fig.subplots_adjust(wspace=0.35)
    save(fig, "split_schematic.png")


def split_distance():
    data = [
        ("A", [0.0, 0.243, 0.422, 0.163, 0.172]),
        ("B", [0.0, 0.0, 0.0, 0.286, 0.714]),
        ("C", [0.804, 0.009, 0.040, 0.060, 0.087]),
        ("D", [0.0, 0.0, 0.0, 0.292, 0.708]),
        ("E", [0.0, 0.0, 0.309, 0.140, 0.551]),
    ]
    bins = ["0 (same RNA, other protein)", "1 edit", "2 edits", "3 edits", "≥4 edits"]
    colors = ["#E9C8B5", "#f6b48f", "#f47230", "#6aabf1", "#1757ac"]
    fig, ax = plt.subplots(figsize=(13, 2.3))
    for i, (k, v) in enumerate(data):
        left = 0
        for j, x in enumerate(v):
            if x > 0:
                ax.barh(i, x, left=left, color=colors[j], height=0.68, edgecolor="white", linewidth=2)
                if x > 0.07:
                    ax.text(left + x / 2, i, f"{x*100:.0f}%", ha="center", va="center", fontsize=10,
                            color="white" if j in (2, 3, 4) else TXT)
            left += x
    ax.set_yticks(range(5))
    ax.set_yticklabels([d[0] for d in data], fontsize=13, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("Test sequences: edit distance to the nearest training sequence", fontsize=13, color=TXT,
                 loc="left", fontweight="bold")
    hs = [Rectangle((0, 0), 1, 1, color=c) for c in colors]
    ax.legend(hs, bins, ncol=5, frameon=False, fontsize=10.5, loc="upper center", bbox_to_anchor=(0.5, -0.02))
    save(fig, "split_distance.png")


def hbar(name, rows, ref=None, xlim=(0.25, 0.48), title=None, xlabel="macro per-protein Spearman, split B validation", w=7.4, h=4.6):
    fig, ax = plt.subplots(figsize=(w, h))
    y = list(range(len(rows)))
    for i, (lab, v, col, bold) in enumerate(rows):
        ax.barh(i, v - xlim[0], left=xlim[0], color=col, height=0.62, alpha=1.0 if bold else 0.55)
        ax.text(v + 0.003, i, f"{v:.3f}", va="center", fontsize=11, color=TXT, fontweight="bold" if bold else "normal")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=11.5)
    for t, r in zip(ax.get_yticklabels(), rows):
        if r[3]:
            t.set_fontweight("bold")
    ax.invert_yaxis()
    ax.set_xlim(*xlim)
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(xlabel, fontsize=11)
    if ref:
        for lab, v, col in ref:
            ax.axvline(v, color=col, ls="--", lw=1.6)
            ax.text(v, -0.75, lab, color=col, fontsize=10.5, ha="right", va="bottom", fontweight="bold")
    if title:
        ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=TXT, pad=22)
    save(fig, name)


def classical():
    c = C["classical"]
    rows = [("ExtraTrees, rank-gauss", 0.404, c, True), ("ExtraTrees", 0.384, c, False), ("Random forest", 0.380, c, False),
            ("CatBoost", 0.374, c, False), ("LightGBM", 0.368, c, False), ("Ridge", 0.366, c, False),
            ("SVR", 0.365, c, False), ("Elastic net", 0.361, c, False), ("XGBoost", 0.357, c, False)]
    hbar("classical.png", rows, ref=[("locked GNN 0.458", 0.458, C["gnn"])], xlim=(0.30, 0.48))


def deep():
    c = C["deep"]
    rows = [("CNN seq+struct, id, rank-gauss", 0.397, c, True), ("CNN seq+struct, per protein, rank-gauss", 0.392, c, False),
            ("CNN seq+struct, per protein", 0.382, c, False), ("CNN seq+struct, protein id", 0.381, c, False),
            ("Multitask CNN, per-protein heads", 0.380, c, False), ("Transformer, struct + id", 0.376, c, False),
            ("CNN seq+struct, protein-agnostic", 0.366, c, False), ("CNN sequence only", 0.349, c, False),
            ("BiGRU + structure", 0.338, c, False)]
    hbar("deep.png", rows, ref=[("locked GNN 0.458", 0.458, C["gnn"])], xlim=(0.30, 0.48))


def outside():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.6, 4.4), gridspec_kw=dict(width_ratios=[1.05, 1], wspace=0.55))
    rows = [("M3 cross-attention (Omni + ESM-2)", 0.347, C["found"]), ("OmniBinder-XL, frozen block 10", 0.323, C["found"]),
            ("CORAL, last 4 RNA blocks adapted", 0.306, C["found"])]
    for i, (lab, v, col) in enumerate(rows):
        a1.barh(i, v - 0.2, left=0.2, color=col, height=0.6)
        a1.text(v + 0.004, i, f"{v:.3f}", va="center", fontsize=11, color=TXT)
    a1.set_yticks(range(3))
    a1.set_yticklabels([r[0] for r in rows], fontsize=11.5)
    a1.invert_yaxis()
    a1.set_xlim(0.2, 0.48)
    a1.axvline(0.458, color=C["gnn"], ls="--", lw=1.6)
    a1.text(0.458, -0.7, "locked GNN 0.458", color=C["gnn"], fontsize=10.5, ha="right", va="bottom", fontweight="bold")
    a1.xaxis.grid(True, color=GRID)
    a1.set_axisbelow(True)
    a1.spines["left"].set_visible(False)
    a1.tick_params(axis="y", length=0)
    a1.set_xlabel("macro Spearman, split B validation", fontsize=11)
    a1.set_title("Pretrained models alone", loc="left", fontsize=13, fontweight="bold", pad=22)
    d = [("+ external MS2 affinity", 0.005, -0.001, 0.011, C["ext"]),
         ("GNN + frozen Omni", -0.012, -0.031, 0.006, C["found"]),
         ("GNN + frozen CORAL", -0.067, -0.099, -0.034, C["found"])]
    for i, (lab, v, lo, hi, col) in enumerate(d):
        a2.plot([lo, hi], [i, i], color=col, lw=2.5, solid_capstyle="round")
        a2.plot(v, i, "o", ms=11, color=col, mec="white", mew=2)
        a2.text(hi + 0.004, i, f"{v:+.3f}", va="center", fontsize=11, color=TXT)
    a2.axvline(0, color="#444444", lw=1.2)
    a2.set_yticks(range(3))
    a2.set_yticklabels([r[0] for r in d], fontsize=11.5)
    a2.invert_yaxis()
    a2.set_xlim(-0.11, 0.04)
    a2.set_ylim(2.6, -0.6)
    a2.xaxis.grid(True, color=GRID)
    a2.set_axisbelow(True)
    a2.spines["left"].set_visible(False)
    a2.tick_params(axis="y", length=0)
    a2.set_xlabel("Δ macro Spearman, split B TEST (95% CI)", fontsize=11)
    a2.set_title("Adding outside information", loc="left", fontsize=13, fontweight="bold", pad=22)
    a2.text(0.002, 2.45, "no gain →", fontsize=10, color=TXT2)
    save(fig, "outside.png")


def gnn_prior():
    rows = [("A", 0.449, 0.446, "n.s."), ("B", 0.407, 0.423, "suggestive"), ("E", 0.415, 0.405, "n.s."),
            ("C · PP7", 0.384, 0.392, "n.s."), ("C · MS2", 0.342, 0.358, "supported"), ("C · Qβ", 0.393, 0.432, "supported"),
            ("D · PP7", 0.281, 0.290, "n.s."), ("D · MS2", 0.380, 0.372, "n.s."), ("D · Qβ", 0.348, 0.363, "n.s.")]
    fig, ax = plt.subplots(figsize=(7.6, 4.9))
    for i, (lab, v1, v2, verd) in enumerate(rows):
        ax.plot([v1, v2], [i, i], color="#C9C9C9", lw=3, zorder=1)
        ax.plot(v1, i, "o", ms=11, color=C["gnn"], mec="white", mew=2, zorder=2)
        ax.plot(v2, i, "D", ms=10, color=C["gnn3"], mec="white", mew=2, zorder=3)
        ax.text(0.465, i, verd, va="center", fontsize=10.5, color=TXT if verd != "n.s." else TXT2,
                fontweight="bold" if verd == "supported" else "normal")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=12)
    ax.invert_yaxis()
    ax.set_xlim(0.26, 0.5)
    ax.axhspan(2.5, 5.5, color="#F3F7FD", zorder=0)
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("TEST Spearman (3-seed ensemble)", fontsize=11)
    ax.plot([], [], "o", ms=10, color=C["gnn"], label="GNN baseline (v1)")
    ax.plot([], [], "D", ms=9, color=C["gnn3"], label="GNN_prior (+ crystal templates)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, 1.13), ncol=2, frameon=False, fontsize=11)
    ax.text(0.465, -0.85, "paired CI", fontsize=10, color=TXT2, fontweight="bold")
    save(fig, "gnn_prior.png")


def gnn_v3():
    rows = [("v3e  flanking context", 0.0079, -0.0030, 0.0198, 183273),
            ("v3c  wild-type structure scalars", -0.0017, -0.0137, 0.0097, 182473),
            ("v3d  typed edges", -0.0045, -0.0159, 0.0073, 249289),
            ("v3a  nucleotide roles", -0.0050, -0.0173, 0.0075, 182345),
            ("v3b  soft base-pair probabilities", -0.0053, -0.0169, 0.0074, 246857)]
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    ax.axvspan(-0.03, 0.005, color="#F5F5F5", zorder=0)
    ax.axvline(0.005, color=C["classical"], ls="--", lw=1.4)
    ax.text(0.0055, -0.75, "pre-registered bar +0.005", color=C["classical"], fontsize=10, va="bottom")
    for i, (lab, v, lo, hi, n) in enumerate(rows):
        ax.plot([lo, hi], [i, i], color=C["gnn2"], lw=2.5, solid_capstyle="round")
        ax.plot(v, i, "o", ms=11, color=C["gnn2"], mec="white", mew=2)
    ax.axvline(0, color="#444444", lw=1.2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=11.5)
    ax.invert_yaxis()
    ax.set_xlim(-0.025, 0.03)
    ax.set_ylim(4.5, -0.9)
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("difference vs GNN baseline, split B validation (95% CI)", fontsize=11)
    save(fig, "gnn_v3.png")


def final():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.4, 5.4), gridspec_kw=dict(width_ratios=[1, 1], wspace=0.75))
    rows = [
        ("CORAL (pretrained)", 0.288, 0.247, 0.332, C["found"], 0),
        ("OmniBinder-XL (pretrained)", 0.297, 0.259, 0.335, C["found"], 0),
        ("Ridge", 0.343, 0.301, 0.384, C["classical"], 0),
        ("CNN seq+struct", 0.344, 0.303, 0.384, C["deep"], 0),
        ("ExtraTrees", 0.377, 0.335, 0.421, C["classical"], 0),
        ("Trees + external affinity", 0.381, 0.339, 0.423, C["ext"], 0),
        ("GNN backbone only", 0.387, 0.348, 0.427, C["gnn"], 1),
        ("GNN baseline (locked)", 0.407, 0.367, 0.448, C["gnn"], 2),
        ("GNN 4 architectures × 3 seeds", 0.418, 0.378, 0.458, C["gnn2"], 2),
        ("GNN_prior (post-hoc)", 0.423, None, None, C["gnn3"], 2),
    ]
    for i, (lab, v, lo, hi, col, g) in enumerate(rows):
        if lo is not None:
            a1.plot([lo, hi], [i, i], color=col, lw=2.2, alpha=0.45, solid_capstyle="round")
        a1.plot(v, i, "o" if g < 2 else "D", ms=11 if g < 2 else 12, color=col, mec="white", mew=2)
        a1.text(0.47, i, f"{v:.3f}", va="center", fontsize=11, color=TXT, fontweight="bold" if g == 2 else "normal")
    a1.axhspan(6.5, 9.5, color="#EEF4FC", zorder=0)
    a1.set_yticks(range(len(rows)))
    a1.set_yticklabels([r[0] for r in rows], fontsize=11.5)
    for t, r in zip(a1.get_yticklabels(), rows):
        if r[5] == 2:
            t.set_fontweight("bold")
    a1.invert_yaxis()
    a1.set_xlim(0.23, 0.49)
    a1.xaxis.grid(True, color=GRID)
    a1.set_axisbelow(True)
    a1.spines["left"].set_visible(False)
    a1.tick_params(axis="y", length=0)
    a1.set_xlabel("held-out TEST, split B, macro Spearman (95% CI)", fontsize=11)
    a1.set_title("Every family on the locked test set", loc="left", fontsize=13.5, fontweight="bold")
    steps = [("No edges (bag of nucleotides)", 0.333), ("+ backbone edges", 0.384), ("+ base pairs, protein at head", 0.400),
             ("+ rank-gauss target", 0.443), ("+ row scalars, SAGE = baseline", 0.458), ("4 architectures × 3 seeds", 0.470)]
    vals = [x[1] for x in steps]
    for i, (lab, v) in enumerate(steps):
        col = C["gnn3"] if i == 5 else (C["gnn2"] if i == 4 else C["gnn"])
        a2.barh(i, v - 0.30, left=0.30, color=col, height=0.62, alpha=1 if i >= 3 else 0.6)
        d = "" if i == 0 else f"  (+{v-vals[i-1]:.3f})"
        a2.text(v + 0.003, i, f"{v:.3f}{d}", va="center", fontsize=10.5, color=TXT, fontweight="bold" if i == 4 else "normal",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    for lab, v, col, yy in [("best trees 0.404 ", 0.404, C["classical"], ("left", 6.35)), ("best CNN 0.397 ", 0.397, C["deep"], ("right", 6.9)), ("best pretrained 0.347 ", 0.347, C["found"], ("right", 6.35))]:
        a2.axvline(v, color=col, ls="--", lw=1.4, zorder=0)
        a2.text(v + (0.002 if yy[0] == "left" else -0.002), yy[1], lab.strip(), color=col, fontsize=9.5, ha=yy[0], va="center", fontweight="bold")
    a2.set_yticks(range(len(steps)))
    a2.set_yticklabels([x[0] for x in steps], fontsize=11)
    for t, x in zip(a2.get_yticklabels(), steps):
        if "baseline" in x[0]:
            t.set_fontweight("bold")
    a2.set_ylim(7.3, -0.6)
    a2.set_xlim(0.30, 0.52)
    a2.xaxis.grid(True, color=GRID)
    a2.set_axisbelow(True)
    a2.spines["left"].set_visible(False)
    a2.tick_params(axis="y", length=0)
    a2.set_xlabel("split B validation, macro Spearman", fontsize=11)
    a2.set_title("Why the GNN wins: each design step", loc="left", fontsize=13.5, fontweight="bold")
    save(fig, "final.png")


if __name__ == "__main__":
    split_schematic()
    split_distance()
    classical()
    deep()
    outside()
    gnn_prior()
    gnn_v3()
    final()
    print(sorted(os.listdir(OUT)))

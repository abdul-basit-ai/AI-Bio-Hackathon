import json
from pathlib import Path

import numpy as np
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch

HERE = Path(__file__).resolve().parent
R = json.load(open(HERE / "verify_results.json"))
EX = R["example"]

INK = "#191919"
INK2 = "#555555"
BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
YELLOW = "#f2a600"
MAGENTA = "#ee7fac"
VIOLET = "#6a4ce2"
RED = "#ec4647"
GREY = "#8a8a8a"


def tint(c, a=0.18):
    c = c.lstrip("#")
    rgb = np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)]) / 255.0
    return tuple(1 - a * (1 - rgb))


def box(ax, x, y, w, h, color, text="", fs=12, a=0.16, ec=None, lw=1.6, ha="center", weight="normal", tc=INK, z=2, pad=0.6, ls="-"):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={pad}", fc=tint(color, a), ec=ec or color, lw=lw, zorder=z, ls=ls)
    ax.add_patch(p)
    if text:
        if ha == "center":
            ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, weight=weight, zorder=z + 1, linespacing=1.25)
        else:
            ax.text(x + 1.0, y + h / 2, text, ha="left", va="center", fontsize=fs, color=tc, weight=weight, zorder=z + 1, linespacing=1.25)
    return p


def arrow(ax, p0, p1, color=INK2, lw=2.2, rad=0.0, ms=16, z=4, ls="-"):
    a = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=color, connectionstyle=f"arc3,rad={rad}", zorder=z, ls=ls, shrinkA=0, shrinkB=0)
    ax.add_patch(a)
    return a


def hairpin_coords():
    c = {}
    for i in range(5):
        c[i] = (-1.0, float(i))
    c[5] = (-2.1, 5.0)
    c[6] = (-1.0, 6.0)
    c[7] = (-1.0, 7.0)
    for k, n in enumerate([8, 9, 10, 11]):
        ang = np.deg2rad(150 - 40 * k)
        c[n] = (1.9 * np.cos(ang), 6.6 + 1.9 * np.sin(ang))
    c[12] = (1.0, 7.0)
    c[13] = (1.0, 6.0)
    for k, n in enumerate([14, 15, 16, 17, 18]):
        c[n] = (1.0, 4.0 - k)
    return c


def draw_hairpin(ax, cx, cy, s, node_fc=None, node_ec=None, fs=10, r=0.42, bb_color=BLUE, bp_color=ORANGE, lw_bb=2.4, lw_bp=2.6, labels=True, node_lw=1.4, node_fcs=None):
    c = hairpin_coords()
    seq = EX["aptamer_rna"]
    pos = {i: (cx + s * x, cy + s * y) for i, (x, y) in c.items()}
    for i in range(18):
        ax.plot([pos[i][0], pos[i + 1][0]], [pos[i][1], pos[i + 1][1]], color=bb_color, lw=lw_bb, zorder=2, solid_capstyle="round")
    for i, j in EX["pairs"]:
        ax.plot([pos[i][0], pos[j][0]], [pos[i][1], pos[j][1]], color=bp_color, lw=lw_bp, ls=(0, (3, 1.6)), zorder=2)
    for i in range(19):
        fc = "white" if node_fcs is None else node_fcs.get(i, "white")
        ax.add_patch(Circle(pos[i], r * s, fc=fc, ec=node_ec or INK, lw=node_lw, zorder=5))
        if labels:
            ax.text(pos[i][0], pos[i][1], seq[i], ha="center", va="center", fontsize=fs, color=INK, zorder=6, weight="bold")
    return pos


def hops_from(src):
    adj = np.array(EX["A_all"])[:19, :19]
    d = {src: 0}
    fr = [src]
    while fr:
        nx = []
        for i in fr:
            for j in np.nonzero(adj[i])[0]:
                if j not in d:
                    d[int(j)] = d[i] + 1
                    nx.append(int(j))
        fr = nx
    return d

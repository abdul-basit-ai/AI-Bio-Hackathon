"""Figure 2: the contact model on structures it never saw. usage: 21_fig_contact.py RESULTS_DIR OUT_PNG"""
import json, sys, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import fig_style as S
S.setup()
R, OUT = sys.argv[1:3]
V = json.load(open(f"{R}/contact_validation.json")); M = np.load(f"{R}/contact_validation_maps.npz")
models = [("random_init", "random weights", S.GRAY), ("no3d", "no 3D input", S.ORANGE), ("main", "full model", S.BLUE)]
sets = [("val", "held-out PDB\nprotein families"), ("test", "second held-out\nPDB set"), ("coat", "coat-protein\ncomplexes"), ("dimers", "the 3 assay\ndimers")]
fig = plt.figure(figsize=(13, 5.6)); gs = GridSpec(2, 5, figure=fig, width_ratios=[1.5, 1.5, 1, 1, 1], wspace=0.45, hspace=0.35)
ax = fig.add_subplot(gs[:, 0:2]); w = 0.26
for k, (m, lab, c) in enumerate(models):
    vals = [V[m][s]["auroc"] for s, _ in sets]
    xs = np.arange(len(sets)) + (k - 1) * (w + 0.02)
    ax.bar(xs, vals, w, color=c, label=lab, lw=0)
    for x, v in zip(xs, vals): ax.text(x, v + 0.012, f"{v:.2f}", ha="center", fontsize=7.5, color=S.INK2)
ax.axhline(0.5, color=S.INK2, lw=1, ls=(0, (4, 3))); ax.text(-0.46, 0.505, "chance", ha="left", va="bottom", fontsize=8, color=S.INK2)
ax.set_xticks(range(len(sets))); ax.set_xticklabels([l for _, l in sets], fontsize=8.5); ax.set_ylim(0.3, 1.0); ax.set_ylabel("AUROC of residue-nucleotide contact (6 A)")
ax.set_title("Seeing the 3D structure is what lets it find contacts", fontsize=10.5); ax.legend(loc="upper left", fontsize=8.5, ncol=1, bbox_to_anchor=(0.0, 1.0))
ax.grid(axis="x", visible=False)
# true vs predicted example maps (full model), interface = residues with any contact
names = {"PP7": "PP7 (2QUX)", "MS2": "MS2 (1ZDI)", "Qb": "Q$\\beta$ (4L8H)"}
for j, p in enumerate(["PP7", "MS2", "Qb"]):
    T = M[f"main_{p}__true"].astype(np.float32) < 6; P = 1 / (1 + np.exp(-M[f"main_{p}__pred"].astype(np.float32)))
    rows = np.where(T.any(1))[0]; lo, hi = max(rows.min() - 6, 0), min(rows.max() + 7, T.shape[0])
    for i, (A, ttl, cm) in enumerate([(T, "crystal contacts", "Greys"), (P, "predicted (no pose given)", "Blues")]):
        a = fig.add_subplot(gs[i, 2 + j]); a.imshow(A[lo:hi], aspect="auto", cmap=cm, vmin=0, vmax=1 if i == 0 else max(P[lo:hi].max(), 0.3), interpolation="nearest")
        a.grid(False); a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values(): s.set_visible(True); s.set_color(S.AXIS)
        if i == 0: a.set_title(names[p], fontsize=9.5, loc="center")
        if j == 0: a.set_ylabel(ttl, fontsize=8)
        if i == 1: a.set_xlabel("hairpin nucleotides ->", fontsize=8)
fig.text(0.50, 0.0, "rows = protein residues around the interface. It finds the right protein surface patches; which nucleotide each residue\ntouches is much less sharp. None of these three complexes, nor any homolog, was in training.", fontsize=8, color=S.INK2, ha="left", va="top")
fig.savefig(OUT, bbox_inches="tight"); print("saved", OUT)

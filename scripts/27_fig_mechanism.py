"""Figure 6: why the contact model does not transfer. usage: 27_fig_mechanism.py TABLES_DIR OUT_PNG"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import fig_style as S
S.setup()
T, OUT = sys.argv[1:3]
m = pd.read_csv(f"{T}/mechanism.csv")
t = m.pivot_table(index="feature", columns="max_edits", values="spearman", aggfunc="mean")
rows = [("edit distance to wild type (closer = better)", "edit distance to the wild type", S.INK2, False),
        ("crystal template: base-contact identity kept", "crystal template: contacting bases kept", S.AQUA, True),
        ("contact model: contact at crystal base-contact sites (vs wt)", "contact model: contact at the crystal base-contact sites", S.BLUE, False),
        [k for k in t.index if "base-readout" in k][0:1] and ([k for k in t.index if "base-readout" in k][0], "contact model: base-readout head, same sites", S.BLUE, False),
        ("contact model: total predicted contact", "contact model: total predicted contact", S.BLUE, False)]
rows = [r for r in rows if r]
fig, ax = plt.subplots(figsize=(10, 3.6))
cols = {1: (S.BLUE, "o", "within 1 edit"), 3: (S.ORANGE, "s", "within 3 edits"), 6: (S.VIOLET, "D", "within 6 edits")}
for i, (key, lab, c, hl) in enumerate(rows[::-1]):
    for k, (cc, mk, _) in cols.items():
        ax.plot(t.loc[key, k], i + (list(cols).index(k) - 1) * 0.2, mk, color=cc, ms=7, mec="white", mew=0.8)
ax.axvline(0, color=S.INK, lw=1); ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[1] for r in rows[::-1]], fontsize=9)
for tk, r in zip(ax.get_yticklabels(), rows[::-1]): tk.set_fontweight("bold" if r[3] else "normal")
ax.set_xlabel("Spearman with rscore among variants close to each protein's wild-type site (mean of 3 proteins)"); ax.grid(axis="y", visible=False)
ax.legend(handles=[plt.Line2D([], [], color=c, marker=mk, ls="", ms=7, label=l) for c, mk, l in cols.values()], fontsize=8.5, loc="lower right")
ax.set_title("Near the wild type: edit distance wins at 1 edit but vanishes; the template persists; the contact model never tracks", fontsize=11)
fig.savefig(OUT, bbox_inches="tight"); print("saved", OUT)

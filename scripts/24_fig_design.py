"""Figure 5: design stretch. GNRPA vs best-of-N under an equal evaluation budget, scored by the search model (A) and by an independent judge (B).
usage: 24_fig_design.py RESULTS_DIR OUT_PNG"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import fig_style as S
S.setup()
R, OUT = sys.argv[1:3]
D = pd.read_csv(f"{R}/design/designs.csv")
if os.path.exists(f"{R}/design_trust/designs.csv"): D = pd.concat([D, pd.read_csv(f"{R}/design_trust/designs.csv")])
meth = [("random", "best of N random", S.GRAY, "o"), ("gnrpa", "GNRPA", S.BLUE, "s"), ("gnrpa_tmplprior", "GNRPA + crystal-template prior", S.AQUA, "D")]
if "random_trust" in set(D.method): meth += [("random_trust", "best of N, trust region", S.ORANGE, "o"), ("gnrpa_trust", "GNRPA, trust region", S.VIOLET, "s")]
tg = [("PP7", "PP7"), ("MS2", "MS2"), ("Qb", "Q$\\beta$")]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw=dict(wspace=0.25))
for ax, col, ttl, yl in [(axes[0], "score_A", "A  What the search optimised (model A)", "predicted specificity, model A (rscore units)"),
                         (axes[1], "B_spec", "B  What an independent judge says (model B)", "predicted specificity, model B (rscore units)")]:
    n = len(meth); w = 0.8 / n
    for k, (m, lab, c, mk) in enumerate(meth):
        for j, (t, _) in enumerate(tg):
            v = D[(D.method == m) & (D.target == t)][col].values
            if not len(v): continue
            x = j + (k - (n - 1) / 2) * w
            ax.plot([x, x], [np.percentile(v, 12.5) if col == "B_spec" else v.min(), np.percentile(v, 87.5) if col == "B_spec" else v.max()], color=c, lw=1.4, alpha=0.9)
            ax.plot(x, v.mean(), mk, color=c, ms=7, mec="white", mew=0.8, label=lab if j == 0 else None)
    ax.axhline(0, color=S.INK, lw=0.8); ax.set_xticks(range(3)); ax.set_xticklabels([l for _, l in tg]); ax.set_xlim(-0.6, 2.6); ax.grid(axis="x", visible=False)
    ax.set_title(ttl, fontsize=10.5); ax.set_ylabel(yl); ax.set_xlabel("target protein (specificity = target minus best other protein)")
axes[0].legend(fontsize=8, loc="upper left", ncol=1)
fig.text(0.01, -0.03, "Each point is the mean of 8 independent searches with 3,000 evaluations each; bars show min-max (A) and the middle 75% (B). Every design folds into the intended hairpin.", fontsize=8, color=S.INK2)
fig.savefig(OUT, bbox_inches="tight"); print("saved", OUT)

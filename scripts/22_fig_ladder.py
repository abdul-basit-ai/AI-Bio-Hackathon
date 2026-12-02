"""Figure 3: which outside information helps rscore prediction, under which kind of out-of-distribution test.
usage: 22_fig_ladder.py TABLES_DIR OUT_PNG"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import fig_style as S
S.setup()
T, OUT = sys.argv[1:3]
REG = [("newseq", "new sequence\nneighbourhoods"), ("newshape", "new design\nclasses"), ("lopo", "new protein\n(held out)"), ("lopo_strict", "new protein AND\nneighbourhoods")]
RC = {"newseq": (S.BLUE, "o"), "newshape": (S.ORANGE, "s"), "lopo": (S.AQUA, "D"), "lopo_strict": (S.VIOLET, "^")}
M = pd.concat([pd.read_csv(f"{T}/metrics_{t}.csv") for t in ("seeds", "ensemble", "ladder1")]); M = M[(M.protein == "macro") & (M.metric == "spearman")].drop_duplicates(["regime", "model"])
Dl = pd.concat([pd.read_csv(f"{T}/deltas_{t}.csv") for t in ("seeds", "ladder1", "ladder2", "ensemble")]); Dl = Dl[(Dl.protein == "macro") & (Dl.metric == "spearman")]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14.5, 5.8), gridspec_kw=dict(width_ratios=[1.0, 1.2], wspace=0.62))
# panel A: absolute accuracy of data-only vs data + crystal template
models = [("gbm_seq", "k-mer boosting", S.GRAY), ("katz", "Katz-style CNN, 1 seed (our re-implementation)", S.BLUE), ("katz4", "same CNN, 4 seeds averaged", S.ORANGE),
          ("ens4_data", "ensemble of CNN x4 + boosting, data only", S.VIOLET), ("ens4_tmpl", "same ensemble + crystal template", S.AQUA)]
x = np.arange(len(REG)); w = 0.16
for k, (m, lab, c) in enumerate(models):
    est, lo, hi = [], [], []
    for r, _ in REG:
        g = M[(M.regime == r) & (M.model == m)]; est.append(g.est.iloc[0]); lo.append(g.lo.iloc[0]); hi.append(g.hi.iloc[0])
    xs = x + (k - 2) * (w + 0.015); est, lo, hi = map(np.array, (est, lo, hi))
    a1.bar(xs, est, w, color=c, label=lab, lw=0); a1.errorbar(xs, est, yerr=[est - lo, hi - est], fmt="none", ecolor=S.INK, elinewidth=1, capsize=0)
a1.set_xticks(x); a1.set_xticklabels([l for _, l in REG], fontsize=8); a1.set_ylabel("Spearman with rscore (mean of 3 proteins, 95% CI)"); a1.set_ylim(0, 0.48)
a1.set_title("A  Accuracy on data unlike the training set", fontsize=10.5); a1.legend(fontsize=7.6, loc="upper left", ncol=1, bbox_to_anchor=(0.0, 1.0)); a1.grid(axis="x", visible=False)
# panel B: paired deltas of each outside-information rung vs its data-only twin
rungs = [("ens4_tmpl", "ens4_data", "template in the best ensemble", True),
         ("gbm_seq@tmpl", "gbm_seq", "crystal template (boosting)", True),
         ("gbm_seq@tmpl+phys", "gbm_seq", "template + folding physics", True),
         ("gbm_seq@phys", "gbm_seq", "folding physics (ViennaRNA)", False),
         ("gbm_seq@rf", "gbm_seq", "RhoFold embedding", False),
         ("gbm_seq@geo", "gbm_seq", "3D geometry descriptors", False),
         ("gbm_seq@cmain", "gbm_seq", "contact model (frozen)", False),
         ("gbm_seq@c4", "gbm_seq", "contact model, base head", False),
         ("gbm_seq@cprof", "gbm_seq", "contact at crystal sites", False),
         ("gbm_seq@cshuf", "gbm_seq", "control: shuffled structures", False),
         ("gbm_seq@cno3d", "gbm_seq", "control: no 3D input", False),
         ("gbm_seq@crand", "gbm_seq", "control: untrained network", False)]
for i, (a, b, lab, hl) in enumerate(rungs[::-1]):
    for j, (r, _) in enumerate(REG):
        g = Dl[(Dl.regime == r) & (Dl.a == a) & (Dl.b == b)]
        if g.empty: continue
        g = g.iloc[0]; y = i + (j - 1.5) * 0.17; c, mk = RC[r]
        a2.plot([g.lo, g.hi], [y, y], color=c, lw=1.6, solid_capstyle="butt", alpha=0.95); a2.plot(g.delta, y, mk, color=c, ms=5.5, mec="white", mew=0.8)
a2.axvline(0, color=S.INK, lw=1); a2.set_yticks(range(len(rungs))); a2.set_yticklabels([r[2] for r in rungs[::-1]], fontsize=8.6)
for t, (_, _, _, hl) in zip(a2.get_yticklabels(), rungs[::-1]): t.set_fontweight("bold" if hl else "normal")
a2.axhline(2.5, color=S.AXIS, lw=0.8, ls=(0, (3, 3))); a2.set_xlabel("change in Spearman vs the same model without it (95% paired CI)"); a2.grid(axis="y", visible=False)
a2.set_title("B  What each piece of outside information adds", fontsize=10.5)
a2.text(0.995, 0.015, "right of 0 = helps", transform=a2.transAxes, ha="right", fontsize=8, color=S.INK2)
for r, lab in REG:
    pass
handles = [plt.Line2D([], [], color=RC[r][0], marker=RC[r][1], lw=1.6, ms=5.5, label=l.replace("\n", " ")) for r, l in REG]
fig.legend(handles=handles, fontsize=8.5, loc="lower center", ncol=4, bbox_to_anchor=(0.66, -0.06), title="test regime (panel B)", title_fontsize=8.5)
fig.savefig(OUT, bbox_inches="tight"); print("saved", OUT)

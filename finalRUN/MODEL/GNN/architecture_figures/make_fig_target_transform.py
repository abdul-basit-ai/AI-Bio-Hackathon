import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm
from fig_common import *

sys.path.insert(0, "/home/ec2-user/SageMaker/finalRUN")
sys.path.insert(0, "/home/ec2-user/SageMaker/finalRUN/MODEL/GNN")
import core
from MODEL.COMMON import data as D

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["mathtext.fontset"] = "dejavusans"
d, T = core.get_tensors()
tr, va = D.train_val("B")
y = T["y"].numpy().astype(float)
pr = T["prot"].numpy()
names = ["PP7", "MS2", "Qb"]
cols = [BLUE, ORANGE, AQUA]

fig = plt.figure(figsize=(20, 11.25), facecolor="white")
gs = fig.add_gridspec(2, 4, left=0.05, right=0.985, top=0.80, bottom=0.09, wspace=0.28, hspace=0.42, width_ratios=[1, 1, 1, 1.25])
fig.text(0.02, 0.955, "Per-protein rank-gauss: from a heavy-tailed rscore to a standard normal training target", fontsize=22, weight="bold", color=INK)
fig.text(0.02, 0.915, "Split B, TRAIN rows only (n = 16,148: PP7 5,508, MS2 5,494, Qb 5,146). The statistics are never fitted on validation or test rows.", fontsize=13.5, color=INK2)
fig.text(0.02, 0.88, "Step 1: rank each row inside its own protein.   Step 2: q = (# train rows below + 0.5)/(n+1).   Step 3: t = Phi^-1(clip(q, 1e-4, 1-1e-4)).   Prediction is mapped back by interpolating the train quantiles.", fontsize=13, color=INK)

for k, (nm, c) in enumerate(zip(names, cols)):
    yy = y[tr[pr[tr] == k]]
    a = fig.add_subplot(gs[0, k])
    bins = np.linspace(-250, 45, 60)
    a.hist(yy, bins=bins, color=c, alpha=0.85, edgecolor="white", lw=0.4)
    a.set_yscale("log")
    a.set_title(f"{nm}: raw rscore", fontsize=15, weight="bold", color=INK, loc="left")
    a.set_xlabel("rscore", fontsize=13, color=INK)
    a.set_ylabel("rows (log scale)" if k == 0 else "", fontsize=13, color=INK)
    a.tick_params(labelsize=12, colors=INK)
    a.axvline(-50, color=INK, ls="--", lw=1.4)
    sk = R["rankgauss"][nm]["skew"]
    fr = R["rankgauss"][nm]["frac_below_m50"]
    a.text(0.03, 0.96, f"skew {sk:.2f}\nmedian {np.median(yy):.2f}\nmin {yy.min():.0f}, max {yy.max():.0f}\n{fr*100:.1f}% of rows below -50", transform=a.transAxes, fontsize=12, va="top", color=INK, bbox=dict(fc="white", ec="none", alpha=0.85))
    for s_ in ["top", "right"]:
        a.spines[s_].set_visible(False)
    a2 = fig.add_subplot(gs[1, k])
    srt = np.sort(yy)
    t = norm.ppf(np.clip((np.searchsorted(srt, yy) + 0.5) / (len(srt) + 1), 1e-4, 1 - 1e-4))
    a2.hist(t, bins=40, density=True, color=c, alpha=0.85, edgecolor="white", lw=0.4)
    xs = np.linspace(-4, 4, 200)
    a2.plot(xs, norm.pdf(xs), color=INK, lw=2)
    a2.set_title(f"{nm}: rank-gauss target t", fontsize=15, weight="bold", color=INK, loc="left")
    a2.set_xlabel("t (standard-normal units)", fontsize=13, color=INK)
    a2.set_ylabel("density" if k == 0 else "", fontsize=13, color=INK)
    a2.tick_params(labelsize=12, colors=INK)
    a2.set_ylim(0, 0.56)
    a2.text(0.03, 0.96, f"sample sd {t.std():.2f}\nblack line: N(0,1)", transform=a2.transAxes, fontsize=12, va="top", color=INK)
    for s_ in ["top", "right"]:
        a2.spines[s_].set_visible(False)

a3 = fig.add_subplot(gs[:, 3])
for k, (nm, c) in enumerate(zip(names, cols)):
    yy = np.sort(y[tr[pr[tr] == k]])
    q = (np.arange(len(yy)) + 0.5) / (len(yy) + 1)
    a3.plot(yy, norm.ppf(np.clip(q, 1e-4, 1 - 1e-4)), color=c, lw=3, label=nm)
a3.scatter([EX["rscore"]], [EX["target_rg"]], s=110, color=INK, zorder=6)
a3.annotate("worked example (MS2)\nrscore 36.01\nt = 3.09", (EX["rscore"], EX["target_rg"]), (-120, 3.5), fontsize=12.5, color=INK, arrowprops=dict(arrowstyle="-", color=INK2), ha="center", va="center")
a3.set_xlabel("rscore (original scale)", fontsize=13, color=INK)
a3.set_ylabel("rank-gauss t", fontsize=13, color=INK)
a3.set_title("rscore to t map, per protein", fontsize=14.5, weight="bold", color=INK, loc="left")
a3.tick_params(labelsize=12, colors=INK)
a3.grid(alpha=0.25)
a3.set_ylim(-4.2, 4.5)
a3.legend(loc='lower right', fontsize=13, frameon=False)
for s_ in ["top", "right"]:
    a3.spines[s_].set_visible(False)
rows = ["train quantile of rscore at t = -2 / 0 / +2:"]
for nm in names:
    g = R["rankgauss"][nm]["inverse_grid"]
    rows.append(f"{nm}: {g['-2']:.1f} / {g['0']:.2f} / {g['2']:.1f}")
a3.text(0.04, 0.60, "\n".join(rows), transform=a3.transAxes, fontsize=12, va="top", ha="left", color=INK, bbox=dict(fc="white", ec=GREY, lw=0.8, boxstyle="round,pad=0.4"))

fig.savefig(HERE / "gnn_target_transform.png", dpi=250)
fig.savefig(HERE / "gnn_target_transform.svg")

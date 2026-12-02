import numpy as np
import pandas as pd
from scipy.stats import norm

from fcommon import *

plt = setup_style()
d = table()
m = split()
tr = m[m.partition == "train"].row_id.to_numpy()
y = d.rscore.to_numpy()
prot = d.rbp.to_numpy()
dist = pd.read_csv(RES / "qa_train_distribution.csv").set_index("protein")
null = pd.read_csv(RES / "qa_loss_share_null.csv")
vs = pd.read_csv(RES / "qa_val_residual_share.csv")

fig = plt.figure(figsize=(18, 7.4))
gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 1.5], hspace=0.5, wspace=0.42)
for j, p in enumerate(PROTS):
    i = tr[prot[tr] == p]
    v = y[i]
    srt = np.sort(v)
    r = norm.ppf(np.clip((np.searchsorted(srt, v) + 0.5) / (len(srt) + 1), 1e-4, 1 - 1e-4))
    ax = fig.add_subplot(gs[0, j])
    ax.hist(v, bins=np.arange(-240, 50, 5), color=PCOL[p], alpha=0.85)
    ax.axvspan(-250, -50, color="#999999", alpha=0.18)
    ax.axvline(-50, color="k", lw=1, ls="--")
    ax.set_yscale("log")
    ax.set_title(f"{p} raw rscore (n={len(v):,})", fontsize=12)
    ax.set_xlabel("rscore")
    if j == 0:
        ax.set_ylabel("rows (log scale)")
    ax.text(0.03, 0.97, f"skew {dist.loc[p,'skew']:.2f}\nexcess kurtosis {dist.loc[p,'excess_kurtosis']:.1f}\nbelow -50: {100*dist.loc[p,'share_below_minus50']:.1f}% of rows,\n{100*dist.loc[p,'variance_share_of_rows_below_minus50']:.0f}% of variance", transform=ax.transAxes, va="top", fontsize=9.5)
    ax2 = fig.add_subplot(gs[1, j])
    ax2.hist(r, bins=np.linspace(-4, 4, 49), color=PCOL[p], alpha=0.85, density=True)
    xs = np.linspace(-4, 4, 200)
    ax2.plot(xs, norm.pdf(xs), color="k", lw=1.2)
    ax2.set_title(f"{p} rank-gauss target", fontsize=12)
    ax2.set_xlabel("normal score (train quantiles)")
    ax2.set_ylim(0, 0.6)
    if j == 0:
        ax2.set_ylabel("density")
    ax2.text(0.03, 0.97, f"skew {dist.loc[p,'skew_rankgauss']:.2f}\nexcess kurtosis {dist.loc[p,'excess_kurtosis_rankgauss']:.2f}\nsame rows: {100*dist.loc[p,'variance_share_same_rows_rankgauss']:.0f}% of variance", transform=ax2.transAxes, va="top", fontsize=9.5)

ax = fig.add_subplot(gs[:, 3])
labels = ["row share", "squared-error share,\nconstant prediction (train)", "Huber gradient share,\nconstant prediction (train)", "squared-error share,\ntrained GNN residuals (val)"]
zv = [0.0611, null[(null.target == "global_z") & null.quantity.str.startswith("MSE")].share_of_rows_below_minus50.iloc[0], null[(null.target == "global_z") & null.quantity.str.startswith("Huber")].share_of_rows_below_minus50.iloc[0], vs[vs.model == "global_z"].sse_share_below_minus50.mean()]
rv = [0.0611, null[(null.target == "per_protein_rankgauss") & null.quantity.str.startswith("MSE")].share_of_rows_below_minus50.iloc[0], null[(null.target == "per_protein_rankgauss") & null.quantity.str.startswith("Huber")].share_of_rows_below_minus50.iloc[0], vs[vs.model == "rank_gauss"].sse_share_below_minus50.mean()]
zs = [0, 0, 0, vs[vs.model == "global_z"].sse_share_below_minus50.std()]
rs = [0, 0, 0, vs[vs.model == "rank_gauss"].sse_share_below_minus50.std()]
yy = np.arange(4)[::-1]
ax.barh(yy + 0.19, [100 * a for a in zv], height=0.36, color="#0072B2", label="global z target", xerr=[100 * a for a in zs], capsize=3)
ax.barh(yy - 0.19, [100 * a for a in rv], height=0.36, color="#E69F00", label="per-protein rank-gauss", xerr=[100 * a for a in rs], capsize=3)
for k in range(4):
    ax.text(100 * zv[k] + 1.5, yy[k] + 0.19, f"{100*zv[k]:.0f}%", va="center", fontsize=9.5)
    ax.text(100 * rv[k] + 1.5, yy[k] - 0.19, f"{100*rv[k]:.0f}%", va="center", fontsize=9.5)
ax.set_yticks(yy)
ax.set_yticklabels(labels, fontsize=9.5)
ax.set_xlim(0, 100)
ax.set_xlabel("share attributable to rows with rscore < -50 (%)")
ax.set_title("Weight of the 6% extreme rows", fontsize=12)
ax.legend(loc="lower right", fontsize=9.5)
fig.suptitle("Why the target transform matters: heavy negative tail of rscore, before and after per-protein rank-gauss", fontsize=15, fontweight="bold", y=1.0)
fig.text(0.5, 0.945, "Split B, TRAIN rows (n=16,148) for distributions and null-predictor shares; VALIDATION rows for GNN residual shares (rel_bbbp_id_head_big, Huber, 3 seeds, mean +- sd). Descriptive, no test data.", ha="center", fontsize=10)
save(fig, "fig_a_rscore_distributions_rankgauss")

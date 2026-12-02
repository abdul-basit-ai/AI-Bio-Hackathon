import json

import numpy as np
import pandas as pd

from fcommon import *

plt = setup_style()
t = pd.read_csv(RES / "qb_independent_ablation_pairs.csv")
t = t[t.group.isin(["edges", "basepair", "protein", "scalars"])].reset_index(drop=True)
lab = []
for _, r in t.iterrows():
    nm = {"edges": "no edges -> backbone edges", "basepair": "backbone -> +base-pair edges", "protein": "no protein info -> protein id", "scalars": "+ row scalars (mfe, WT dist.)"}[r.group]
    lab.append(f"{nm}\n{r.config}")
fig, (ax, bx) = plt.subplots(1, 2, figsize=(16, 8.2), gridspec_kw={"width_ratios": [1.9, 1], "wspace": 0.55})
n = len(t)
ys = np.arange(n)[::-1]
cmap = {"edges": "#CC79A7", "basepair": "#0072B2", "protein": "#009E73", "scalars": "#E69F00"}
for y_, (_, r) in zip(ys, t.iterrows()):
    dif = [float(x) for x in r.per_seed_diffs.split(";")]
    ax.scatter(dif, [y_] * len(dif), color=cmap[r.group], s=34, alpha=0.8, zorder=3)
    ax.plot([r.paired_diff_mean] * 2, [y_ - 0.3, y_ + 0.3], color="k", lw=2, zorder=4)
    if r.n_seeds > 1:
        ax.plot([r.paired_diff_mean - r.paired_diff_sd, r.paired_diff_mean + r.paired_diff_sd], [y_, y_], color="k", lw=1, zorder=2)
    ax.text(0.092, y_, f"{r.paired_diff_mean:+.3f}  ({r.n_positive}/{r.n_seeds})", va="center", fontsize=9)
ax.axvline(0, color="k", lw=0.8)
ax.axvspan(-0.015, 0.015, color="#999999", alpha=0.15)
ax.set_yticks(ys)
ax.set_yticklabels(lab, fontsize=8.3)
ax.set_xlim(-0.03, 0.115)
ax.set_xlabel("paired change in validation macro Spearman (variant minus baseline)")
ax.set_title("Independently retrained pairs (split B, validation)", fontsize=12)
ax.text(0.0, -0.09, "dots: individual seeds (42, 123, 2026); bar: mean; line: +- 1 sd across seeds; grey band: about 1 seed sd (+-0.015); text: mean (seeds positive / seeds).\nNo-edge pair has a single seed.", transform=ax.transAxes, fontsize=8.5, va="top")
a3 = json.load(open(MODEL / "INTERPRETABILITY/results/gnn_ablation.json"))["edge_ablation"]
base = np.array(a3["nopair"]["macro_baseline_per_seed"])
names = ["trained model\n(no change)", "pair edges\nzeroed", "backbone edges\nzeroed", "all edges\nzeroed"]
vals = [base, np.array(a3["nopair"]["macro_per_seed"]), np.array(a3["nobb"]["macro_per_seed"]), np.array(a3["noedge"]["macro_per_seed"])]
for i, v in enumerate(vals):
    bx.bar(i, v.mean(), color="#999999" if i == 0 else "#D55E00", alpha=0.85, width=0.6)
    bx.scatter([i] * 3, v, color="k", s=18, zorder=3)
    bx.text(i, v.mean() + 0.03, f"{v.mean():.2f}", ha="center", fontsize=10)
bx.set_xticks(range(4))
bx.set_xticklabels(names, fontsize=9)
bx.set_ylabel("validation macro Spearman")
bx.set_ylim(0, 0.55)
bx.set_title("Inference-time masking, NO retraining\n(measures reliance, not necessity)", fontsize=12)
fig.suptitle("Structural ablations of the GNN: retraining without base-pair edges costs 0 to 0.03, masking a trained model collapses it", fontsize=15, fontweight="bold", y=1.0)
fig.text(0.5, 0.955, "Split B VALIDATION, macro (per-protein mean) Spearman, GNN family (rel/sage/gat/gcn/gin/gine; z target unless row 'row scalars' which uses rank-gauss). Right: rel_bbbp_id_head_big_rg_rank, 3 seeds.", ha="center", fontsize=10)
save(fig, "fig_c_structural_ablation")

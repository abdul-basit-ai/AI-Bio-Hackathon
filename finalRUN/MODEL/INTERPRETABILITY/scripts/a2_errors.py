import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *
from style import plt, MODEL_COL

df = data.load_table()
tr, va = data.train_val("B")
M = MODEL
files = {
    "GNN": [M / f"GNN/protein_conditioned/rel_bbbp_id_head_big_rg_rank/B_seed{s}/predictions_val.csv" for s in (42, 123, 2026)],
    "CNN": [M / "DEEP_LEARNING/multitask/cnn_ss_separate_z_rank/B_seed42/predictions_val.csv"],
    "ExtraTrees": [M / "CLASSICAL_ML/extra_trees/results/B_seed42/predictions_val.csv"],
    "Omni": [M / "OMNI/frozen_intermediate/b10_all3/results/B_seed42/predictions_val.csv"],
    "CORAL": [M / "CORAL/deep_intermediate/results/CORAL_A4_rna4_cross0/B_seed42/predictions_val.csv"],
}
v = df.loc[va].copy().reset_index(drop=True)
v["own_dist"] = [r[{"PP7": "edit_dist_pp7", "MS2": "edit_dist_ms2", "Qb": "edit_dist_qb"}[r["rbp"]]] for _, r in v.iterrows()]
raw = {}
for k, fl in files.items():
    ps = [load_preds(f).reindex(va).to_numpy() for f in fl]
    assert not np.isnan(ps[0]).any()
    raw[k] = np.mean(ps, 0)
y = v["rscore"].to_numpy()
prot = v["rbp"].to_numpy()

def pct(x, g):
    o = np.zeros(len(x))
    for q in PROTS:
        m = g == q
        o[m] = (rankdata(x[m]) - 0.5) / m.sum()
    return o

yp = pct(y, prot)
P = {k: pct(r, prot) for k, r in raw.items()}
R = {k: P[k] - yp for k in P}
summary = {"n_val": int(len(v)), "n_by_protein": {q: int((prot == q).sum()) for q in PROTS}}
summary["spearman"] = {k: {q: float(spearmanr(y[prot == q], raw[k][prot == q])[0]) for q in PROTS} for k in raw}
for k in summary["spearman"]:
    summary["spearman"][k]["macro"] = float(np.mean([summary["spearman"][k][q] for q in PROTS]))

def binned(col, bins, labels):
    v["_b"] = pd.cut(v[col], bins, labels=labels, right=False)
    rows = []
    for q in PROTS:
        for b in labels:
            m = ((prot == q) & (v["_b"] == b)).to_numpy()
            if m.sum() < 25:
                continue
            for k in P:
                rows.append({"protein": q, "bin": b, "model": k, "n": int(m.sum()), "spearman": float(spearmanr(y[m], raw[k][m])[0]), "mae_rank": float(np.abs(R[k][m]).mean()), "bias_rank": float(R[k][m].mean())})
    return pd.DataFrame(rows)

def lineplot(tab, title, xlabel, name):
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, q in zip(axs, PROTS):
        t = tab[tab.protein == q]
        labs = list(dict.fromkeys(t["bin"]))
        for k in P:
            tk = t[t.model == k]
            ax.plot([labs.index(b) for b in tk["bin"]], tk["spearman"], marker="o", color=MODEL_COL[k], lw=2, ms=6, label=k)
        ax.set_xticks(range(len(labs)))
        ax.set_xticklabels(labs, rotation=0)
        ax.set_title(f"{q} (n per bin: {int(t.groupby('bin')['n'].first().min())}-{int(t.groupby('bin')['n'].first().max())})", fontsize=12)
        ax.set_xlabel(xlabel)
        ax.axhline(0, color="k", lw=0.8)
    axs[0].set_ylabel("within-bin Spearman")
    axs[-1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=10)
    fig.suptitle(title, fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / name)
    plt.close(fig)

wt = binned("own_dist", [0, 3, 5, 7, 9, 11, 13, 100], ["0-2", "3-4", "5-6", "7-8", "9-10", "11-12", "13+"])
wt.to_csv(RES / "err_by_wt_distance.csv", index=False)
lineplot(wt, "Ranking skill vs distance to the protein's wild-type hairpin (split B val)", "edit distance to own wild type", "err_wt_distance.png")
mf = binned("mfe", [-100, -10, -7, -5, -3, 1], ["<-10", "-10..-7", "-7..-5", "-5..-3", ">=-3"])
mf.to_csv(RES / "err_by_mfe.csv", index=False)
lineplot(mf, "Ranking skill vs predicted fold stability, mfe (kcal/mol, split B val)", "mfe bin", "err_mfe.png")
ln = binned("site_length", [0, 19, 20, 23, 25, 100], ["<=18", "19", "20-22", "23-24", "25+"])
ln = ln if len(ln) else ln
ln.to_csv(RES / "err_by_length.csv", index=False)
lineplot(ln, "Ranking skill vs hairpin length (split B val)", "site length (nt)", "err_length.png")

dc = []
for q in PROTS:
    for c, g in v[prot == q].groupby("design_class"):
        if len(g) < 30:
            continue
        m = ((prot == q) & (v.design_class == c)).to_numpy()
        dc.append({"protein": q, "design_class": c, "n": int(m.sum()), "mean_rscore": float(y[m].mean()),
                   **{f"spearman_{k}": float(spearmanr(y[m], raw[k][m])[0]) for k in P},
                   **{f"mae_rank_{k}": float(np.abs(R[k][m]).mean()) for k in P}})
dc = pd.DataFrame(dc).sort_values(["protein", "n"], ascending=[True, False])
dc.to_csv(RES / "err_by_design_class.csv", index=False)
fig, axs = plt.subplots(1, 3, figsize=(16, 6), sharex=True)
for ax, q in zip(axs, PROTS):
    t = dc[dc.protein == q].sort_values("n")
    yy = np.arange(len(t))
    ax.barh(yy, t["spearman_GNN"], color=COL[q], height=0.65)
    ax.set_yticks(yy)
    ax.set_yticklabels([f"{c.split('_', 1)[1]} (n={n})" for c, n in zip(t.design_class, t.n)], fontsize=9)
    ax.axvline(0, color="k", lw=0.8)
    for yi, s in zip(yy, t["spearman_GNN"]):
        ax.text(s + (0.01 if s >= 0 else -0.01), yi, f"{s:.2f}", va="center", ha="left" if s >= 0 else "right", fontsize=8)
    ax.set_title(q)
    ax.set_xlabel("GNN within-class Spearman")
fig.suptitle("Where the GNN ranks well: per design class, classes with n>=30 (split B val)", fontsize=15, fontweight="bold")
fig.tight_layout()
fig.savefig(FIG / "err_design_class.png")
plt.close(fig)

thr = {q: np.quantile(y[prot == q], 0.9) for q in PROTS}
strong = np.array([y[i] >= thr[prot[i]] for i in range(len(y))])
weak = ~strong
sw = []
for q in PROTS:
    m = prot == q
    for k in P:
        topk = P[k] >= 0.9
        sw.append({"protein": q, "model": k, "n_strong": int((strong & m).sum()),
                   "mean_pred_pct_strong": float(P[k][strong & m].mean()), "mean_pred_pct_weak": float(P[k][weak & m].mean()),
                   "recall_top10": float((topk & strong & m).sum() / (strong & m).sum()),
                   "spearman_within_strong": float(spearmanr(y[strong & m], raw[k][strong & m])[0]),
                   "spearman_within_weak": float(spearmanr(y[weak & m], raw[k][weak & m])[0]),
                   "mae_rank_strong": float(np.abs(R[k][strong & m]).mean()), "mae_rank_weak": float(np.abs(R[k][weak & m]).mean()),
                   "rscore_strong_threshold": float(thr[q])})
sw = pd.DataFrame(sw)
sw.to_csv(RES / "err_strong_vs_weak.csv", index=False)
fig, axs = plt.subplots(1, 2, figsize=(14, 5))
w = 0.16
for ax, col, ttl in [(axs[0], "recall_top10", "Recall of top-10% binders in model's top-10%"), (axs[1], "mean_pred_pct_strong", "Mean predicted percentile of true strong binders")]:
    for j, k in enumerate(P):
        vals = [sw[(sw.protein == q) & (sw.model == k)][col].iloc[0] for q in PROTS]
        xs = np.arange(3) + (j - 2) * w
        ax.bar(xs, vals, w * 0.9, color=MODEL_COL[k], label=k)
        for x, vv in zip(xs, vals):
            ax.text(x, vv + 0.01, f"{vv:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(3))
    ax.set_xticklabels(PROTS)
    ax.set_title(ttl, fontsize=12)
axs[0].axhline(0.1, color="k", lw=1, ls="--")
axs[0].text(2.45, 0.115, "chance", ha="right", fontsize=9)
axs[1].axhline(0.5, color="k", lw=1, ls="--")
axs[0].legend(ncol=2, fontsize=9)
fig.suptitle("Top-10% binders are found well only for PP7; near chance for MS2 and Qb (split B val)", fontsize=15, fontweight="bold")
fig.tight_layout()
fig.savefig(FIG / "err_strong_weak.png")
plt.close(fig)

ks = list(P)
RC = np.corrcoef(np.stack([R[k] for k in ks]))
PC = np.corrcoef(np.stack([P[k] for k in ks]))
fig, axs = plt.subplots(1, 2, figsize=(13, 5.4))
for ax, mat, ttl in [(axs[0], RC, "Residual correlation (rank-scale)"), (axs[1], PC, "Prediction correlation (within-protein percentile)")]:
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels(ks)
    ax.set_yticks(range(len(ks)))
    ax.set_yticklabels(ks)
    ax.grid(False)
    for i in range(len(ks)):
        for j in range(len(ks)):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", color="white" if mat[i, j] > 0.6 else "black")
    ax.set_title(ttl, fontsize=12)
fig.suptitle("Model families make largely shared errors (split B val)", fontsize=15, fontweight="bold")
fig.tight_layout()
fig.savefig(FIG / "err_residual_corr.png")
plt.close(fig)

comp = {"resid_corr": dict(zip(ks, RC.tolist())), "pred_corr": dict(zip(ks, PC.tolist()))}
absr = np.stack([np.abs(R[k]) for k in ks])
comp["mean_abs_rank_resid"] = {k: float(np.abs(R[k]).mean()) for k in ks}
comp["oracle_best_of_all_abs_rank_resid"] = float(absr.min(0).mean())
comp["oracle_best_of_GNN_ET_CNN"] = float(np.stack([np.abs(R[k]) for k in ["GNN", "ExtraTrees", "CNN"]]).min(0).mean())
comp["oracle_per_protein"] = {q: {"best_single_GNN": float(np.abs(R["GNN"][prot == q]).mean()), "oracle_all": float(absr[:, prot == q].min(0).mean())} for q in PROTS}
comp["random_pick_expected_abs"] = float(absr.mean())
share = np.bincount(absr.argmin(0), minlength=len(ks)) / absr.shape[1]
comp["oracle_pick_share"] = dict(zip(ks, share.tolist()))
mean_ens = np.mean([P[k] for k in ["GNN", "CNN", "ExtraTrees"]], 0)
comp["mean_rank_ens_GNN_CNN_ET_macro"] = macro(y, mean_ens, prot)
comp["GNN_macro"] = macro(y, P["GNN"], prot)
summary["complementarity"] = comp
hi_gap = {}
for k in ks:
    hi_gap[k] = {q: float(np.mean(R[k][(prot == q) & (y < -50)])) for q in PROTS}
summary["bias_rank_for_rscore_below_-50"] = hi_gap
summary["frac_rscore_below_-50"] = {q: float((y[prot == q] < -50).mean()) for q in PROTS}
json.dump(summary, open(RES / "error_summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))

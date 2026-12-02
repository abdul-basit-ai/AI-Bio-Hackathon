import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *
from gnn_lib import regions, REGIONS
from style import plt

imp = json.load(open(RES / "tree_importance.json"))
sv = np.load(RES / "shap_values.npz", allow_pickle=True)
names = list(sv["names"])
va = sv["row_ids"]
prot = sv["prot"].astype(str)
df = data.load_table()
seqs = df.seq.to_numpy()[va]
sts = df.struct.to_numpy()[va]
lens = np.array([len(s) for s in seqs])
gi = {g: np.array([i for i, n in enumerate(names) if group_of(n) == g]) for g in GROUPS}
out = {}

fig, axs = plt.subplots(1, 2, figsize=(15, 5.2), sharey=True)
w = 0.26
for ax, mn in zip(axs, ["lightgbm", "extra_trees"]):
    for j, q in enumerate(PROTS):
        v = [imp[mn]["perm_group"][q][g][0] for g in GROUPS]
        e = [imp[mn]["perm_group"][q][g][1] for g in GROUPS]
        ax.bar(np.arange(len(GROUPS)) + (j - 1) * w, v, w * 0.92, yerr=e, color=COL[q], label=q, error_kw={"lw": 1})
    ax.set_xticks(range(len(GROUPS)))
    ax.set_xticklabels([g.replace(" ", "\n", 1) for g in GROUPS], fontsize=9)
    ax.set_title(f"{mn} (macro Spearman {imp[mn]['macro']:.3f})", fontsize=12)
axs[0].set_ylabel("drop in within-protein Spearman\nwhen group is permuted (5 reps)")
axs[0].legend()
fig.suptitle("Which descriptor groups carry the signal (permutation, split B val, rank-gauss models)", fontsize=15, fontweight="bold")
fig.tight_layout()
fig.savefig(FIG / "trees_group_permutation.png")
plt.close(fig)
out["perm_group"] = imp

shap_group = {}
fig, axs = plt.subplots(1, 1, figsize=(9, 5.2), sharey=True)
axs = [axs]
for ax, mn in zip(axs, ["lightgbm"]):
    S = sv[mn]
    ok = np.isfinite(S).all(1)
    shap_group[mn] = {}
    for j, q in enumerate(PROTS):
        m = (prot == q) & ok
        tot = np.abs(S[m]).mean(0)
        gs = np.array([tot[gi[g]].sum() for g in GROUPS])
        shap_group[mn][q] = dict(zip(GROUPS, (gs / gs.sum()).tolist()))
        ax.bar(np.arange(len(GROUPS)) + (j - 1) * w, gs / gs.sum(), w * 0.92, color=COL[q], label=q)
    ax.set_xticks(range(len(GROUPS)))
    ax.set_xticklabels([g.replace(" ", "\n", 1) for g in GROUPS], fontsize=9)
    ax.set_title(f"{mn} (n rows: {int(ok.sum())})", fontsize=12)
axs[0].set_ylabel("share of total mean |SHAP|\n(sum over features in group)")
axs[0].legend()
fig.suptitle("SHAP share per descriptor group (summed over features; groups with many features are favoured)", fontsize=14, fontweight="bold")
fig.tight_layout()
fig.savefig(FIG / "trees_group_shap.png")
plt.close(fig)
out["shap_group_share"] = shap_group

S = sv["lightgbm"]
fig, axs = plt.subplots(1, 3, figsize=(17, 5.6))
top = {}
for ax, q in zip(axs, PROTS):
    m = prot == q
    a = np.abs(S[m]).mean(0)
    o = np.argsort(-a)[:14][::-1]
    top[q] = [(names[i], float(a[i])) for i in o[::-1]]
    ax.barh(range(len(o)), a[o], color=COL[q])
    ax.set_yticks(range(len(o)))
    ax.set_yticklabels([names[i] for i in o], fontsize=10)
    ax.set_title(q)
    ax.set_xlabel("mean |SHAP| (rank-gauss units)")
fig.suptitle("Top features per protein, LightGBM SHAP (split B val)", fontsize=15, fontweight="bold")
fig.tight_layout()
fig.savefig(FIG / "trees_top_features.png")
plt.close(fig)
out["top_features_lgbm"] = top

pos_names = {(p, n): names.index(f"pos{p + 1:02d}_{n}") for p in range(SEQ_LEN) for n in "ACGU"}
posimp = {}
posmap = {}
posimp["lightgbm"] = {}
posmap["lightgbm"] = {}
posimp["extra_trees"] = {q: np.array([imp["extra_trees"]["perm_position"][q][str(p + 1)] for p in range(SEQ_LEN)]) for q in PROTS}
posimp["lightgbm_perm"] = {q: np.array([imp["lightgbm"]["perm_position"][q][str(p + 1)] for p in range(SEQ_LEN)]) for q in PROTS}
S = sv["lightgbm"]
for q in PROTS:
    m = prot == q
    imp_p = np.full(SEQ_LEN, np.nan)
    pm = np.full((4, SEQ_LEN), np.nan)
    for p in range(SEQ_LEN):
        has = m & (lens > p)
        if has.sum() < 20:
            continue
        tot = sum(S[has][:, pos_names[(p, n)]] for n in "ACGU")
        imp_p[p] = np.abs(tot).mean()
        for k, n in enumerate("ACGU"):
            sel = has & np.array([s_[p] == n if len(s_) > p else False for s_ in seqs])
            if sel.sum() >= 15:
                pm[k, p] = S[sel][:, pos_names[(p, n)]].mean()
    posimp["lightgbm"][q] = imp_p
    posmap["lightgbm"][q] = pm
for q in PROTS:
    n_ok = np.array([((prot == q) & (lens > p)).sum() >= 20 for p in range(SEQ_LEN)])
    posimp["extra_trees"][q] = np.where(n_ok, posimp["extra_trees"][q], np.nan)
gp = pd.read_csv(RES / "gnn_position_sensitivity.csv")
fig, axs = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
cors = {}
for ax, q in zip(axs, PROTS):
    xs = np.arange(1, SEQ_LEN + 1)
    a = posimp["lightgbm"][q]
    b = posimp["extra_trees"][q]
    g = gp[gp.protein == q].set_index("position")["mask_abs_delta"].reindex(xs).to_numpy()
    ax.plot(xs, a / np.nanmax(a), marker="o", color="#009E73", lw=2, label="LightGBM |SHAP| (position one-hot, summed)")
    ax.plot(xs, b / np.nanmax(b), marker="s", color="#E69F00", lw=2, label="ExtraTrees permutation drop (position block)")
    ax.plot(xs, g / np.nanmax(g), marker="^", color="#0072B2", lw=2, label="GNN |change| when nucleotide masked")
    ax.set_title(q)
    ax.set_ylabel("scaled to max=1")
    ok = np.isfinite(a) & np.isfinite(g)
    c1 = spearmanr(a[ok], g[ok])[0]
    ok2 = np.isfinite(b) & np.isfinite(g)
    c2 = spearmanr(b[ok2], g[ok2])[0]
    c3 = spearmanr(a[np.isfinite(a) & np.isfinite(b)], b[np.isfinite(a) & np.isfinite(b)])[0]
    cors[q] = {"lgbm_vs_gnn": float(c1), "et_vs_gnn": float(c2), "lgbm_vs_et": float(c3)}
    ax.text(0.99, 0.95, f"rank corr across positions: LGBM-GNN {c1:.2f}, ET-GNN {c2:.2f}, LGBM-ET {c3:.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=10)
axs[0].legend(loc="upper left", fontsize=9, ncol=1)
axs[-1].set_xlabel("position from 5' end (1-based)")
fig.suptitle("Per-position importance, 5' to 3' (split B val; positions beyond 19 only exist in longer hairpins)", fontsize=14, fontweight="bold")
fig.tight_layout()
fig.savefig(FIG / "position_importance_tree_vs_gnn.png")
plt.close(fig)
out["position_corr"] = cors
out["position_importance"] = {mn: {q: v.tolist() for q, v in d_.items()} for mn, d_ in posimp.items()}

fig, axs = plt.subplots(2, 3, figsize=(17, 6.4))
for r, (src, ttl) in enumerate([("tree", "LightGBM mean SHAP of observed nucleotide"), ("gnn", "GNN mean output change when position set to nucleotide")]):
    for c, q in enumerate(PROTS):
        ax = axs[r, c]
        if src == "tree":
            M_ = posmap["lightgbm"][q]
        else:
            sc = pd.read_csv(RES / "gnn_substitution_scan.csv")
            sc = sc[sc.protein == q]
            M_ = np.full((4, SEQ_LEN), np.nan)
            for _, rr in sc.iterrows():
                M_["ACGU".index(rr.nt), int(rr.position) - 1] = rr.mean_delta
        lim = np.nanpercentile(np.abs(M_), 98)
        im = ax.imshow(M_, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        ax.set_yticks(range(4))
        ax.set_yticklabels(list("ACGU"))
        ax.set_xticks(range(0, SEQ_LEN, 2))
        ax.set_xticklabels(range(1, SEQ_LEN + 1, 2), fontsize=8)
        ax.grid(False)
        ax.set_title(f"{q}: {ttl}", fontsize=9)
        plt.colorbar(im, ax=ax, fraction=0.03)
axs[1, 1].set_xlabel("position from 5' end")
fig.suptitle("Nucleotide preference maps (blue lowers predicted rank-gauss score, red raises)", fontsize=14, fontweight="bold")
fig.tight_layout()
fig.savefig(FIG / "nucleotide_preference_maps.png")
plt.close(fig)

rows = []
for mn in ["lightgbm"]:
    S = sv[mn]
    ok = np.isfinite(S).all(1)
    for q in PROTS:
        idx = np.where((prot == q) & ok)[0]
        acc = {r_: [] for r_ in REGIONS}
        for i in idx:
            lab, _ = regions(sts[i])
            for p in range(len(lab)):
                tot = sum(S[i, pos_names[(p, n)]] for n in "ACGU")
                acc[lab[p]].append(abs(tot))
        for r_ in REGIONS:
            if len(acc[r_]) >= 50:
                rows.append({"model": mn, "protein": q, "region": r_, "n_pos": len(acc[r_]), "mean_abs_shap_per_nt": float(np.mean(acc[r_]))})
tr_ = pd.DataFrame(rows)
tr_.to_csv(RES / "tree_region_shap.csv", index=False)
gr = pd.read_csv(RES / "gnn_region_nt_sensitivity.csv")
fig, axs = plt.subplots(1, 3, figsize=(17, 5.2), sharey=True)
rc = {}
for ax, q in zip(axs, PROTS):
    t = tr_[(tr_.protein == q) & (tr_.model == "lightgbm")].set_index("region")["mean_abs_shap_per_nt"]
    g = gr[gr.protein == q].set_index("region")["mean_abs_mask"]
    regs = [r_ for r_ in REGIONS if r_ in t.index and r_ in g.index]
    xs = np.arange(len(regs))
    ax.bar(xs - 0.2, [t[r_] / t[regs].max() for r_ in regs], 0.38, color="#009E73", label="LightGBM |SHAP| per nt")
    ax.bar(xs + 0.2, [g[r_] / g[regs].max() for r_ in regs], 0.38, color="#0072B2", label="GNN |mask change| per nt")
    ax.set_xticks(xs)
    ax.set_xticklabels([r_.replace(" (", "\n(").replace("/", "/\n") for r_ in regs], fontsize=8, rotation=0)
    ax.set_title(q)
    rc[q] = {"lgbm_vs_gnn": float(spearmanr(t[regs], g[regs])[0]), "n_regions": len(regs)}
axs[0].set_ylabel("per-nucleotide importance, scaled to max=1")
axs[0].legend(fontsize=9)
fig.suptitle("Importance per structural region, per nucleotide (split B val)", fontsize=15, fontweight="bold")
fig.tight_layout()
fig.savefig(FIG / "region_importance_tree_vs_gnn.png")
plt.close(fig)
out["region_corr"] = rc

ab = json.load(open(RES / "gnn_ablation.json"))
fig, axs = plt.subplots(1, 2, figsize=(14, 5))
labs = ["baseline", "no base-pair\nedges", "no backbone\nedges", "no edges\nat all"]
keys = [None, "nopair", "nobb", "noedge"]
ax = axs[0]
vals = []
for k in keys:
    if k is None:
        per = ab["edge_ablation"]["nopair"]["macro_baseline_per_seed"]
    else:
        per = ab["edge_ablation"][k]["macro_per_seed"]
    vals.append(per)
for i, per in enumerate(vals):
    ax.bar(i, np.mean(per), 0.6, color="#0072B2" if i == 0 else "#D55E00", yerr=np.std(per), error_kw={"lw": 1.2})
    ax.scatter([i] * 3, per, color="k", s=14, zorder=3)
    ax.text(i, np.mean(per) + 0.02, f"{np.mean(per):.3f}", ha="center", fontsize=10)
ax.set_xticks(range(4))
ax.set_xticklabels(labs)
ax.set_ylabel("macro Spearman (3 seeds)")
ax.set_title("Edges zeroed at inference (no retraining)", fontsize=12)
ax = axs[1]
bar_w = 0.26
for j, q in enumerate(PROTS):
    v = [ab["base_per_protein_ens"][q]] + [ab["edge_ablation"][k]["per_protein_ens"][q] for k in keys[1:]]
    ax.bar(np.arange(4) + (j - 1) * bar_w, v, bar_w * 0.92, color=COL[q], label=q)
ax.set_xticks(range(4))
ax.set_xticklabels(labs)
ax.set_title("3-seed ensemble, per protein", fontsize=12)
ax.legend()
fig.suptitle("GNN relies on graph edges at inference (split B val, rg_rank big GNN)", fontsize=15, fontweight="bold")
fig.tight_layout()
fig.savefig(FIG / "gnn_edge_ablation.png")
plt.close(fig)

rr = pd.read_csv(RES / "gnn_region_sensitivity.csv")
fig, axs = plt.subplots(1, 2, figsize=(15, 5.4))
regs = [r_ for r_ in REGIONS]
for ax, col, ttl in [(axs[0], "mask_region_abs_delta", "mean |output change| when whole region is masked"),
                     (axs[1], "drop", "Spearman drop on affected rows when region is masked")]:
    rr["drop"] = rr["spearman_rowsubset_base"] - rr["spearman_rowsubset_masked"]
    for j, q in enumerate(PROTS):
        t = rr[rr.protein == q].set_index("region").reindex(regs)
        ax.bar(np.arange(len(regs)) + (j - 1) * 0.26, t[col], 0.24, color=COL[q], label=q)
    ax.set_xticks(range(len(regs)))
    ax.set_xticklabels([r_.replace(" (", "\n(").replace("/", "/\n") for r_ in regs], fontsize=8)
    ax.set_title(ttl, fontsize=11)
axs[0].legend()
fig.suptitle("GNN sensitivity to masking whole structural regions (3-seed mean, split B val)", fontsize=15, fontweight="bold")
fig.tight_layout()
fig.savefig(FIG / "gnn_region_masking.png")
plt.close(fig)

pe = gp.pivot(index="position", columns="protein", values="pair_ablate_abs_delta")
fig, ax = plt.subplots(figsize=(11, 4.2))
for q in PROTS:
    s = pe[q].dropna()
    ax.plot(s.index, s.values, marker="o", color=COL[q], lw=2, label=q)
ax.set_xlabel("5' partner position of the removed base pair")
ax.set_ylabel("mean |output change|")
ax.set_title("Removing one base pair at a time (GNN, 3-seed mean, split B val)", fontsize=13)
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "gnn_single_pair_ablation.png")
plt.close(fig)
json.dump(out, open(RES / "tree_gnn_comparison.json", "w"), indent=1, default=lambda o: float(o))
print(json.dumps({k: v for k, v in out.items() if k not in ("perm_group", "position_importance")}, indent=1, default=float))

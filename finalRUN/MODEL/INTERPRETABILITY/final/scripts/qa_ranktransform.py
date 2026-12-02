import json

import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis, norm, spearmanr, pearsonr, rankdata

from fcommon import *

d = table()
m = split()
tr = m[m.partition == "train"].row_id.to_numpy()
va = m[m.partition == "val"].row_id.to_numpy()
y = d.rscore.to_numpy()
prot = d.rbp.to_numpy()
cl = m.set_index("row_id").loc[va, "cluster_id"].to_numpy()

rows = []
rg = np.zeros(len(d))
srt = {}
for p in PROTS:
    i = tr[prot[tr] == p]
    s = np.sort(y[i])
    srt[p] = s
    mk = prot == p
    q = (np.searchsorted(s, y[mk]) + 0.5) / (len(s) + 1)
    rg[mk] = norm.ppf(np.clip(q, 1e-4, 1 - 1e-4))
mu_g, sd_g = y[tr].mean(), y[tr].std()
zg = (y - mu_g) / sd_g

for p in PROTS + ["ALL"]:
    i = tr if p == "ALL" else tr[prot[tr] == p]
    v = y[i]
    tail = v < -50
    ss = (v - v.mean()) ** 2
    r = rg[i]
    rows.append({
        "protein": p, "n_train": len(i), "mean": v.mean(), "sd": v.std(), "median": np.median(v),
        "min": v.min(), "p01": np.quantile(v, .01), "p05": np.quantile(v, .05), "p95": np.quantile(v, .95), "max": v.max(),
        "skew": skew(v), "excess_kurtosis": kurtosis(v), "share_below_minus50": tail.mean(),
        "variance_share_of_rows_below_minus50": ss[tail].sum() / ss.sum(),
        "skew_rankgauss": skew(r), "excess_kurtosis_rankgauss": kurtosis(r),
        "variance_share_same_rows_rankgauss": ((r - r.mean()) ** 2)[tail].sum() / ((r - r.mean()) ** 2).sum(),
        "max_abs_rankgauss": np.abs(r).max(),
    })
dist = pd.DataFrame(rows)
dist.to_csv(RES / "qa_train_distribution.csv", index=False)

share = []
tail_tr = y[tr] < -50
for name, t, tgt in [("global_z", zg[tr], "z"), ("per_protein_rankgauss", rg[tr], "rg")]:
    r = t - t.mean()
    for loss, g in [("MSE (squared error share)", r ** 2), ("Huber delta=1 gradient magnitude share", np.minimum(np.abs(r), 1.0)), ("MAE gradient share (equal per row)", np.ones_like(r))]:
        share.append({"target": name, "scope": "train, constant prediction at target mean", "quantity": loss, "share_of_rows_below_minus50": g[tail_tr].sum() / g.sum(), "row_share": tail_tr.mean()})
pd.DataFrame(share).to_csv(RES / "qa_loss_share_null.csv", index=False)

PZ = "protein_conditioned/rel_bbbp_id_head_big"
RGN = "protein_conditioned/rel_bbbp_id_head_big_rankgauss"
PZN = "protein_conditioned/rel_bbbp_id_head_big_pz"
RGS = "protein_conditioned/rel_bbbp_id_head_big_rg_scal"


def metrics(yt, pp, pr):
    out = {}
    out["pooled_spearman"] = spearmanr(yt, pp)[0]
    out["pooled_pearson"] = pearsonr(yt, pp)[0]
    out["macro_spearman"] = np.mean([spearmanr(yt[pr == k], pp[pr == k])[0] for k in PROTS])
    out["macro_pearson"] = np.mean([pearsonr(yt[pr == k], pp[pr == k])[0] for k in PROTS])
    res = yt - pp
    out["rmse"] = np.sqrt(np.mean(res ** 2))
    out["mae"] = np.mean(np.abs(res))
    out["r2"] = 1 - np.sum(res ** 2) / np.sum((yt - yt.mean()) ** 2)
    out["macro_r2"] = np.mean([1 - np.sum(res[pr == k] ** 2) / np.sum((yt[pr == k] - yt[pr == k].mean()) ** 2) for k in PROTS])
    t = yt < -50
    out["sse_share_rows_below_minus50"] = np.sum(res[t] ** 2) / np.sum(res ** 2)
    out["rmse_rows_below_minus50"] = np.sqrt(np.mean(res[t] ** 2))
    out["rmse_rows_above"] = np.sqrt(np.mean(res[~t] ** 2))
    out["mae_rows_below_minus50"] = np.mean(np.abs(res[t]))
    out["mae_rows_above"] = np.mean(np.abs(res[~t]))
    out["mean_pred_minus_true_below_minus50"] = np.mean(pp[t] - yt[t])
    from sklearn.metrics import roc_auc_score
    out["auroc_tail_below_minus50"] = roc_auc_score(t.astype(int), -pp)
    return out


def auroc_within(yt, pp, pr, frac, top):
    from sklearn.metrics import roc_auc_score
    v = []
    for k in PROTS:
        mk = pr == k
        thr = np.quantile(yt[mk], 1 - frac if top else frac)
        lab = (yt[mk] >= thr) if top else (yt[mk] <= thr)
        v.append(roc_auc_score(lab.astype(int), pp[mk] if top else -pp[mk]))
    return float(np.mean(v))


def slices(yt, pp, pr):
    out = {}
    for name, lo, hi in [("bottom10", 0, .1), ("10_50", .1, .5), ("50_90", .5, .9), ("top10", .9, 1.0)]:
        v = []
        for k in PROTS:
            mk = np.where(pr == k)[0]
            r = rankdata(yt[mk]) / len(mk)
            s = mk[(r > lo) & (r <= hi)] if lo > 0 else mk[r <= hi]
            v.append(spearmanr(yt[s], pp[s])[0])
        out["spearman_within_true_" + name] = float(np.mean(v))
    return out


def get(rel, seed):
    p = load_pred(rel, "B", seed)
    return p.loc[va]


rows = []
preds = {}
for tag, rel in [("global_z", PZ), ("per_protein_z", PZN), ("rank_gauss", RGN)]:
    for s in SEEDS:
        p = get(rel, s)
        assert (p.index.to_numpy() == va).all() or set(p.index) == set(va)
        p = p.loc[va]
        yt, pp, pr = p.y_true.to_numpy(), p.y_pred.to_numpy(), p.protein.to_numpy()
        preds[(tag, s)] = pp
        r = {"model": tag, "seed": s}
        r.update(metrics(yt, pp, pr))
        r.update(slices(yt, pp, pr))
        r["macro_auroc_top10"] = auroc_within(yt, pp, pr, .1, True)
        r["macro_auroc_bottom10"] = auroc_within(yt, pp, pr, .1, False)
        rows.append(r)
    pm = np.mean([preds[(tag, s)] for s in SEEDS], 0)
    r = {"model": tag, "seed": "mean_pred_3seed"}
    r.update(metrics(yt, pm, pr))
    r.update(slices(yt, pm, pr))
    r["macro_auroc_top10"] = auroc_within(yt, pm, pr, .1, True)
    r["macro_auroc_bottom10"] = auroc_within(yt, pm, pr, .1, False)
    rows.append(r)
    preds[(tag, "ens")] = pm
mt = pd.DataFrame(rows)
mt.to_csv(RES / "qa_matched_pair_metrics.csv", index=False)
yt_v = y[va]
pr_v = prot[va]
assert np.allclose(yt_v, p.y_true.to_numpy())

summ = []
cols = [c for c in mt.columns if c not in ("model", "seed")]
for tag in ["global_z", "per_protein_z", "rank_gauss"]:
    sub = mt[(mt.model == tag) & (mt.seed != "mean_pred_3seed")]
    r = {"model": tag}
    for c in cols:
        r[c + "_mean"] = sub[c].mean()
        r[c + "_sd"] = sub[c].std()
    summ.append(r)
pd.DataFrame(summ).to_csv(RES / "qa_matched_pair_summary.csv", index=False)

paired = []
for c in cols:
    a = mt[(mt.model == "rank_gauss") & (mt.seed != "mean_pred_3seed")].sort_values("seed")[c].to_numpy().astype(float)
    b = mt[(mt.model == "global_z") & (mt.seed != "mean_pred_3seed")].sort_values("seed")[c].to_numpy().astype(float)
    paired.append({"metric": c, "mean_diff_rg_minus_z": (a - b).mean(), "per_seed_diff": list(np.round(a - b, 4)), "n_seeds_rg_better_or_higher": int((a > b).sum())})
pd.DataFrame(paired).to_csv(RES / "qa_paired_seed_differences.csv", index=False)

boot = {k: [] for k in ["macro_spearman", "pooled_spearman", "rmse", "mae", "r2", "macro_pearson"]}
za, ra = preds[("global_z", "ens")], preds[("rank_gauss", "ens")]
gen = boot_clusters(cl, 1000, 1)
for ix in gen:
    a = metrics_small = None
    for nm, pp in (("z", za), ("rg", ra)):
        t, q, g = yt_v[ix], pp[ix], pr_v[ix]
        res = t - q
        v = {
            "macro_spearman": np.mean([spearmanr(t[g == k], q[g == k])[0] for k in PROTS]),
            "pooled_spearman": spearmanr(t, q)[0],
            "macro_pearson": np.mean([pearsonr(t[g == k], q[g == k])[0] for k in PROTS]),
            "rmse": np.sqrt(np.mean(res ** 2)), "mae": np.mean(np.abs(res)),
            "r2": 1 - np.sum(res ** 2) / np.sum((t - t.mean()) ** 2),
        }
        if nm == "z":
            vz = v
        else:
            vr = v
    for k in boot:
        boot[k].append(vr[k] - vz[k])
bt = []
for k, v in boot.items():
    v = np.array(v)
    bt.append({"metric": k, "diff_rg_minus_z_on_3seed_mean_prediction": float(np.nanmean(v)), "ci_lo": float(np.nanquantile(v, .025)), "ci_hi": float(np.nanquantile(v, .975)), "n_boot": 1000})
pd.DataFrame(bt).to_csv(RES / "qa_cluster_bootstrap_rg_minus_z.csv", index=False)

res_share = []
for tag in ["global_z", "rank_gauss", "per_protein_z"]:
    for s in SEEDS:
        pp = preds[(tag, s)]
        if tag == "global_z":
            r = (yt_v - pp) / sd_g
            tgt = "global_z target units"
        elif tag == "per_protein_z":
            r = np.zeros(len(va))
            for k in PROTS:
                mk = pr_v == k
                i = tr[prot[tr] == k]
                r[mk] = (yt_v[mk] - pp[mk]) / y[i].std()
            tgt = "per-protein z units"
        else:
            r = np.zeros(len(va))
            for k in PROTS:
                mk = pr_v == k
                grid = np.linspace(1e-4, 1 - 1e-4, 4001)
                qv = np.quantile(srt[k], grid)
                u = np.interp(pp[mk], qv, grid)
                r[mk] = rg[va][mk] - norm.ppf(np.clip(u, 1e-4, 1 - 1e-4))
            tgt = "rank-gauss units (prediction mapped back approximately)"
        t = yt_v < -50
        res_share.append({"model": tag, "seed": s, "units": tgt, "sse_share_below_minus50": float(np.sum(r[t] ** 2) / np.sum(r ** 2)), "huber_grad_share_below_minus50": float(np.sum(np.minimum(np.abs(r[t]), 1)) / np.sum(np.minimum(np.abs(r), 1))), "row_share_val": float(t.mean())})
pd.DataFrame(res_share).to_csv(RES / "qa_val_residual_share.csv", index=False)

within = []
for tag in ["global_z", "rank_gauss"]:
    pp = preds[(tag, "ens")]
    for k in PROTS:
        mk = pr_v == k
        t = yt_v[mk] < -50
        within.append({"model": tag, "protein": k, "n_val": int(mk.sum()), "n_below_minus50": int(t.sum()), "spearman": float(spearmanr(yt_v[mk], pp[mk])[0]), "pearson": float(pearsonr(yt_v[mk], pp[mk])[0])})
pd.DataFrame(within).to_csv(RES / "qa_per_protein_3seed_mean_pred.csv", index=False)
print(dist.round(3).to_string())
print(pd.DataFrame(share).round(3).to_string())
print(pd.DataFrame(summ).T.to_string())
print(pd.DataFrame(paired).to_string())
print(pd.DataFrame(bt).to_string())
print(pd.DataFrame(res_share).round(3).to_string())
print(pd.DataFrame(within).round(3).to_string())

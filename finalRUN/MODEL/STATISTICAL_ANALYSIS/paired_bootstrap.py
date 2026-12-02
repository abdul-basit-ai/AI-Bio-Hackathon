import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

MODEL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODEL_DIR))
from COMMON import data

SCALE_METRICS = ("pearson", "r2", "mae", "rmse")
LOWER_BETTER = ("mae", "rmse")
Y_COLS = ("y_true", "y")
P_COLS = ("y_pred", "pred")
PROT_COLS = ("protein", "rbp")


def load_pred(path, col=None):
    d = pd.read_csv(path)
    ycol = next(c for c in Y_COLS if c in d.columns)
    pcol = col or next(c for c in P_COLS if c in d.columns)
    prot = next((c for c in PROT_COLS if c in d.columns), None)
    out = pd.DataFrame({"row_id": d["row_id"].to_numpy(), "y_true": d[ycol].to_numpy(float), "pred": d[pcol].to_numpy(float)})
    if prot is not None:
        out["protein"] = d[prot].to_numpy()
    if out["row_id"].duplicated().any():
        raise ValueError(f"duplicate row_id in {path}")
    return out.set_index("row_id")


def parse_entry(entry, i):
    seed = None
    if isinstance(entry, (list, tuple)):
        seed, entry = entry
    s = str(entry)
    if seed is None and "=" in s and s.split("=", 1)[0].isdigit():
        seed, s = s.split("=", 1)
    col = None
    if "::" in s:
        s, col = s.split("::", 1)
    if seed is None:
        m = re.search(r"seed(\d+)", s) or re.search(r"_s(\d+)(?:/|$)", s)
        seed = m.group(1) if m else None
    if seed is None:
        seed = str(i)
    return str(seed), s, col


def normalise_files(files):
    if isinstance(files, dict):
        items = [(k, v) for k, v in files.items()]
    elif isinstance(files, (str, Path)):
        items = [files]
    else:
        items = list(files)
    out = {}
    for i, e in enumerate(items):
        seed, path, col = parse_entry(e, i)
        out[seed] = (path, col)
    return out


def manifest_rows(split, partition, group_key):
    m = pd.read_csv(data.MANIFESTS / data.PROTOCOLS[split])
    m = m[m["partition"] == partition].sort_values("row_id")
    if group_key not in m.columns:
        raise ValueError(f"group key {group_key} not in manifest")
    return m[["row_id", group_key]].reset_index(drop=True)


def assemble(model_files, split, partition, group_key, rank_only=()):
    man = manifest_rows(split, partition, group_key)
    rid = man["row_id"].to_numpy()
    y_ref = None
    prot_ref = None
    preds = {}
    for name, files in model_files.items():
        preds[name] = {}
        for seed, (path, col) in normalise_files(files).items():
            d = load_pred(path, col)
            missing = np.setdiff1d(rid, d.index.to_numpy())
            if len(missing):
                raise ValueError(f"{path} lacks {len(missing)} of {len(rid)} {partition} rows of {split}")
            d = d.loc[rid]
            if y_ref is None:
                y_ref = d["y_true"].to_numpy()
            elif not np.allclose(y_ref, d["y_true"].to_numpy(), rtol=1e-5, atol=1e-5, equal_nan=True):
                raise ValueError(f"y_true mismatch in {path}")
            if "protein" in d.columns:
                pr = d["protein"].to_numpy().astype(str)
                if prot_ref is None:
                    prot_ref = pr
                elif not np.array_equal(prot_ref, pr):
                    raise ValueError(f"protein mismatch in {path}")
            if not np.isfinite(d["pred"].to_numpy()).all():
                raise ValueError(f"non-finite predictions in {path}")
            preds[name][seed] = d["pred"].to_numpy()
    if prot_ref is None:
        tab = data.load_table().set_index("row_id")
        prot_ref = tab.loc[rid, "rbp"].to_numpy().astype(str)
    groups = man[group_key].to_numpy().astype(str)
    return {"row_id": rid, "y": y_ref, "protein": prot_ref, "groups": groups, "preds": preds}


def draw_counts(n_groups, n_boot, seed, subset=None):
    rng = np.random.default_rng(seed)
    size = n_groups if subset is None else len(subset)
    picks = rng.integers(0, size, (n_boot, size))
    if subset is not None:
        picks = subset[picks]
    off = (np.arange(n_boot) * n_groups)[:, None]
    return np.bincount((picks + off).ravel(), minlength=n_boot * n_groups).reshape(n_boot, n_groups)


def wranks(W, x):
    u, inv = np.unique(x, return_inverse=True)
    M = sparse.csr_matrix((np.ones(len(x)), (np.arange(len(x)), inv)), shape=(len(x), len(u)))
    G = np.asarray((M.T @ W.T).T)
    cum = np.cumsum(G, axis=1)
    R = cum - G + (G + 1.0) / 2.0
    return R[:, inv]


def wpearson(W, a, b, min_n=3):
    sw = W.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ma = (W * a).sum(1) / sw
        mb = (W * b).sum(1) / sw
        da = a - ma[:, None]
        db = b - mb[:, None]
        cov = (W * da * db).sum(1)
        va = (W * da * da).sum(1)
        vb = (W * db * db).sum(1)
        r = cov / np.sqrt(va * vb)
    bad = (sw < min_n) | (va <= 1e-12) | (vb <= 1e-12)
    r = np.where(bad, np.nan, r)
    return r


def block_metrics(W, y, p, ry=None, spearman_only=False):
    out = {}
    if ry is None:
        ry = wranks(W, y)
    out["spearman"] = wpearson(W, wranks(W, p), ry)
    if spearman_only:
        return out
    sw = W.sum(1)
    out["pearson"] = wpearson(W, y, p)
    res = y - p
    with np.errstate(invalid="ignore", divide="ignore"):
        ybar = (W * y).sum(1) / sw
        ss = (W * (y - ybar[:, None]) ** 2).sum(1)
        out["r2"] = 1.0 - (W * res**2).sum(1) / ss
        out["mae"] = (W * np.abs(res)).sum(1) / sw
        out["rmse"] = np.sqrt((W * res**2).sum(1) / sw)
    return out


def all_metrics(W, y, protein, group_codes, preds, rank_only, within_W=None):
    names = list(preds)
    res = {n: {} for n in names}
    ry_all = wranks(W, y)
    for n in names:
        bm = block_metrics(W, y, preds[n], ry_all)
        res[n]["pooled_spearman"] = bm["spearman"]
        for k in SCALE_METRICS:
            res[n][k] = np.full(W.shape[0], np.nan) if rank_only.get(n) else bm[k]
    protos = sorted(set(protein))
    per = {n: [] for n in names}
    for pr in protos:
        idx = np.where(protein == pr)[0]
        Wp = W[:, idx]
        ryp = wranks(Wp, y[idx])
        for n in names:
            bm = block_metrics(Wp, y[idx], preds[n][idx], ryp)
            res[n][f"spearman_{pr}"] = bm["spearman"]
            per[n].append(bm["spearman"])
        if within_W is not None:
            Ww = within_W[pr][:, idx]
            ryw = wranks(Ww, y[idx])
            for n in names:
                bm = block_metrics(Ww, y[idx], preds[n][idx], ryw)
                res[n][f"within_{pr}_spearman"] = bm["spearman"]
                if rank_only.get(n):
                    res[n][f"within_{pr}_mae"] = np.full(W.shape[0], np.nan)
                else:
                    res[n][f"within_{pr}_mae"] = bm["mae"]
    for n in names:
        with np.errstate(all="ignore"):
            res[n]["macro_spearman"] = np.nanmean(np.vstack(per[n]), axis=0)
    return res


METRIC_ORDER = ["macro_spearman", "pooled_spearman", "pearson", "r2", "mae", "rmse"]


def paired_analysis(y, protein, groups, A, B, n_boot=2000, boot_seed=0, a_mode="seeds", rank_only_a=False, rank_only_b=False, within_protein=True):
    ug, gcode = np.unique(groups, return_inverse=True)
    G = len(ug)
    counts = np.vstack([np.ones((1, G)), draw_counts(G, n_boot, boot_seed)])
    W = counts[:, gcode]
    within_W = None
    if within_protein:
        within_W = {}
        for k, pr in enumerate(sorted(set(protein))):
            present = np.unique(gcode[protein == pr])
            c = np.vstack([np.ones((1, G)), draw_counts(G, n_boot, boot_seed + 1 + k, subset=present)])
            within_W[pr] = c[:, gcode]
    seeds_a = sorted(A)
    seeds_b = sorted(B)
    cols = {}
    ro = {}
    pair_defs = []
    if a_mode == "mean":
        am = np.mean([A[s] for s in seeds_a], axis=0)
        cols["A::ens"] = am
        ro["A::ens"] = rank_only_a
        for s in seeds_b:
            cols[f"B::{s}"] = B[s]
            ro[f"B::{s}"] = rank_only_b
            pair_defs.append((s, "A::ens", f"B::{s}"))
        ens_def = None
    else:
        common = [s for s in seeds_a if s in B]
        if not common:
            n = min(len(seeds_a), len(seeds_b))
            common_pairs = [(seeds_a[i], seeds_b[i], f"{seeds_a[i]}|{seeds_b[i]}") for i in range(n)]
        else:
            common_pairs = [(s, s, s) for s in common]
        for sa_, sb_, lab in common_pairs:
            cols[f"A::{sa_}"] = A[sa_]
            cols[f"B::{sb_}"] = B[sb_]
            ro[f"A::{sa_}"] = rank_only_a
            ro[f"B::{sb_}"] = rank_only_b
            pair_defs.append((lab, f"A::{sa_}", f"B::{sb_}"))
        cols["A::ens"] = np.mean([A[s] for s in seeds_a], axis=0)
        cols["B::ens"] = np.mean([B[s] for s in seeds_b], axis=0)
        ro["A::ens"] = rank_only_a
        ro["B::ens"] = rank_only_b
        ens_def = ("ensemble", "A::ens", "B::ens")
    res = all_metrics(W, y, protein, gcode, cols, ro, within_W)
    metrics = list(res[next(iter(res))].keys())
    ordered = [m for m in METRIC_ORDER if m in metrics] + [m for m in metrics if m not in METRIC_ORDER]
    levels = []
    if ens_def is not None:
        levels.append(ens_def)
    levels += [(lab, a, b) for lab, a, b in pair_defs]
    rows = []
    diffs = {}
    for lab, a, b in levels:
        for m in ordered:
            va, vb = res[a][m], res[b][m]
            d = va - vb
            diffs[(lab, m)] = d
            rows.append(summarise_draws(lab, m, va, vb, d))
    if len(pair_defs) > 0:
        for m in ordered:
            dm = np.nanmean(np.vstack([diffs[(lab, m)] for lab, _, _ in pair_defs]), axis=0) if not np.isnan(diffs[(pair_defs[0][0], m)]).all() else np.full(n_boot + 1, np.nan)
            rows.append(summarise_draws("seedmean", m, np.nan, np.nan, dm))
    long = pd.DataFrame(rows)
    long["n_rows"] = len(y)
    long["n_groups"] = G
    long["n_boot"] = n_boot
    return long


def summarise_draws(level, metric, va, vb, d):
    point = d[0] if np.ndim(d) else d
    dd = d[1:]
    ok = ~np.isnan(dd)
    base = metric.split("_")[-1] if metric.startswith("within_") else metric
    lower = base in LOWER_BETTER
    if ok.sum() < 10 or np.isnan(point):
        lo = hi = np.nan
        frac = np.nan
        frac_better = np.nan
        inc = np.nan
    else:
        lo, hi = np.percentile(dd[ok], [2.5, 97.5])
        frac = float(np.mean(dd[ok] > 0))
        frac_better = float(np.mean(dd[ok] < 0)) if lower else frac
        inc = bool(lo <= 0.0 <= hi)
    a0 = va[0] if np.ndim(va) else va
    b0 = vb[0] if np.ndim(vb) else vb
    return {"level": level, "metric": metric, "A": a0, "B": b0, "diff": point, "ci_lo": lo, "ci_hi": hi, "ci_includes_zero": inc,
            "frac_A_gt_B": frac, "frac_A_better": frac_better, "n_valid_draws": int(ok.sum())}


def seed_summary(long):
    out = []
    for m, g in long.groupby("metric", sort=False):
        ens = g[g["level"] == "ensemble"]
        sm = g[g["level"] == "seedmean"]
        ps = g[~g["level"].isin(["ensemble", "seedmean"])]
        row = {"metric": m}
        if len(ens):
            e = ens.iloc[0]
            row.update({"A_ens": e["A"], "B_ens": e["B"], "diff_ens": e["diff"], "ens_ci_lo": e["ci_lo"], "ens_ci_hi": e["ci_hi"],
                        "ens_ci_includes_zero": e["ci_includes_zero"], "ens_frac_A_gt_B": e["frac_A_gt_B"]})
        row["n_seed_pairs"] = len(ps)
        d = ps["diff"].to_numpy(float)
        row["seed_diff_mean"] = float(np.nanmean(d)) if len(d) and not np.isnan(d).all() else np.nan
        row["seed_diff_sd"] = float(np.nanstd(d, ddof=1)) if np.sum(~np.isnan(d)) > 1 else np.nan
        row["n_seeds_diff_positive"] = int(np.sum(d > 0)) if len(d) else 0
        row["A_seed_mean"] = float(np.nanmean(ps["A"].to_numpy(float))) if len(ps) and not ps["A"].isna().all() else np.nan
        row["B_seed_mean"] = float(np.nanmean(ps["B"].to_numpy(float))) if len(ps) and not ps["B"].isna().all() else np.nan
        row["per_seed_diffs"] = ";".join(f"{l}:{v:.4f}" for l, v in zip(ps["level"], ps["diff"]))
        if len(sm):
            s = sm.iloc[0]
            row.update({"seedmean_ci_lo": s["ci_lo"], "seedmean_ci_hi": s["ci_hi"], "seedmean_ci_includes_zero": s["ci_includes_zero"],
                        "seedmean_frac_A_gt_B": s["frac_A_gt_B"]})
        out.append(row)
    return pd.DataFrame(out)


def compare(model_files_a, model_files_b, split="B", partition="val", group_key="cluster_id", n_boot=2000, boot_seed=0,
            a_mode="seeds", rank_only_a=False, rank_only_b=False, within_protein=True):
    ds = assemble({"A": model_files_a, "B": model_files_b}, split, partition, group_key)
    long = paired_analysis(ds["y"], ds["protein"], ds["groups"], ds["preds"]["A"], ds["preds"]["B"], n_boot, boot_seed, a_mode,
                           rank_only_a, rank_only_b, within_protein)
    long["split"] = split
    long["partition"] = partition
    long["group_key"] = group_key
    return long, seed_summary(long)


def _parse_cli_files(s):
    return [x for x in s.split(",") if x]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--split", default="B", choices=list(data.PROTOCOLS))
    ap.add_argument("--partition", default="val", choices=["val", "test"])
    ap.add_argument("--group", default="cluster_id", choices=["cluster_id", "sequence_id"])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--boot-seed", type=int, default=0)
    ap.add_argument("--a-mode", default="seeds", choices=["seeds", "mean"])
    ap.add_argument("--rank-only-a", action="store_true")
    ap.add_argument("--rank-only-b", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.partition == "test":
        import json
        mp = MODEL_DIR / "RESULTS" / "final_evaluation_manifest.json"
        if not mp.exists() or not json.load(open(mp)).get("locked", False):
            raise SystemExit("test partition refused: final_evaluation_manifest.json missing or not locked")
    long, summ = compare(_parse_cli_files(a.a), _parse_cli_files(a.b), a.split, a.partition, a.group, a.n_boot, a.boot_seed, a.a_mode,
                         a.rank_only_a, a.rank_only_b)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(summ.drop(columns=["per_seed_diffs"]).round(4).to_string(index=False))
    if a.out:
        long.to_csv(a.out, index=False)
        summ.to_csv(str(a.out).replace(".csv", "_summary.csv"), index=False)


if __name__ == "__main__":
    main()

import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gnn_lib import *

torch.set_num_threads(1)
tr, va = data.train_val("B")
d, T = setup(torch.from_numpy(tr))
vt = torch.from_numpy(va)
y = d.rscore.to_numpy()[va]
prot = d.rbp.to_numpy()[va]
sts = d.struct.to_numpy()[va]
seqs = d.seq.to_numpy()[va]
lens = np.array([len(s) for s in seqs])
reg = [regions(s) for s in sts]
n = len(va)
L = SEQ_LEN
res = {"seeds": [42, 123, 2026]}
acc = {k: [] for k in ["base", "mask", "sub", "nopair", "nobb", "noedge", "pair_each", "region_mask", "pooled", "hidden"]}
for seed in res["seeds"]:
    model, ds = load_model(seed)
    b = core.make_batch(T, vt, DEV, ds)
    base = run(model, b)
    ref = load_preds(RUN / f"B_seed{seed}/predictions_val.csv").reindex(va).to_numpy()
    res[f"repro_spearman_vs_saved_{seed}"] = float(spearmanr(base, ref)[0])
    res[f"macro_{seed}"] = macro(y, base, prot)
    acc["base"].append(base)
    mk = np.zeros((n, L))
    for i in range(L):
        bb = dict(b)
        s = b["seq"].clone()
        s[:, i] = 0
        bb["seq"] = s
        o = run(model, bb)
        mk[:, i] = np.where(lens > i, o - base, np.nan)
    acc["mask"].append(mk)
    sub = np.full((n, L, 4), np.nan)
    for i in range(L):
        for nt in range(4):
            bb = dict(b)
            s = b["seq"].clone()
            s[:, i] = nt + 1
            bb["seq"] = s
            o = run(model, bb) - base
            same = (b["seq"][:, i].cpu().numpy() == nt + 1) | (lens <= i)
            sub[:, i, nt] = np.where(same, np.nan, o)
    acc["sub"].append(sub)
    for key, mod in [("nopair", {"abp": 1}), ("nobb", {"abb": 1}), ("noedge", {"abp": 1, "abb": 1})]:
        bb = dict(b)
        for k in mod:
            bb[k] = torch.zeros_like(b[k])
        acc[key].append(run(model, bb))
    pe = np.full((n, L), np.nan)
    pair_lists = [r[1] for r in reg]
    abp_cpu = b["abp"].cpu()
    for i in range(L):
        has = np.array([any(p[0] == i for p in pl) for pl in pair_lists])
        if not has.any():
            continue
        a = abp_cpu.clone()
        for r in np.where(has)[0]:
            j = [p[1] for p in pair_lists[r] if p[0] == i][0]
            a[r, i, j] = 0
            a[r, j, i] = 0
        bb = dict(b)
        bb["abp"] = a.to(DEV)
        o = run(model, bb)
        pe[:, i] = np.where(has, o - base, np.nan)
    acc["pair_each"].append(pe)
    rm = {}
    for rg in REGIONS:
        m = np.zeros((n, L), dtype=np.float32)
        for r in range(n):
            for i, l in enumerate(reg[r][0]):
                if l == rg:
                    m[r, i] = 1
        has = m.sum(1) > 0
        if not has.any():
            continue
        s = b["seq"].clone()
        s[torch.from_numpy(m).to(DEV).bool()] = 0
        bb = dict(b)
        bb["seq"] = s
        o = run(model, bb)
        rm[rg] = np.where(has, o - base, np.nan)
    acc["region_mask"].append(rm)
    gs, hs = [], []
    with torch.no_grad():
        for i in range(0, n, 1024):
            sub_b = {k: (v[i:i + 1024] if (hasattr(v, "shape") and v.shape[0] == n) else v) for k, v in b.items()}
            g, cv = model.encode(sub_b)
            gs.append(g.cpu())
            h = torch.cat([g, cv], -1)
            h = model.head[1](model.head[0](h))
            hs.append(h.cpu())
    acc["pooled"].append(torch.cat(gs).numpy())
    acc["hidden"].append(torch.cat(hs).numpy())
    del model
    torch.cuda.empty_cache()
    print("seed", seed, "done", res[f"macro_{seed}"], res[f"repro_spearman_vs_saved_{seed}"], flush=True)

base = np.mean(acc["base"], 0)
res["macro_ensemble"] = macro(y, base, prot)
res["edge_ablation"] = {}
for key in ["nopair", "nobb", "noedge"]:
    row = {"macro_per_seed": [macro(y, o, prot) for o in acc[key]], "macro_baseline_per_seed": [macro(y, o, prot) for o in acc["base"]]}
    row["macro_ens"] = macro(y, np.mean(acc[key], 0), prot)
    row["per_protein_ens"] = {q: float(spearmanr(y[prot == q], np.mean(acc[key], 0)[prot == q])[0]) for q in PROTS}
    row["mean_abs_shift_per_protein"] = {q: float(np.mean([np.abs(o - bs)[prot == q].mean() for o, bs in zip(acc[key], acc["base"])])) for q in PROTS}
    row["rank_corr_with_base"] = float(np.mean([spearmanr(o, bs)[0] for o, bs in zip(acc[key], acc["base"])]))
    res["edge_ablation"][key] = row
res["base_per_protein_ens"] = {q: float(spearmanr(y[prot == q], base[prot == q])[0]) for q in PROTS}

mk = np.mean(acc["mask"], 0)
subm = np.mean(acc["sub"], 0)
pe = np.nanmean(np.stack(acc["pair_each"]), 0)
pos_rows = []
for q in PROTS:
    m = prot == q
    for i in range(L):
        v = mk[m, i]
        if np.isfinite(v).sum() < 20:
            continue
        pos_rows.append({"protein": q, "position": i + 1, "n": int(np.isfinite(v).sum()), "mask_abs_delta": float(np.nanmean(np.abs(v))), "mask_signed_delta": float(np.nanmean(v)),
                         "pair_ablate_abs_delta": float(np.nanmean(np.abs(pe[m, i]))) if np.isfinite(pe[m, i]).sum() >= 20 else np.nan, "n_paired": int(np.isfinite(pe[m, i]).sum())})
pos = pd.DataFrame(pos_rows)
pos.to_csv(RES / "gnn_position_sensitivity.csv", index=False)
sub_rows = []
for q in PROTS:
    m = prot == q
    for i in range(L):
        for nt in range(4):
            v = subm[m, i, nt]
            if np.isfinite(v).sum() >= 20:
                sub_rows.append({"protein": q, "position": i + 1, "nt": "ACGU"[nt], "mean_delta": float(np.nanmean(v)), "n": int(np.isfinite(v).sum())})
pd.DataFrame(sub_rows).to_csv(RES / "gnn_substitution_scan.csv", index=False)

rrows = []
rm_mean = {k: np.nanmean(np.stack([r[k] for r in acc["region_mask"]]), 0) for k in acc["region_mask"][0]}
for q in PROTS:
    m = prot == q
    for rg in REGIONS:
        if rg not in rm_mean:
            continue
        v = rm_mean[rg][m]
        nn_ = np.isfinite(v).sum()
        if nn_ < 20:
            continue
        frac = np.mean([sum(1 for l in reg[r][0] if l == rg) for r in np.where(m)[0] if rg in reg[r][0]])
        mm = np.isfinite(rm_mean[rg])
        sel = m & mm
        pm = base.copy()
        pm[sel] = base[sel] + rm_mean[rg][sel]
        rrows.append({"protein": q, "region": rg, "n_rows": int(nn_), "mean_n_nt": float(frac), "mask_region_abs_delta": float(np.abs(v[np.isfinite(v)]).mean()),
                      "mask_region_signed_delta": float(np.nanmean(v)), "spearman_rowsubset_base": float(spearmanr(y[sel], base[sel])[0]), "spearman_rowsubset_masked": float(spearmanr(y[sel], pm[sel])[0])})
rr = pd.DataFrame(rrows)
rr["abs_delta_per_nt"] = rr["mask_region_abs_delta"] / rr["mean_n_nt"]
rr.to_csv(RES / "gnn_region_sensitivity.csv", index=False)

rows = []
for q in PROTS:
    m = np.where(prot == q)[0]
    for r in m:
        lab = reg[r][0]
        for i in range(lens[r]):
            rows.append((q, lab[i], abs(mk[r, i]), pe[r, i]))
pr = pd.DataFrame(rows, columns=["protein", "region", "abs_mask", "pair"])
pr2 = pr.groupby(["protein", "region"]).agg(n=("abs_mask", "size"), mean_abs_mask=("abs_mask", "mean")).reset_index()
pr2.to_csv(RES / "gnn_region_nt_sensitivity.csv", index=False)
json.dump(res, open(RES / "gnn_ablation.json", "w"), indent=1)
np.savez_compressed(RES / "gnn_attr_arrays.npz", row_ids=va, prot=prot, mask=mk, pair_each=pe, sub=subm, base=base,
                    pooled=acc["pooled"][0], hidden=acc["hidden"][0])
print(json.dumps(res, indent=1))

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import norm, skew, kurtosis

ROOT = Path("/home/ec2-user/SageMaker/finalRUN")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "MODEL" / "GNN"))
import core
import models_gnn
from configs import ALL
from MODEL.COMMON import data as D

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(1)

cfg = [c for c in ALL if c["name"] == "sage_big_rg_scal"][0]
model = models_gnn.build(cfg["model"])
res = {"model_cfg": cfg["model"], "train_cfg": cfg["train"]}

per_mod = {}
for n, m in model.named_parameters():
    per_mod[n] = [list(m.shape), m.numel()]
res["params_by_tensor"] = per_mod
res["params_total"] = core.count_params(model)
groups = {"nt_embedding": model.nt, "pos_embedding": model.pos, "input_linear": model.inp, "protein_embedding": model.pemb, "head": model.head}
res["params_by_module"] = {k: sum(p.numel() for p in v.parameters()) for k, v in groups.items()}
for i, b in enumerate(model.blocks):
    res["params_by_module"][f"block{i}_sage_linear_self"] = sum(p.numel() for p in b.layer.ws.parameters())
    res["params_by_module"][f"block{i}_sage_linear_neigh"] = sum(p.numel() for p in b.layer.wn.parameters())
    res["params_by_module"][f"block{i}_layernorm"] = sum(p.numel() for p in b.norm.parameters())
res["head_l1"] = sum(p.numel() for p in model.head[0].parameters())
res["head_l2"] = sum(p.numel() for p in model.head[3].parameters())
res["pool_params"] = sum(p.numel() for p in model.pool.parameters())

d, T = core.get_tensors()
tr_ids, va_ids = D.train_val("B")
tr = torch.from_numpy(tr_ids)
sc = T["scal"]
T["scal_n"] = (sc - sc[tr].mean(0)) / (sc[tr].std(0) + 1e-6)
dtr = T["dist"][tr]
ds = (float(dtr.mean()), float(dtr.std()) + 1e-6)
res["scal_names"] = ["mfe", "edit_dist_pp7", "edit_dist_ms2", "edit_dist_qb", "own_wt_dist"]
res["scal_mean_train"] = sc[tr].mean(0).tolist()
res["scal_std_train"] = sc[tr].std(0).tolist()

ysv, inv = core.make_target(T, tr, "rg")
sd = torch.load(ROOT / "MODEL/GNN/ensemble_diversity/sage_big_rg_scal/B_seed42/best.pt", map_location="cpu")
model.load_state_dict(sd)
model.eval()

idx = tr[:128]
b = core.make_batch(T, idx, torch.device("cpu"), ds)
shapes = {k: list(v.shape) + [str(v.dtype).replace("torch.", "")] for k, v in b.items()}
res["batch_shapes"] = shapes

def trace(b):
    t = {}
    mask = b["mask"]
    pos = torch.arange(core.L)
    e_nt = model.nt(b["seq"])
    e_pos = model.pos(pos).unsqueeze(0).expand(mask.shape[0], -1, -1)
    t["nt_emb"] = e_nt
    t["pos_emb"] = e_pos
    x = torch.cat([e_nt, e_pos], -1)
    t["concat"] = x
    pre = model.inp(x)
    t["inp_linear"] = pre
    h = torch.nn.functional.gelu(pre) * mask.unsqueeze(-1)
    t["h0"] = h
    A = model.adj(b)
    t["A_all"] = A["all"]
    t["A_norm"] = models_gnn.norm_adj(A["all"])
    for i, blk in enumerate(model.blocks):
        selfp = blk.layer.ws(h)
        neigh = blk.layer.wn(models_gnn.norm_adj(A["all"]) @ h)
        z = selfp + neigh
        t[f"b{i}_self"] = selfp
        t[f"b{i}_neigh"] = neigh
        t[f"b{i}_sum"] = z
        n = blk.norm(z)
        t[f"b{i}_ln"] = n
        g = torch.nn.functional.gelu(n)
        t[f"b{i}_gelu"] = g
        h_new = (h + blk.drop(g)) * mask.unsqueeze(-1)
        t[f"b{i}_out"] = h_new
        assert torch.allclose(h_new, blk(h, A, mask), atol=1e-6)
        h = h_new
    g = model.pool(h, mask)
    t["pooled"] = g
    cv = model.cond_vec(b)
    t["prot_emb"] = cv
    t["scal"] = b["scal"]
    cat = torch.cat([g, cv, b["scal"]], -1)
    t["head_in"] = cat
    t["head_hidden_pre"] = model.head[0](cat)
    t["head_hidden"] = model.head[2](torch.nn.functional.gelu(t["head_hidden_pre"]))
    t["out"] = model.head[3](t["head_hidden"]).squeeze(-1)
    assert torch.allclose(t["out"], model(b), atol=1e-5)
    return t

with torch.no_grad():
    tb = trace(b)
res["trace_shapes_batch128"] = {k: list(v.shape) for k, v in tb.items()}

EX = 4
row = d.iloc[EX]
assert EX in set(tr_ids.tolist())
ex = torch.tensor([EX])
be = core.make_batch(T, ex, torch.device("cpu"), ds)
with torch.no_grad():
    te = trace(be)
e = {}
e["row_id"] = EX
for k in ["aptamer_id", "variant_id", "rbp", "aptamer_rna", "structure", "mfe", "edit_dist_pp7", "edit_dist_ms2", "edit_dist_qb", "rscore", "design_class"]:
    v = row[k]
    e[k] = v.item() if hasattr(v, "item") else v
e["n"] = len(row.aptamer_rna)
e["pairs"] = core.pairs_from_structure(row.structure)
e["seq_ids"] = be["seq"][0].tolist()
e["st_ids"] = be["st"][0].tolist()
e["mask"] = be["mask"][0].tolist()
e["prot_id"] = int(be["prot"][0])
e["scal_raw"] = T["scal"][EX].tolist()
e["scal_std"] = be["scal"][0].tolist()
e["A_bb"] = be["abb"][0].int().tolist()
e["A_bp"] = be["abp"][0].int().tolist()
e["A_all"] = te["A_all"][0].int().tolist()
e["A_norm_row"] = {str(i): te["A_norm"][0, i].tolist() for i in range(e["n"])}
e["nt_emb_n0"] = te["nt_emb"][0, 0, :6].tolist()
e["pos_emb_n0"] = te["pos_emb"][0, 0, :6].tolist()
e["h0_n0"] = te["h0"][0, 0, :6].tolist()
e["h_norm_per_stage"] = {"h0": te["h0"][0, :e["n"]].norm(dim=-1).tolist()}
for i in range(4):
    e["h_norm_per_stage"][f"b{i}"] = te[f"b{i}_out"][0, :e["n"]].norm(dim=-1).tolist()
e["pooled_first8"] = te["pooled"][0, :8].tolist()
e["pooled_norm"] = float(te["pooled"][0].norm())
e["prot_emb_first6"] = te["prot_emb"][0, :6].tolist()
e["head_in_len"] = int(te["head_in"].shape[-1])
e["pred_rg"] = float(te["out"][0])
e["pred_rscore"] = float(inv(te["out"].numpy(), np.array([e["prot_id"]]))[0])
e["target_rg"] = float(ysv[EX])
e["trace_shapes_example"] = {k: list(v.shape) for k, v in te.items()}
mid = 6
e["central_node"] = mid
e["central_aggregation"] = {
    "self_h": te["b0_self"][0, mid, :4].tolist(),
    "neigh": te["b0_neigh"][0, mid, :4].tolist(),
    "sum": te["b0_sum"][0, mid, :4].tolist(),
}

adj = np.array(e["A_all"])[: e["n"], : e["n"]]
reach = {}
for src in range(e["n"]):
    cur = {src}
    seen = [1]
    for k in range(4):
        nxt = set(cur)
        for i in cur:
            nxt |= set(np.nonzero(adj[i])[0].tolist())
        cur = nxt
        seen.append(len(cur))
    reach[src] = seen
e["receptive_field_counts"] = reach
res["example"] = e

y = T["y"].numpy().astype(np.float64)
pr = T["prot"].numpy()
trn = tr.numpy()
rg = {}
for name, k in core.PROT.items():
    i = trn[pr[trn] == k]
    srt = np.sort(y[i])
    qs = [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100]
    rg[name] = {
        "n_train": int(len(i)),
        "quantiles": {str(q): float(np.percentile(srt, q)) for q in qs},
        "skew": float(skew(y[i])),
        "excess_kurtosis": float(kurtosis(y[i])),
        "frac_below_m50": float((y[i] < -50).mean()),
        "mean": float(y[i].mean()),
        "std": float(y[i].std()),
        "n_ties_at_min": int((srt == srt[0]).sum()),
        "n_ties_at_max": int((srt == srt[-1]).sum()),
        "n_unique": int(len(np.unique(srt))),
    }
    ex_q = (np.searchsorted(srt, y[EX]) + 0.5) / (len(srt) + 1)
    rg[name]["example_q_if_this_protein"] = float(ex_q)
k = e["prot_id"]
i = trn[pr[trn] == k]
srt = np.sort(y[i])
q = (np.searchsorted(srt, y[EX]) + 0.5) / (len(srt) + 1)
e["rank_count_below"] = int(np.searchsorted(srt, y[EX]))
e["rank_n"] = int(len(srt))
e["rank_q"] = float(q)
e["rank_probit"] = float(norm.ppf(np.clip(q, 1e-4, 1 - 1e-4)))
assert abs(e["rank_probit"] - e["target_rg"]) < 1e-5
grid = [-3, -2, -1, 0, 1, 2]
for name, kk in core.PROT.items():
    ii = trn[pr[trn] == kk]
    s = np.sort(y[ii])
    rg[name]["inverse_grid"] = {str(g): float(np.quantile(s, norm.cdf(g))) for g in grid}
res["rankgauss"] = rg
res["clip_value"] = float(norm.ppf(1 - 1e-4))
res["n_rows"] = int(len(d))
res["n_rna"] = int(d.aptamer_rna.nunique())
res["n_train"] = int(len(tr_ids))
res["n_val"] = int(len(va_ids))
res["n_train_rna"] = int(d.iloc[tr_ids].aptamer_rna.nunique())
res["rows_by_protein"] = d.rbp.value_counts().to_dict()
res["len_min_max"] = [int(d.aptamer_rna.str.len().min()), int(d.aptamer_rna.str.len().max())]
res["rscore_stats"] = {"min": float(y.min()), "max": float(y.max()), "mean": float(y.mean()), "std": float(y.std()), "median": float(np.median(y))}
json.dump(res, open(OUT / "verify_results.json", "w"), indent=1, default=float)
print("params", res["params_total"])
print(json.dumps(res["params_by_module"], indent=0))
print(json.dumps(res["trace_shapes_batch128"]))
print(json.dumps(shapes))
print(json.dumps({k: e[k] for k in ["pred_rg", "pred_rscore", "target_rg", "rank_q", "rank_count_below", "rank_n", "scal_raw", "scal_std", "pairs", "head_in_len", "receptive_field_counts"]}))
print(json.dumps(rg["PP7"]["quantiles"]), json.dumps({n: rg[n]["inverse_grid"] for n in rg}))

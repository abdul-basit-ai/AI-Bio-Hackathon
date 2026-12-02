import json

import numpy as np
import torch
import yaml

from fcommon import *
import core

torch.set_num_threads(2)
m = split()
ids = m.row_id.to_numpy()
tr = torch.as_tensor(m[m.partition == "train"].row_id.to_numpy())
d, T = core.get_tensors()
sc = T["scal"]
T["scal_n"] = (sc - sc[tr].mean(0)) / (sc[tr].std(0) + 1e-6)
out = {}
for s in SEEDS:
    run = GNN / "ensemble_diversity/sage_big_rg_scal" / f"B_seed{s}"
    cfg = yaml.safe_load(open(run / "config.yaml"))
    st = json.load(open(run / "results" / "metrics.json"))["dist_stats"]["all"]
    model = core.build_model(cfg).to("cuda")
    model.load_state_dict(torch.load(run / "best.pt", map_location="cuda"))
    model.eval()
    idx = torch.as_tensor(ids, dtype=torch.long)
    o = []
    with torch.no_grad():
        for i in range(0, len(idx), 256):
            b = core.make_batch(T, idx[i:i + 256], "cuda", (st["mean"], st["std"]))
            g, _ = model.encode(b)
            o.append(g.float().cpu())
    out[f"gnn_s{s}"] = torch.cat(o).numpy()
    print(s, out[f"gnn_s{s}"].shape, flush=True)
np.savez_compressed(RES / "qc_gnn_pooled_B.npz", row_id=ids, **out)

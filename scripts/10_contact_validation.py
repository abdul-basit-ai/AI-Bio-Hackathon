"""Contact-prediction validation of trained checkpoints on data the model never trained on:
  val / test   PDB complexes from protein clusters held out (30% identity)
  coat         the 59 coat-protein-hairpin complexes (PP7/MS2/Qb and relatives): removed from training by homology search
  dimers       the three assay dimers with their native crystal hairpin (also removed from training)
usage: 10_contact_validation.py DATA_DIR OUT_JSON CKPT [CKPT ...]
"""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from a51ood import dataset as DS, transfer
from a51ood.contact_metrics import contact_metrics
from a51ood.assay import PROTEINS
from sklearn.metrics import roc_auc_score
D, OUT, CKPTS = sys.argv[1], sys.argv[2], sys.argv[3:]
dev = "cuda"
dimers = dict(np.load(f"{D}/assay/dimers.npz"))
res, maps = {}, {}
sets = {s: DS.PdbSamples(D, (s,)) for s in ("val", "test", "coat")}
for ck in CKPTS:
    name = os.path.basename(ck).replace(".pt", "")
    net, _ = transfer.load_model(ck, dev)
    r = {}
    for s, ds in sets.items():
        L, Dm = [], []
        for i in range(0, len(ds), 16):
            items = [ds.get(j, False) for j in range(i, min(len(ds), i + 16))]
            b = DS.collate(items, dev)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                lg = net(b).float().cpu().numpy()
            for k, x in enumerate(items):
                L.append(lg[k, :len(x["aa"]), :len(x["nt"]), 0]); Dm.append(x["dmin"])
        r[s] = contact_metrics(L, Dm, 6.0)
    # assay dimers with native crystal hairpin
    pooled_L, pooled_D, per_res = [], [], {}
    for p in PROTEINS:
        it = transfer.dimer_items(dimers, p, f"{D}/esm")
        n = len(dimers[f"{p}_r_seq"].item()) if False else len(str(dimers[f"{p}_r_seq"]))
        it.update(nt=DS.enc_seq(str(dimers[f"{p}_r_seq"]), DS.NT_IDX, 4), bp=dimers[f"{p}_r_bp"], r_pos=dimers[f"{p}_r_pos"], r_vec=dimers[f"{p}_r_vec"],
                  r_resnum=np.arange(n, dtype=np.int64), dmin=dimers[f"{p}_dmin"].astype(np.float32))
        b = DS.collate([it], dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            lg = net(b).float().cpu().numpy()[0, :len(it["aa"]), :n]
        pooled_L.append(lg[..., 0]); pooled_D.append(it["dmin"])
        y = (it["dmin"] < 6).any(1); sc = lg[..., 0].max(1)
        per_res[p] = float(roc_auc_score(y, sc))
        maps[f"{name}_{p}"] = dict(pred=lg[..., 0].astype(np.float16), true=it["dmin"].astype(np.float16))
    r["dimers"] = contact_metrics(pooled_L, pooled_D, 6.0); r["dimers"]["per_residue_interface_auroc"] = per_res
    res[name] = r
    print(name, {s: (round(v["auprc"], 3), round(v["auroc"], 3), round(v["prevalence"], 3)) for s, v in r.items()}, "iface AUROC", per_res, flush=True)
json.dump(res, open(OUT, "w"), indent=1)
np.savez_compressed(OUT.replace(".json", "_maps.npz"), **{f"{k}__{kk}": vv for k, v in maps.items() for kk, vv in v.items()})

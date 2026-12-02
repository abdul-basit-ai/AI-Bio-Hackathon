import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "protein_agnostic_cd"))
import core
import agnostic_cd
from MODEL.COMMON import data as D

MODEL = HERE.parent
ADDENDUM = MODEL / "RESULTS" / "final_evaluation_manifest_gnn_prior_addendum.json"
PRED = HERE / "predictions"
KINDS = {"id": ("sage_big_rg_scal_prior", "gnn_prior_sage_big_rg_scal", ["A", "B", "E"]),
         "agn": ("agnostic_rg_unseen_pooled_prior", "gnn_prior_agnostic_rg_unseen_pooled", ["C_PP7", "C_MS2", "C_Qb", "D_PP7", "D_MS2", "D_Qb"])}
SEEDS = [42, 123, 2026]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def require_lock():
    j = json.load(open(ADDENDUM))
    assert j["locked"] is True
    return j


def predict_run(run, split, partition, dev):
    cfg = yaml.safe_load(open(run / "config.yaml"))
    assert cfg["split"] == split
    d, T = core.get_tensors()
    parts = D.load_split(split)
    tr = torch.from_numpy(parts["train"])
    ids = torch.from_numpy(parts[partition])
    sc = T["scal"]
    T["scal_n"] = (sc - sc[tr].mean(0)) / (sc[tr].std(0) + 1e-6)
    dtr = T["dist"][tr]
    ds = (float(dtr.mean()), float(dtr.std()) + 1e-6)
    _, inv = agnostic_cd.make_target(T, tr, cfg["train"]["target"])
    model = core.build_model(cfg).to(dev)
    model.load_state_dict(torch.load(run / "best.pt", map_location=dev))
    raw = core.predict(model, T, ids, dev, ds)
    p = inv(raw, T["prot"][ids].numpy())
    return ids.numpy(), p, core.count_params(model)


def frame(split, ids, yp):
    d = core.D.load_table()
    mm = pd.read_csv(D.MANIFESTS / D.PROTOCOLS[split]).set_index("row_id")
    return pd.DataFrame({"row_id": ids, "protein": d["rbp"].to_numpy()[ids], "y_true": d["rscore"].to_numpy()[ids], "y_pred": np.asarray(yp, dtype=np.float64),
                         "sequence_id": mm.loc[ids, "sequence_id"].to_numpy(), "cluster_id": mm.loc[ids, "cluster_id"].to_numpy()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--partition", choices=["val", "test"], required=True)
    ap.add_argument("--out_val_check", default=None)
    a = ap.parse_args()
    if a.partition == "test":
        require_lock()
    dev = torch.device("cuda")
    torch.set_num_threads(1)
    maxdiff = 0.0
    for kind, (rname, mname, splits) in KINDS.items():
        for sp in splits:
            fr = {}
            for sd in SEEDS:
                run = HERE / "runs" / rname / f"{sp}_seed{sd}"
                ids, p, npar = predict_run(run, sp, a.partition, dev)
                f = frame(sp, ids, p)
                assert np.isfinite(f.y_pred).all()
                fr[sd] = f
                if a.partition == "val":
                    sv = pd.read_csv(run / "predictions_val.csv").set_index("row_id").loc[ids]
                    maxdiff = max(maxdiff, float(np.abs(sv.y_pred.to_numpy() - p).max()))
                else:
                    out = PRED / mname
                    out.mkdir(parents=True, exist_ok=True)
                    f.to_csv(out / f"{sp}_seed{sd}_test.csv", index=False)
            if a.partition == "test":
                e = fr[SEEDS[0]].copy()
                e["y_pred"] = np.mean([fr[s].y_pred.to_numpy() for s in SEEDS], axis=0)
                e.to_csv(PRED / mname / f"{sp}_seedens_test.csv", index=False)
            print(kind, sp, "done", flush=True)
    if a.partition == "val":
        print("max abs diff regenerated val vs saved val predictions", maxdiff)


if __name__ == "__main__":
    main()

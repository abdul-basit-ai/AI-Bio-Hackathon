import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_v3
import core
from MODEL.COMMON import data as D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--partition", choices=["val", "test"], default="val")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.partition == "test":
        mp = HERE.parents[0] / "RESULTS" / "final_evaluation_manifest.json"
        if not mp.exists() or not json.load(open(mp)).get("locked", False):
            raise SystemExit("test partition refused: final_evaluation_manifest.json missing or not locked")
        if os.environ.get("GNN_V3_TEST_AUTHORISED") != "yes":
            raise SystemExit("test partition refused: set GNN_V3_TEST_AUTHORISED=yes only after explicit user authorisation")
    run_v3.STATE["flags"] = run_v3.flags_for(a.version)
    run_v3.STATE["T"] = None
    run_v3.STATE["feats"] = run_v3.features_v3.load()
    cfg = run_v3.make_config(a.version, a.split)
    d, T = core.get_tensors()
    tr_ids, _, _ = core.split_ids(a.split)
    tr = torch.from_numpy(tr_ids)
    rows = D.load_split(a.split.split("_")[0] if a.split.startswith(("Bproxy", "Binprot")) else a.split)[a.partition]
    idx = torch.from_numpy(rows)
    sc = T["scal"]
    T["scal_n"] = (sc - sc[tr].mean(0)) / (sc[tr].std(0) + 1e-6)
    dtr = T["dist"][tr]
    ds = (float(dtr.mean()), float(dtr.std()) + 1e-6)
    _, inv = core.make_target(T, tr, cfg["train"]["target"])
    dev = torch.device("cuda")
    model = core.build_model(cfg).to(dev)
    model.load_state_dict(torch.load(HERE / "runs" / a.version / f"{a.split}_seed{a.seed}" / "best.pt", map_location=dev))
    p = inv(core.predict(model, T, idx, dev, ds), T["prot"][idx].numpy())
    pd.DataFrame({"row_id": rows, "protein": d.rbp.to_numpy()[rows], "y_pred": p}).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import agnostic_cd
from agnostic_cd import core, D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="agnostic_rg_unseen_pooled_prior")
    ap.add_argument("--split", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--partition", default="val", choices=["val", "test"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rd = HERE.parent / "runs" / a.name / f"{a.split}_seed{a.seed}"
    cfg = yaml.safe_load(open(rd / "config.yaml"))
    assert cfg["split"] == a.split and cfg["seed"] == a.seed
    dev = torch.device("cuda")
    d, T = core.get_tensors()
    parts = D.load_split(a.split)
    tr = torch.from_numpy(parts["train"])
    ids = torch.from_numpy(parts[a.partition])
    sc = T["scal"]
    T["scal_n"] = (sc - sc[tr].mean(0)) / (sc[tr].std(0) + 1e-6)
    dtr = T["dist"][tr]
    ds = (float(dtr.mean()), float(dtr.std()) + 1e-6)
    _, inv = agnostic_cd.make_target(T, tr, cfg["train"]["target"])
    model = core.build_model(cfg).to(dev)
    model.load_state_dict(torch.load(rd / "best.pt", map_location=dev))
    raw = core.predict(model, T, ids, dev, ds)
    pv = T["prot"][ids].numpy()
    p = inv(raw, pv)
    names = np.array(["PP7", "MS2", "Qb"])
    pd.DataFrame({"row_id": ids.numpy(), "protein": names[pv], "y_pred": p, "y_pred_gauss_space": raw}).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()

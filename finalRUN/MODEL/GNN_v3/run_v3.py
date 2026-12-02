import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0] / "GNN"))
sys.path.insert(0, str(HERE.parents[0] / "GNN" / "protein_agnostic_cd"))
import core
import features_v3
import model_v3
import agnostic_cd
from configs import GNN_BIG, make_cfg

PY = core.PY
FAMILY = "GNN_V3"
GROUP = "GNN_v3"
FLAGS = {
    "v1": {},
    "v3a_roles": {"roles": True},
    "v3b_softpairs": {"soft": True},
    "v3c_wtstruct": {"wt": True},
    "v3d_typededges": {"typed": True},
    "v3e_flank": {"cat": True},
    "v3x_bundle": None,
}
LABEL = {
    "v1": "sage_big_rg_scal (v1)",
    "v3a_roles": "v3a_roles",
    "v3b_softpairs": "v3b_softpairs",
    "v3c_wtstruct": "v3c_wtstruct",
    "v3d_typededges": "v3d_typededges",
    "v3e_flank": "v3e_flank",
    "v3x_bundle": "v3x_bundle",
}
AGNOSTIC_SPLITS = ("C_PP7", "C_MS2", "C_Qb", "D_PP7", "D_MS2", "D_Qb")

STATE = {"flags": {}, "feats": None, "T": None}
_orig_get_tensors = core.get_tensors
_orig_build_model = core.build_model
_orig_make_batch = core.make_batch


def bundle_members():
    p = HERE / "results" / "bundle_members.json"
    return json.load(open(p))["members"]


def flags_for(version):
    if version == "v3x_bundle":
        out = {}
        for m in bundle_members():
            out.update(FLAGS[m])
        return out
    return FLAGS[version]


def get_tensors():
    if STATE["T"] is not None:
        return STATE["T"]
    d, T = _orig_get_tensors()
    T = dict(T)
    f = STATE["feats"]
    fl = STATE["flags"]
    nodex = []
    if fl.get("roles"):
        nodex.append(torch.from_numpy(f["roles"]))
    if fl.get("soft"):
        nodex.append(torch.from_numpy(f["punp"]).unsqueeze(-1))
        T["psoft"] = torch.from_numpy(f["psoft"])
    if nodex:
        T["nodex"] = torch.cat(nodex, -1)
    if fl.get("typed"):
        T["typed"] = torch.from_numpy(f["typed"])
    if fl.get("wt"):
        T["scal"] = torch.cat([T["scal"], torch.from_numpy(f["wt"])], 1)
    if fl.get("cat"):
        T["cat"] = torch.from_numpy(f["cat"])
    STATE["T"] = (d, T)
    return STATE["T"]


def make_batch(T, idx, dev, dist_stats):
    b = _orig_make_batch(T, idx, dev, dist_stats)
    for k in ("nodex", "psoft", "typed", "cat"):
        if k in T:
            b[k] = T[k][idx].to(dev, non_blocking=True).float() if k != "cat" else T[k][idx].to(dev)
    return b


def build_model(cfg):
    m = dict(cfg["model"])
    if not m.pop("v3", False):
        return _orig_build_model(cfg)
    return model_v3.V3GNN(**m)


core.get_tensors = get_tensors
core.make_batch = make_batch
core.build_model = build_model


def make_config(version, split):
    fl = flags_for(version)
    agn = split in AGNOSTIC_SPLITS or split.startswith("Bproxy_") or split.startswith("Binprot_")
    if agn:
        base = dict(GNN_BIG, cond="none", scalars=True)
        target = "rg_unseen_pooled" if split in AGNOSTIC_SPLITS else "rg"
    else:
        base = dict(GNN_BIG, scalars=True, arch="sage")
        target = "rg"
    model = dict(base, v3=True)
    ne = 0
    if fl.get("roles"):
        ne += 9
    if fl.get("soft"):
        ne += 1
    model["node_extra"] = ne
    model["soft"] = bool(fl.get("soft"))
    model["typed"] = bool(fl.get("typed"))
    model["scal_extra"] = 5 if fl.get("wt") else 0
    model["cat"] = bool(fl.get("cat"))
    mode = "agnostic" if agn else "protein-id"
    return make_cfg(GROUP, LABEL[version], FAMILY, model, train={"target": target}, hypothesis=f"{LABEL[version]} {mode}")


def run_one(version, split, seed, force):
    STATE["flags"] = flags_for(version)
    STATE["T"] = None
    STATE["feats"] = features_v3.load()
    cfg = make_config(version, split)
    if split in agnostic_cd.HELD:
        agnostic_cd.guard(split)
    root = HERE / "runs" / version
    m = core.run(cfg, split, seed, root, archive=False, force=force)
    out = root / f"{split}_seed{seed}"
    (out / "repro.sh").write_text(f"{PY} {HERE}/run_v3.py --version {version} --split {split} --seed {seed} --force\n")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", nargs="+", required=True)
    ap.add_argument("--split", nargs="+", default=["B"])
    ap.add_argument("--seed", nargs="+", type=int, default=[42, 123, 2026])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    for v in a.version:
        for sp in a.split:
            for sd in a.seed:
                m = run_one(v, sp, sd, a.force)
                if m is None:
                    print(v, sp, sd, "FAILED", flush=True)
                else:
                    print(v, sp, sd, round(m["overall"]["spearman"], 4), round(m["macro_spearman"], 4), m["trainable_params"], round(m["train_seconds"]), flush=True)


if __name__ == "__main__":
    main()

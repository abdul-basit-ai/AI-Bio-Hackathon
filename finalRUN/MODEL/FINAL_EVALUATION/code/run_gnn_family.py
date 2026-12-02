import argparse
import copy
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from final_lib import *

sys.path.insert(0, str(MODEL / "GNN"))
sys.path.insert(0, str(MODEL / "GNN" / "protein_agnostic_cd"))
sys.path.insert(0, str(MODEL / "DEEP_LEARNING"))
import core
import agnostic_cd
from configs import ALL

RETRAIN_ROOT = FE / "retrained_checkpoints"


def find_cfg(spec):
    if spec["kind"] == "gnn_agn":
        return copy.deepcopy(agnostic_cd.CFGS[spec["cfgname"]])
    for c in ALL:
        if c["group"] == spec["group"] and c["name"] == spec["cfgname"]:
            return copy.deepcopy(c)
    raise KeyError(spec["name"])


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def prep(cfg, trset, T, dev):
    sc = T["scal"]
    T["scal_n"] = (sc - sc[trset].mean(0)) / (sc[trset].std(0) + 1e-6)
    dtr = T["dist"][trset]
    ds = (float(dtr.mean()), float(dtr.std()) + 1e-6)
    _, inv = core.make_target(T, trset, cfg["train"].get("target", "z"))
    if cfg.get("feat"):
        T["feat"] = core.get_feat(cfg["feat"], dev)
    else:
        T.pop("feat", None)
    return ds, inv


def load_state(model, path, dev):
    r = model.load_state_dict(torch.load(path, map_location=dev), strict=False)
    assert not r.unexpected_keys and set(r.missing_keys) <= {"pcav"}, r


def predict_ids(model, T, ids, dev, ds, inv):
    if len(ids) == 0:
        return np.zeros(0)
    t = torch.from_numpy(np.asarray(ids))
    raw = core.predict(model, T, t, dev, ds)
    return inv(raw, T["prot"][t].numpy())


def run_one(spec, split, seed, partitions, force=False):
    name = spec["name"]
    if not force and all(pred_path(name, split, seed, p).exists() for p in partitions):
        return
    require_lock(partitions)
    dev = torch.device("cuda")
    torch.set_num_threads(1)
    d, T = core.get_tensors()
    pt = parts(split)
    tr = torch.from_numpy(pt["train"])
    va = torch.from_numpy(pt["val"])
    ids = {p: pt[p] for p in ["val", "test"]}
    rd = MODEL / spec["path"] / f"{split}_seed{seed}"
    ck = sorted(rd.glob("best*.pt")) if rd.exists() else []
    cfg = yaml.safe_load(open(rd / "config.yaml")) if ck else find_cfg(spec)
    mode = "checkpoint" if ck else "retrain"
    per_protein = bool(cfg.get("per_protein"))
    outdir = RETRAIN_ROOT / name / f"{split}_seed{seed}"
    preds = {p: np.zeros(len(ids[p])) for p in partitions}
    params = 0
    ckinfo = []
    if per_protein:
        for pn, pi in core.PROT.items():
            trp = tr[T["prot"][tr] == pi]
            vam = (T["prot"][va] == pi).numpy()
            vap = va[torch.from_numpy(vam)]
            if mode == "retrain":
                torch.manual_seed(seed)
                model, info = core.fit_one(cfg, trp, vap, seed, dev, T, [], tag=pn)
                outdir.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), outdir / f"best_{pn}.pt")
                ckinfo.append({"path": str((outdir / f"best_{pn}.pt").relative_to(ROOT)), "sha256": sha(outdir / f"best_{pn}.pt")})
            ds, inv = prep(cfg, trp, T, dev)
            if mode == "checkpoint":
                model = core.build_model(cfg).to(dev)
                load_state(model, rd / f"best_{pn}.pt", dev)
            model.eval()
            params += core.count_params(model)
            for p in partitions:
                m = (d.rbp.to_numpy()[ids[p]] == pn)
                if m.any():
                    preds[p][m] = predict_ids(model, T, ids[p][m], dev, ds, inv)
    else:
        if mode == "retrain":
            torch.manual_seed(seed)
            model, info = core.fit_one(cfg, tr, va, seed, dev, T, [])
            outdir.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), outdir / "best.pt")
            ckinfo.append({"path": str((outdir / "best.pt").relative_to(ROOT)), "sha256": sha(outdir / "best.pt")})
            (outdir / "config.yaml").write_text(yaml.safe_dump({**cfg, "split": split, "seed": seed}, sort_keys=False))
        ds, inv = prep(cfg, tr, T, dev)
        if mode == "checkpoint":
            model = core.build_model(cfg).to(dev)
            load_state(model, rd / "best.pt", dev)
        model.eval()
        params = core.count_params(model)
        for p in partitions:
            preds[p] = predict_ids(model, T, ids[p], dev, ds, inv)
    rv = registry_val(spec["exp_id"], split, seed)
    extra = {"mode": mode, "registry_val_macro": rv, "checkpoints": ckinfo}
    out = emit(name, split, seed, partitions, ids, preds, mode + ":" + (str(rd.relative_to(ROOT)) if ck else str(outdir.relative_to(ROOT))), params, extra)
    if "val" in out and rv is not None:
        mv = val_macro(out["val"])["macro_spearman"]
        print(name, split, seed, mode, "val_macro", round(mv, 4), "registry", rv, "dev", round(mv - rv, 4), flush=True)
    else:
        print(name, split, seed, mode, "val_macro", round(val_macro(out["val"])["macro_spearman"], 4) if "val" in out else None, flush=True)
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", nargs="+", required=True)
    ap.add_argument("--split", nargs="*")
    ap.add_argument("--seed", nargs="*", type=int)
    ap.add_argument("--partitions", default="val,test")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    models, _ = resolved_models()
    byname = {m["name"]: m for m in models}
    parts_ = a.partitions.split(",")
    names = [m["name"] for m in models if m["kind"] in ("gnn", "dl", "gnn_agn")] if a.model == ["all"] else a.model
    for n in names:
        spec = byname[n]
        for s, seeds in spec["splits"].items():
            if a.split and s not in a.split:
                continue
            for sd in seeds:
                if a.seed and sd not in a.seed:
                    continue
                run_one(spec, s, sd, parts_, a.force)


if __name__ == "__main__":
    main()

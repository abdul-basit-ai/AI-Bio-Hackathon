import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
MODEL = HERE.parent
sys.path.insert(0, str(MODEL / "GNN"))
sys.path.insert(0, str(MODEL / "GNN" / "protein_agnostic_cd"))
import core
import models_gnn
import agnostic_cd
from configs import GNN_BIG, RG, make_cfg

FEAT_CSV = HERE / "template_features_aligned.csv"
TCOLS = ["tmpl_base_id_w", "tmpl_bb_kept_w", "tmpl_n_sub_base", "tmpl_n_del_base", "tmpl_strong_kept", "tmpl_strong_lost",
         "tmpl_n_insert", "tmpl_n_changed_span", "tmpl_pair_state_w", "tmpl_transversion_w", "tmpl_len_diff"]
SHUF_SEED = 20240611
HELD = agnostic_cd.HELD
VER = {"v1": ("v1twin", "none"), "v2": ("tmplv2", "tmpl"), "shuf": ("shuf_tmplv2", "shuf")}
KINDS = {"id": "sage_big_rg_scal", "agn": "agnostic_scal", "agncd": "agnostic_cd"}


class RNAGNNT(models_gnn.RNAGNN):
    def __init__(self, n_extra=11, **kw):
        super().__init__(**kw)
        old = self.head[0]
        new = nn.Linear(old.in_features + n_extra, old.out_features)
        with torch.no_grad():
            new.weight[:, :old.in_features] = old.weight
            new.bias.copy_(old.bias)
        self.head[0] = new


def _build_model(cfg):
    p = dict(cfg["model"])
    if p.pop("tmpl", False):
        return RNAGNNT(**p)
    return models_gnn.build(p)


core.build_model = _build_model


def load_feats(d):
    f = pd.read_csv(FEAT_CSV)
    assert len(f) == len(d)
    assert (f.variant_id.values == d.variant_id.values).all()
    assert (f.aptamer_id.values == d.aptamer_id.values).all()
    assert (f.protein.values == d.rbp.values).all()
    x = f[TCOLS].to_numpy(np.float32)
    assert np.isfinite(x).all()
    return x


def shuffled(x, prot):
    rng = np.random.default_rng(SHUF_SEED)
    out = x.copy()
    for p in np.unique(prot):
        i = np.where(prot == p)[0]
        out[i] = x[rng.permutation(i)]
    return out


def prepare(mode):
    d, T = core.get_tensors()
    if "scal5" not in T:
        T["scal5"] = T["scal"].clone()
        T["tmpl_raw"] = load_feats(d)
        T["tmpl_shuf"] = shuffled(T["tmpl_raw"], d.rbp.to_numpy())
    if mode == "none":
        T["scal"] = T["scal5"]
    else:
        x = T["tmpl_raw"] if mode == "tmpl" else T["tmpl_shuf"]
        T["scal"] = torch.cat([T["scal5"], torch.from_numpy(x)], 1)


def make(kind, ver, split):
    suffix, mode = VER[ver]
    base = KINDS[kind]
    name = f"{base}_{suffix}"
    model = dict(GNN_BIG, scalars=True, arch="sage") if kind == "id" else dict(GNN_BIG, cond="none", scalars=True)
    if mode != "none":
        model["tmpl"] = True
    target = {"target": "rg_unseen_pooled"} if kind == "agncd" else dict(RG)
    label = {"v1": "sage_big_rg_scal (v1)", "v2": "sage_big_rg_scal_tmpl (v2)", "shuf": "sage_big_rg_scal_tmpl (v2) shuffled-feature control"}[ver]
    if kind != "id":
        label = label.replace("sage_big_rg_scal", "agnostic_scal")
    cfg = make_cfg("templatefeat", name, "GNN_TEMPLATE", model, train=target,
                   hypothesis=f"{label}; template features {'none' if mode == 'none' else '11 label-free crystal-template features' + (' permuted within protein' if mode == 'shuf' else '')}")
    cfg["version"] = ver
    cfg["feature_mode"] = mode
    return cfg, HERE / "runs" / name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=list(KINDS), required=True)
    ap.add_argument("--ver", nargs="+", choices=list(VER), required=True)
    ap.add_argument("--split", nargs="+", required=True)
    ap.add_argument("--seed", nargs="+", type=int, default=[42, 123, 2026])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    for sp in a.split:
        if sp in HELD:
            agnostic_cd.guard(sp)
        for sd in a.seed:
            for v in a.ver:
                cfg, root = make(a.kind, v, sp)
                prepare(cfg["feature_mode"])
                m = core.run(cfg, sp, sd, root, archive=False, force=a.force)
                out = root / f"{sp}_seed{sd}"
                if out.exists():
                    cmd = f"{core.PY} {HERE}/tmpl_gnn.py --kind {a.kind} --ver {v} --split {sp} --seed {sd} --force"
                    (out / "repro.sh").write_text(cmd + "\n")
                print(cfg["name"], sp, sd, None if m is None else (round(m["overall"]["spearman"], 4), round(m["macro_spearman"], 4)), flush=True)


if __name__ == "__main__":
    main()

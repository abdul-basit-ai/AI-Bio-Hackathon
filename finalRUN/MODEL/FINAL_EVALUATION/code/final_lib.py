import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from final_specs import *
from MODEL.COMMON import data as D
from MODEL.COMMON import metrics as M

MANIFEST = MODEL / "RESULTS" / "final_evaluation_manifest.json"
PRED = FE / "predictions"
RUNLOG = FE / "run_log.jsonl"

_C = {}


def table():
    if "d" not in _C:
        _C["d"] = D.load_table()
    return _C["d"]


def man_meta(split):
    if ("m", split) not in _C:
        m = pd.read_csv(D.MANIFESTS / D.PROTOCOLS[split])
        _C[("m", split)] = m.set_index("row_id")
    return _C[("m", split)]


def parts(split):
    return D.load_split(split)


def require_lock(partitions):
    if "test" in partitions:
        j = json.load(open(MANIFEST))
        assert j["locked"] is True and j["version"] >= 1


def pred_frame(split, ids, yp):
    d = table()
    mm = man_meta(split)
    ids = np.asarray(ids)
    return pd.DataFrame({"row_id": ids, "protein": d["rbp"].to_numpy()[ids], "y_true": d["rscore"].to_numpy()[ids], "y_pred": np.asarray(yp, dtype=np.float64),
                         "sequence_id": mm.loc[ids, "sequence_id"].to_numpy(), "cluster_id": mm.loc[ids, "cluster_id"].to_numpy()})


def pred_path(model, split, seed, part):
    return PRED / model / f"{split}_seed{seed}_{part}.csv"


def write_pred(model, split, seed, part, ids, yp):
    p = pred_path(model, split, seed, part)
    p.parent.mkdir(parents=True, exist_ok=True)
    f = pred_frame(split, ids, yp)
    assert np.isfinite(f.y_pred).all()
    f.to_csv(p, index=False)
    return f


def val_macro(f):
    m = M.full(f.y_true.to_numpy(), f.y_pred.to_numpy(), f.protein.to_numpy())
    return m


def log_run(model, split, seed, source, params, extra=None):
    rec = {"model": model, "split": split, "seed": seed, "source": source, "trainable_params": params, "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if extra:
        rec.update(extra)
    with open(RUNLOG, "a") as f:
        f.write(json.dumps(rec, default=float) + "\n")


def emit(model, split, seed, partitions, ids_by_part, pred_by_part, source, params, extra=None):
    out = {}
    for p in partitions:
        out[p] = write_pred(model, split, seed, p, ids_by_part[p], pred_by_part[p])
    ref = None
    if "val" in out:
        mv = val_macro(out["val"])
        ref = {"val_macro_spearman_rerun": mv["macro_spearman"], "val_spearman_rerun": mv["overall"]["spearman"]}
        if extra:
            ref.update(extra)
    log_run(model, split, seed, source, params, ref if ref else extra)
    return out


def registry_val(exp_id, split, seed):
    for r in registry_rows():
        if r["exp_id"] == exp_id and r["split"] == split and r["seed"] == str(seed):
            return float(r["val_macro_spearman"])
    return None

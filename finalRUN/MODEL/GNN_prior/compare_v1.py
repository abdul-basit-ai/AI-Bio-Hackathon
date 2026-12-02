import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MODEL = HERE.parent
sys.path.insert(0, str(MODEL / "STATISTICAL_ANALYSIS"))
import paired_bootstrap as pb
import run_test_analysis as rta

FE = MODEL / "FINAL_EVALUATION"
RES = HERE / "results"
V1 = {"id": "gnn_sage_big_rg_scal", "agn": "gnn_agnostic_rg_unseen_pooled"}
V2 = {"id": "gnn_prior_sage_big_rg_scal", "agn": "gnn_prior_agnostic_rg_unseen_pooled"}
SPLITS = {"id": ["A", "B", "E"], "agn": ["C_PP7", "C_MS2", "C_Qb", "D_PP7", "D_MS2", "D_Qb"]}


def v1_files(model):
    ix = json.load(open(FE / "prediction_index.json"))[model]
    out = {}
    for f in ix:
        m = re.match(r"^(?P<split>.+)_seed(?P<seed>[^_]+)_test\.csv$", Path(f).name)
        out.setdefault(m["split"], {})[m["seed"]] = str(FE / f)
    return out


def v2_files(model, split):
    return {s: str(HERE / "predictions" / model / f"{split}_seed{s}_test.csv") for s in ["42", "123", "2026"]}


def main(group="cluster_id", n_boot=2000):
    rta.check_locked()
    assert json.load(open(MODEL / "RESULTS" / "final_evaluation_manifest_gnn_prior_addendum.json"))["locked"] is True
    out, detail = [], []
    for kind in ["id", "agn"]:
        v1 = v1_files(V1[kind])
        for sp in SPLITS[kind]:
            fa = v2_files(V2[kind], sp)
            fb = v1[sp]
            assert set(fb) == set(fa) == {"42", "123", "2026"}
            long, summ = pb.compare(fa, fb, sp, "test", group, n_boot, 0, "seeds", False, False)
            c = {"id": "P1_gnn_prior_vs_v1_" + ("id_form" if kind == "id" else "agnostic_form"), "a": V2[kind], "b": V1[kind],
                 "matched": "matched: GNN recipe, target, optimiser, schedule, early stopping, seeds, splits; unmatched: 11 template features appended to the row scalars",
                 "notes": "A=GNN_prior (v2-prior), B=v1 locked baseline; post-hoc addition after the v1 test evaluation"}
            meta = {"n_rows": int(long["n_rows"].iloc[0]), "n_groups": int(long["n_groups"].iloc[0])}
            out += rta.flatten(summ, long, c, sp, group, n_boot, meta)
            long.insert(0, "comparison_id", c["id"])
            detail.append(long)
            print(sp, flush=True)
    R = pd.DataFrame(out)
    prim = R[R.metric == "macro_spearman"].copy()
    p = prim.boot_p_two_sided.to_numpy()
    order = np.argsort(p)
    n = len(p)
    q = np.empty(n)
    run = 1.0
    for rank, i in zip(range(n, 0, -1), order[::-1]):
        run = min(run, p[i] * n / rank)
        q[i] = run
    prim["bh_q_primary"] = q
    R = R.merge(prim[["split", "metric", "bh_q_primary"]], on=["split", "metric"], how="left")
    R["n_comparison_units_primary"] = n
    suf = "" if group == "cluster_id" else "_" + group
    R.to_csv(RES / f"comparison_vs_v1_test{suf}.csv", index=False)
    pd.concat(detail).to_csv(RES / f"comparison_vs_v1_test_detail{suf}.csv", index=False)


if __name__ == "__main__":
    main(*(sys.argv[1:2] or ["cluster_id"]))

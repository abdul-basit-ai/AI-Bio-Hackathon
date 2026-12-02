import argparse
import hashlib
import sys

import numpy as np
import pandas as pd

from common import PARTS, PROTEINS, SEPARATION_MIN_EDIT, VERSION, distance_matrix, fingerprints, load_rows, out_dir, read_json

ID_KEYS = ["sequence_id", "aptamer_id", "variant_id"]


def load(od):
    cfg = read_json(od / "split_config.json")
    seqs = pd.read_csv(od / "sequence_table.csv", keep_default_na=False)
    mans = {p.stem: pd.read_csv(p, keep_default_na=False, dtype={"replicate_group": str}) for p in sorted((od / "manifests").glob("*.csv"))}
    return cfg, seqs, mans


class Checker:
    def __init__(self):
        self.rows = []

    def add(self, protocol, fold, check, ok, detail=""):
        self.rows.append({"protocol": protocol, "fold": fold, "check": check, "pass": bool(ok), "detail": str(detail)})

    def frame(self):
        return pd.DataFrame(self.rows)


def crossing(m, key, parts):
    sub = m[m["partition"].isin(parts) & (m[key] != "")]
    n = sub.groupby(key)["partition"].nunique()
    return int((n > 1).sum())


def min_cross_distance(D, seq_index, a_ids, b_ids):
    ia = np.array([seq_index[s] for s in sorted(set(a_ids))], dtype=int)
    ib = np.array([seq_index[s] for s in sorted(set(b_ids))], dtype=int)
    if len(ia) == 0 or len(ib) == 0:
        return None
    return int(D[np.ix_(ia, ib)].min())


def check_common(c, name, fold, m, raw):
    c.add(name, fold, "every raw row assigned exactly once", len(m) == len(raw) and m["row_id"].is_unique and set(m["row_id"]) == set(raw["row_id"]), len(m))
    c.add(name, fold, "partition values valid", m["partition"].isin(PARTS + ["excluded"]).all(), sorted(m["partition"].unique()))
    ex = m["partition"] == "excluded"
    c.add(name, fold, "every excluded row has a reason and no kept row has one", (m.loc[ex, "exclusion_reason"] != "").all() and (m.loc[~ex, "exclusion_reason"] == "").all(), int(ex.sum()))
    joined = m.merge(raw[["row_id", "aptamer_id", "variant_id", "rbp"]], on="row_id", suffixes=("", "_raw"))
    ok = (joined["aptamer_id"] == joined["aptamer_id_raw"]).all() and (joined["protein_id"] == joined["rbp"]).all() and (joined["variant_id"] == joined["variant_id_raw"]).all()
    c.add(name, fold, "row identifiers match raw data", ok)
    c.add(name, fold, "no label column in manifest", "rscore" not in m.columns)
    for p in PARTS:
        c.add(name, fold, f"partition {p} non-empty", (m["partition"] == p).any(), int((m["partition"] == p).sum()))


def check_rna_disjoint(c, name, fold, m, parts):
    for key in ID_KEYS:
        c.add(name, fold, f"no {key} shared across {'/'.join(parts)}", crossing(m, key, parts) == 0, crossing(m, key, parts))
    c.add(name, fold, f"no replicate group shared across {'/'.join(parts)}", crossing(m, "replicate_group", parts) == 0)
    pairs = m[m["partition"].isin(parts)].groupby(["sequence_id", "protein_id"])["partition"].nunique()
    c.add(name, fold, "no RNA-protein pair split across partitions", int((pairs > 1).sum()) == 0)


def check_separation(c, name, fold, m, D, seq_index, groups):
    for a, b in groups:
        ia = m.loc[m["partition"] == a, "sequence_id"]
        ib = m.loc[m["partition"] == b, "sequence_id"]
        d = min_cross_distance(D, seq_index, ia, ib)
        c.add(name, fold, f"min edit distance {a}->{b} >= {SEPARATION_MIN_EDIT}", d is not None and d >= SEPARATION_MIN_EDIT, d)


def check_units(c, name, fold, m):
    kept = m[m["partition"] != "excluded"]
    n = kept.groupby("cluster_id")["partition"].nunique()
    c.add(name, fold, "no <=1-edit neighbourhood unit split across partitions", int((n > 1).sum()) == 0, int((n > 1).sum()))


def run(od):
    cfg, seqs, mans = load(od)
    raw = load_rows()
    c = Checker()
    fp = fingerprints()
    c.add("data", "-", "raw file fingerprints match split_config", fp == cfg["fingerprints"], {k: v["sha256"][:12] for k, v in fp.items()})
    c.add("data", "-", "sequence table covers every unique sequence once", seqs["aptamer_rna"].is_unique and set(seqs["aptamer_rna"]) == set(raw["aptamer_rna"]), len(seqs))
    c.add("data", "-", "replicate groups each map to one sequence and protein", (raw[raw["replicate_group"] != ""].groupby("replicate_group")[["aptamer_rna", "rbp"]].nunique() == 1).all().all())
    expected = {"A_rna_site", "B_rna_neighbourhood", "E_wt_distance"} | {f"C_lopo_{p}" for p in PROTEINS} | {f"D_dual_cold_{p}" for p in PROTEINS}
    c.add("data", "-", "all protocol and fold manifests present", set(mans) == expected, sorted(mans))
    for k, h in cfg["manifest_sha256"].items():
        c.add("data", k, "manifest sha256 matches split_config", hashlib.sha256((od / "manifests" / f"{k}.csv").read_bytes()).hexdigest() == h)
    seq_index = {s: i for i, s in enumerate(seqs["sequence_id"])}
    D = distance_matrix(seqs["aptamer_rna"].values)
    np.fill_diagonal(D, 255)
    all3 = [("train", "val"), ("train", "test"), ("val", "test")]

    m = mans["A_rna_site"]
    check_common(c, "A", "all", m, raw)
    check_rna_disjoint(c, "A", "all", m, PARTS)
    c.add("A", "all", "no exclusions", (m["partition"] != "excluded").all())

    m = mans["B_rna_neighbourhood"]
    check_common(c, "B", "all", m, raw)
    check_rna_disjoint(c, "B", "all", m, PARTS)
    check_separation(c, "B", "all", m, D, seq_index, all3)
    check_units(c, "B", "all", m)

    for p in PROTEINS:
        m = mans[f"C_lopo_{p}"]
        f = f"heldout_{p}"
        check_common(c, "C", f, m, raw)
        c.add("C", f, "test contains only the held-out protein", set(m.loc[m["partition"] == "test", "protein_id"]) == {p})
        c.add("C", f, "held-out protein absent from train/val", not m.loc[m["partition"].isin(["train", "val"]), "protein_id"].eq(p).any())
        c.add("C", f, "every held-out protein row is in test", m.loc[m["protein_id"] == p, "partition"].eq("test").all())
        check_rna_disjoint(c, "C", f, m, ["train", "val"])
        check_separation(c, "C", f, m, D, seq_index, [("train", "val")])

    for p in PROTEINS:
        m = mans[f"D_dual_cold_{p}"]
        f = f"heldout_{p}"
        check_common(c, "D", f, m, raw)
        c.add("D", f, "test contains only the held-out protein", set(m.loc[m["partition"] == "test", "protein_id"]) == {p})
        c.add("D", f, "held-out protein absent from train/val", not m.loc[m["partition"].isin(["train", "val"]), "protein_id"].eq(p).any())
        check_rna_disjoint(c, "D", f, m, PARTS)
        check_separation(c, "D", f, m, D, seq_index, all3)
        b = mans["B_rna_neighbourhood"].set_index("row_id")["partition"]
        mm = m.set_index("row_id")
        kept = mm["partition"] != "excluded"
        c.add("D", f, "kept rows keep their split B neighbourhood partition", (mm.loc[kept, "partition"] == b.loc[mm.index[kept]]).all())

    m = mans["E_wt_distance"]
    check_common(c, "E", "all", m, raw)
    check_rna_disjoint(c, "E", "all", m, PARTS)
    e = cfg["protocols"]["E_wt_distance"]
    ss = seqs.set_index("sequence_id")["parent_wt_dist"]
    dist = m["sequence_id"].map(ss)
    ok = (dist[m["partition"] == "train"] <= e["train_max_parent_wt_dist"]).all() and (dist[m["partition"] == "val"].between(e["train_max_parent_wt_dist"] + 1, e["val_max_parent_wt_dist"])).all() and (dist[m["partition"] == "test"] >= e["test_min_parent_wt_dist"]).all()
    c.add("E", "all", "partitions follow the distance thresholds", ok, f"train<={e['train_max_parent_wt_dist']} val<={e['val_max_parent_wt_dist']} test>={e['test_min_parent_wt_dist']}")
    return c.frame()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--version", default=VERSION)
    a = ap.parse_args()
    od = out_dir(a.version, a.out)
    res = run(od)
    (od / "stats").mkdir(exist_ok=True)
    res.to_csv(od / "stats" / "validation_checks.csv", index=False)
    with pd.option_context("display.max_rows", None, "display.width", 200, "display.max_colwidth", 60):
        print(res.to_string(index=False))
    bad = res[~res["pass"]]
    print(f"{len(res) - len(bad)}/{len(res)} checks passed")
    sys.exit(1 if len(bad) else 0)

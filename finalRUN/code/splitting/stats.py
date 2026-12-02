import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import PROTEINS, ROOT, VERSION, distance_matrix, out_dir, read_json

EVAL = ["val", "test"]
PREV_EDA = ROOT.parent / "EDA" / "outputs" / "splits"
PREV_QB = ROOT.parent / "EDA" / "a51" / "data" / "splits_qb_new_rna_seed42" / "pair_split_manifest.csv"


def seq_level(m, seqs):
    s = m.drop_duplicates(["sequence_id", "partition"])[["sequence_id", "partition"]]
    return s.merge(seqs[["sequence_id", "aptamer_rna", "family", "structure"]], on="sequence_id")


def eval_stats(name, fold, train_seqs, eval_sets, seqs, D, idx, m_rows=None):
    out = []
    tr = np.array(sorted({idx[s] for s in train_seqs}))
    tr_struct = set(seqs.loc[tr, "structure"])
    for part, ev in eval_sets.items():
        ev = np.array(sorted({idx[s] for s in ev}))
        if len(ev) == 0 or len(tr) == 0:
            continue
        nn = D[np.ix_(ev, tr)].min(axis=1).astype(int)
        r = {
            "split": name, "fold": fold, "eval_partition": part,
            "n_train_sequences": len(tr), "n_eval_sequences": len(ev),
            "eval_exact_sequence_in_train": float((nn == 0).mean()),
            "eval_nn_le1": float((nn <= 1).mean()), "eval_nn_le2": float((nn <= 2).mean()),
            "eval_nn_ge3": float((nn >= 3).mean()), "eval_nn_ge4": float((nn >= 4).mean()),
            "eval_nn_median": float(np.median(nn)), "eval_nn_min": int(nn.min()),
            "eval_structure_seen_in_train": float(seqs.loc[ev, "structure"].isin(tr_struct).mean()),
        }
        for b, lab in [(0, "0"), (1, "1"), (2, "2"), (3, "3")]:
            r[f"nn_bin_{lab}"] = float((nn == b).mean())
        r["nn_bin_4plus"] = float((nn >= 4).mean())
        out.append(r)
    return out


def partition_table(name, fold, m):
    t = m.groupby("partition").agg(rows=("row_id", "size"), sequences=("sequence_id", "nunique")).reset_index()
    t["row_share"] = t["rows"] / t["rows"].sum()
    t["sequence_share"] = t["sequences"] / m["sequence_id"].nunique()
    for p in PROTEINS:
        t[f"rows_{p}"] = t["partition"].map(m[m["protein_id"] == p].groupby("partition").size()).fillna(0).astype(int)
    t.insert(0, "fold", fold)
    t.insert(0, "split", name)
    return t


def family_balance(name, fold, m, seqs):
    s = m[m["partition"] != "excluded"].drop_duplicates("sequence_id")[["sequence_id", "partition"]].merge(seqs[["sequence_id", "family"]], on="sequence_id")
    t = pd.crosstab(s["family"], s["partition"], normalize="index").reset_index()
    t.insert(0, "fold", fold)
    t.insert(0, "split", name)
    return t


def previous_manifests(seqs):
    res = {}
    key = seqs.set_index("aptamer_rna")["sequence_id"]
    if (PREV_EDA / "split_manifest_rows.csv").exists():
        r = pd.read_csv(PREV_EDA / "split_manifest_rows.csv", keep_default_na=False)
        sq = pd.read_csv(PREV_EDA / "split_manifest_sequences.csv", keep_default_na=False)
        r["sequence_id"] = r["aptamer_rna"].map(key)
        r = r.rename(columns={"rbp": "protein_id"})
        res["prev_EDA_A_exact"] = r.assign(partition=r["split_exact"])
        res["prev_EDA_B_cluster"] = r.assign(partition=r["split_cluster"].replace({"buffer": "excluded"}))
        for col, label in [("shell_candidate", "prev_EDA_C_shell"), ("fold_candidate", "prev_EDA_D_fold"), ("designclass_candidate", "prev_EDA_E_designclass")]:
            mp = sq.set_index("aptamer_rna")[col]
            res[label] = r.assign(partition=r["aptamer_rna"].map(mp))
    if PREV_QB.exists():
        q = pd.read_csv(PREV_QB, keep_default_na=False)
        q["sequence_id"] = q["aptamer_rna"].map(key)
        q = q.rename(columns={"protein": "protein_id"})
        mp = {"train": "train", "validation": "val", "test_new_rna": "test_new_rna", "test_new_protein": "test_new_protein", "test_new_both": "test_new_both", "excluded_qb_validation_rna": "excluded"}
        q["partition"] = q["split"].map(mp)
        q["row_id"] = np.arange(len(q))
        res["prev_Qb_heldout"] = q
    return res


def build_stats(od):
    cfg = read_json(od / "split_config.json")
    seqs = pd.read_csv(od / "sequence_table.csv", keep_default_na=False)
    idx = {s: i for i, s in enumerate(seqs["sequence_id"])}
    D = distance_matrix(seqs["aptamer_rna"].values)
    mans = {p.stem: pd.read_csv(p, keep_default_na=False) for p in sorted((od / "manifests").glob("*.csv"))}
    st = od / "stats"
    st.mkdir(exist_ok=True)
    sim, parts, fam = [], [], []
    for name, m in mans.items():
        fold = m["fold"].iloc[0]
        parts.append(partition_table(name, fold, m))
        fam.append(family_balance(name, fold, m, seqs))
        tr = m.loc[m["partition"] == "train", "sequence_id"]
        ev = {p: m.loc[m["partition"] == p, "sequence_id"] for p in EVAL}
        if name.startswith("C_lopo"):
            ev = {"val": ev["val"]}
            tst = m.loc[m["partition"] == "test", "sequence_id"]
            sim += eval_stats(name, fold, tr, {"test": tst}, seqs, D, idx)
        sim += eval_stats(name, fold, tr, ev, seqs, D, idx)
    pd.concat(parts).to_csv(st / "partition_sizes.csv", index=False)
    pd.concat(fam).to_csv(st / "family_balance.csv", index=False)
    pd.DataFrame(sim).to_csv(st / "sequence_similarity_to_train.csv", index=False)

    comp = []
    for name, m in previous_manifests(seqs).items():
        m = m[m["sequence_id"].notna()]
        tr = m.loc[m["partition"] == "train", "sequence_id"]
        evs = [p for p in m["partition"].unique() if p not in ("train", "excluded", "")]
        comp += eval_stats(name, "-", tr, {p: m.loc[m["partition"] == p, "sequence_id"] for p in evs}, seqs, D, idx)
    new = pd.DataFrame(sim)
    allc = pd.concat([new.assign(source="finalRUN_v1"), pd.DataFrame(comp).assign(source="previous")], ignore_index=True)
    excl = {}
    for name, m in {**mans, **previous_manifests(seqs)}.items():
        excl[name] = float((m["partition"] == "excluded").mean())
    allc["excluded_row_share"] = allc["split"].map(excl)
    allc.to_csv(st / "comparison_with_previous_splits.csv", index=False)
    return allc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--version", default=VERSION)
    a = ap.parse_args()
    c = build_stats(out_dir(a.version, a.out))
    cols = ["source", "split", "fold", "eval_partition", "n_train_sequences", "n_eval_sequences", "eval_nn_le1", "eval_nn_le2", "eval_nn_median", "eval_nn_min", "eval_structure_seen_in_train", "excluded_row_share"]
    with pd.option_context("display.width", 250, "display.max_rows", None):
        print(c[cols].round(3).to_string(index=False))

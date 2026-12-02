import argparse

import numpy as np
import pandas as pd

from common import PROTEINS, VERSION, close_pairs, components, distance_matrix, fingerprints, load_rows, out_dir, sequence_table, write_json


def audit(od):
    rows = load_rows()
    seqs = sequence_table(rows)
    st = od / "stats"
    st.mkdir(parents=True, exist_ok=True)
    D = distance_matrix(seqs["aptamer_rna"].values)
    np.fill_diagonal(D, 255)
    nn = D.min(axis=1)

    rep = rows[rows["replicate_group"] != ""]
    pair_counts = rows.groupby(["aptamer_rna", "rbp"]).size()
    seq_dup_ids = rows.groupby("aptamer_rna")["aptamer_id"].nunique()
    id_multi_var = rows.groupby("aptamer_id")["variant_id"].nunique()
    var_multi_id = rows.groupby("variant_id")["aptamer_id"].nunique()

    summary = {
        "fingerprints": fingerprints(),
        "rows": int(len(rows)),
        "unique_sequences": int(seqs.shape[0]),
        "unique_aptamer_id": int(rows["aptamer_id"].nunique()),
        "unique_variant_id": int(rows["variant_id"].nunique()),
        "proteins": rows["rbp"].value_counts().reindex(PROTEINS).to_dict(),
        "unique_sequence_protein_pairs": int(len(pair_counts)),
        "pairs_measured_more_than_once": int((pair_counts > 1).sum()),
        "rows_in_repeated_pairs": int(pair_counts[pair_counts > 1].sum()),
        "replicate_groups": int(rep["replicate_group"].nunique()),
        "replicate_rows": int(len(rep)),
        "replicate_distinct_sequences": int(rep["aptamer_rna"].nunique()),
        "repeated_pairs_without_replicate_label": int(((pair_counts > 1) & ~pair_counts.index.isin(rep.groupby(["aptamer_rna", "rbp"]).size().index)).sum()),
        "sequences_with_multiple_aptamer_id": int((seq_dup_ids > 1).sum()),
        "aptamer_id_with_multiple_variant_id": int((id_multi_var > 1).sum()),
        "variant_id_with_multiple_aptamer_id": int((var_multi_id > 1).sum()),
        "aptamer_id_with_multiple_sequences": int((rows.groupby("aptamer_id")["aptamer_rna"].nunique() > 1).sum()),
        "sequences_with_multiple_design_family": int((seqs["n_families"] > 1).sum()),
        "rows_sharing_sequence_with_another_row": float((rows["aptamer_rna"].map(rows["aptamer_rna"].value_counts()) > 1).mean()),
        "sequences_by_proteins_measured": seqs["proteins_measured"].value_counts().to_dict(),
        "length_min_max": [int(seqs["length"].min()), int(seqs["length"].max())],
        "length_by_family_median": seqs.groupby("family")["length"].median().to_dict(),
        "parent_wt_dist_median_mean_max": [float(seqs["parent_wt_dist"].median()), float(seqs["parent_wt_dist"].mean()), int(seqs["parent_wt_dist"].max())],
        "min_wt_dist_share_le4_rows": float((rows["aptamer_rna"].map(seqs.set_index("aptamer_rna")["min_wt_dist"]) <= 4).mean()),
        "nearest_neighbour_edit_counts": {int(k): int(v) for k, v in zip(*np.unique(nn, return_counts=True))},
        "share_sequences_with_neighbour_le1": float((nn <= 1).mean()),
        "share_sequences_with_neighbour_le2": float((nn <= 2).mean()),
        "grouping_columns": {
            "rna_site": "aptamer_rna (exact sequence; aptamer_id is not one-to-one with sequence)",
            "measurement": "row_id (0-based row of interactions.csv)",
            "pair": "aptamer_rna + rbp",
            "replicates": "replicate_group (one sequence and one protein per group)",
        },
        "constant_or_redundant_columns": {c: int(rows[c].nunique()) for c in ["prefix", "position"]},
        "suffix_share_rows_matching_length_modal_suffix": float((rows["suffix"] == rows["site_length"].map(rows.groupby("site_length")["suffix"].agg(lambda x: x.value_counts().idxmax()))).mean()),
    }

    thr = []
    for k in [1, 2, 3]:
        i, j, _ = close_pairs(D, k)
        lab = components(len(seqs), i, j)
        c = np.sort(np.bincount(lab))[::-1]
        thr.append({"max_edit": k, "n_components": int(len(c)), "largest": int(c[0]), "second": int(c[1]), "largest_share": float(c[0] / len(seqs)), "top2_share": float(c[:2].sum() / len(seqs)), "singletons": int((c == 1).sum()), "pairs_within_threshold": int(len(i))})
    thr = pd.DataFrame(thr)
    thr.to_csv(st / "cluster_threshold_scan.csv", index=False)
    summary["cluster_threshold_scan"] = thr.to_dict(orient="records")

    i, j, _ = close_pairs(D, 2)
    lab = components(len(seqs), i, j)
    size = np.bincount(lab)[lab]
    order = np.argsort(-np.bincount(lab))
    tag = np.full(len(seqs), "small", dtype=object)
    tag[lab == order[0]] = "giant_1"
    tag[lab == order[1]] = "giant_2"
    comp = pd.crosstab(tag, seqs["family"])
    comp.to_csv(st / "giant_components_at_2_edits_by_family.csv")
    summary["giant_components_at_2_edits_by_family"] = comp.to_dict()
    summary["parent_wt_dist_by_giant_vs_small_mean"] = pd.Series(seqs["parent_wt_dist"].values).groupby(tag).mean().round(2).to_dict()

    seqs.assign(nn_edit=nn).to_csv(st / "audit_sequence_table.csv", index=False)
    pd.Series(seqs["parent_wt_dist"]).value_counts().sort_index().rename("n_sequences").to_csv(st / "parent_wt_distance_counts.csv")
    pd.crosstab(seqs["length"], seqs["family"]).to_csv(st / "length_by_family.csv")
    write_json(st / "dataset_audit.json", summary)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--version", default=VERSION)
    a = ap.parse_args()
    s = audit(out_dir(a.version, a.out))
    for k, v in s.items():
        if k != "fingerprints":
            print(k, ":", v)

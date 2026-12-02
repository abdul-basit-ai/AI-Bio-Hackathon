import argparse
import hashlib
from collections import defaultdict

import networkx as nx
import numpy as np
import pandas as pd

from common import (
    PARTS,
    PROTEINS,
    SEED,
    SEPARATION_MIN_EDIT,
    TARGET,
    UNIT_MAX_EDIT,
    VERSION,
    close_pairs,
    components,
    distance_matrix,
    fingerprints,
    load_rows,
    out_dir,
    sequence_table,
    write_json,
)

COMMUNITY_CAP = 300
RESOLUTION = 1.0
RESOLUTION_STEP = 1.5
N_CANDIDATES = 200
CONFLICT_EDIT = SEPARATION_MIN_EDIT - 1
GRAPH_MAX_EDIT = 3
EDGE_WEIGHT = {2: 4.0, 3: 1.0}
ALLOC_TARGET = {"train": 0.64, "val": 0.18, "test": 0.18}


def allocate_stratified(keys, sizes, strata, rng, target):
    assign = {}
    for st in sorted(set(strata.values())):
        members = [k for k in keys if strata[k] == st]
        order = sorted(members, key=lambda k: -sizes[k])
        head, tail = order[:3], order[3:]
        tail = [tail[i] for i in rng.permutation(len(tail))]
        total = sum(sizes[k] for k in members)
        load = {p: 0 for p in PARTS}
        for k in head + tail:
            deficit = {p: (target[p] * total - load[p]) / (target[p] * total) for p in PARTS}
            p = max(PARTS, key=lambda q: (deficit[q], -PARTS.index(q)))
            assign[k] = p
            load[p] += sizes[k]
    return assign


def split_a(seqs, rng):
    part = np.empty(len(seqs), dtype=object)
    strata = seqs["family"] + "|" + seqs["proteins_measured"]
    for st in sorted(strata.unique()):
        idx = np.flatnonzero((strata == st).values)
        idx = idx[rng.permutation(len(idx))]
        n = len(idx)
        cut1 = int(round(TARGET["train"] * n))
        cut2 = cut1 + int(round(TARGET["val"] * n))
        part[idx[:cut1]] = "train"
        part[idx[cut1:cut2]] = "val"
        part[idx[cut2:]] = "test"
    return part


def neighbourhood_units(D):
    n = len(D)
    i, j, _ = close_pairs(D, UNIT_MAX_EDIT)
    return components(n, i, j)


def unit_graph(D, unit):
    i, j, d = close_pairs(D, GRAPH_MAX_EDIT)
    ui, uj = unit[i], unit[j]
    keep = ui != uj
    w = defaultdict(float)
    for a, b, dd in zip(ui[keep], uj[keep], d[keep]):
        key = (a, b) if a < b else (b, a)
        w[key] += EDGE_WEIGHT[int(dd)]
    G = nx.Graph()
    G.add_nodes_from(np.unique(unit).tolist())
    G.add_weighted_edges_from((int(a), int(b), x) for (a, b), x in w.items())
    return G


def capped_communities(G, unit_size, seed):
    pending = [(set(G.nodes), RESOLUTION)]
    final = []
    while pending:
        nodes, res = pending.pop()
        H = G.subgraph(nodes)
        comms = nx.community.louvain_communities(H, weight="weight", resolution=res, seed=seed)
        for c in comms:
            size = sum(unit_size[u] for u in c)
            if size > COMMUNITY_CAP and len(c) > 1 and len(comms) > 1:
                pending.append((set(c), res * RESOLUTION_STEP))
            elif size > COMMUNITY_CAP and len(c) > 1:
                pending.append((set(c), res * RESOLUTION_STEP * RESOLUTION_STEP))
            else:
                final.append(sorted(c))
    final.sort(key=lambda c: (-sum(unit_size[u] for u in c), c[0]))
    return final


def resolve_conflicts(part, conflict_i, conflict_j):
    part = part.copy()
    removed = np.zeros(len(part), dtype=bool)
    while True:
        a, b = part[conflict_i], part[conflict_j]
        live = (~removed[conflict_i]) & (~removed[conflict_j]) & (a != b)
        if not live.any():
            return part, removed
        ci, cj = conflict_i[live], conflict_j[live]
        cand = np.concatenate([ci[part[ci] != "train"], cj[part[cj] != "train"]])
        counts = np.bincount(cand, minlength=len(part))
        worst = int(np.argmax(counts))
        removed[worst] = True


def balance_score(seqs, part, removed):
    keep = ~removed
    score = 0.0
    kept = part[keep]
    for p in PARTS:
        share = (kept == p).mean()
        score += abs(share - TARGET[p]) / TARGET[p]
    for f in ["pp7", "ms2", "qb"]:
        m = keep & (seqs["family"].values == f)
        for p in PARTS:
            score += 0.5 * abs((part[m] == p).mean() - TARGET[p]) / TARGET[p]
    for prot in PROTEINS:
        has = seqs["proteins_measured"].str.contains(prot).values
        m = keep & has
        for p in PARTS:
            score += 0.5 * abs((part[m] == p).mean() - TARGET[p]) / TARGET[p]
    score += 4.0 * removed.mean()
    return score


def split_b(seqs, D):
    rng = np.random.default_rng(SEED)
    unit = neighbourhood_units(D)
    unit_size = np.bincount(unit)
    G = unit_graph(D, unit)
    comms = capped_communities(G, unit_size, SEED)
    comm_of_unit = np.empty(len(unit_size), dtype=int)
    for k, c in enumerate(comms):
        comm_of_unit[c] = k
    comm = comm_of_unit[unit]
    csize = np.bincount(comm)
    cfam = pd.Series(seqs["family"].values).groupby(comm).agg(lambda x: x.value_counts().sort_index().idxmax())
    strata = {k: (cfam[k] if cfam[k] in ("pp7", "ms2", "qb") else "qb") for k in range(len(csize))}
    ci, cj, _ = close_pairs(D, CONFLICT_EDIT)
    best = None
    log = []
    for cand in range(N_CANDIDATES):
        assign = allocate_stratified(list(range(len(csize))), dict(enumerate(csize)), strata, rng, ALLOC_TARGET)
        part = np.array([assign[c] for c in comm], dtype=object)
        part, removed = resolve_conflicts(part, ci, cj)
        score = balance_score(seqs, part, removed)
        log.append({"candidate": cand, "score": score, "removed": int(removed.sum())})
        if best is None or score < best[0]:
            best = (score, cand, part, removed)
    score, cand, part, removed = best
    final = part.copy()
    final[removed] = "excluded"
    info = {
        "unit_max_edit": UNIT_MAX_EDIT,
        "separation_min_edit": SEPARATION_MIN_EDIT,
        "community_cap_sequences": COMMUNITY_CAP,
        "resolution": RESOLUTION,
        "resolution_step": RESOLUTION_STEP,
        "n_candidates": N_CANDIDATES,
        "allocation_target_before_buffer": ALLOC_TARGET,
        "graph_max_edit": GRAPH_MAX_EDIT,
        "edge_weight_by_edit": EDGE_WEIGHT,
        "chosen_candidate": cand,
        "chosen_score": score,
        "median_candidate_score": float(np.median([x["score"] for x in log])),
        "n_units": int(len(unit_size)),
        "largest_unit": int(unit_size.max()),
        "n_communities": int(len(csize)),
        "largest_community": int(csize.max()),
        "excluded_sequences": int(removed.sum()),
    }
    return final, unit, comm, info, pd.DataFrame(log)


def split_e(seqs):
    v = seqs["parent_wt_dist"].values
    levels = np.sort(np.unique(v))
    best = None
    for a in levels:
        for b in levels[levels > a]:
            tr, va, te = (v <= a).mean(), ((v > a) & (v <= b)).mean(), (v > b).mean()
            if min(tr, va, te) == 0:
                continue
            dev = abs(tr - TARGET["train"]) + abs(va - TARGET["val"]) + abs(te - TARGET["test"])
            if best is None or dev < best[0]:
                best = (dev, int(a), int(b))
    _, a, b = best
    part = np.where(v <= a, "train", np.where(v <= b, "val", "test")).astype(object)
    return part, {"train_max_parent_wt_dist": a, "val_max_parent_wt_dist": b, "test_min_parent_wt_dist": b + 1,
                  "threshold_rule": "contiguous cut points minimising sum of absolute deviations from 70/15/15 sequence shares"}


def row_manifest(rows, seqs, seq_part, unit, comm, protocol, fold, reasons=None, per_sequence=True):
    m = rows[["row_id", "aptamer_id", "variant_id", "rbp", "replicate_group"]].copy()
    idx = rows["seq_index"].values
    m.insert(1, "sequence_id", seqs["sequence_id"].values[idx])
    m["cluster_id"] = [f"U{u:05d}" for u in unit[idx]]
    m["community_id"] = [f"C{c:04d}" for c in comm[idx]]
    m["partition"] = seq_part[idx] if per_sequence else seq_part
    m["exclusion_reason"] = "" if reasons is None else reasons
    m.insert(0, "protocol", protocol)
    m.insert(1, "fold", fold)
    return m.rename(columns={"rbp": "protein_id"})


def build(base=None, version=VERSION):
    rows = load_rows()
    seqs = sequence_table(rows)
    pos = pd.Series(np.arange(len(seqs)), index=seqs["aptamer_rna"])
    rows["seq_index"] = rows["aptamer_rna"].map(pos).values
    D = distance_matrix(seqs["aptamer_rna"].values)
    od = out_dir(version, base)
    (od / "manifests").mkdir(parents=True, exist_ok=True)
    manifests = {}

    part_a = split_a(seqs, np.random.default_rng(SEED))
    part_b, unit, comm, info_b, cand_log = split_b(seqs, D)
    part_e, info_e = split_e(seqs)

    ra = row_manifest(rows, seqs, part_a, unit, comm, "A_rna_site", "all")
    manifests["A_rna_site"] = ra

    reasons_b = np.where(part_b[rows["seq_index"].values] == "excluded", "buffer_within_2_edits_of_other_partition", "")
    manifests["B_rna_neighbourhood"] = row_manifest(rows, seqs, part_b, unit, comm, "B_rna_neighbourhood", "all", reasons_b)

    ci, cj, _ = close_pairs(D, CONFLICT_EDIT)
    near_val = np.zeros(len(seqs), dtype=bool)
    is_val = part_b == "val"
    near_val[ci[is_val[cj]]] = True
    near_val[cj[is_val[ci]]] = True
    c_seq = np.where(part_b == "val", "val", "train").astype(object)
    c_seq[(part_b == "excluded") & near_val] = "excluded"
    sidx = rows["seq_index"].values
    for held in PROTEINS:
        prot = rows["rbp"].values
        p = np.where(prot == held, "test", c_seq[sidx]).astype(object)
        reason = np.where((prot != held) & (p == "excluded"), "buffer_within_2_edits_of_val", "")
        manifests[f"C_lopo_{held}"] = row_manifest(rows, seqs, p, unit, comm, "C_leave_one_protein_out", f"heldout_{held}", reason, per_sequence=False)

        bseq = part_b[sidx]
        p = np.full(len(rows), "excluded", dtype=object)
        reason = np.full(len(rows), "", dtype=object)
        dev = prot != held
        p[dev & (bseq == "train")] = "train"
        p[dev & (bseq == "val")] = "val"
        p[(~dev) & (bseq == "test")] = "test"
        reason[dev & (bseq == "test")] = "dev_protein_on_test_neighbourhood"
        reason[(~dev) & np.isin(bseq, ["train", "val"])] = "heldout_protein_on_dev_neighbourhood"
        reason[bseq == "excluded"] = "split_B_buffer"
        manifests[f"D_dual_cold_{held}"] = row_manifest(rows, seqs, p, unit, comm, "D_dual_cold", f"heldout_{held}", reason, per_sequence=False)

    manifests["E_wt_distance"] = row_manifest(rows, seqs, part_e, unit, comm, "E_wt_distance", "all")

    hashes = {}
    for name, m in manifests.items():
        f = od / "manifests" / f"{name}.csv"
        m.to_csv(f, index=False)
        hashes[name] = hashlib.sha256(f.read_bytes()).hexdigest()

    seq_out = seqs.copy()
    seq_out["cluster_id"] = [f"U{u:05d}" for u in unit]
    seq_out["community_id"] = [f"C{c:04d}" for c in comm]
    seq_out["split_A"] = part_a
    seq_out["split_B"] = part_b
    seq_out["split_E"] = part_e
    seq_out["split_C_dev"] = c_seq
    seq_out.to_csv(od / "sequence_table.csv", index=False)
    (od / "stats").mkdir(exist_ok=True)
    cand_log.to_csv(od / "stats" / "B_candidate_scores.csv", index=False)

    config = {
        "version": version,
        "seed": SEED,
        "fingerprints": fingerprints(),
        "n_rows": int(len(rows)),
        "n_sequences": int(len(seqs)),
        "target_proportions": TARGET,
        "sequence_key": "aptamer_rna (exact string); sequence_id assigned in sorted order",
        "distance": "Levenshtein edit distance, exact all-pairs (rapidfuzz)",
        "protocols": {
            "A_rna_site": {"unit": "unique aptamer_rna", "method": "random allocation within strata (design family x proteins measured)"},
            "B_rna_neighbourhood": {**info_b, "method": "units = connected components at <=1 edit (never split); unit graph weighted by cross-unit pairs at 2 edits (weight 4) and 3 edits (weight 1); capped Louvain communities; deficit-greedy allocation of whole communities within design family; best of candidate orderings by input-only balance score; GraphPart-style removal of val/test sequences with any sequence <=2 edits away in another partition"},
            "C_leave_one_protein_out": {"test": "all rows of the held-out protein", "train_val": "rows of the two development proteins; val = split B val sequences, train = split B train and test sequences plus B buffer sequences not within 2 edits of val", "note": "RNA overlap between development and test is intentional"},
            "D_dual_cold": {"train": "development proteins on split B train sequences", "val": "development proteins on split B val sequences", "test": "held-out protein on split B test sequences", "excluded": "everything else, with a reason per row"},
            "E_wt_distance": {**info_e, "distance": "edit distance to the wild type of the design family the variant was made from (control: minimum over the three wild types)"},
        },
        "manifest_sha256": hashes,
    }
    write_json(od / "split_config.json", config)
    return od, config


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--version", default=VERSION)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    od = out_dir(a.version, a.out)
    if (od / "split_config.json").exists() and not a.force:
        raise SystemExit(f"{od} already exists; splits are frozen. Use --force only with explicit approval.")
    od, cfg = build(a.out, a.version)
    print(od)
    for k, v in cfg["manifest_sha256"].items():
        print(k, v)

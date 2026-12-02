"""Parse public PDB protein-RNA complexes into training samples.

Sample = one RNA chain (5-500 nt) + the protein chains that touch it (>= MIN_PAIRS residue-nucleotide pairs within 6 A,
at most 4 chains, <= 1000 residues in total). Labels: minimum heavy-atom distance for every residue x nucleotide pair.
Asymmetric unit only (crystal-symmetry mates are not added); identical copies inside one entry are kept once.

usage: 01_parse_pdb.py RAW_DIR OUT_DIR [--workers N]
"""
import argparse, json, os, sys, traceback
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from a51ood import geom, rnafeat  # noqa: E402

MIN_PAIRS = 8
CUT = 6.0


def parse_entry(path):
    entry = os.path.basename(path).split(".")[0]
    out_rows = []
    try:
        st = geom.load_structure(path)
        model = st[0]
        prot, rna = [], []
        for ch in model:
            kind, poly = geom.chain_type(ch)
            if kind == "protein":
                nd = geom.protein_nodes(poly)
                if 5 <= len(nd["seq"]) <= 800: prot.append((ch.name, nd))
            elif kind == "rna":
                nd = geom.rna_nodes(poly)
                if 5 <= len(nd["seq"]) <= 500: rna.append((ch.name, nd))
        seen = set()
        for rname, r in rna:
            cands = []
            for pname, p in prot:
                d = geom.min_dist_matrix(p["atoms"], p["atom_res"], len(p["seq"]), r["atoms"], r["atom_res"], len(r["seq"]), CUT)
                n = int((d < CUT).sum())
                if n >= MIN_PAIRS:
                    ab = r["atom_base"]
                    db = geom.min_dist_matrix(p["atoms"], p["atom_res"], len(p["seq"]), r["atoms"][ab], r["atom_res"][ab], len(r["seq"]), CUT)
                    dbb = geom.min_dist_matrix(p["atoms"], p["atom_res"], len(p["seq"]), r["atoms"][~ab], r["atom_res"][~ab], len(r["seq"]), CUT)
                    cands.append((n, pname, p, d, db, dbb))
            if not cands:
                continue
            cands.sort(key=lambda t: -t[0])
            chosen, tot = [], 0
            for c in cands[:4]:
                if tot + len(c[2]["seq"]) <= 1000:
                    chosen.append(c); tot += len(c[2]["seq"])
            if not chosen:
                continue
            key = (r["seq"], tuple(sorted(c[2]["seq"] for c in chosen)))
            if key in seen:
                continue
            seen.add(key)
            sid = f"{entry}_{rname}"
            p_seq = "".join(c[2]["seq"] for c in chosen)
            arr = dict(
                p_seq=np.array(p_seq), r_seq=np.array(r["seq"]),
                p_pos=np.concatenate([c[2]["pos"] for c in chosen]), p_vec=np.concatenate([c[2]["vec"] for c in chosen]),
                p_resnum=np.concatenate([c[2]["resnum"] for c in chosen]),
                p_chain=np.concatenate([np.full(len(c[2]["seq"]), k, np.int16) for k, c in enumerate(chosen)]),
                r_pos=r["pos"], r_vec=r["vec"], r_resnum=r["resnum"],
                dmin=np.concatenate([c[3] for c in chosen], 0).astype(np.float16),
                dmin_base=np.concatenate([c[4] for c in chosen], 0).astype(np.float16),
                dmin_bb=np.concatenate([c[5] for c in chosen], 0).astype(np.float16),
                r_bp=rnafeat.bp_feats(r["seq"]),
            )
            np.savez_compressed(os.path.join(args.out, sid + ".npz"), **arr)
            out_rows.append(dict(id=sid, entry=entry, rna_chain=rname, prot_chains=[c[1] for c in chosen],
                                 chain_seqs=[c[2]["seq"] for c in chosen], chain_contacts=[c[0] for c in chosen],
                                 n_prot=len(p_seq), n_rna=len(r["seq"]), n_contacts=int((arr["dmin"] < CUT).sum()),
                                 rna_seq=r["seq"]))
    except Exception:  # noqa: BLE001
        print("FAILED", entry, traceback.format_exc()[-400:], flush=True)
    return out_rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("raw"); ap.add_argument("out"); ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    files = sorted(os.path.join(args.raw, f) for f in os.listdir(args.raw) if f.endswith(".cif.gz"))
    print(len(files), "entries", flush=True)
    n = 0
    with Pool(args.workers) as pool, open(os.path.join(args.out, "index.jsonl"), "w") as fh:
        for rows in pool.imap_unordered(parse_entry, files, chunksize=4):
            for r in rows:
                fh.write(json.dumps(r) + "\n")
            n += 1
            if n % 100 == 0:
                print(f"{n}/{len(files)} entries", flush=True)
    print("done", flush=True)

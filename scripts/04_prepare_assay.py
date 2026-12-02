"""Assay-side inputs.
  data/assay/hairpins.npz   RhoFold+ (single sequence, 1 recycle) structure features for every hairpin: C4' positions,
                            4 orientation vectors per nucleotide, ViennaRNA pairing probabilities, mean pLDDT
  data/assay/dimers.npz     the three coat-protein dimers (PP7 2QUX, MS2 1ZDI, Qb 4L8H): same node features as the PDB samples,
                            plus the crystal hairpin and its residue x nucleotide minimum distances (validation only)
  data/assay/assay_table.csv  one row per (hairpin, protein) measurement with rscore and design annotations
usage: 04_prepare_assay.py DATA_DIR FOLD_DIR INTERACTIONS_CSV
"""
import os, sys, glob
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from a51ood import geom, rnafeat  # noqa: E402

D, FOLD, CSV = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(f"{D}/assay", exist_ok=True)


def one(aid):
    st = geom.load_structure(f"{FOLD}/{aid}.pdb")
    ch = st[0][0]
    kind, poly = geom.chain_type(ch)
    n = geom.rna_nodes(poly)
    z = np.load(f"{FOLD}/{aid}.npz")
    return aid, n["seq"], n["pos"], n["vec"], rnafeat.bp_feats(n["seq"]), float(np.mean(z["plddt"].astype(np.float32)))


if __name__ == "__main__":
    df = pd.read_csv(CSV)
    ids = sorted(a for a in df.aptamer_id.unique() if os.path.exists(f"{FOLD}/{a}.pdb") and os.path.exists(f"{FOLD}/{a}.npz"))
    print(len(ids), "hairpins with a fold of", df.aptamer_id.nunique(), flush=True)
    with Pool(16) as p:
        res = p.map(one, ids, chunksize=32)
    seqs = [r[1] for r in res]
    off = np.concatenate([[0], np.cumsum([len(s) for s in seqs])])
    np.savez_compressed(f"{D}/assay/hairpins.npz", ids=np.array(ids), seq=np.array(seqs), offset=off,
                        pos=np.concatenate([r[2] for r in res]), vec=np.concatenate([r[3] for r in res]),
                        bp=np.concatenate([r[4] for r in res]), plddt=np.array([r[5] for r in res], np.float32))
    mism = [(r[0], r[1]) for r in res if r[1] != df.loc[df.aptamer_id == r[0], "aptamer_rna"].iloc[0]]
    print("sequence mismatches vs table:", len(mism), mism[:2])
    df = df[df.aptamer_id.isin(ids)].copy()
    df["protein"] = df.rbp
    df.to_csv(f"{D}/assay/assay_table.csv", index=False)
    print("table rows:", len(df), flush=True)
    # protein dimers + crystal hairpin
    out = {}
    for name, f in [("PP7", "PP7_2QUX"), ("MS2", "MS2_1ZDI"), ("Qb", "Qb_4L8H")]:
        st = geom.load_structure(f"{D}/assay/protein_structures/{f}_dimer_hairpin.pdb")
        prots, rna = [], None
        for ch in st[0]:
            kind, poly = geom.chain_type(ch)
            if kind == "protein": prots.append(geom.protein_nodes(poly))
            elif kind == "rna": rna = geom.rna_nodes(poly)
        pa = np.concatenate([p["atoms"] for p in prots]); off_res = np.cumsum([0] + [len(p["seq"]) for p in prots])
        ar = np.concatenate([p["atom_res"] + off_res[k] for k, p in enumerate(prots)])
        n_p = int(off_res[-1])
        dmin = geom.min_dist_matrix(pa, ar, n_p, rna["atoms"], rna["atom_res"], len(rna["seq"]), 6.0)
        out[f"{name}_p_seq"] = np.array("".join(p["seq"] for p in prots))
        out[f"{name}_chain_seqs"] = np.array([p["seq"] for p in prots])
        out[f"{name}_p_pos"] = np.concatenate([p["pos"] for p in prots]); out[f"{name}_p_vec"] = np.concatenate([p["vec"] for p in prots])
        out[f"{name}_p_resnum"] = np.concatenate([p["resnum"] for p in prots])
        out[f"{name}_p_chain"] = np.concatenate([np.full(len(p["seq"]), k, np.int16) for k, p in enumerate(prots)])
        out[f"{name}_r_seq"] = np.array(rna["seq"]); out[f"{name}_r_pos"] = rna["pos"]; out[f"{name}_r_vec"] = rna["vec"]
        out[f"{name}_dmin"] = dmin.astype(np.float16); out[f"{name}_r_bp"] = rnafeat.bp_feats(rna["seq"])
        print(name, "protein residues", n_p, "chains", [len(p['seq']) for p in prots], "crystal hairpin", rna["seq"], "contacts<6A:", int((dmin < 6).sum()))
    np.savez_compressed(f"{D}/assay/dimers.npz", **out)

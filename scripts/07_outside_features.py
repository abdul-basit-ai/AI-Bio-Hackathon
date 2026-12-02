"""Build the outside-information feature blocks (phys, rf, tmpl) for every row of the assay table.
usage: 07_outside_features.py DATA_DIR FOLD_DIR OUT_NPZ
"""
import csv, os, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from a51ood import assay, outside
from sklearn.decomposition import PCA
D, FOLD, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
df = assay.load_table(D)
u = df.drop_duplicates("aptamer_id").set_index("aptamer_id")


def ph(a): return outside.phys_features(u.loc[a, "aptamer_rna"], u.loc[a, "structure"])
def rfp(a):
    z = np.load(f"{FOLD}/{a}.npz"); s = z["single"].astype(np.float32)
    return np.concatenate([s.mean(0), s.max(0)])


if __name__ == "__main__":
    ids = list(u.index)
    with Pool(16) as p:
        P = np.array(p.map(ph, ids, chunksize=64)); R = np.array(p.map(rfp, ids, chunksize=64))
    pos = {a: i for i, a in enumerate(ids)}
    Rp = PCA(16, random_state=0).fit_transform((R - R.mean(0)) / (R.std(0) + 1e-6)).astype(np.float32)
    hrow = df.aptamer_id.map(pos).values
    # crystal templates
    RB = {r["name"]: r for r in csv.DictReader(open(f"{D}/../../data_set/RBPs.csv"))} if os.path.exists(f"{D}/../../data_set/RBPs.csv") else {r["name"]: r for r in csv.DictReader(open(f"{D}/assay/RBPs.csv"))}
    xt = {}
    for name, f in [("PP7", "PP7_2QUX"), ("MS2", "MS2_1ZDI"), ("Qb", "Qb_4L8H")]:
        cs, w = outside.crystal_weights(f"{D}/assay/protein_structures/{f}_dimer_hairpin.pdb")
        wt = RB[name]["wt_binding_site_rna"]; wst = RB[name]["wt_binding_site_structure"]
        xt[name] = (wt, wst, outside.map_to_wt(cs, w, wt))
        print(name, "crystal hairpin", cs, "| wt site", wt, "| base-contact nucleotides", int((xt[name][2][:, 0] > 0).sum()), "backbone", int((xt[name][2][:, 1] > 0).sum()))
    T = np.zeros((len(df), len(outside.TMPL_NAMES)), np.float32)
    seqs, sts, prots = df.aptamer_rna.values, df.structure.values, df.protein.values
    for i in range(len(df)):
        wt, wst, wm = xt[prots[i]]
        T[i] = outside.template_features(seqs[i], sts[i], wt, wst, wm)
    hp = dict(np.load(f"{D}/assay/hairpins.npz")); hpi = {x: i for i, x in enumerate(hp["ids"])}
    G = np.zeros((len(ids), len(outside.GEO_NAMES)), np.float32)
    for k, a in enumerate(ids):
        i = hpi[a]; a0, a1 = hp["offset"][i], hp["offset"][i + 1]
        G[k] = outside.geometry_features(hp["pos"][a0:a1], u.loc[a, "structure"], float(hp["plddt"][i]))
    np.savez_compressed(OUT, geo=G[hrow], geo_names=np.array(outside.GEO_NAMES), phys=P[hrow], rf=Rp[hrow], tmpl=T, phys_names=np.array(outside.PHYS_NAMES), tmpl_names=np.array(outside.TMPL_NAMES))
    print("saved", OUT, P.shape, Rp.shape, T.shape)

"""Frozen contact model -> contact maps and summary features for every (hairpin, protein) measurement row.
usage: 08_contact_features.py DATA_DIR CKPT OUT_NPZ [--control shuffle_structure]
"""
import argparse, os, sys, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from a51ood import assay, transfer
ap = argparse.ArgumentParser()
ap.add_argument("data"); ap.add_argument("ckpt"); ap.add_argument("out")
ap.add_argument("--control", default=None, choices=[None, "shuffle_structure"])
a = ap.parse_args()
df = assay.load_table(a.data)
hp = dict(np.load(f"{a.data}/assay/hairpins.npz")); ids = list(hp["ids"]); hp_index = {x: i for i, x in enumerate(ids)}
dimers = dict(np.load(f"{a.data}/assay/dimers.npz"))
net, ck = transfer.load_model(a.ckpt)
hrow = df.aptamer_id.map(hp_index).values
struct = df.drop_duplicates("aptamer_id").set_index("aptamer_id").structure.to_dict()
regions = {i: transfer.region_labels(struct[ids[i]]) for i in range(len(ids)) if ids[i] in struct}
shuf = None
if a.control == "shuffle_structure":     # swap in the 3D structure of a random other hairpin of the same length
    rng = np.random.RandomState(0); L = np.array([len(s) for s in hp["seq"]]); shuf = np.arange(len(ids))
    for l in np.unique(L):
        m = np.where(L == l)[0]; shuf[m] = rng.permutation(m)
feats = np.zeros((len(df), len(transfer.FEATURE_NAMES)), np.float32)
NMAX = 27
NC = ck['cfg'].get('n_out', 2)
prof = np.zeros((len(df), NC, NMAX), np.float32)                      # per-nucleotide contact mass per head (6 A, 4.5 A [, base, backbone])
emb = np.zeros((len(df), NMAX, ck["cfg"]["d"]), np.float16)           # RNA-node embeddings after cross-attention with the protein
t0 = time.time()
for p in assay.PROTEINS:
    rows = np.where(df.protein.values == p)[0]
    hidx = hrow[rows]
    # crystal interface residues of the protein dimer (residues within 6 A of the crystal hairpin)
    iface = (dimers[f"{p}_dmin"].astype(np.float32) < 6).any(1)
    maps = transfer.predict_maps(net, dimers, hp, f"{a.data}/esm", p, hidx, shuffle_structure=shuf, with_emb=True)
    for k, (r, (L, E)) in enumerate(zip(rows, maps)):
        n = L.shape[1]; sg = 1.0 / (1.0 + np.exp(-L.astype(np.float32)))
        for c in range(NC): prof[r, c, :n] = sg[..., c].sum(0)
        emb[r, :n] = E
        # regions of the hairpin whose nodes were used (control keeps the sequence of the hairpin, so truncate to the map width)
        feats[r] = transfer.map_features(L, regions[hidx[k]][:L.shape[1]], iface)
        if k % 2000 == 0: print("  ", p, k, f"{(time.time()-t0)/60:.1f} min", flush=True)
    print(p, len(rows), "pairs done", f"{(time.time()-t0)/60:.1f} min", flush=True)
np.savez_compressed(a.out, feats=feats, names=np.array(transfer.FEATURE_NAMES), prof=prof)
np.save(a.out.replace(".npz", "_emb.npy"), emb)
print("saved", a.out, feats.shape)

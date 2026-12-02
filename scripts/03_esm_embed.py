"""ESM-2 embeddings for every protein sequence used anywhere (PDB chains + the three assay dimers' chains).
usage: 03_esm_embed.py DATA_DIR
Weights: fair-esm esm2_t33_650M_UR50D (MIT), read from $TORCH_HOME (data/raw/torch_hub).
"""
import json, os, sys, glob
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from a51ood import geom, esm_embed  # noqa: E402
D = sys.argv[1]
os.environ.setdefault("TORCH_HOME", f"{D}/raw/torch_hub")
seqs = set()
for ln in open(f"{D}/pdb_samples/index.jsonl"):
    seqs.update(json.loads(ln)["chain_seqs"])
for f in glob.glob(f"{D}/assay/protein_structures/*_dimer_hairpin.pdb"):
    st = geom.load_structure(f)
    for ch in st[0]:
        kind, poly = geom.chain_type(ch)
        if kind == "protein":
            seqs.add(geom.protein_nodes(poly)["seq"])
print(len(seqs), "unique protein sequences", flush=True)
esm_embed.embed_all(sorted(seqs), f"{D}/esm")
print("done", flush=True)

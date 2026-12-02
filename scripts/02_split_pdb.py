"""Group split of the PDB samples by protein sequence cluster (mmseqs2, 30% identity, 50% coverage).

* samples that contain a coat-protein homolog (hit list from 'mmseqs easy-search' vs PP7/MS2/Qb) are removed from
  training and kept as a separate 'coat' validation set;
* samples sharing any protein cluster are merged (connected components), so no protein family is seen on both sides;
* components are split 80/10/10 at random (seed 0) into train/val/test.
usage: 02_split_pdb.py DATA_DIR
"""
import hashlib, json, sys, collections
import numpy as np
D = sys.argv[1]
rows = [json.loads(l) for l in open(f"{D}/pdb_samples/index.jsonl")]
h = lambda s: hashlib.md5(s.encode()).hexdigest()[:12]
rep = {}
for ln in open(f"{D}/seq/clu30_cluster.tsv"):
    a, b = ln.rstrip().split("\t"); rep[b] = a
coat_hits = {ln.split("\t")[1] for ln in open(f"{D}/seq/homologs.m8")}
parent = {}
def find(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x
def union(a, b): parent[find(a)] = find(b)
for r in rows:
    r["clusters"] = sorted({rep[h(s)] for s in r["chain_seqs"]})
    r["coat"] = any(h(s) in coat_hits for s in r["chain_seqs"])
    if not r["coat"]:
        for c in r["clusters"][1:]: union(r["clusters"][0], c)
        find(r["clusters"][0])
comp = collections.defaultdict(list)
for r in rows:
    if not r["coat"]: comp[find(r["clusters"][0])].append(r["id"])
keys = sorted(comp); rng = np.random.RandomState(0); rng.shuffle(keys)
keys.sort(key=lambda k: -len(comp[k]))          # stable: ties keep the shuffled order
total = sum(len(v) for v in comp.values()); target = {"train": 0.8 * total, "val": 0.1 * total, "test": 0.1 * total}
cur = {s: 0 for s in target}; split_of = {}
for k in keys:    # greedy: biggest protein families first, always into the split with the largest remaining deficit
    s = max(target, key=lambda t: target[t] - cur[t])
    for sid in comp[k]: split_of[sid] = s
    cur[s] += len(comp[k])
sizes = {k: len(comp[k]) for k in keys}
for r in rows:
    r["split"] = "coat" if r["coat"] else split_of[r["id"]]
    r["component"] = None if r["coat"] else find(r["clusters"][0])
json.dump(rows, open(f"{D}/pdb_samples/split.json", "w"))
cnt = collections.Counter(r["split"] for r in rows)
print("samples per split:", dict(cnt))
print("components:", len(comp), "largest:", max(sizes.values()), "| entries per split:",
      {s: len({r['entry'] for r in rows if r['split'] == s}) for s in cnt})
print("coat-protein samples:", [(r['id'], r['n_rna']) for r in rows if r['coat']][:40])

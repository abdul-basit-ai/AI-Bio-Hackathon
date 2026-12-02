import sys, time
import numpy as np
import torch
sys.path.insert(0, "/home/ec2-user/SageMaker/finalRUN/MODEL/CORAL/common")
from coral_lib import *
from MODEL.COMMON import data

torch.set_num_threads(1)
df = data.load_table()
prots = data.load_proteins()
model = build_coral().eval()
for p in model.parameters():
    p.requires_grad_(False)
rt, pt, rid, pid = tokenize_all(df, prots)
N = len(df)
rbp = df["rbp"].to_numpy()
order = np.argsort([len(x) for x in rid])
B = 256
names = ["s0", "s1", "s2"]
feats = {}
def put(key, idx, v):
    if key not in feats:
        feats[key] = np.zeros((N, v.shape[1]), np.float16)
    feats[key][idx] = v.float().cpu().numpy().astype(np.float16)
margin = np.zeros(N, np.float32)
t = time.time()
for s in range(0, N, B):
    idx = order[s:s + B]
    ri, rm = pad(rt, [rid[i] for i in idx], "cuda")
    pi, pm = pad(pt, [pid[rbp[i]] for i in idx], "cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        outs, rmask, pmask = stages(model, {"input_ids": ri, "attention_mask": rm}, {"input_ids": pi, "attention_mask": pm})
        for nm, (rh, ph) in zip(names, outs):
            for k, v in pool_vectors(rh, rmask).items():
                put(f"{nm}_rna_{k}", idx, v)
            for k, v in pool_vectors(ph, pmask).items():
                put(f"{nm}_prot_{k}", idx, v)
        po = model.bert.pooler(outs[-1][0], rmask, outs[-1][1], pmask)
        lg = model.cls.seq_relationship(po).float()
    put("pooler", idx, po)
    margin[idx] = (lg[:, 1] - lg[:, 0]).cpu().numpy()
print("seconds", round(time.time() - t, 1))
np.savez(f"{CACHE}/frozen_all_rows.npz", margin=margin, **feats)
print(sorted(feats), N)

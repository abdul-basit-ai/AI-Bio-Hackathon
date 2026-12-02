import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/home/ec2-user/SageMaker/finalRUN/MODEL/OMNI/common")
from omni_lib import *

torch.set_num_threads(1)
torch.set_grad_enabled(False)
LAYERS = [1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24]
KINDS = ["first", "prot", "rna"]


def main():
    d, seqs, lp, ln = build_tokens()
    model = load_model()
    enc = model.omnibiota
    N = len(d)
    CACHE.mkdir(exist_ok=True)
    out = {L: np.lib.format.open_memmap(CACHE / f"block{L}.npy", mode="w+", dtype=np.float16, shape=(N, 3, D)) for L in LAYERS}
    outf = np.lib.format.open_memmap(CACHE / "final_ln.npy", mode="w+", dtype=np.float16, shape=(N, 3, D))
    dg = np.zeros(N, np.float32)
    caps = {}
    hooks = []
    for i, blk in enumerate(enc.transformer.h):
        if (i + 1) in LAYERS:
            hooks.append(blk.register_forward_hook(lambda mod, inp, o, i=i: caps.__setitem__(i + 1, o)))
    order = np.argsort([len(s) for s in seqs])
    t = time.time()
    B = 64
    for s in range(0, N, B):
        idx = order[s : s + B]
        ids, mask, pm, rm = collate(seqs, lp, ln, idx)
        caps.clear()
        fin = enc(ids, attn_mask=mask[:, None, None, :], return_embeddings=True)
        for L in LAYERS:
            out[L][idx] = torch.stack([pool(caps[L], mask, pm, rm, k) for k in KINDS], 1).half().cpu().numpy()
        outf[idx] = torch.stack([pool(fin, mask, pm, rm, k) for k in KINDS], 1).half().cpu().numpy()
        dg[idx] = (model.proj_head(fin[:, 0]) * (1024 / D) * model.stats[1] + model.stats[0]).float().squeeze(-1).cpu().numpy()
        if (s // B) % 50 == 0:
            print(s, round(time.time() - t), "s", flush=True)
    for v in out.values():
        v.flush()
    outf.flush()
    np.save(CACHE / "zero_shot_dG.npy", dg)
    print("done", round(time.time() - t), "s")


main()

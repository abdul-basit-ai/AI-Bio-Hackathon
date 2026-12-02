import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "OMNI" / "common"))
from COMMON import data

CACHE = HERE / "cache"
CACHE.mkdir(exist_ok=True)
OMNI_CACHE = HERE.parent / "OMNI" / "cache"
BLOCKS = [4, 8, 11]
torch.set_num_threads(1)


def esm_cache(name):
    from transformers import AutoTokenizer, EsmModel

    prot = data.load_proteins()
    tk = AutoTokenizer.from_pretrained(name)
    m = EsmModel.from_pretrained(name, torch_dtype=torch.float16).cuda().eval()
    embs = []
    for p in data.PROTEINS:
        x = tk(prot[p], return_tensors="pt").to("cuda")
        with torch.no_grad():
            h = m(**x).last_hidden_state[0, 1:-1].float().cpu().numpy()
        assert h.shape[0] == len(prot[p])
        embs.append(h)
    L = max(len(e) for e in embs)
    D = embs[0].shape[1]
    arr = np.zeros((3, L, D), np.float16)
    lens = np.array([len(e) for e in embs])
    for i, e in enumerate(embs):
        arr[i, : len(e)] = e
    tag = name.split("/")[-1]
    np.savez(CACHE / "esm2.npz", emb=arr, lens=lens, model=tag)
    print("esm", tag, arr.shape, lens)


def omni_cache():
    from omni_lib import build_tokens, OmniTokenizer, OMNI_REPO

    d, seqs, lp, ln = build_tokens()
    tok = OmniTokenizer(tokenizer_dir=OMNI_REPO + "/tokenizers", single_char=False)
    N = len(d)
    offs = np.load(OMNI_CACHE / "hid_offsets.npy")
    K = int((ln - 2).max())
    nuc2tok = np.full((N, data.MAXLEN), -1, np.int16)
    ntok = np.zeros(N, np.int16)
    bad = 0
    piece_cache = {}
    for i in range(N):
        s = d["seq"].iloc[i].replace("U", "T")
        r = seqs[i][lp[i] + 1 : lp[i] + ln[i] - 1]
        pos = 0
        for j, t in enumerate(r):
            if t not in piece_cache:
                piece_cache[t] = tok.nuc_sp.Decode(t)
            pc = piece_cache[t]
            if s[pos : pos + len(pc)] != pc:
                bad += 1
            nuc2tok[i, pos : pos + len(pc)] = j
            pos += len(pc)
        if pos != len(s):
            bad += 1
        ntok[i] = len(r)
    print("rows", N, "K", K, "mismatch", bad, "nuc uncovered", int((nuc2tok[:, :].min(1) < 0).sum()))
    cover = np.array([(nuc2tok[i, : len(d["seq"].iloc[i])] >= 0).all() for i in range(N)])
    assert cover.all() and bad == 0
    np.savez(CACHE / "omni_map.npz", nuc2tok=nuc2tok, ntok=ntok, K=K)
    prot_idx = d["rbp"].map({p: i for i, p in enumerate(data.PROTEINS)}).to_numpy()
    for b in BLOCKS:
        t0 = time.time()
        src = np.load(OMNI_CACHE / f"hid_b{b}.npy", mmap_mode="r")
        out = np.lib.format.open_memmap(CACHE / f"omni_rna_b{b}.npy", mode="w+", dtype=np.float16, shape=(N, K, src.shape[1]))
        psum = {p: None for p in range(3)}
        pcnt = np.zeros(3)
        plen = {}
        for i in range(N):
            a = offs[i]
            out[i, : ntok[i]] = src[a + lp[i] + 1 : a + lp[i] + ln[i] - 1]
            pr = prot_idx[i]
            blk = np.asarray(src[a : a + lp[i]], np.float32)
            psum[pr] = blk if psum[pr] is None else psum[pr] + blk
            pcnt[pr] += 1
            plen[pr] = int(lp[i])
        out.flush()
        L = max(plen.values())
        parr = np.zeros((3, L, src.shape[1]), np.float16)
        for p in range(3):
            parr[p, : plen[p]] = (psum[p] / pcnt[p]).astype(np.float16)
        np.savez(CACHE / f"omni_prot_b{b}.npz", emb=parr, lens=np.array([plen[p] for p in range(3)]), n_rows=pcnt)
        print("block", b, "done", round(time.time() - t0), "s", parr.shape, flush=True)


if __name__ == "__main__":
    which = sys.argv[1]
    if which == "esm":
        esm_cache(sys.argv[2])
    else:
        omni_cache()

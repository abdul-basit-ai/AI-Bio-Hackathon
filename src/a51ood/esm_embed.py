"""ESM-2 (650M, MIT licence, fair-esm) per-residue embeddings, cached per unique sequence."""
import hashlib, os
import numpy as np
import torch


def seq_hash(s: str) -> str:
    return hashlib.md5(s.encode()).hexdigest()[:12]


def embed_all(seqs, outdir, device="cuda", max_tokens=6000, layer=33):
    import esm
    os.makedirs(outdir, exist_ok=True)
    todo = {seq_hash(s): s for s in seqs if not os.path.exists(os.path.join(outdir, seq_hash(s) + ".npy"))}
    if not todo:
        return
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model = model.eval().to(device)
    bc = alphabet.get_batch_converter()
    items = sorted(todo.items(), key=lambda kv: len(kv[1]))
    batch, tok = [], 0
    def flush(batch):
        _, _, t = bc([(k, s) for k, s in batch])
        with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16):
            rep = model(t.to(device), repr_layers=[layer])["representations"][layer].float().cpu().numpy()
        for (k, s), r in zip(batch, rep):
            np.save(os.path.join(outdir, k + ".npy"), r[1:len(s) + 1].astype(np.float16))
    for k, s in items:
        if batch and (len(batch) + 1) * (len(s) + 2) > max_tokens:
            flush(batch); batch = []
        batch.append((k, s))
    if batch:
        flush(batch)

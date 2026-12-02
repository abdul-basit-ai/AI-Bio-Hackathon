"""Sequence-only RNA features from ViennaRNA (same for PDB RNAs and assay hairpins)."""
import numpy as np


def bp_feats(seq: str) -> np.ndarray:
    """[L,3]: probability unpaired, paired with a downstream partner (5' side of a pair), paired with an upstream partner."""
    import RNA
    s = "".join(c if c in "ACGU" else "A" for c in seq)
    n = len(s)
    fc = RNA.fold_compound(s)
    fc.mfe()
    fc.exp_params_rescale(fc.mfe()[1])
    fc.pf()
    p = np.zeros((n, n), np.float32)
    for i, row in enumerate(fc.bpp()):
        if i == 0:
            continue
        for j, v in enumerate(row):
            if j > i and v > 1e-6:
                p[i - 1, j - 1] = v
    down = p.sum(1)       # i pairs with a later position
    up = p.sum(0)         # i pairs with an earlier position
    unp = np.clip(1.0 - down - up, 0.0, 1.0)
    return np.stack([unp, down, up], 1).astype(np.float32)

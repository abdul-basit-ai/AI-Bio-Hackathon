"""Outside-information feature blocks for the assay hairpins (each block is one rung of the 'outside information ladder').

phys      ViennaRNA folding physics of the site sequence: ensemble free energy, MFE, probability of the MFE structure, ensemble
          diversity, mean pairing probability of the designed structure, fraction of the ensemble that keeps the designed stem
rf        RhoFold+ single-representation (RNA-FM + evoformer) pooled over nucleotides, PCA-16 (fitted label-free on all hairpins)
tmpl      crystal template: for each protein the public PDB complex (PP7 2QUX, MS2 1ZDI, Qb 4L8H) gives, per wild-type nucleotide, how many
          protein atoms touch its base / its backbone. Features say how much of that contact surface a variant keeps (identity at
          contacting positions, pairing state, indels in the contacting span). Same definition for every protein, so it transfers.
"""
from __future__ import annotations

import numpy as np
from rapidfuzz.distance import Levenshtein

BACKBONE = {"P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "O2'", "C1'", "O1P", "O2P"}


def phys_features(seq, structure):
    import RNA
    n = len(seq)
    fc = RNA.fold_compound(seq)
    _, mfe = fc.mfe()
    fc.exp_params_rescale(mfe)
    _, g = fc.pf()
    p_mfe = float(np.exp(-(mfe - g) / (0.0019872 * 310.15)))
    bpp = np.array(fc.bpp())[1:, 1:]
    bpp = bpp + bpp.T
    pr = bpp.sum(1)
    ens_div = float(fc.mean_bp_distance())
    # probability that the designed pairs are formed
    stack, pairs = [], []
    for i, c in enumerate(structure):
        if c == "(": stack.append(i)
        elif c == ")": pairs.append((stack.pop(), i))
    des = float(np.mean([bpp[i, j] for i, j in pairs])) if pairs else 0.0
    return np.array([g, mfe, p_mfe, ens_div, ens_div / n, des, float(np.min([bpp[i, j] for i, j in pairs])) if pairs else 0.0,
                     float((1 - pr).mean()), float(pr.max())], np.float32)


PHYS_NAMES = ["ens_G", "mfe", "p_mfe", "ens_div", "ens_div_per_nt", "designed_bpp_mean", "designed_bpp_min", "unpaired_mean", "pair_max"]


def crystal_weights(dimer_pdb, cutoff=4.5):
    """per crystal-hairpin nucleotide: [n protein atoms near its base, n near its sugar-phosphate backbone]."""
    import gemmi
    from scipy.spatial import cKDTree
    from . import geom
    st = geom.load_structure(dimer_pdb)
    prot, rna = [], None
    for ch in st[0]:
        kind, poly = geom.chain_type(ch)
        if kind == "protein":
            prot += [_a(a) for r in poly for a in r]
        elif kind == "rna":
            rna = poly
    tree = cKDTree(np.array(prot))
    seq, w = [], []
    for r in rna:
        base = [a for a in r if a.name not in BACKBONE]; bb = [a for a in r if a.name in BACKBONE]
        nb = sum(len(tree.query_ball_point(_a(a), cutoff)) for a in base)
        nbb = sum(len(tree.query_ball_point(_a(a), cutoff)) for a in bb)
        seq.append(geom.one_letter(r) if geom.one_letter(r) in "ACGU" else "N"); w.append([nb, nbb])
    return "".join(seq), np.array(w, np.float32)


def _a(atom):
    p = atom.pos
    return [p.x, p.y, p.z]


def map_to_wt(crystal_seq, w, wt_site):
    """transfer crystal-hairpin contact weights onto the assay wild-type site by sequence alignment."""
    out = np.zeros((len(wt_site), 2), np.float32)
    for tag, i1, i2, j1, j2 in Levenshtein.opcodes(crystal_seq, wt_site):
        if tag in ("equal", "replace"):
            n = min(i2 - i1, j2 - j1)
            out[j1:j1 + n] = w[i1:i1 + n]
    return out


PURINE = set("AG")


def template_features(var_seq, var_struct, wt_site, wt_struct, wmap):
    """how much of the crystal contact surface does the variant keep? wmap [len(wt),2] (base, backbone) weights."""
    var_state = np.array([c != "." for c in var_struct]); wt_state = np.array([c != "." for c in wt_struct])
    status = np.zeros(len(wt_site), int)      # 0 deleted, 1 substituted, 2 identical
    var_pos = -np.ones(len(wt_site), int)
    ins = 0
    for tag, i1, i2, j1, j2 in Levenshtein.opcodes(wt_site, var_seq):
        if tag == "equal":
            status[i1:i2] = 2; var_pos[i1:i2] = np.arange(j1, j2)
        elif tag == "replace":
            n = min(i2 - i1, j2 - j1)
            status[i1:i1 + n] = 1; var_pos[i1:i1 + n] = np.arange(j1, j1 + n)
            ins += (j2 - j1) - n
        elif tag == "insert":
            ins += j2 - j1
    wb, wbb = wmap[:, 0], wmap[:, 1]
    sb = wb / max(wb.sum(), 1e-6); sbb = wbb / max(wbb.sum(), 1e-6)
    contact = (wb + wbb) > 0
    span = np.where(contact)[0]
    lo, hi = (span.min(), span.max()) if len(span) else (0, len(wt_site) - 1)
    strong = wb >= np.sort(wb)[::-1][:min(6, len(wb))][-1]; strong &= wb > 0
    pair_match = np.array([(var_state[var_pos[i]] == wt_state[i]) if var_pos[i] >= 0 else False for i in range(len(wt_site))])
    transv = np.array([(status[i] == 1 and var_pos[i] >= 0 and ((wt_site[i] in PURINE) != (var_seq[var_pos[i]] in PURINE))) for i in range(len(wt_site))])
    return np.array([
        (sb * (status == 2)).sum(),                       # base-contact-weighted identity
        (sbb * (status >= 1)).sum(),                      # backbone contacts that still have a nucleotide there
        float(((wb > 0) & (status == 1)).sum()),          # substitutions at base-contacting positions
        float(((wb > 0) & (status == 0)).sum()),          # deletions at base-contacting positions
        float((strong & (status == 2)).sum()), float(strong.sum() - (strong & (status == 2)).sum()),   # strongest 6 contacts kept / lost
        float(ins), float(Levenshtein.distance(wt_site[lo:hi + 1], var_seq)) if False else float(((status[lo:hi + 1] < 2)).sum()),
        ((sb + sbb) * pair_match).sum() / max((sb + sbb).sum(), 1e-6),   # pairing state agrees at contacting positions
        float((sb * transv).sum()),                       # weighted transversions
        float(len(var_seq) - len(wt_site)),
    ], np.float32)


TMPL_NAMES = ["base_id_w", "bb_kept_w", "n_sub_base", "n_del_base", "strong_kept", "strong_lost", "n_insert", "n_changed_span",
              "pair_state_w", "transversion_w", "len_diff"]


def align_to_wt(var_seq, wt_site):
    """map every wild-type position to the aligned variant position (-1 if deleted)."""
    var_pos = -np.ones(len(wt_site), int)
    for tag, i1, i2, j1, j2 in Levenshtein.opcodes(wt_site, var_seq):
        if tag == "equal":
            var_pos[i1:i2] = np.arange(j1, j2)
        elif tag == "replace":
            n = min(i2 - i1, j2 - j1); var_pos[i1:i1 + n] = np.arange(j1, j1 + n)
    return var_pos


CPROF_NAMES = ["rel_base", "rel_bb", "abs_base", "diff_base", "min_strong_rel", "tot_rel", "cos_span", "overlap_base", "rel_base45", "abs_bb"]


def contact_profile_features(prof, n, var_pos, wmap, wt_prof):
    """prof [2,27] per-nucleotide contact mass of the variant, wt_prof [2,len(wt)] of the wild-type hairpin (same protein)."""
    wb, wbb = wmap[:, 0], wmap[:, 1]
    ok = var_pos >= 0
    mv = np.zeros((2, len(var_pos)), np.float32); mv[:, ok] = prof[:, var_pos[ok]]
    mw = wt_prof
    eps = 1e-6
    strong = (wb >= np.sort(wb)[::-1][:min(6, len(wb))][-1]) & (wb > 0)
    span = (wb + wbb) > 0
    a, b = mv[0][span], mw[0][span]
    cos = float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + eps))
    return np.array([
        (wb * mv[0]).sum() / ((wb * mw[0]).sum() + eps), (wbb * mv[0]).sum() / ((wbb * mw[0]).sum() + eps),
        (wb * mv[0]).sum() / (wb.sum() + eps), (wb * (mv[0] - mw[0])).sum() / (wb.sum() + eps),
        float(np.min(mv[0][strong] / (mw[0][strong] + eps))) if strong.any() else 0.0,
        prof[0, :n].sum() / (mw[0].sum() + eps), cos,
        (wb * np.minimum(mv[0], mw[0])).sum() / ((wb * mw[0]).sum() + eps),
        (wb * mv[1]).sum() / ((wb * mw[1]).sum() + eps), (wbb * mv[0]).sum() / (wbb.sum() + eps)], np.float32)


def build_templates(data_dir):
    """per protein: (wild-type site, its structure, crystal contact weights mapped onto the wild-type positions)."""
    import csv
    RB = {r["name"]: r for r in csv.DictReader(open(f"{data_dir}/assay/RBPs.csv"))}
    out = {}
    for name, f in [("PP7", "PP7_2QUX"), ("MS2", "MS2_1ZDI"), ("Qb", "Qb_4L8H")]:
        cs, w = crystal_weights(f"{data_dir}/assay/protein_structures/{f}_dimer_hairpin.pdb")
        wt = RB[name]["wt_binding_site_rna"]
        out[name] = (wt, RB[name]["wt_binding_site_structure"], map_to_wt(cs, w, wt))
    return out


GEO_NAMES = ["rg", "end_to_end", "bond_mean", "bond_std", "max_dist", "asph_1_2", "asph_2_3", "pair_d_mean", "pair_d_std", "loop_span",
             "loop_radius", "stem_bend_deg", "upper_len", "lower_len", "plddt"]


def _axis(P):
    c = P - P.mean(0)
    return np.linalg.svd(c, full_matrices=False)[2][0] if len(P) >= 3 else np.array([1.0, 0, 0])


def geometry_features(pos, structure, plddt):
    """explicit descriptors of the RhoFold C4' backbone: compactness, pair distances, loop width, bend between lower and upper stem."""
    from .assay import PROTEINS  # noqa: F401  (keeps module import order simple)
    n = len(pos); d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    stack, pairs = [], []
    for i, c in enumerate(structure):
        if c == "(": stack.append(i)
        elif c == ")": pairs.append((stack.pop(), i))
    pairs.sort()
    ev = np.sort(np.linalg.eigvalsh(np.cov((pos - pos.mean(0)).T)))[::-1] + 1e-6
    pd_ = np.array([d[i, j] for i, j in pairs]) if pairs else np.array([0.0])
    loop = [i for i, c in enumerate(structure) if c == "."]
    # loop = the unpaired run enclosed by the innermost pair
    inner = pairs[-1] if pairs else (0, n - 1)
    # innermost pair = the one with the smallest span
    if pairs:
        inner = min(pairs, key=lambda p: p[1] - p[0])
    lp = np.arange(inner[0] + 1, inner[1]); lp = lp if len(lp) else np.array([inner[0]])
    loop_span = d[inner[0], inner[1]]; loop_rad = np.linalg.norm(pos[lp] - pos[lp].mean(0), axis=1).mean()
    # bend: angle between the axes of the outer and inner halves of the pairs
    half = max(2, len(pairs) // 2)
    lower = [p for p in pairs[:half]]; upper = [p for p in pairs[half:]]
    if len(lower) >= 2 and len(upper) >= 2:
        a1 = _axis(pos[[i for i, _ in lower] + [j for _, j in lower]]); a2 = _axis(pos[[i for i, _ in upper] + [j for _, j in upper]])
        bend = float(np.degrees(np.arccos(np.clip(abs(a1 @ a2), 0, 1))))
    else:
        bend = 0.0
    bonds = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    return np.array([np.sqrt(((pos - pos.mean(0)) ** 2).sum(1).mean()), d[0, -1], bonds.mean(), bonds.std(), d.max(), ev[0] / ev[1], ev[1] / ev[2],
                     pd_.mean(), pd_.std(), loop_span, loop_rad, bend, len(upper), len(lower), plddt], np.float32)

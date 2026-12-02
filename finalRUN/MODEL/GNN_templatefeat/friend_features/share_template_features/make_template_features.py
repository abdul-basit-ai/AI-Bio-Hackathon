"""Crystal-template features (11 numbers per hairpin x protein), standalone: needs only numpy, pandas, scipy, gemmi, rapidfuzz.
Uses NO labels: only the hairpin sequence, its dot-bracket structure, the protein name and the public crystal structures in ./crystal.
usage: python make_template_features.py TABLE.csv OUT.csv [--seq_col aptamer_rna] [--struct_col structure] [--prot_col protein]
TABLE.csv needs the three columns (protein values: PP7, MS2, Qb). Rows are kept in order; extra columns are copied through."""
import argparse, csv, os
import gemmi
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from rapidfuzz.distance import Levenshtein

HERE = os.path.dirname(os.path.abspath(__file__))

def _unit(v, eps=1e-6):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(n > eps, v / np.maximum(n, eps), 0.0)


def one_letter(res: gemmi.Residue) -> str:
    info = gemmi.find_tabulated_residue(res.name)
    return info.one_letter_code.upper() if info is not None and info.one_letter_code != " " else "X"


def chain_type(chain: gemmi.Chain):
    poly = chain.get_polymer()
    if len(poly) == 0:
        return None, poly
    t = poly.check_polymer_type()
    if t in (gemmi.PolymerType.PeptideL,):
        return "protein", poly
    if t == gemmi.PolymerType.Rna:
        return "rna", poly
    return None, poly


def load_structure(path):
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    st.remove_hydrogens()
    return st


NT_IDX = {a: i for i, a in enumerate('ACGU')}


class geom:   # the three helpers used by crystal_weights
    one_letter = staticmethod(one_letter)
    chain_type = staticmethod(chain_type)
    load_structure = staticmethod(load_structure)


BACKBONE = {'P', "C2'", 'OP2', "C4'", "C5'", "C3'", "O3'", "O4'", 'O2P', 'OP1', 'O1P', "O2'", "C1'", "O5'"}


def _a(atom):
    p = atom.pos
    return [p.x, p.y, p.z]


def crystal_weights(dimer_pdb, cutoff=4.5):
    """per crystal-hairpin nucleotide: [n protein atoms near its base, n near its sugar-phosphate backbone]."""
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


def map_to_wt(crystal_seq, w, wt_site):
    """transfer crystal-hairpin contact weights onto the assay wild-type site by sequence alignment."""
    out = np.zeros((len(wt_site), 2), np.float32)
    for tag, i1, i2, j1, j2 in Levenshtein.opcodes(crystal_seq, wt_site):
        if tag in ("equal", "replace"):
            n = min(i2 - i1, j2 - j1)
            out[j1:j1 + n] = w[i1:i1 + n]
    return out


PURINE = set('AG')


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


TMPL_NAMES = ['base_id_w', 'bb_kept_w', 'n_sub_base', 'n_del_base', 'strong_kept', 'strong_lost', 'n_insert', 'n_changed_span', 'pair_state_w', 'transversion_w', 'len_diff']


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("table"); ap.add_argument("out")
    ap.add_argument("--seq_col", default="aptamer_rna"); ap.add_argument("--struct_col", default="structure"); ap.add_argument("--prot_col", default="protein")
    a = ap.parse_args()
    df = pd.read_csv(a.table); wt = pd.read_csv(os.path.join(HERE, "wild_types.csv")).set_index("protein")
    T = {}
    for p, r in wt.iterrows():
        cs, w = crystal_weights(os.path.join(HERE, "crystal", r.crystal_pdb))
        T[p] = (r.wt_site, r.wt_structure, map_to_wt(cs, w, r.wt_site))
    F = np.zeros((len(df), len(TMPL_NAMES)), np.float32)
    for i, (s, st, p) in enumerate(zip(df[a.seq_col], df[a.struct_col], df[a.prot_col])):
        w, wst, wm = T[p]
        F[i] = template_features(s.replace("T", "U"), st, w, wst, wm)
    out = pd.concat([df.reset_index(drop=True), pd.DataFrame(F, columns=["tmpl_" + n for n in TMPL_NAMES])], axis=1)
    out.to_csv(a.out, index=False); print("wrote", a.out, out.shape)


if __name__ == "__main__":
    main()

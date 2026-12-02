"""Structure parsing shared by every part of the pipeline (PDB complexes, RhoFold hairpins, protein dimers).

One node per residue / nucleotide.
  protein node : position = C-alpha, 4 orientation vectors (C-beta direction, N->C direction, C-alpha->C direction,
                 side-chain centroid offset / 5 A)
  RNA node     : position = C4', 4 orientation vectors (C4'->P, C4'->glycosidic N, base-plane normal,
                 base centroid offset from N / 5 A)
Only heavy atoms are used. The same code reads crystal structures and RhoFold models, so features have no
source-specific parts.
"""
from __future__ import annotations

import gemmi
import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_IDX = {a: i for i, a in enumerate(AA)}          # 20 = unknown
NT = "ACGU"
NT_IDX = {a: i for i, a in enumerate(NT)}          # 4 = unknown / modified
M_VEC = 4


def _unit(v, eps=1e-6):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(n > eps, v / np.maximum(n, eps), 0.0)


def _xyz(atom):
    p = atom.pos
    return np.array([p.x, p.y, p.z], dtype=np.float64)


def virtual_cb(n, ca, c):
    b = ca - n
    cc = c - ca
    a = np.cross(b, cc)
    return -0.58273431 * a + 0.56802827 * b - 0.54067466 * cc + ca


def one_letter(res: gemmi.Residue) -> str:
    info = gemmi.find_tabulated_residue(res.name)
    return info.one_letter_code.upper() if info is not None and info.one_letter_code != " " else "X"


def protein_nodes(residues):
    """residues: iterable of gemmi.Residue (one chain, already filtered to amino acids).
    returns dict(seq, pos[N,3], vec[N,4,3], resnum[N], atoms[M,3], atom_res[M])"""
    seq, pos, vec, resnum, atoms, atom_res = [], [], [], [], [], []
    for r in residues:
        ca, n, c = r.find_atom("CA", "*"), r.find_atom("N", "*"), r.find_atom("C", "*")
        if ca is None or n is None or c is None:
            continue
        ca_x, n_x, c_x = _xyz(ca), _xyz(n), _xyz(c)
        cb = r.find_atom("CB", "*")
        cb_x = _xyz(cb) if cb is not None else virtual_cb(n_x, ca_x, c_x)
        sc = [_xyz(a) for a in r if a.name not in ("N", "CA", "C", "O", "OXT") and a.element.name != "H"]
        sc_off = (np.mean(sc, axis=0) - ca_x) / 5.0 if sc else np.zeros(3)
        idx = len(pos)
        seq.append(one_letter(r))
        pos.append(ca_x)
        vec.append(np.stack([_unit(cb_x - ca_x), _unit(c_x - n_x), _unit(c_x - ca_x), sc_off]))
        resnum.append(r.seqid.num)
        for a in r:
            if a.element.name != "H":
                atoms.append(_xyz(a)); atom_res.append(idx)
    return dict(seq="".join(seq), pos=np.array(pos, np.float32).reshape(-1, 3), vec=np.array(vec, np.float32).reshape(-1, M_VEC, 3),
                resnum=np.array(resnum, np.int32), atoms=np.array(atoms, np.float32).reshape(-1, 3), atom_res=np.array(atom_res, np.int32))


BACKBONE_ATOMS = {"P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "O2'", "C1'", "O1P", "O2P", "OP3"}
_PURINE_RING = ("C4", "C8")      # bonded to N9
_PYRIMIDINE_RING = ("C2", "C6")  # bonded to N1


def rna_nodes(residues):
    seq, pos, vec, resnum, atoms, atom_res, atom_base = [], [], [], [], [], [], []
    for r in residues:
        c4 = r.find_atom("C4'", "*")
        if c4 is None:
            continue
        c4_x = _xyz(c4)
        base = one_letter(r)
        base = base if base in NT_IDX else "N"
        n_atom = r.find_atom("N9", "*") if base in "AG" else r.find_atom("N1", "*")
        if n_atom is None and base == "N":
            n_atom = r.find_atom("N9", "*") or r.find_atom("N1", "*")
        p = r.find_atom("P", "*")
        v_p = _unit(_xyz(p) - c4_x) if p is not None else np.zeros(3)
        v_n = np.zeros(3); normal = np.zeros(3); cen = np.zeros(3)
        if n_atom is not None:
            n_x = _xyz(n_atom)
            v_n = _unit(n_x - c4_x)
            ring = _PURINE_RING if n_atom.name == "N9" else _PYRIMIDINE_RING
            a1, a2 = r.find_atom(ring[0], "*"), r.find_atom(ring[1], "*")
            if a1 is not None and a2 is not None:
                normal = _unit(np.cross(_xyz(a1) - n_x, _xyz(a2) - n_x))
            names = [a for a in r if a.name not in ("P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "O2'", "C1'")
                     and a.element.name != "H"]
            if names:
                cen = (np.mean([_xyz(a) for a in names], axis=0) - n_x) / 5.0
        idx = len(pos)
        seq.append(base)
        pos.append(c4_x)
        vec.append(np.stack([v_p, v_n, normal, cen]))
        resnum.append(r.seqid.num)
        for a in r:
            if a.element.name != "H":
                atoms.append(_xyz(a)); atom_res.append(idx); atom_base.append(a.name not in BACKBONE_ATOMS)
    return dict(seq="".join(seq), pos=np.array(pos, np.float32).reshape(-1, 3), vec=np.array(vec, np.float32).reshape(-1, M_VEC, 3),
                resnum=np.array(resnum, np.int32), atoms=np.array(atoms, np.float32).reshape(-1, 3), atom_res=np.array(atom_res, np.int32),
                atom_base=np.array(atom_base, bool))


def min_dist_matrix(p_atoms, p_res, n_p, r_atoms, r_res, n_r, cutoff=6.0, cap=30.0):
    """minimum heavy-atom distance between every protein residue and nucleotide (cap where farther than cutoff)."""
    from scipy.spatial import cKDTree
    d = np.full((n_p, n_r), cap, np.float32)
    if len(p_atoms) == 0 or len(r_atoms) == 0:
        return d
    tp, tr = cKDTree(p_atoms), cKDTree(r_atoms)
    sp = tp.sparse_distance_matrix(tr, cutoff, output_type="ndarray")
    if len(sp) == 0:
        return d
    i, j, v = sp["i"], sp["j"], sp["v"].astype(np.float32)
    np.minimum.at(d, (p_res[i], r_res[j]), v)
    return d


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

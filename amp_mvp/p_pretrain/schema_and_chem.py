"""Unified building-block + crosslink-edge + free RDKit 2D/3D physical representation for peptides."""
from __future__ import annotations

import math
from typing import Any
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, Descriptors3D, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

CANONICAL_AA = "ACDEFGHIKLMNPQRSTVWY"
# Vocab: 0=PAD, 1=CLS, 2..21=canonical AA, 22=O(Orn), 23=B(DAB), 24=X/NCAA, 25=MASK
VOCAB: dict[str, int] = {"<PAD>": 0, "<CLS>": 1}
for idx, aa in enumerate(CANONICAL_AA, start=2):
    VOCAB[aa] = idx
VOCAB["O"] = 22
VOCAB["B"] = 23
VOCAB["X"] = 24
VOCAB["<MASK>"] = 25

# Standard free amino acid SMILES for building-block RDKit vectors
AA_SMILES: dict[str, str] = {
    "A": "C[C@H](N)C(=O)O",
    "C": "N[C@@H](CS)C(=O)O",
    "D": "N[C@@H](CC(=O)O)C(=O)O",
    "E": "N[C@@H](CCC(=O)O)C(=O)O",
    "F": "N[C@@H](Cc1ccccc1)C(=O)O",
    "G": "NCC(=O)O",
    "H": "N[C@@H](Cc1c[nH]cn1)C(=O)O",
    "I": "CC[C@H](C)[C@H](N)C(=O)O",
    "K": "NCCCC[C@H](N)C(=O)O",
    "L": "CC(C)C[C@H](N)C(=O)O",
    "M": "CSCC[C@H](N)C(=O)O",
    "N": "NC(=O)C[C@H](N)C(=O)O",
    "P": "O=C(O)[C@@H]1CCCN1",
    "Q": "NC(=O)CC[C@H](N)C(=O)O",
    "R": "N=C(N)NCCC[C@H](N)C(=O)O",
    "S": "N[C@@H](CO)C(=O)O",
    "T": "C[C@@H](O)[C@H](N)C(=O)O",
    "V": "CC(C)[C@H](N)C(=O)O",
    "W": "N[C@@H](Cc1c[nH]c2ccccc12)C(=O)O",
    "Y": "N[C@@H](Cc1ccc(O)cc1)C(=O)O",
    "O": "NCCC[C@H](N)C(=O)O",
    "B": "NCC[C@H](N)C(=O)O",
}

WIMLEY_WHITE_IF = {
    "A": 0.17, "C": -0.24, "D": 1.23, "E": 2.02, "F": -1.13,
    "G": 0.01, "H": 0.96, "I": -0.31, "K": 0.99, "L": -0.56,
    "M": -0.23, "N": 0.42, "P": 0.45, "Q": 0.58, "R": 0.81,
    "S": 0.13, "T": 0.14, "V": 0.07, "W": -1.85, "Y": -0.94,
    "O": 0.99, "B": 0.99, "X": 0.0,
}

EISENBERG = {
    "A": 0.62, "C": 0.29, "D": -0.90, "E": -0.74, "F": 1.19,
    "G": 0.48, "H": -0.40, "I": 1.38, "K": -1.50, "L": 1.06,
    "M": 0.64, "N": -0.78, "P": 0.12, "Q": -0.85, "R": -2.53,
    "S": -0.18, "T": -0.05, "V": 1.08, "W": 0.81, "Y": 0.26,
    "O": -1.50, "B": -1.50, "X": 0.0,
}

KYTE_DOOLITTLE = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8,
    "G": -0.4, "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8,
    "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5,
    "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
    "O": -3.9, "B": -3.9, "X": 0.0,
}

POS_PKA = {"K": 10.5, "R": 12.5, "H": 6.0, "O": 10.8, "B": 10.4}
NEG_PKA = {"D": 3.9, "E": 4.3, "C": 8.3, "Y": 10.1}

_MONOMER_CHEM_CACHE: dict[str, np.ndarray] = {}


def monomer_chem_vector(aa_symbol: str, monomer_smiles: str | None = None, is_nme: bool = False) -> np.ndarray:
    """Return 12-d deterministic chemistry/biophysical vector for a single residue building block."""
    aa_u = aa_symbol.upper() if aa_symbol else "X"
    key = f"{aa_u}|{monomer_smiles or ''}|{int(is_nme)}"
    if key in _MONOMER_CHEM_CACHE:
        return _MONOMER_CHEM_CACHE[key]

    sm = monomer_smiles or AA_SMILES.get(aa_u)
    mol = Chem.MolFromSmiles(sm) if sm else None
    if mol is not None:
        mw = Descriptors.MolWt(mol) / 200.0
        logp = Descriptors.MolLogP(mol)
        tpsa = rdMolDescriptors.CalcTPSA(mol) / 100.0
        hbd = float(rdMolDescriptors.CalcNumHBD(mol))
        hba = float(rdMolDescriptors.CalcNumHBA(mol))
        rot = float(rdMolDescriptors.CalcNumRotatableBonds(mol))
        arings = float(rdMolDescriptors.CalcNumAromaticRings(mol))
        rings = float(rdMolDescriptors.CalcNumRings(mol) > 0)
    else:
        mw, logp, tpsa, hbd, hba, rot, arings, rings = 0.65, 0.0, 0.6, 2.0, 2.0, 2.0, 0.0, 0.0

    # Sidechain pH 7.4 charge approximation
    if aa_u in POS_PKA:
        q74 = 1.0 / (1.0 + 10.0 ** (7.4 - POS_PKA[aa_u]))
    elif aa_u in NEG_PKA:
        q74 = -1.0 / (1.0 + 10.0 ** (NEG_PKA[aa_u] - 7.4))
    else:
        q74 = 0.0

    if is_nme:
        hbd = max(0.0, hbd - 1.0)
        logp += 0.35

    vec = np.array(
        [
            mw,
            logp,
            tpsa,
            hbd,
            hba,
            rot,
            arings,
            q74,
            WIMLEY_WHITE_IF.get(aa_u, 0.0),
            EISENBERG.get(aa_u, 0.0),
            KYTE_DOOLITTLE.get(aa_u, 0.0) / 4.5,
            rings,
        ],
        dtype=np.float32,
    )
    _MONOMER_CHEM_CACHE[key] = vec
    return vec


def net_charge_at_ph(
    seq_upper: str,
    ph: float,
    has_nterm_act: bool = False,
    has_cterm_amd: bool = False,
    n_dsb_bonds: int = 0,
    has_head_tail_cycle: bool = False,
) -> float:
    q = 0.0
    if not has_nterm_act and not has_head_tail_cycle:
        q += 1.0 / (1.0 + 10.0 ** (ph - 8.0))
    if not has_cterm_amd and not has_head_tail_cycle:
        q -= 1.0 / (1.0 + 10.0 ** (3.1 - ph))
    for aa, pka in POS_PKA.items():
        cnt = seq_upper.count(aa)
        if cnt:
            q += cnt / (1.0 + 10.0 ** (ph - pka))
    cys_free = max(0, seq_upper.count("C") - 2 * n_dsb_bonds)
    for aa, pka in NEG_PKA.items():
        cnt = cys_free if aa == "C" else seq_upper.count(aa)
        if cnt:
            q -= cnt / (1.0 + 10.0 ** (pka - ph))
    return float(q)


FREE_PHYS_NAMES = [
    "net_q_pH55",
    "net_q_pH74",
    "net_q_pH90",
    "MolLogP",
    "TPSA",
    "MolWt",
    "HBD",
    "HBA",
    "RotBonds",
    "FractionCSP3",
    "LabuteASA",
    "MolMR",
    "BertzCT",
    "Asphericity_3D",
    "RadiusOfGyration_3D",
    "PBF_3D",
]


def compute_free_physics_targets(
    seq_upper: str,
    smiles: str | None,
    has_nterm_act: bool = False,
    has_cterm_amd: bool = False,
    n_dsb_bonds: int = 0,
    has_head_tail_cycle: bool = False,
    compute_3d: bool = True,
    mol: Chem.Mol | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 16 free biophysical + RDKit 2D/3D target properties + 16-d observation mask."""
    vals = np.full(16, np.nan, dtype=np.float32)
    mask = np.zeros(16, dtype=bool)

    vals[0] = net_charge_at_ph(seq_upper, 5.5, has_nterm_act, has_cterm_amd, n_dsb_bonds, has_head_tail_cycle)
    vals[1] = net_charge_at_ph(seq_upper, 7.4, has_nterm_act, has_cterm_amd, n_dsb_bonds, has_head_tail_cycle)
    vals[2] = net_charge_at_ph(seq_upper, 9.0, has_nterm_act, has_cterm_amd, n_dsb_bonds, has_head_tail_cycle)
    mask[:3] = True

    if mol is None and smiles:
        mol = Chem.MolFromSmiles(smiles)
    if mol is not None:
        n_heavy = mol.GetNumHeavyAtoms()
        vals[3] = float(Descriptors.MolLogP(mol))
        vals[4] = float(rdMolDescriptors.CalcTPSA(mol))
        vals[5] = float(Descriptors.MolWt(mol))
        vals[6] = float(rdMolDescriptors.CalcNumHBD(mol))
        vals[7] = float(rdMolDescriptors.CalcNumHBA(mol))
        vals[8] = float(rdMolDescriptors.CalcNumRotatableBonds(mol))
        vals[9] = float(rdMolDescriptors.CalcFractionCSP3(mol))
        vals[10] = float(rdMolDescriptors.CalcLabuteASA(mol))
        vals[11] = float(Descriptors.MolMR(mol))
        mask[3:12] = np.isfinite(vals[3:12])

        if n_heavy <= 220:
            vals[12] = float(Descriptors.BertzCT(mol))
            mask[12] = np.isfinite(vals[12])

        if compute_3d and n_heavy <= 75:
            try:
                m3 = Chem.AddHs(mol)
                params = AllChem.ETKDGv3()
                params.randomSeed = 42
                params.useRandomCoords = True
                params.maxIterations = 20
                cid = AllChem.EmbedMolecule(m3, params)
                if cid >= 0:
                    vals[13] = float(Descriptors3D.Asphericity(m3))
                    vals[14] = float(Descriptors3D.RadiusOfGyration(m3))
                    vals[15] = float(rdMolDescriptors.CalcPBF(m3))
                    mask[13:16] = np.isfinite(vals[13:16])
            except Exception:
                pass

    return vals, mask


def dist_to_bucket(d: int) -> int:
    if d == 0:
        return 0
    if d == 1:
        return 1
    if d == 2:
        return 2
    if d == 3:
        return 3
    if d == 4:
        return 4
    if d <= 7:
        return 5
    if d <= 15:
        return 6
    return 7


def encode_building_blocks(
    residues: list[dict[str, Any]],
    bonds_1idx: list[tuple[int, int, str]],
    max_len: int = 100,
) -> dict[str, np.ndarray]:
    """Convert standardized residue blocks + 1-indexed bond edges into fixed graph-transformer tensors."""
    L_res = min(len(residues), max_len - 1)
    L = L_res + 1  # position 0 is <CLS>

    monomer_ids = np.zeros(max_len, dtype=np.int64)
    mod_flags = np.zeros((max_len, 5), dtype=np.float32)
    monomer_chem = np.zeros((max_len, 12), dtype=np.float32)
    pad_mask = np.zeros(max_len, dtype=bool)

    monomer_ids[0] = VOCAB["<CLS>"]
    pad_mask[0] = True

    bonded_pos = set()
    for s_i, d_i, _ in bonds_1idx:
        bonded_pos.add(s_i)
        bonded_pos.add(d_i)

    is_d_arr = np.zeros(max_len, dtype=np.int64)
    for idx_0 in range(L_res):
        r = residues[idx_0]
        pos = idx_0 + 1
        aa = (r.get("aa") or "X").upper()
        monomer_ids[pos] = VOCAB.get(aa, VOCAB["X"])
        is_d = 1 if r.get("is_d", False) else 0
        is_nme = 1 if r.get("is_nme", False) else 0
        n_act = 1 if (idx_0 == 0 and r.get("nterm_act", False)) else 0
        c_amd = 1 if (idx_0 == L_res - 1 and r.get("cterm_amd", False)) else 0
        has_b = 1 if pos in bonded_pos else 0

        mod_flags[pos] = [float(is_d), float(is_nme), float(n_act), float(c_amd), float(has_b)]
        monomer_chem[pos] = monomer_chem_vector(aa, r.get("monomer_smiles"), is_nme=bool(is_nme))
        pad_mask[pos] = True
        is_d_arr[pos] = 1 + is_d  # 1=L, 2=D

    dist_bucket = np.zeros((max_len, max_len), dtype=np.int64)
    bond_type = np.zeros((max_len, max_len), dtype=np.int64)
    chiral_pair = np.zeros((max_len, max_len), dtype=np.int64)

    # CLS-residue distance bucket = 8; valid residue-residue buckets = 0..7
    dist_bucket[0, 1:L] = 8
    dist_bucket[1:L, 0] = 8
    for i in range(1, L):
        for j in range(1, L):
            dist_bucket[i, j] = dist_to_bucket(abs(i - j))
            di, dj = is_d_arr[i], is_d_arr[j]
            if di == 1 and dj == 1:
                chiral_pair[i, j] = 1  # LL
            elif di == 2 and dj == 2:
                chiral_pair[i, j] = 2  # DD
            else:
                chiral_pair[i, j] = 3  # DL / LD flip

    bond_map = {"DSB": 1, "AMD": 2}
    for s_i, d_i, btype in bonds_1idx:
        if 1 <= s_i < L and 1 <= d_i < L:
            bt = bond_map.get(btype, 3)
            bond_type[s_i, d_i] = bt
            bond_type[d_i, s_i] = bt

    return {
        "monomer_ids": monomer_ids,
        "mod_flags": mod_flags,
        "monomer_chem": monomer_chem,
        "pad_mask": pad_mask,
        "dist_bucket": dist_bucket,
        "bond_type": bond_type,
        "chiral_pair": chiral_pair,
    }

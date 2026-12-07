"""P v2 building-block chemistry, explicit N/C terminal cap nodes, SMARTS ionization,
and 100%-coverage amphipathic 3D helical/sheet + per-residue structural targets.
"""
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, DataStructs, Descriptors, Descriptors3D, rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

CANONICAL_AA = "ACDEFGHIKLMNPQRSTVWY"

# Vocab v2 (29 tokens):
# 0=PAD, 1=CLS, 2..21=canonical AA, 22=O(Orn), 23=B(DAB), 24=X(other NCAA),
# 25=<CAP_N>, 26=<CAP_C>, 27=<LIPID>, 28=<MASK>
VOCAB_V2: dict[str, int] = {"<PAD>": 0, "<CLS>": 1}
for _idx, _aa in enumerate(CANONICAL_AA, start=2):
    VOCAB_V2[_aa] = _idx
VOCAB_V2["O"] = 22
VOCAB_V2["B"] = 23
VOCAB_V2["X"] = 24
VOCAB_V2["<CAP_N>"] = 25
VOCAB_V2["<CAP_C>"] = 26
VOCAB_V2["<LIPID>"] = 27
VOCAB_V2["<MASK>"] = 28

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

BOMAN_VALUES = {
    "A": 1.81, "C": 1.28, "D": -8.72, "E": -6.81, "F": 2.98,
    "G": 0.94, "H": -4.66, "I": 4.92, "K": -5.55, "L": 4.92,
    "M": 2.35, "N": -6.64, "P": 0.0, "Q": -5.54, "R": -14.92,
    "S": -3.40, "T": -2.57, "V": 4.04, "W": 2.33, "Y": -0.14,
    "O": -5.55, "B": -5.55, "X": 0.0,
}

HELIX_PROPENSITY = {
    "A": 1.42, "C": 0.70, "D": 1.01, "E": 1.51, "F": 1.13,
    "G": 0.57, "H": 1.00, "I": 1.08, "K": 1.16, "L": 1.21,
    "M": 1.45, "N": 0.67, "P": 0.57, "Q": 1.11, "R": 0.98,
    "S": 0.77, "T": 0.83, "V": 1.06, "W": 1.08, "Y": 0.69,
    "O": 1.16, "B": 1.16, "X": 1.00,
}

POS_PKA = {"K": 10.5, "R": 12.5, "H": 6.0, "O": 10.8, "B": 10.4}
NEG_PKA = {"D": 3.9, "E": 4.3, "C": 8.3, "Y": 10.1}

# Terminal cap taxonomy (12 clean discrete classes for MLM/classification + exact SMILES)
CAP_CLASSES = {
    "FREE_N": 0,
    "ACT": 1,
    "LIPID_SHORT": 2,   # C3..C7 acyl
    "LIPID_MED": 3,     # C8..C12 acyl
    "LIPID_LONG": 4,    # C13..C20 acyl
    "FORMYL": 5,
    "TAG_AROM": 6,      # FITC, dansyl, rhodamine, Fmoc, Cbz
    "FREE_C": 7,
    "AMD": 8,
    "ESTER_OR_ALC": 9,  # Ome, OtBu, NHCH2CH2OH
    "AMINE_MOD": 10,    # guanyl, diaminoethyl, N-alkylamide
    "OTHER_CAP": 11,
}

_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=32)

# Pre-compiled SMARTS for pH 7.4 sidechain/cap ionizable group estimation
_SMARTS_PATTERNS = {
    "guanidine": Chem.MolFromSmarts("[NX3;H2,H1][CX3](=[NX2])[NX3]"),
    "aliph_amine": Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(NC=O);!$(Nc);!$([N+]);!$(N=C);!$(NS=O)]"),
    "imidazole_n": Chem.MolFromSmarts("c1cnc[nH]1"),
    "quat_n": Chem.MolFromSmarts("[N+;X4]"),
    "carboxylic": Chem.MolFromSmarts("[CX3](=O)[OX2H1,OX1-]"),
    "sulf_phos": Chem.MolFromSmarts("[SX4,PX4](=O)(=O)[OX2H1,OX1-]"),
    "phenol_thiol": Chem.MolFromSmarts("[$([OX2H][c]),$([SX2H][CX4])]"),
    "halogen": Chem.MolFromSmarts("[F,Cl,Br,I]"),
    "amide_bond": Chem.MolFromSmarts("[CX3](=O)[NX3]"),
    "bb_alpha_aa": Chem.MolFromSmarts("[NX3;H2,H1][CX4][CX3](=O)[OX2H1,OX1-]"),
}
assert all(v is not None for v in _SMARTS_PATTERNS.values()), "Invalid SMARTS pattern in schema_and_chem_v2"

_MONOMER_CHEM_V2_CACHE: dict[str, np.ndarray] = {}
_Q74_SIDECHAIN_CACHE: dict[str, float] = {}


def _fatty_acyl_smiles(n_c: int) -> str:
    n_c = max(2, min(22, int(n_c)))
    # Methylamide form mirrors acyl attachment to N-terminus without fake carboxylic acid ionization
    return "C" * (n_c - 1) + "C(=O)NC"


def parse_terminal_cap(term_raw: Any, side: str = "N", explicit_smiles: str | None = None) -> dict[str, Any]:
    """Normalize arbitrary N/C terminal annotation into (tok_name, cap_class_id, smiles, q74_val)."""
    s_raw = "" if term_raw is None else str(term_raw).strip()
    s_low = s_raw.lower()
    # Replace SMILES attachment point [*] with methyl carbon (avoids fake COOH group on acyl caps)
    sm_clean = (explicit_smiles or "").replace("[*]", "C").replace("*", "C").strip() or None

    if side.upper() == "N":
        if s_low in ("", "none", "free", "h", "na", "nan", "not included yet", "no specific n-terminal", "nh3", "nh2"):
            return {"tok": "<CAP_N>", "cap_cls": CAP_CLASSES["FREE_N"], "smiles": "NC", "q74_val": 0.85, "is_free": True, "is_act": False, "is_lipid": False}
        if s_low in ("act", "acetyl", "acetylation", "ac", "ch3co", "ch3conh") or "acetyl" in s_low:
            return {"tok": "<CAP_N>", "cap_cls": CAP_CLASSES["ACT"], "smiles": sm_clean or "CC(=O)NC", "q74_val": 0.0, "is_free": False, "is_act": True, "is_lipid": False}
        if "formyl" in s_low or s_low == "for":
            return {"tok": "<CAP_N>", "cap_cls": CAP_CLASSES["FORMYL"], "smiles": sm_clean or "O=CNC", "q74_val": 0.0, "is_free": False, "is_act": False, "is_lipid": False}
        if s_low in ("gu", "guanyl", "guanidino"):
            return {"tok": "<CAP_N>", "cap_cls": CAP_CLASSES["AMINE_MOD"], "smiles": sm_clean or "NC(=N)NC", "q74_val": 1.0, "is_free": False, "is_act": False, "is_lipid": False}

        # Detect fatty acyl chains (C8, C12, C14, palmitate, myristoyl, octanoyl, heptanoyl, etc.)
        lipid_names = {
            "palmit": 16, "hexadecan": 16, "myrist": 14, "tetradecan": 14,
            "laur": 12, "dodecan": 12, "decan": 10, "capric": 10,
            "octan": 8, "capryl": 8, "heptan": 7, "hexan": 6, "pentan": 5, "butan": 4, "stear": 18,
        }
        n_carb = None
        for kw, nc in lipid_names.items():
            if kw in s_low:
                n_carb = nc
                break
        if n_carb is None:
            m = re.search(r"\b(?:c\s*(\d{1,2})|(\d{1,2})\s*c)\b", s_low)
            if m:
                val = int(m.group(1) or m.group(2))
                if 3 <= val <= 22:
                    n_carb = val
        if n_carb is not None:
            cls = CAP_CLASSES["LIPID_SHORT"] if n_carb <= 7 else (CAP_CLASSES["LIPID_MED"] if n_carb <= 12 else CAP_CLASSES["LIPID_LONG"])
            return {"tok": "<LIPID>", "cap_cls": cls, "smiles": sm_clean or _fatty_acyl_smiles(n_carb), "q74_val": 0.0, "is_free": False, "is_act": False, "is_lipid": True}

        if any(k in s_low for k in ("fitc", "fluor", "dansyl", "rhod", "fmoc", "cbz", "boc", "biotin")):
            return {"tok": "<CAP_N>", "cap_cls": CAP_CLASSES["TAG_AROM"], "smiles": sm_clean or "O=C(NC)c1ccccc1", "q74_val": 0.0, "is_free": False, "is_act": False, "is_lipid": False}
        if "amid" in s_low:
            return {"tok": "<CAP_N>", "cap_cls": CAP_CLASSES["OTHER_CAP"], "smiles": sm_clean or "CC(=O)NC", "q74_val": 0.0, "is_free": False, "is_act": False, "is_lipid": False}
        return {"tok": "<CAP_N>", "cap_cls": CAP_CLASSES["OTHER_CAP"], "smiles": sm_clean or "CC(=O)NC", "q74_val": 0.0, "is_free": False, "is_act": False, "is_lipid": False}

    # C-terminal side
    if s_low in ("", "none", "free", "oh", "-oh", "cooh", "carboxyl (coo-)", "carboxylic acid", "na", "nan"):
        return {"tok": "<CAP_C>", "cap_cls": CAP_CLASSES["FREE_C"], "smiles": "CC(=O)O", "q74_val": -0.99, "is_free": True, "is_amd": False}
    if s_low in ("amd", "amide", "amidation", "nh2", "-nh2") or "amida" in s_low:
        return {"tok": "<CAP_C>", "cap_cls": CAP_CLASSES["AMD"], "smiles": sm_clean or "CC(N)=O", "q74_val": 0.0, "is_free": False, "is_amd": True}
    if any(k in s_low for k in ("ome", "otbu", "ester", "nhch2ch2oh", "alcohol", "ol")):
        return {"tok": "<CAP_C>", "cap_cls": CAP_CLASSES["ESTER_OR_ALC"], "smiles": sm_clean or "CC(=O)NCCO", "q74_val": 0.0, "is_free": False, "is_amd": True}
    if "nh(ch2)" in s_low or "amine" in s_low:
        return {"tok": "<CAP_C>", "cap_cls": CAP_CLASSES["AMINE_MOD"], "smiles": sm_clean or "CC(=O)NCCN", "q74_val": 0.95, "is_free": False, "is_amd": True}
    if any(k in s_low for k in ("dansyl", "cbz", "myrist", "palmit")):
        return {"tok": "<CAP_C>", "cap_cls": CAP_CLASSES["TAG_AROM"], "smiles": sm_clean or "CC(=O)Nc1ccccc1", "q74_val": 0.0, "is_free": False, "is_amd": True}
    return {"tok": "<CAP_C>", "cap_cls": CAP_CLASSES["OTHER_CAP"], "smiles": sm_clean or "CC(=O)NC", "q74_val": 0.0, "is_free": False, "is_amd": True}


def estimate_sidechain_q74_from_smiles(smiles: str | None, aa_fallback: str = "X") -> float:
    """Estimate sidechain/monomer net formal charge at pH 7.4 via SMARTS protonation."""
    aa_u = (aa_fallback or "X").upper()
    if aa_u in POS_PKA and not smiles:
        return float(1.0 / (1.0 + 10.0 ** (7.4 - POS_PKA[aa_u])))
    if aa_u in NEG_PKA and not smiles:
        return float(-1.0 / (1.0 + 10.0 ** (NEG_PKA[aa_u] - 7.4)))
    if not smiles:
        return 0.0

    key = f"{aa_u}|{smiles}"
    if key in _Q74_SIDECHAIN_CACHE:
        return _Q74_SIDECHAIN_CACHE[key]

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 0.0

    # For an amino acid monomer SMILES containing its own alpha backbone NH2-CH-COOH,
    # baseline alpha-amino (+1) and alpha-carboxyl (-1) cancel out (net 0 backbone).
    n_guan = len(mol.GetSubstructMatches(_SMARTS_PATTERNS["guanidine"]))
    n_amin = len(mol.GetSubstructMatches(_SMARTS_PATTERNS["aliph_amine"]))
    n_imid = len(mol.GetSubstructMatches(_SMARTS_PATTERNS["imidazole_n"]))
    n_quat = len(mol.GetSubstructMatches(_SMARTS_PATTERNS["quat_n"]))
    n_carb = len(mol.GetSubstructMatches(_SMARTS_PATTERNS["carboxylic"]))
    n_sulp = len(mol.GetSubstructMatches(_SMARTS_PATTERNS["sulf_phos"]))
    n_phen = len(mol.GetSubstructMatches(_SMARTS_PATTERNS["phenol_thiol"]))

    has_bb_amine = bool(mol.HasSubstructMatch(_SMARTS_PATTERNS["bb_alpha_aa"]))
    extra_pos = n_guan * 0.999 + max(0, n_amin - (1 if has_bb_amine else 0)) * 0.998 + n_imid * 0.038 + n_quat * 1.0
    extra_neg = max(0, n_carb - (1 if has_bb_amine else 0)) * 0.999 + n_sulp * 1.0 + n_phen * 0.05
    q = float(extra_pos - extra_neg)
    _Q74_SIDECHAIN_CACHE[key] = q
    return q


def monomer_chem_vector_v2(
    aa_symbol: str,
    monomer_smiles: str | None = None,
    is_nme: bool = False,
    is_cap: bool = False,
    cap_q74_override: float | None = None,
) -> np.ndarray:
    """Return 48-d deterministic atom + SMARTS-protonation + Morgan fingerprint vector per building block."""
    aa_u = (aa_symbol or "X").upper()
    q_tag = "" if cap_q74_override is None else f"{cap_q74_override:.2f}"
    key = f"{aa_u}|{monomer_smiles or ''}|{int(is_nme)}|{int(is_cap)}|{q_tag}"
    if key in _MONOMER_CHEM_V2_CACHE:
        return _MONOMER_CHEM_V2_CACHE[key]

    sm = monomer_smiles or AA_SMILES.get(aa_u)
    mol = Chem.MolFromSmiles(sm) if sm else None
    if mol is not None:
        mw = Descriptors.MolWt(mol) / 200.0
        logp = Descriptors.MolLogP(mol)
        tpsa = rdMolDescriptors.CalcTPSA(mol) / 100.0
        hbd = float(rdMolDescriptors.CalcNumHBD(mol))
        hba = float(rdMolDescriptors.CalcNumHBA(mol))
        rot = float(rdMolDescriptors.CalcNumRotatableBonds(mol)) / 8.0
        arings = float(rdMolDescriptors.CalcNumAromaticRings(mol))
        rings = float(rdMolDescriptors.CalcNumRings(mol) > 0)
        csp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))
        heavy = float(mol.GetNumHeavyAtoms()) / 20.0
        n_hal = float(len(mol.GetSubstructMatches(_SMARTS_PATTERNS["halogen"])))
        fp = _MORGAN_GEN.GetFingerprintAsNumPy(mol).astype(np.float32) * 0.5
    else:
        mw, logp, tpsa, hbd, hba, rot, arings, rings, csp3, heavy, n_hal = (
            0.65, 0.0, 0.6, 2.0, 2.0, 0.25, 0.0, 0.0, 0.5, 0.5, 0.0,
        )
        fp = np.zeros(32, dtype=np.float32)

    if is_cap:
        q74 = float(cap_q74_override) if cap_q74_override is not None else estimate_sidechain_q74_from_smiles(sm, aa_fallback="X")
    elif monomer_smiles:
        q74 = estimate_sidechain_q74_from_smiles(monomer_smiles, aa_fallback=aa_u)
    elif aa_u in POS_PKA:
        q74 = 1.0 / (1.0 + 10.0 ** (7.4 - POS_PKA[aa_u]))
    elif aa_u in NEG_PKA:
        q74 = -1.0 / (1.0 + 10.0 ** (NEG_PKA[aa_u] - 7.4))
    else:
        q74 = 0.0

    if is_nme:
        hbd = max(0.0, hbd - 1.0)
        logp += 0.35

    ww = WIMLEY_WHITE_IF.get(aa_u, -0.5 * logp if monomer_smiles else 0.0)
    eis = EISENBERG.get(aa_u, 0.4 * logp if monomer_smiles else 0.0)
    kd = (KYTE_DOOLITTLE[aa_u] / 4.5) if aa_u in KYTE_DOOLITTLE else float(np.clip(logp / 4.0, -1.0, 1.0))

    head = np.array(
        [mw, logp, tpsa, hbd, hba, rot, arings, q74, ww, eis, kd, rings, csp3, heavy, n_hal, float(is_nme)],
        dtype=np.float32,
    )
    vec = np.concatenate([head, fp]).astype(np.float32)
    _MONOMER_CHEM_V2_CACHE[key] = vec
    return vec


def net_charge_at_ph_v2(
    residues: list[dict[str, Any]],
    ph: float,
    n_cap_info: dict[str, Any],
    c_cap_info: dict[str, Any],
    n_dsb_bonds: int = 0,
    has_head_tail_cycle: bool = False,
) -> float:
    q = 0.0
    if n_cap_info.get("is_free", True) and not has_head_tail_cycle:
        q += 1.0 / (1.0 + 10.0 ** (ph - 8.0))
    else:
        # e.g., guanyl/amine N-cap shift near neutral pH
        if n_cap_info.get("cap_cls") == CAP_CLASSES["AMINE_MOD"]:
            q += 1.0 / (1.0 + 10.0 ** (ph - 10.5))
    if c_cap_info.get("is_free", True) and not has_head_tail_cycle:
        q -= 1.0 / (1.0 + 10.0 ** (3.1 - ph))
    elif c_cap_info.get("cap_cls") == CAP_CLASSES["AMINE_MOD"]:
        q += 0.5 / (1.0 + 10.0 ** (ph - 9.5))

    cys_used = 2 * n_dsb_bonds
    for r in residues:
        aa = (r.get("aa") or "X").upper()
        msm = r.get("monomer_smiles")
        if aa == "C":
            if cys_used > 0:
                cys_used -= 1
                continue
            q -= 1.0 / (1.0 + 10.0 ** (8.3 - ph))
        elif aa in POS_PKA and not msm:
            q += 1.0 / (1.0 + 10.0 ** (ph - POS_PKA[aa]))
        elif aa in NEG_PKA and not msm:
            q -= 1.0 / (1.0 + 10.0 ** (NEG_PKA[aa] - ph))
        elif msm:
            # Estimate monomer ionizable group shift cleanly even for non-canonical residues
            q_sc = estimate_sidechain_q74_from_smiles(msm, aa_fallback=aa)
            if q_sc > 0.2:
                q += q_sc / (1.0 + 10.0 ** (ph - 10.4))
            elif q_sc < -0.2:
                q += q_sc / (1.0 + 10.0 ** (4.1 - ph))
    return float(q)


def compute_amphipathic_profiles(
    residues: list[dict[str, Any]],
    n_cap_info: dict[str, Any],
    c_cap_info: dict[str, Any],
    max_len: int = 104,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 16-d global + (max_len, 4) per-residue 3D helical/sheet/amphipathic/chiral targets in <0.2ms."""
    L_res = min(len(residues), max_len - 3)
    res_phys = np.zeros((max_len, 4), dtype=np.float32)

    if L_res == 0:
        return np.zeros(16, dtype=np.float32), res_phys

    h_eis = np.zeros(L_res, dtype=np.float32)
    q_arr = np.zeros(L_res, dtype=np.float32)
    is_d = np.zeros(L_res, dtype=np.float32)
    helix_p = np.zeros(L_res, dtype=np.float32)
    boman_arr = np.zeros(L_res, dtype=np.float32)
    aa_list = []

    for i in range(L_res):
        r = residues[i]
        aa = (r.get("aa") or "X").upper()
        aa_list.append(aa)
        msm = r.get("monomer_smiles")
        chem = monomer_chem_vector_v2(aa, msm, is_nme=bool(r.get("is_nme", False)))
        h_eis[i] = chem[9]    # Eisenberg scale (or logP proxy)
        q_arr[i] = chem[7]    # pH 7.4 sidechain charge
        is_d[i] = 1.0 if r.get("is_d", False) else 0.0
        helix_p[i] = HELIX_PROPENSITY.get(aa, 1.0) * (0.55 if is_d[i] > 0.5 else 1.0)
        boman_arr[i] = BOMAN_VALUES.get(aa, 0.0)

    # Terminal charges belong to N-term / C-term residues structurally for end-to-end polarity
    q_eff = q_arr.copy()
    if n_cap_info.get("is_free", True):
        q_eff[0] += 0.85
    if c_cap_info.get("is_free", True):
        q_eff[-1] -= 0.99

    def _window_moment(vals: np.ndarray, angle_deg: float, win: int = 11) -> np.ndarray:
        theta = math.radians(angle_deg)
        cos_v = vals * np.cos(theta * np.arange(L_res, dtype=np.float32))
        sin_v = vals * np.sin(theta * np.arange(L_res, dtype=np.float32))
        out = np.zeros(L_res, dtype=np.float32)
        hw = win // 2
        for idx in range(L_res):
            a = max(0, idx - hw)
            b = min(L_res, idx + hw + 1)
            w_len = b - a
            out[idx] = math.sqrt(float(cos_v[a:b].sum() ** 2 + sin_v[a:b].sum() ** 2)) / max(1, w_len)
        return out

    mu_100 = _window_moment(h_eis, 100.0, win=min(11, max(3, L_res)))
    mu_160 = _window_moment(h_eis, 160.0, win=min(9, max(3, L_res)))
    mu_120 = _window_moment(h_eis, 120.0, win=min(9, max(3, L_res)))

    # Amphipathic charge-vs-hydrophobic helical wheel vector opposition (100 deg):
    # Positive alignment (-dot(q_vec, h_vec)) means cationic face sits opposite hydrophobic face!
    th100 = math.radians(100.0) * np.arange(L_res, dtype=np.float32)
    hx, hy = float((h_eis * np.cos(th100)).sum()), float((h_eis * np.sin(th100)).sum())
    qx, qy = float((q_eff * np.cos(th100)).sum()), float((q_eff * np.sin(th100)).sum())
    amp_sep = -(hx * qx + hy * qy) / max(1.0, float(L_res))
    h_net_vec = math.sqrt(hx * hx + hy * hy) / max(1.0, float(L_res))

    mid = max(1, L_res // 2)
    q_n_minus_c = float(q_eff[:mid].mean() - q_eff[L_res - mid :].mean())
    h_n_minus_c = float(h_eis[:mid].mean() - h_eis[L_res - mid :].mean())
    q_center = float(q_eff[L_res // 4 : max(L_res // 4 + 1, 3 * L_res // 4)].mean())
    h_center = float(h_eis[L_res // 4 : max(L_res // 4 + 1, 3 * L_res // 4)].mean())

    # D-chirality positional helical disruption: D-AA in interior core disrupts helix far more than at termini
    pos_center_w = np.sin(math.pi * (np.arange(L_res, dtype=np.float32) + 0.5) / float(L_res))
    d_core_disrupt = float((is_d * pos_center_w).sum() / max(1.0, float(L_res)))
    ld_switches = float(np.sum(np.abs(np.diff(is_d))) / max(1, L_res - 1)) if L_res > 1 else 0.0

    # Local 5-mer window per-residue targets stored at shifted indices 2..L_res+1
    for i in range(L_res):
        a = max(0, i - 2)
        b = min(L_res, i + 3)
        res_phys[i + 2, 0] = mu_100[i]
        res_phys[i + 2, 1] = float(h_eis[a:b].mean())
        res_phys[i + 2, 2] = float(q_eff[a:b].mean())
        res_phys[i + 2, 3] = float(is_d[i] * pos_center_w[i] + (1.0 - helix_p[i] / 1.5))

    # Also encode cap positions 1 and L_res+2 cleanly
    res_phys[1, 2] = 0.85 if n_cap_info.get("is_free", True) else 0.0
    res_phys[1, 1] = 1.0 if n_cap_info.get("is_lipid", False) else 0.0
    res_phys[L_res + 2, 2] = -0.99 if c_cap_info.get("is_free", True) else 0.0

    # Protease site densities
    tryp_sites = sum(1 for i, aa in enumerate(aa_list[:-1]) if aa in ("K", "R") and is_d[i] < 0.5 and aa_list[i + 1] != "P")
    chym_sites = sum(1 for i, aa in enumerate(aa_list[:-1]) if aa in ("F", "W", "Y", "L") and is_d[i] < 0.5 and aa_list[i + 1] != "P")

    global_amph = np.array(
        [
            float(mu_100.mean()),
            float(mu_100.max()),
            float(mu_100.std()),
            float(mu_160.max()),
            float(mu_120.max()),
            float(amp_sep),
            float(h_net_vec),
            float(q_n_minus_c),
            float(h_n_minus_c),
            float(q_center),
            float(h_center),
            float(helix_p.mean()),
            float(d_core_disrupt),
            float(ld_switches),
            float(boman_arr.mean()),
            float(tryp_sites / max(1, L_res) + 0.5 * chym_sites / max(1, L_res)),
        ],
        dtype=np.float32,
    )
    return global_amph, res_phys


FREE_PHYS_V2_DIM = 32  # [0..2]: charges(3), [3..12]: RDKit2D(10), [13..15]: ETKDG3D(3), [16..31]: amphipathic(16)


def compute_free_physics_v2(
    residues: list[dict[str, Any]],
    smiles: str | None,
    n_cap_info: dict[str, Any],
    c_cap_info: dict[str, Any],
    n_dsb_bonds: int = 0,
    has_head_tail_cycle: bool = False,
    etkdg_max_heavy: int = 165,
    mol: Chem.Mol | None = None,
    max_len: int = 104,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute 32-d global targets + 32-d mask + (max_len, 4) per-residue 3D amphipathic targets."""
    vals = np.full(FREE_PHYS_V2_DIM, np.nan, dtype=np.float32)
    mask = np.zeros(FREE_PHYS_V2_DIM, dtype=bool)

    vals[0] = net_charge_at_ph_v2(residues, 5.5, n_cap_info, c_cap_info, n_dsb_bonds, has_head_tail_cycle)
    vals[1] = net_charge_at_ph_v2(residues, 7.4, n_cap_info, c_cap_info, n_dsb_bonds, has_head_tail_cycle)
    vals[2] = net_charge_at_ph_v2(residues, 9.0, n_cap_info, c_cap_info, n_dsb_bonds, has_head_tail_cycle)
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

        if n_heavy <= 260:
            vals[12] = float(Descriptors.BertzCT(mol))
            mask[12] = np.isfinite(vals[12])

        if etkdg_max_heavy > 0 and n_heavy <= etkdg_max_heavy:
            try:
                m3 = Chem.AddHs(mol)
                params = AllChem.ETKDGv3()
                params.randomSeed = 42
                params.useRandomCoords = True
                params.maxIterations = 12
                cid = AllChem.EmbedMolecule(m3, params)
                if cid >= 0:
                    vals[13] = float(Descriptors3D.Asphericity(m3))
                    vals[14] = float(Descriptors3D.RadiusOfGyration(m3))
                    vals[15] = float(rdMolDescriptors.CalcPBF(m3))
                    mask[13:16] = np.isfinite(vals[13:16])
            except Exception:
                pass

    amph, res_phys = compute_amphipathic_profiles(residues, n_cap_info, c_cap_info, max_len=max_len)
    vals[16:32] = amph
    mask[16:32] = np.isfinite(amph)
    return vals, mask, res_phys


def dist_to_bucket(d: int) -> int:
    if d == 0:
        return 0
    if d <= 4:
        return d
    if d <= 7:
        return 5
    if d <= 15:
        return 6
    return 7


def encode_building_blocks_v2(
    residues: list[dict[str, Any]],
    bonds_1idx: list[tuple[int, int, str]],
    n_cap_info: dict[str, Any],
    c_cap_info: dict[str, Any],
    max_len: int = 104,
) -> dict[str, np.ndarray]:
    """Encode peptide with explicit N-cap node at pos 1, residues at 2..L_res+1, C-cap node at L_res+2."""
    L_res = min(len(residues), max_len - 3)
    L_total = L_res + 3  # 0=<CLS>, 1=<CAP_N>/<LIPID>, 2..L_res+1=residues, L_res+2=<CAP_C>

    monomer_ids = np.zeros(max_len, dtype=np.int64)
    mod_flags = np.zeros((max_len, 6), dtype=np.float32)  # is_d, is_nme, is_ncap, is_ccap, has_bond, is_ncaa
    monomer_chem = np.zeros((max_len, 48), dtype=np.float32)
    pad_mask = np.zeros(max_len, dtype=bool)

    monomer_ids[0] = VOCAB_V2["<CLS>"]
    pad_mask[0] = True

    # Position 1: explicit N-terminal cap / lipid building block
    n_tok = n_cap_info["tok"]
    monomer_ids[1] = VOCAB_V2[n_tok]
    mod_flags[1] = [0.0, 0.0, 1.0, 0.0, 1.0 if n_cap_info.get("is_lipid") else 0.0, 0.0]
    monomer_chem[1] = monomer_chem_vector_v2(
        n_tok, n_cap_info.get("smiles"), is_cap=True, cap_q74_override=n_cap_info.get("q74_val"),
    )
    pad_mask[1] = True

    # Shift 1-indexed residue positions by +1 -> graph positions 2..L_res+1
    bonded_pos = set()
    shifted_bonds: list[tuple[int, int, str]] = []
    for s_i, d_i, btype in bonds_1idx:
        if 1 <= s_i <= L_res and 1 <= d_i <= L_res:
            sp, dp = s_i + 1, d_i + 1
            bonded_pos.add(sp)
            bonded_pos.add(dp)
            shifted_bonds.append((sp, dp, btype))

    is_d_arr = np.zeros(max_len, dtype=np.int64)
    for idx_0 in range(L_res):
        r = residues[idx_0]
        pos = idx_0 + 2
        aa = (r.get("aa") or "X").upper()
        monomer_ids[pos] = VOCAB_V2.get(aa, VOCAB_V2["X"])
        is_d = 1 if r.get("is_d", False) else 0
        is_nme = 1 if r.get("is_nme", False) else 0
        has_b = 1 if pos in bonded_pos else 0
        is_ncaa = 1 if (aa not in CANONICAL_AA or r.get("monomer_smiles") is not None) else 0
        mod_flags[pos] = [float(is_d), float(is_nme), 0.0, 0.0, float(has_b), float(is_ncaa)]
        monomer_chem[pos] = monomer_chem_vector_v2(aa, r.get("monomer_smiles"), is_nme=bool(is_nme), is_cap=False)
        pad_mask[pos] = True
        is_d_arr[pos] = 1 + is_d  # 1=L, 2=D

    # Position L_res+2: explicit C-terminal cap building block
    c_pos = L_res + 2
    monomer_ids[c_pos] = VOCAB_V2[c_cap_info["tok"]]
    mod_flags[c_pos] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    monomer_chem[c_pos] = monomer_chem_vector_v2(
        c_cap_info["tok"], c_cap_info.get("smiles"), is_cap=True, cap_q74_override=c_cap_info.get("q74_val"),
    )
    pad_mask[c_pos] = True

    dist_bucket = np.zeros((max_len, max_len), dtype=np.int64)
    bond_type = np.zeros((max_len, max_len), dtype=np.int64)
    chiral_pair = np.zeros((max_len, max_len), dtype=np.int64)

    dist_bucket[0, 1:L_total] = 8
    dist_bucket[1:L_total, 0] = 8
    for i in range(1, L_total):
        for j in range(1, L_total):
            dist_bucket[i, j] = dist_to_bucket(abs(i - j))
            di, dj = is_d_arr[i], is_d_arr[j]
            if di == 0 or dj == 0:
                chiral_pair[i, j] = 0  # involves terminal cap node
            elif di == 1 and dj == 1:
                chiral_pair[i, j] = 1  # LL
            elif di == 2 and dj == 2:
                chiral_pair[i, j] = 2  # DD
            else:
                chiral_pair[i, j] = 3  # DL / LD flip

    # Explicit covalent cap attachment edges + crosslinks
    bond_map = {"DSB": 1, "AMD": 2}
    if L_res >= 1:
        bond_type[1, 2] = 3
        bond_type[2, 1] = 3
        bond_type[L_res + 1, c_pos] = 3
        bond_type[c_pos, L_res + 1] = 3
    for s_p, d_p, btype in shifted_bonds:
        bt = bond_map.get(btype, 3)
        bond_type[s_p, d_p] = bt
        bond_type[d_p, s_p] = bt

    return {
        "monomer_ids": monomer_ids,
        "mod_flags": mod_flags,
        "monomer_chem": monomer_chem,
        "pad_mask": pad_mask,
        "dist_bucket": dist_bucket,
        "bond_type": bond_type,
        "chiral_pair": chiral_pair,
        "cap_ids": np.array([n_cap_info["cap_cls"], c_cap_info["cap_cls"]], dtype=np.int64),
        "n_res": np.int64(L_res),
    }

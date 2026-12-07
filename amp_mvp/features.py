"""First-principles biophysical, modification, and RDKit chemical-graph features for AMPs."""
from __future__ import annotations

import math
from typing import Iterable
import numpy as np

CANONICAL_AA = "ACDEFGHIKLMNPQRSTVWY"

# Eisenberg consensus normalized hydrophobicity scale (with O/B proxied like Lys)
EISENBERG = {
    "A": 0.62, "C": 0.29, "D": -0.90, "E": -0.74, "F": 1.19,
    "G": 0.48, "H": -0.40, "I": 1.38, "K": -1.50, "L": 1.06,
    "M": 0.64, "N": -0.78, "P": 0.12, "Q": -0.85, "R": -2.53,
    "S": -0.18, "T": -0.05, "V": 1.08, "W": 0.81, "Y": 0.26,
    "O": -1.50, "B": -1.50, "X": 0.0,
}

# Kyte-Doolittle hydropathy
KYTE_DOOLITTLE = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8,
    "G": -0.4, "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8,
    "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5,
    "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
    "O": -3.9, "B": -3.9, "X": 0.0,
}

# Wimley-White whole-residue interfacial partitioning free energy (kcal/mol; negative = favorable to interface)
WIMLEY_WHITE_IF = {
    "A": 0.17, "C": -0.24, "D": 1.23, "E": 2.02, "F": -1.13,
    "G": 0.01, "H": 0.96, "I": -0.31, "K": 0.99, "L": -0.56,
    "M": -0.23, "N": 0.42, "P": 0.45, "Q": 0.58, "R": 0.81,
    "S": 0.13, "T": 0.14, "V": 0.07, "W": -1.85, "Y": -0.94,
    "O": 0.99, "B": 0.99, "X": 0.0,
}

# Wimley-White octanol transfer free energy (kcal/mol; negative = favorable to hydrophobic core)
WIMLEY_WHITE_OCT = {
    "A": 0.50, "C": -0.02, "D": 3.64, "E": 3.63, "F": -1.71,
    "G": 1.15, "H": 2.33, "I": -1.12, "K": 2.80, "L": -1.25,
    "M": -0.67, "N": 0.85, "P": 0.14, "Q": 0.77, "R": 1.81,
    "S": 0.46, "T": 0.25, "V": -0.46, "W": -2.09, "Y": -0.71,
    "O": 2.80, "B": 2.80, "X": 0.0,
}

# Boman binding potential (kcal/mol)
BOMAN_SCALE = {
    "A": 1.81, "C": 1.28, "D": -8.72, "E": -6.81, "F": 2.98,
    "G": 0.94, "H": -4.66, "I": 4.92, "K": -5.55, "L": 4.92,
    "M": 2.35, "N": -6.64, "P": 0.0, "Q": -5.54, "R": -14.92,
    "S": -3.40, "T": -2.57, "V": 4.04, "W": 2.33, "Y": -0.14,
    "O": -5.55, "B": -5.55, "X": 0.0,
}

POS_PKA = {"K": 10.5, "R": 12.5, "H": 6.0, "O": 10.8, "B": 10.4}
NEG_PKA = {"D": 3.9, "E": 4.3, "C": 8.3, "Y": 10.1}


def _net_charge_at_ph(
    seq_upper: str,
    ph: float,
    has_nterm_act: bool,
    has_cterm_amd: bool,
    n_dsb_bonds: int,
    has_backbone_amd_bond: bool,
) -> float:
    # Approximate N/C termini accounting for acetylation, amidation, or head-to-tail amide cyclization
    charge = 0.0
    if not has_nterm_act and not has_backbone_amd_bond:
        charge += 1.0 / (1.0 + 10.0 ** (ph - 8.0))
    if not has_cterm_amd and not has_backbone_amd_bond:
        charge -= 1.0 / (1.0 + 10.0 ** (3.1 - ph))
    for aa, pka in POS_PKA.items():
        cnt = seq_upper.count(aa)
        if cnt:
            charge += cnt / (1.0 + 10.0 ** (ph - pka))
    # Disulfide bonds tie up 2 Cys thiols per bond
    cys_free = max(0, seq_upper.count("C") - 2 * n_dsb_bonds)
    for aa, pka in NEG_PKA.items():
        cnt = cys_free if aa == "C" else seq_upper.count(aa)
        if cnt:
            charge -= cnt / (1.0 + 10.0 ** (pka - ph))
    return float(charge)


def _isoelectric_point(
    seq_upper: str,
    has_nterm_act: bool,
    has_cterm_amd: bool,
    n_dsb_bonds: int,
    has_backbone_amd_bond: bool,
) -> float:
    lo, hi = 1.0, 14.0
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        q = _net_charge_at_ph(seq_upper, mid, has_nterm_act, has_cterm_amd, n_dsb_bonds, has_backbone_amd_bond)
        if q > 0:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def _hydrophobic_moment(values: list[float], angle_deg: float) -> float:
    if not values:
        return 0.0
    theta = math.radians(angle_deg)
    sin_sum = sum(v * math.sin(i * theta) for i, v in enumerate(values))
    cos_sum = sum(v * math.cos(i * theta) for i, v in enumerate(values))
    return float(math.hypot(sin_sum, cos_sum) / len(values))


def _max_window_moment(values: list[float], angle_deg: float, win: int = 9) -> float:
    if len(values) <= win:
        return _hydrophobic_moment(values, angle_deg)
    return float(max(_hydrophobic_moment(values[i:i + win], angle_deg) for i in range(len(values) - win + 1)))


def _max_window_mean(values: list[float], win: int) -> float:
    if not values:
        return 0.0
    if len(values) <= win:
        return float(sum(values) / len(values))
    return float(max(sum(values[i:i + win]) / win for i in range(len(values) - win + 1)))


def extract_sequence_physics(sample) -> tuple[np.ndarray, list[str]]:
    """Compute explicit sequence, terminal-modification, and pH-aware biophysical features."""
    raw_seq = sample.sequence
    seq = raw_seq.upper()
    n = max(1, len(seq))

    has_nterm_act = sample.nterminal == "ACT"
    has_cterm_amd = sample.cterminal == "AMD"
    bonds = getattr(sample, "bonds", []) or []
    n_dsb = sum(1 for b in bonds if b.bond_type == "DSB")
    n_amd_bond = sum(1 for b in bonds if b.bond_type == "AMD")
    has_head_tail_amd = any(
        b.bond_type == "AMD" and (min(b.src, b.dst) <= 1 and max(b.src, b.dst) >= n)
        for b in bonds
    )
    bond_span = (
        float(np.mean([abs(b.dst - b.src) / n for b in bonds])) if bonds else 0.0
    )

    n_d_aa = sum(1 for c in raw_seq if c.islower())
    q55 = _net_charge_at_ph(seq, 5.5, has_nterm_act, has_cterm_amd, n_dsb, has_head_tail_amd)
    q74 = _net_charge_at_ph(seq, 7.4, has_nterm_act, has_cterm_amd, n_dsb, has_head_tail_amd)
    q90 = _net_charge_at_ph(seq, 9.0, has_nterm_act, has_cterm_amd, n_dsb, has_head_tail_amd)
    pi = _isoelectric_point(seq, has_nterm_act, has_cterm_amd, n_dsb, has_head_tail_amd)

    eis = [EISENBERG.get(c, 0.0) for c in seq]
    kd = [KYTE_DOOLITTLE.get(c, 0.0) for c in seq]
    ww_if = [WIMLEY_WHITE_IF.get(c, 0.0) for c in seq]
    ww_oct = [WIMLEY_WHITE_OCT.get(c, 0.0) for c in seq]
    boman = [BOMAN_SCALE.get(c, 0.0) for c in seq]

    eis_mean = float(np.mean(eis))
    eis_std = float(np.std(eis))
    kd_mean = float(np.mean(kd))
    ww_if_mean = float(np.mean(ww_if))
    ww_if_sum = float(np.sum(ww_if))
    ww_oct_mean = float(np.mean(ww_oct))
    ww_oct_sum = float(np.sum(ww_oct))

    mu_alpha = _hydrophobic_moment(eis, 100.0)
    mu_alpha_w9 = _max_window_moment(eis, 100.0, 9)
    mu_beta = _hydrophobic_moment(eis, 160.0)
    mu_beta_w9 = _max_window_moment(eis, 160.0, 9)

    max_kd_w5 = _max_window_mean(kd, 5)
    max_kd_w7 = _max_window_mean(kd, 7)

    pos_res = [1.0 if c in "KRHOB" else 0.0 for c in seq]
    neg_res = [1.0 if c in "DE" else 0.0 for c in seq]
    pos_frac = float(np.mean(pos_res))
    neg_frac = float(np.mean(neg_res))
    max_pos_w5 = _max_window_mean(pos_res, 5)
    max_pos_w7 = _max_window_mean(pos_res, 7)

    n_k = seq.count("K") + seq.count("O") + seq.count("B")
    n_r = seq.count("R")
    arg_ratio = float(n_r / max(1, n_r + n_k))

    arom_frac = float(sum(seq.count(c) for c in "FWY") / n)
    trp_frac = float(seq.count("W") / n)
    phe_frac = float(seq.count("F") / n)
    kink_frac = float((seq.count("P") + seq.count("G")) / n)
    aliph_frac = float(sum(seq.count(c) for c in "AVIL") / n)
    polar_frac = float(sum(seq.count(c) for c in "STNQ") / n)
    aliphatic_idx = float(
        (seq.count("A") + 2.9 * seq.count("V") + 3.9 * (seq.count("I") + seq.count("L"))) * 100.0 / n
    )
    boman_idx = float(-np.mean(boman))

    # Shannon entropy of residue distribution
    counts = [seq.count(c) for c in set(seq)]
    probs = [cnt / n for cnt in counts]
    entropy = float(-sum(p * math.log2(p) for p in probs if p > 0))

    # N-half vs C-half asymmetry and hydrophobic/polar alternation
    half = max(1, n // 2)
    n_half_kd = float(np.mean(kd[:half]))
    c_half_kd = float(np.mean(kd[n - half:]))
    n_half_q = float(np.mean(pos_res[:half]) - np.mean(neg_res[:half]))
    c_half_q = float(np.mean(pos_res[n - half:]) - np.mean(neg_res[n - half:]))

    hydro_mask = [1 if v > 0 else 0 for v in kd]
    transitions = (
        sum(1 for i in range(n - 1) if hydro_mask[i] != hydro_mask[i + 1]) / max(1, n - 1)
    )

    q_dens = q74 / n
    charge_x_hydro = q_dens * kd_mean
    mu_x_charge = mu_alpha * q_dens

    feats = [
        float(n), math.log(n + 1.0),
        float(has_nterm_act), float(has_cterm_amd),
        float(len(bonds)), float(n_dsb), float(n_amd_bond), float(has_head_tail_amd), bond_span,
        n_d_aa / n, float(n_d_aa > 0),
        seq.count("O") / n, seq.count("B") / n, seq.count("X") / n,
        q55, q74, q90, q55 - q74, q_dens, abs(q74) / n, pi,
        pos_frac, neg_frac, arg_ratio,
        eis_mean, eis_std, kd_mean, ww_if_mean, ww_if_sum, ww_oct_mean, ww_oct_sum,
        mu_alpha, mu_alpha_w9, mu_beta, mu_beta_w9,
        max_kd_w5, max_kd_w7, max_pos_w5, max_pos_w7,
        arom_frac, trp_frac, phe_frac, kink_frac, aliph_frac, polar_frac,
        aliphatic_idx, boman_idx, entropy,
        n_half_kd - c_half_kd, n_half_q - c_half_q, float(transitions),
        charge_x_hydro, mu_x_charge,
    ]
    names = [
        "length", "log_length",
        "has_nterm_act", "has_cterm_amd",
        "n_bonds", "n_dsb", "n_amd_bond", "has_head_tail_amd", "bond_span",
        "frac_d_aa", "has_d_aa",
        "frac_orn", "frac_dab", "frac_x",
        "net_q_pH55", "net_q_pH74", "net_q_pH90", "q_delta_55_74", "q_density_74", "abs_q_density_74", "pI",
        "pos_frac", "neg_frac", "arg_cation_ratio",
        "eis_mean", "eis_std", "kd_mean", "ww_if_mean", "ww_if_sum", "ww_oct_mean", "ww_oct_sum",
        "muH_alpha", "muH_alpha_w9", "muH_beta", "muH_beta_w9",
        "max_kd_w5", "max_kd_w7", "max_pos_w5", "max_pos_w7",
        "arom_frac", "trp_frac", "phe_frac", "kink_pg_frac", "aliph_frac", "polar_frac",
        "aliphatic_idx", "boman_idx", "seq_entropy",
        "nc_kd_asym", "nc_charge_asym", "hydro_transitions",
        "charge_x_hydro", "muH_x_charge",
    ]
    for aa in CANONICAL_AA:
        feats.append(seq.count(aa) / n)
        names.append(f"frac_{aa}")
    return np.asarray(feats, dtype=np.float32), names


def extract_rdkit_features(smiles_list: Iterable[list[str]], fp_bits: int = 128) -> tuple[np.ndarray, list[str]]:
    """Compute RDKit physicochemical descriptors + compact Morgan fingerprint from SMILES."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdMolDescriptors, rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=fp_bits)
    desc_names = [
        "has_smiles", "MolWt", "MolLogP", "TPSA", "NumHDonors", "NumHAcceptors",
        "NumRotatableBonds", "FractionCSP3", "RingCount", "NumAromaticRings",
        "HeavyAtomCount", "FormalCharge", "BertzCT", "LabuteASA", "MolMR",
        "LogP_per_heavy", "TPSA_per_heavy", "HBD_per_heavy", "RotBonds_per_heavy",
    ]
    names = desc_names + [f"morgan_{i}" for i in range(fp_bits)]
    rows = []
    n_desc = len(desc_names) - 1

    for sm_list in smiles_list:
        mol = None
        if sm_list:
            for sm in sm_list:
                if sm:
                    mol = Chem.MolFromSmiles(sm)
                    if mol is not None:
                        break
        if mol is None:
            row = np.full(len(names), np.nan, dtype=np.float32)
            row[0] = 0.0
            rows.append(row)
            continue

        heavy = max(1, mol.GetNumHeavyAtoms())
        molwt = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        tpsa = rdMolDescriptors.CalcTPSA(mol)
        hbd = rdMolDescriptors.CalcNumHBD(mol)
        hba = rdMolDescriptors.CalcNumHBA(mol)
        rot = rdMolDescriptors.CalcNumRotatableBonds(mol)
        fcsp3 = rdMolDescriptors.CalcFractionCSP3(mol)
        rings = rdMolDescriptors.CalcNumRings(mol)
        arings = rdMolDescriptors.CalcNumAromaticRings(mol)
        fcharge = float(Chem.GetFormalCharge(mol))
        bertz = Descriptors.BertzCT(mol)
        lasa = rdMolDescriptors.CalcLabuteASA(mol)
        molmr = Descriptors.MolMR(mol)
        fp = gen.GetFingerprintAsNumPy(mol).astype(np.float32)

        desc = np.array([
            1.0, molwt, logp, tpsa, hbd, hba, rot, fcsp3, rings, arings,
            heavy, fcharge, bertz, lasa, molmr,
            logp / heavy, tpsa / heavy, hbd / heavy, rot / heavy,
        ], dtype=np.float32)
        assert len(desc) - 1 == n_desc
        rows.append(np.concatenate([desc, fp]))
    return np.vstack(rows), names

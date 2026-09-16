"""Shared geometric, numeric and residue-level constants.

Everything here is a physical or numerical constant with an explicit source.
Nothing in this module encodes a scoring weight.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable

# --------------------------------------------------------------------------
# Numerical helpers
# --------------------------------------------------------------------------


def clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return max(lower, min(upper, value))


def safe_ratio(numerator: float, denominator: float, default: float = 0.0) -> float:
    if denominator == 0:
        return default
    return numerator / denominator


def soft_index(energy_kt: float, midpoint_kt: float, slope_kt: float) -> float:
    """Map a signed energy in kT onto 0..1 with a logistic curve.

    ``energy_kt < 0`` means adsorption is favourable.
    """
    return 1.0 / (1.0 + math.exp((energy_kt - midpoint_kt) / max(1e-9, slope_kt)))


def kt_to_kjmol(temperature_c: float) -> float:
    """Thermal energy RT in kJ/mol at the given temperature."""
    gas_constant = 8.314462618e-3  # kJ / (mol K)
    return gas_constant * (temperature_c + 273.15)


# --------------------------------------------------------------------------
# Residue chemistry
# --------------------------------------------------------------------------

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")
AROMATIC = set("FWY")
# Apolar *aliphatic* side chains (Ala, Val, Leu, Ile, Met, Cys). Cys is included
# because a free thiol is apolar; when it is in a disulfide the accessible area
# is small and it contributes little.
#
# This set is deliberately disjoint from AROMATIC. The mechanism branch prices
# aliphatic contact and aromatic contact at different rates per square angstrom,
# so a residue appearing in both sets would be charged twice. Patches that need
# the full apolar set use APOLAR below.
HYDROPHOBIC = set("AVLIMC")
APOLAR = HYDROPHOBIC | AROMATIC
POLAR = set("STNQ")
BASIC = set("KRH")
ACIDIC = set("DE")
CHARGED = BASIC | ACIDIC
HBOND = set("NQSTHKRDEY")

KYTE_DOOLITTLE = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8,
    "G": -0.4, "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8,
    "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5,
    "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
}

RESIDUE_MASS = {
    "A": 71.0788, "R": 156.1875, "N": 114.1038, "D": 115.0886,
    "C": 103.1388, "E": 129.1155, "Q": 128.1307, "G": 57.0519,
    "H": 137.1411, "I": 113.1594, "L": 113.1594, "K": 128.1741,
    "M": 131.1926, "F": 147.1766, "P": 97.1167, "S": 87.0782,
    "T": 101.1051, "W": 186.2132, "Y": 163.1760, "V": 99.1326,
}

# Free-amino-acid pKa values used for a Henderson-Hasselbalch charge estimate.
# These are *model* values, not measured pKa values of a folded protein.
PKA_SIDE = {"D": 3.9, "E": 4.1, "C": 8.3, "Y": 10.1, "H": 6.0, "K": 10.5, "R": 12.5}
PKA_NTERM = 8.0
PKA_CTERM = 3.1

# Reference maximum solvent-accessible surface area per residue in a Gly-X-Gly
# tripeptide, in square angstroms. Source: Tien et al., PLoS ONE 8(11):e80635
# (2013), "Maximum allowed solvent accessibilities of residues in proteins".
MAX_ASA = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0,
    "E": 223.0, "Q": 225.0, "G": 104.0, "H": 224.0, "I": 197.0,
    "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0,
    "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0,
}

# Bondi/Standard van der Waals radii in angstroms, keyed by element symbol.
VDW_RADII = {
    "H": 1.20, "C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80,
    "P": 1.80, "SE": 1.90, "F": 1.47, "CL": 1.75, "BR": 1.85,
    "I": 1.98, "ZN": 1.39, "MG": 1.73, "CA": 1.94, "NA": 2.27, "K": 2.75,
}

# Element used to represent each residue when a coarse side-chain centre is
# needed. These are the terminal heavy atoms that carry the ionisable group.
CHARGE_BEARING = {"K": "NZ", "R": "CZ", "H": "NE2", "D": "CG", "E": "CD", "C": "SG", "Y": "OH"}

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "MSE": "M", "SEC": "C", "PYL": "K",
}


def valid_residues(sequence: str) -> str:
    """Strip non-standard characters so sequence statistics are well defined."""
    return "".join(aa for aa in sequence if aa in VALID_AA)


def fraction(sequence: str, residues: set[str]) -> float:
    seq = valid_residues(sequence)
    return sum(aa in residues for aa in seq) / len(seq) if seq else 0.0


def mean_hydropathy(sequence: str) -> float:
    seq = valid_residues(sequence)
    return sum(KYTE_DOOLITTLE[aa] for aa in seq) / len(seq) if seq else 0.0


def net_charge(sequence: str, ph: float = 7.0) -> float:
    """Whole-chain net charge from a Henderson-Hasselbalch estimate.

    This is the *sequence-level* charge. It is used for the peptide path and for
    continuity with V1; the structure path uses per-residue charges placed in 3D.
    """
    seq = valid_residues(sequence)
    if not seq:
        return 0.0
    counts = Counter(seq)
    positive = 1.0 / (1.0 + 10.0 ** (ph - PKA_NTERM))
    negative = 1.0 / (1.0 + 10.0 ** (PKA_CTERM - ph))
    for aa in ("H", "K", "R"):
        positive += counts[aa] / (1.0 + 10.0 ** (ph - PKA_SIDE[aa]))
    for aa in ("D", "E", "C", "Y"):
        negative += counts[aa] / (1.0 + 10.0 ** (PKA_SIDE[aa] - ph))
    return positive - negative


def theoretical_pi(sequence: str) -> float:
    low, high = 0.0, 14.0
    for _ in range(60):
        midpoint = (low + high) / 2.0
        if net_charge(sequence, midpoint) > 0:
            low = midpoint
        else:
            high = midpoint
    return (low + high) / 2.0


def hydrophobic_moment(sequence: str, angle_degrees: float = 100.0) -> float:
    """Eisenberg hydrophobic moment, normalised by length."""
    seq = valid_residues(sequence)
    if not seq:
        return 0.0
    angle = math.radians(angle_degrees)
    x = sum(KYTE_DOOLITTLE[aa] * math.cos(index * angle) for index, aa in enumerate(seq))
    y = sum(KYTE_DOOLITTLE[aa] * math.sin(index * angle) for index, aa in enumerate(seq))
    return math.sqrt(x * x + y * y) / (len(seq) * 4.5)


def residue_charge(residue: str, ph: float, is_n_terminal: bool = False, is_c_terminal: bool = False) -> float:
    """Fractional side-chain charge of one residue at the given pH."""
    charge = 0.0
    if residue in ("K", "R", "H"):
        charge += 1.0 / (1.0 + 10.0 ** (ph - PKA_SIDE[residue]))
    elif residue in ("D", "E", "C", "Y"):
        charge -= 1.0 / (1.0 + 10.0 ** (PKA_SIDE[residue] - ph))
    if is_n_terminal:
        charge += 1.0 / (1.0 + 10.0 ** (ph - PKA_NTERM))
    if is_c_terminal:
        charge -= 1.0 / (1.0 + 10.0 ** (PKA_CTERM - ph))
    return charge


def mean(values: Iterable[float], default: float = 0.0) -> float:
    items = list(values)
    return sum(items) / len(items) if items else default

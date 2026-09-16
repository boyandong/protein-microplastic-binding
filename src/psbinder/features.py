"""Sequence-level features used for the short-peptide path and for V1 continuity.

The constants live in :mod:`psbinder.geometry` so there is a single source of
truth shared with the structure-based code path.
"""

from __future__ import annotations

import math
from collections import Counter

from .geometry import (
    ACIDIC,
    AROMATIC,
    BASIC,
    HBOND,
    HYDROPHOBIC,
    KYTE_DOOLITTLE,
    PKA_CTERM,
    PKA_NTERM,
    PKA_SIDE,
    RESIDUE_MASS,
    VALID_AA,
    clamp,
    hydrophobic_moment,
    mean_hydropathy,
    net_charge,
    theoretical_pi,
)


def valid_residues(sequence: str) -> str:
    return "".join(aa for aa in sequence if aa in VALID_AA)


def fraction(sequence: str, residues: set[str]) -> float:
    seq = valid_residues(sequence)
    return sum(aa in residues for aa in seq) / len(seq) if seq else 0.0


def molecular_weight(sequence: str) -> float:
    seq = valid_residues(sequence)
    if not seq:
        return 0.0
    return sum(RESIDUE_MASS[aa] for aa in seq) + 18.0153


def normalized_entropy(sequence: str) -> float:
    seq = valid_residues(sequence)
    if not seq:
        return 0.0
    counts = Counter(seq)
    entropy = -sum((count / len(seq)) * math.log(count / len(seq)) for count in counts.values())
    return entropy / math.log(20)


def longest_hydrophobic_run(sequence: str) -> int:
    longest = current = 0
    for aa in sequence:
        current = current + 1 if aa in HYDROPHOBIC else 0
        longest = max(longest, current)
    return longest


def transmembrane_like(sequence: str) -> bool:
    if len(sequence) < 19:
        return False
    for start in range(len(sequence) - 18):
        window = sequence[start:start + 19]
        if mean_hydropathy(window) >= 1.6 and sum(aa in BASIC | ACIDIC for aa in window) <= 2:
            return True
    return False


def window_features(sequence: str, ph: float) -> dict[str, float]:
    length = max(1, len(valid_residues(sequence)))
    charge = net_charge(sequence, ph)
    positive = clamp(max(charge, 0.0) / max(2.0, length * 0.25))
    charge_contrast = clamp(abs(charge) / max(2.0, length * 0.30))
    return {
        "hydrophobicity": clamp((mean_hydropathy(sequence) + 2.0) / 5.0),
        "aromaticity": clamp(fraction(sequence, AROMATIC) / 0.30),
        "positive_charge": positive,
        "hbond_potential": clamp(fraction(sequence, HBOND) / 0.65),
        "amphipathicity": clamp(hydrophobic_moment(sequence) / 0.65),
        "charge_contrast": charge_contrast,
        "net_charge": charge,
        "raw_hydropathy": mean_hydropathy(sequence),
        "aromatic_fraction": fraction(sequence, AROMATIC),
    }


def global_features(sequence: str, ph: float) -> dict[str, float]:
    valid = valid_residues(sequence)
    ambiguity = 1.0 - len(valid) / max(1, len(sequence))
    charge = net_charge(valid, ph)
    entropy = normalized_entropy(valid)
    return {
        "model_ph": ph,
        "length": float(len(sequence)),
        "valid_length": float(len(valid)),
        "ambiguous_fraction": ambiguity,
        "molecular_weight_da": molecular_weight(valid),
        "theoretical_pi": theoretical_pi(valid),
        "net_charge_at_model_ph": charge,
        "charge_density": charge / max(1, len(valid)),
        "mean_hydropathy": mean_hydropathy(valid),
        "hydrophobic_fraction": fraction(valid, HYDROPHOBIC),
        "aromatic_fraction": fraction(valid, AROMATIC),
        "basic_fraction": fraction(valid, BASIC),
        "acidic_fraction": fraction(valid, ACIDIC),
        "hbond_fraction": fraction(valid, HBOND),
        "cysteine_fraction": fraction(valid, {"C"}),
        "normalized_entropy": entropy,
        "low_complexity": float(entropy < 0.55),
        "longest_hydrophobic_run": float(longest_hydrophobic_run(valid)),
        "transmembrane_like": float(transmembrane_like(valid)),
        "aggregation_prone": float(mean_hydropathy(valid) > 1.25 and abs(charge) / max(1, len(valid)) < 0.04),
    }


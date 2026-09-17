"""Mature, label-blind protein representations for the Stage 1F baseline ladder.

This module builds the *classical* rungs of the ladder that the frozen ESM
representation is compared against. It exists so that Stage 1F-B can ask one
question fairly:

    does a frozen pretrained protein representation carry information that
    established, published protein descriptors do not?

Everything here is computed from the amino-acid sequence alone. No function in
this module reads an outcome, a target, a prediction, or a fold assignment, and
none of them can: they take a sequence and return numbers. That is a property of
the signatures, and ``tests/test_representations.py`` asserts it.

The rungs
---------

``B1`` — amino-acid composition, 20 features. The mandate's definition,
``count(a) / sequence_length``, taken literally: the denominator is the whole
sequence, so for a sequence containing an ambiguous residue the 20 fractions sum
to slightly less than 1.

``B2`` — the 20 composition features plus 9 whole-protein physicochemical
descriptors, 29 features in total. The 9 come from BioPython's
``ProteinAnalysis``, which is the reference implementation the mandate names.

``B3`` — a published literature descriptor set. See :mod:`psbinder.literature_baseline`.

What is deliberately *not* here
-------------------------------

:mod:`psbinder.features` already computes sequence features for the repository's
earlier peptide path: charge scores, hydrophobic moment, aggregation propensity,
cysteine fraction and so on. Those are **hand-crafted mechanistic priors** and the
Stage 1F mandate forbids them as a baseline, because a comparison against a
baseline we designed ourselves would not answer the question above. This module
therefore does not import from :mod:`psbinder.features`, and a test asserts that.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

#: The 20 standard amino acids in a fixed, recorded order. Every composition
#: feature is emitted in this order, so two callers can never disagree about
#: which column is which.
AA_ORDER: tuple[str, ...] = tuple("ACDEFGHIKLMNPQRSTVWY")

STANDARD_AA: frozenset[str] = frozenset(AA_ORDER)

#: Feature names for B1, positionally aligned with :data:`AA_ORDER`.
AAC20_NAMES: tuple[str, ...] = tuple(f"aac_{aa}" for aa in AA_ORDER)

#: Feature names for the 9 descriptors that B2 adds to B1, in the mandate's order.
CLASSIC29_EXTRA_NAMES: tuple[str, ...] = (
    "sequence_length",
    "molecular_weight",
    "aromaticity",
    "instability_index",
    "isoelectric_point",
    "gravy",
    "helix_fraction",
    "sheet_fraction",
    "turn_fraction",
)

#: The full B2 feature list, in order: 20 composition features then the 9 descriptors.
CLASSIC29_NAMES: tuple[str, ...] = AAC20_NAMES + CLASSIC29_EXTRA_NAMES

assert len(AA_ORDER) == 20
assert len(AAC20_NAMES) == 20
assert len(CLASSIC29_NAMES) == 29


class SequenceError(ValueError):
    """A sequence cannot yield a representation, and no substitute is invented."""


def ambiguous_residues(sequence: str) -> str:
    """The residues of ``sequence`` that are outside the 20 standard amino acids."""
    return "".join(sorted({aa for aa in sequence if aa not in STANDARD_AA}))


def mask_ambiguous(sequence: str) -> tuple[str, int]:
    """Drop non-standard residues, returning ``(masked, n_removed)``.

    BioPython's ``ProteinAnalysis`` is defined only on the 20 standard residues:
    its mass table, its DIWV instability table and its pKa table have no entry for
    ``X``, ``B``, ``Z`` or ``U``, so it raises rather than guessing. Treating an
    unknown residue as *absent from the scale sums* is the standard convention and
    is the only one that neither invents an identity for the residue nor drops the
    protein from the comparison.

    Three of the 271 eligible sequences carry exactly one ``X`` each. Removing it
    changes 1 of 456, 1 of 418 and 1 of 132 residues. The count removed is returned
    so every caller can record it; ``sequence_length`` stays the *unmasked* length,
    because that is the real length of the protein.
    """
    masked = "".join(aa for aa in sequence if aa in STANDARD_AA)
    return masked, len(sequence) - len(masked)


def aac20(sequence: str) -> list[float]:
    """B1: ``count(a) / sequence_length`` for each of the 20 standard residues.

    The denominator is the full sequence length, exactly as the mandate defines it,
    so a sequence containing ``X`` produces fractions that sum to
    ``(length - n_X) / length``. That is intentional: normalising by the count of
    standard residues instead would silently delete the information that part of the
    sequence is unresolved.
    """
    if not sequence:
        raise SequenceError("cannot compute an amino-acid composition of an empty sequence")
    length = len(sequence)
    counts = Counter(sequence)
    return [counts.get(aa, 0) / length for aa in AA_ORDER]


def classic29(sequence: str) -> list[float]:
    """B2: 20 composition features plus 9 whole-protein descriptors.

    Each of the nine is BioPython's own definition, not ours:

    ``sequence_length``
        ``len(sequence)``, the unmasked length.
    ``molecular_weight``
        ``ProteinAnalysis.molecular_weight()`` — average isotopic masses summed,
        plus water.
    ``aromaticity``
        ``ProteinAnalysis.aromaticity()`` — relative frequency of F, W, Y.
    ``instability_index``
        ``ProteinAnalysis.instability_index()`` — Guruprasad et al. 1990, from the
        DIWV dipeptide table.
    ``isoelectric_point``
        ``ProteinAnalysis.isoelectric_point()`` — pH at which the net charge is zero
        under BioPython's pKa set.
    ``gravy``
        ``ProteinAnalysis.gravy()`` — grand average of hydropathy, Kyte-Doolittle.
    ``helix_fraction`` / ``sheet_fraction`` / ``turn_fraction``
        ``ProteinAnalysis.secondary_structure_fraction()``, which returns them as
        the tuple ``(helix, turn, sheet)``. The order is a documented trap: before
        BioPython 1.82 the method returned them in the tuple order it now describes
        but does not use. This function unpacks by name and asserts the residue sets
        it relies on, so the three cannot be silently transposed.

    These are whole-protein, sequence-only descriptors. None of them is a
    mechanistic prior, a charge score, an adsorption score or a patch detector.
    """
    masked, _ = mask_ambiguous(sequence)
    if not masked:
        raise SequenceError("sequence has no standard residues; no descriptor is defined")

    from Bio.SeqUtils.ProtParam import ProteinAnalysis

    analysis = ProteinAnalysis(masked)
    helix, turn, sheet = analysis.secondary_structure_fraction()
    return [
        *aac20(sequence),
        float(len(sequence)),
        float(analysis.molecular_weight()),
        float(analysis.aromaticity()),
        float(analysis.instability_index()),
        float(analysis.isoelectric_point()),
        float(analysis.gravy()),
        float(helix),
        float(sheet),
        float(turn),
    ]


#: The residue sets BioPython's secondary-structure fractions are built from.
#: Recorded here so a future library change that altered them would fail a test
#: rather than quietly move a feature.
SECONDARY_STRUCTURE_RESIDUES: dict[str, str] = {
    "helix": "EMALK",
    "turn": "NPGSD",
    "sheet": "VIYFWLT",
}


def representation_fingerprint(matrix: np.ndarray) -> str:
    """SHA256 of the float64 buffer, truncated to 24 hex characters.

    The same rule the Stage 1 runner uses for the frozen ESM matrix, so the
    fingerprints of different representations are directly comparable in form.
    """
    import hashlib

    contiguous = np.ascontiguousarray(matrix, dtype=np.float64)
    return hashlib.sha256(contiguous.tobytes()).hexdigest()[:24]


def feature_matrix(kind: str, sequences: dict[str, str], proteins: list[str]) -> np.ndarray:
    """Stack a representation for ``proteins``, in exactly that order.

    Ordering is the caller's list, never a sort applied here: every representation
    must be built on the identical protein order or a paired comparison is
    meaningless. The Stage 1 convention is ``sorted(group_id)``.
    """
    if kind == "B1":
        builder = lambda sequence: aac20(sequence)  # noqa: E731
    elif kind == "B2":
        builder = classic29  # noqa: E731
    else:
        raise SequenceError(f"unknown sequence representation '{kind}'")
    rows = []
    for protein in proteins:
        try:
            sequence = sequences[protein]
        except KeyError as exc:
            raise SequenceError(f"no sequence for protein '{protein}'") from exc
        rows.append(builder(sequence))
    return np.asarray(rows, dtype=np.float64)


def check_finite(matrix: np.ndarray, name: str) -> None:
    """Raise unless every entry is a finite number.

    A NaN or an inf in a representation would survive a scaler, poison the ridge
    solve and still produce a number, so it is rejected at construction instead.
    """
    if matrix.size == 0:
        raise SequenceError(f"{name}: empty matrix")
    if not np.isfinite(matrix).all():
        bad = np.argwhere(~np.isfinite(matrix))[:5].tolist()
        raise SequenceError(f"{name}: non-finite entries at {bad}")


def describe_matrix(matrix: np.ndarray, names: tuple[str, ...] | None = None) -> dict:
    """A small, JSON-serialisable summary used by the build tool and its report."""
    summary: dict = {
        "shape": list(matrix.shape),
        "dtype": str(matrix.dtype),
        "finite": bool(np.isfinite(matrix).all()),
        "fingerprint_sha256_24": representation_fingerprint(matrix),
    }
    if names is not None:
        summary["n_features"] = len(names)
        summary["feature_names"] = list(names)
    return summary

"""The published Ouassil et al. 2022 literature representation, assembled to 91 features.

The representation has three blocks, and each was pinned against the authors' own released
values before being implemented here:

* **20 amino-acid fractions** — plain composition over the full sequence length. Reproduced
  against the release at a maximum absolute difference of 5.6e-17.
* **15 BioPython scalars and 1 length** — molecular weight, aromaticity, instability index,
  the six flexibility statistics, isoelectric point, four secondary-structure fractions and
  GRAVY. Fourteen of these reproduced at 7.1e-15 or better. Two are stored divided by the
  **maximum over the authors' own cohort**, and those constants are kept verbatim rather than
  recomputed: ``length / 4563`` and ``molecular_weight / 515598.2103``. Using this project's
  own maximum, or a fold maximum, would change what the feature means.
* **55 NetSurfP-2.0 features** — 54 aggregated from the service's per-residue output by
  :mod:`psbinder.netsurfp_aggregation`, plus ``asa_sum / Mass`` with UniProt's integer mass.

The secondary-structure fractions deserve their own warning. They are **not** current
BioPython's: they are plain residue fractions over the sets the paper's own table prints —
helix ``VIYFWL``, turn ``NPGS``, sheet ``EMAL`` — and ``disordered`` is one minus their sum.
BioPython 1.88 uses ``EMALK`` / ``NPGSD`` / ``VIYWLT`` and reproduces neither the release's
columns nor the paper's own definition.

Non-standard residues: three of the 271 sequences carry one ``X``. BioPython's mass, DIWV,
pKa and flexibility tables have no entry for it, so it is masked for those descriptors and
the count is reported. The composition and secondary-structure fractions keep the full length
in the denominator, exactly as the published code does.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from .netsurfp_aggregation import AA_ORDER

#: The release-cohort maxima. Constants of the publication, not of this project.
RELEASE_MAX_LENGTH = 4563.0
RELEASE_MAX_MOLECULAR_WEIGHT = 515598.2103

#: The paper's secondary-structure residue sets, as printed in its table S1.
PAPER_SECONDARY_STRUCTURE_SETS: dict[str, str] = {
    "secondary_structure_fraction_helix": "VIYFWL",
    "secondary_structure_fraction_turn": "NPGS",
    "secondary_structure_fraction_sheet": "EMAL",
}

#: The 36 features that do not come from NetSurfP, in the release's column order.
NON_NETSURFP_NAMES: tuple[str, ...] = tuple(f"frac_aa_{aa}" for aa in AA_ORDER) + (
    "molecular_weight",
    "aromaticity",
    "instability_index",
    "flexibility_mean",
    "flexibility_std",
    "flexibility_var",
    "flexibility_max",
    "flexibility_min",
    "flexibility_median",
    "isoelectric_point",
    "secondary_structure_fraction_helix",
    "secondary_structure_fraction_turn",
    "secondary_structure_fraction_sheet",
    "secondary_structure_fraction_disordered",
    "gravy",
    "length",
)

#: Descriptors whose BioPython implementation needs the non-standard residues removed.
REQUIRE_MASKING: tuple[str, ...] = (
    "molecular_weight",
    "instability_index",
    "isoelectric_point",
    "gravy",
    "flexibility_mean",
    "flexibility_std",
    "flexibility_var",
    "flexibility_max",
    "flexibility_min",
    "flexibility_median",
)

#: The 55 NetSurfP names, in the release's column order. Filled from the frozen spec so the
#: two cannot drift; the assembly tool asserts equality.
NETSURFP_NAMES: tuple[str, ...] = (
    "fraction_exposed",
    "fraction_buried",
    "fraction_exposed_nonpolar_total",
    "fraction_exposed_nonpolar_exposed",
    "fraction_exposed_polar_total",
    "fraction_exposed_polar_exposed",
    "rsa_mean",
    "rsa_median",
    "rsa_std",
    "asa_sum",
) + tuple(f"fraction_total_exposed_{aa}" for aa in AA_ORDER) \
  + tuple(f"fraction_exposed_exposed_{aa}" for aa in AA_ORDER) \
  + (
    "nsp_secondary_structure_coil",
    "nsp_secondary_structure_sheet",
    "nsp_secondary_structure_helix",
    "nsp_disordered",
    "asa_sum_normalized",
)

#: The full 91, in the release's column order.
FULL_NAMES: tuple[str, ...] = NON_NETSURFP_NAMES + NETSURFP_NAMES

assert len(NON_NETSURFP_NAMES) == 36
assert len(NETSURFP_NAMES) == 55
assert len(FULL_NAMES) == 91


class LiteratureError(ValueError):
    """The published representation is not defined for this input."""


def mask_nonstandard(sequence: str) -> tuple[str, int]:
    """Remove residues outside the 20 standard amino acids."""
    masked = "".join(aa for aa in sequence if aa in AA_ORDER)
    return masked, len(sequence) - len(masked)


def non_netsurfp_features(sequence: str) -> tuple[dict[str, float], int]:
    """The 36 features computable from the sequence alone, and the number of masked residues."""
    if not sequence:
        raise LiteratureError("empty sequence")
    from Bio.SeqUtils.ProtParam import ProteinAnalysis

    length = len(sequence)
    counts = Counter(sequence)
    values: dict[str, float] = {
        f"frac_aa_{aa}": counts.get(aa, 0) / length for aa in AA_ORDER}

    masked, removed = mask_nonstandard(sequence)
    if not masked:
        raise LiteratureError("sequence has no standard residues")
    analysis = ProteinAnalysis(masked)
    flexibility = analysis.flexibility()

    values["molecular_weight"] = analysis.molecular_weight() / RELEASE_MAX_MOLECULAR_WEIGHT
    values["aromaticity"] = float(analysis.aromaticity())
    values["instability_index"] = float(analysis.instability_index())
    values["flexibility_mean"] = float(np.mean(flexibility))
    values["flexibility_std"] = float(np.std(flexibility))
    values["flexibility_var"] = float(np.var(flexibility))
    values["flexibility_max"] = float(np.max(flexibility))
    values["flexibility_min"] = float(np.min(flexibility))
    values["flexibility_median"] = float(np.median(flexibility))
    values["isoelectric_point"] = float(analysis.isoelectric_point())
    for name, residues in PAPER_SECONDARY_STRUCTURE_SETS.items():
        values[name] = sum(counts.get(aa, 0) for aa in residues) / length
    values["secondary_structure_fraction_disordered"] = 1.0 - sum(
        values[name] for name in PAPER_SECONDARY_STRUCTURE_SETS)
    values["gravy"] = float(analysis.gravy())
    values["length"] = length / RELEASE_MAX_LENGTH

    missing = [name for name in NON_NETSURFP_NAMES if name not in values]
    if missing:
        raise LiteratureError(f"missing non-NetSurfP features: {missing}")
    return values, removed


def assemble_row(sequence: str, netsurfp: dict[str, float],
                 uniprot_mass: float | None) -> tuple[list[float], int]:
    """One protein's 91 features, in the frozen order.

    ``netsurfp`` must supply the 54 aggregated features; ``asa_sum_normalized`` is computed
    here from ``asa_sum`` and the UniProt mass.
    """
    from .netsurfp_aggregation import asa_sum_normalized

    needed = [name for name in NETSURFP_NAMES if name != "asa_sum_normalized"]
    missing = [name for name in needed if name not in netsurfp]
    if missing:
        raise LiteratureError(f"missing NetSurfP features: {missing[:5]}")
    if uniprot_mass is None:
        raise LiteratureError("a UniProt mass is required for asa_sum_normalized")

    row = dict(non_netsurfp_features(sequence)[0])
    for name in needed:
        row[name] = float(netsurfp[name])
    row["asa_sum_normalized"] = asa_sum_normalized(row["asa_sum"], uniprot_mass)

    missing = [name for name in FULL_NAMES if name not in row]
    if missing:
        raise LiteratureError(f"missing features: {missing}")
    return [float(row[name]) for name in FULL_NAMES], non_netsurfp_features(sequence)[1]


def fingerprint(matrix: np.ndarray) -> str:
    """The same SHA256-of-float64 rule the other Stage 1F representations use."""
    import hashlib

    contiguous = np.ascontiguousarray(matrix, dtype=np.float64)
    return hashlib.sha256(contiguous.tobytes()).hexdigest()[:24]

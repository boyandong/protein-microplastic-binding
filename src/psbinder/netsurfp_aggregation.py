"""Aggregate raw NetSurfP-2.0 per-residue output into the 55 published features.

This is the local half of the B3 literature representation: the service returns per-residue
predictions, and these are the aggregations the Ouassil et al. 2022 code applies to them.
Every rule below is transcribed from the authors' released
``uniprot_netsurfp_scraping.py::netsurfp_2_data_processing`` and from
``data_workup_script.ipynb``; nothing is chosen here.

The rules, and the traps in them:

* a residue is **exposed** iff its RSA is **strictly greater than 0.25** — the boundary
  value itself is buried;
* ``fraction_exposed`` and ``fraction_buried`` are rounded to 3 dp; ``rsa_mean``,
  ``rsa_median``, ``rsa_std``, ``asa_sum`` and the four ``nsp_*`` features are rounded to
  3 dp; the 40 per-amino-acid exposure fractions and the four nonpolar/polar fractions are
  **not** rounded;
* ``rsa_std`` is pandas' ``Series.std``, which is the **sample** standard deviation
  (``ddof=1``), not the population one;
* the exposed-residue amino-acid counts are taken over exposed positions only, while
  ``fraction_total_exposed_X`` divides by the **total** residue count and
  ``fraction_exposed_exposed_X`` divides by the **exposed** count;
* the nonpolar set is ``A F G I L M P V W`` and "polar" is defined by subtraction:
  ``polar_exposed = (exposed - nonpolar_exposed) / exposed``, so the polar features are
  complements of the nonpolar ones rather than counts of a polar set;
* when **no** residue is exposed, the published code sets all 40 per-amino-acid fractions
  to zero and then divides by zero for the polar pair. That case is not defined by the
  published method, so it is reported as an error naming the protein rather than filled
  with a value;
* a non-standard residue (``X``) among the exposed positions would make the published code
  raise. Three of the 271 sequences carry one ``X``. Such a residue is left out of the
  amino-acid buckets but still counted in the denominator, and the fact that it happened is
  reported per protein, so the deviation is visible rather than silent.

``asa_sum_normalized`` is ``asa_sum / Mass`` with UniProt's integer mass; it is not computed
here because it needs a data field that is fetched separately, and it is appended by the
assembly step.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

#: The 20 standard residues, in the order the published feature list uses.
AA_ORDER: tuple[str, ...] = tuple("ACDEFGHIKLMNPQRSTVWY")

#: The published exposure call: RSA strictly greater than this is "exposed".
EXPOSURE_RSA_THRESHOLD = 0.25

#: The published disorder call: probability greater than or equal to this is disordered.
DISORDER_THRESHOLD = 0.5

#: The published nonpolar set.
NONPOLAR: tuple[str, ...] = tuple("AFGILMPVW")

#: The 54 features computed here, in the release's column order. The 55th NetSurfP feature,
#: ``asa_sum_normalized``, is appended by the assembly step.
FEATURE_NAMES: tuple[str, ...] = (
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
)


class AggregationError(ValueError):
    """The published method is not defined for this record, so no value is produced."""


@dataclass
class AggregationNotes:
    """What had to be recorded about this record, so nothing is silent."""

    nonstandard_exposed: dict[str, int] = field(default_factory=dict)
    n_exposed: int = 0
    n_residues: int = 0

    def as_dict(self) -> dict:
        return {
            "n_residues": self.n_residues,
            "n_exposed": self.n_exposed,
            "nonstandard_exposed_residues": dict(self.nonstandard_exposed),
        }


def feature_names() -> tuple[str, ...]:
    return FEATURE_NAMES


def aggregate_record(record: dict) -> tuple[dict[str, float], AggregationNotes]:
    """Aggregate one NetSurfP-2.0 per-sequence record into the 54 computable features.

    ``record`` is the JSON the service returns for one sequence: ``rsa``, ``asa`` and
    ``disorder`` are per-residue arrays, ``q3`` is a per-residue string over ``H``/``E``/``C``
    and ``seq`` is the sequence.
    """
    sequence = str(record.get("seq", ""))
    rsa = np.asarray(record.get("rsa", []), dtype=float)
    asa = np.asarray(record.get("asa", []), dtype=float)
    disorder = np.asarray(record.get("disorder", []), dtype=float)
    q3 = str(record.get("q3", ""))

    n = len(sequence)
    if n == 0:
        raise AggregationError("record has an empty sequence")
    if not (len(rsa) == len(asa) == len(disorder) == len(q3) == n):
        raise AggregationError(
            f"per-residue arrays disagree with the sequence length: seq={n} "
            f"rsa={len(rsa)} asa={len(asa)} disorder={len(disorder)} q3={len(q3)}")

    exposed_mask = rsa > EXPOSURE_RSA_THRESHOLD
    exposed_count = int(exposed_mask.sum())

    fractions: dict[str, float] = {}
    fractions["fraction_exposed"] = float(np.around(exposed_count / n, 3))
    fractions["fraction_buried"] = float(np.around(1 - exposed_count / n, 3))

    notes = AggregationNotes(n_residues=n, n_exposed=exposed_count)

    exposed_residues = [sequence[i] for i in np.flatnonzero(exposed_mask)]
    counts: dict[str, int] = {aa: 0 for aa in AA_ORDER}
    for residue in exposed_residues:
        if residue in counts:
            counts[residue] += 1
        else:
            notes.nonstandard_exposed[residue] = notes.nonstandard_exposed.get(residue, 0) + 1

    if exposed_count == 0:
        # The published code zeroes the 40 per-amino-acid fractions here and then divides by
        # zero for the polar pair, so the record is outside the published method.
        raise AggregationError(
            "no residue has RSA > 0.25, so the published polar fractions are 0/0; the "
            "method does not define this case")
    if len(exposed_residues) != exposed_count:
        raise AggregationError("exposed mask and exposed residue list disagree")

    for aa in AA_ORDER:
        fractions[f"fraction_total_exposed_{aa}"] = counts[aa] / n
        fractions[f"fraction_exposed_exposed_{aa}"] = counts[aa] / exposed_count

    nonpolar_counts = sum(counts[aa] for aa in NONPOLAR)
    if nonpolar_counts == 0:
        fractions["fraction_exposed_nonpolar_exposed"] = 0
        fractions["fraction_exposed_nonpolar_total"] = 0
    else:
        fractions["fraction_exposed_nonpolar_exposed"] = nonpolar_counts / exposed_count
        fractions["fraction_exposed_nonpolar_total"] = nonpolar_counts / n
    fractions["fraction_exposed_polar_exposed"] = (exposed_count - nonpolar_counts) / exposed_count
    fractions["fraction_exposed_polar_total"] = (n - nonpolar_counts) / n

    fractions["rsa_mean"] = float(np.around(rsa.mean(), 3))
    fractions["rsa_median"] = float(np.around(np.median(rsa), 3))
    # pandas' Series.std is the sample standard deviation; ddof=1 is required to match it.
    fractions["rsa_std"] = float(np.around(rsa.std(ddof=1), 3)) if n > 1 else 0.0
    fractions["asa_sum"] = float(np.around(asa.sum(), 3))

    fractions["nsp_secondary_structure_coil"] = float(np.around(q3.count("C") / n, 3))
    fractions["nsp_secondary_structure_sheet"] = float(np.around(q3.count("E") / n, 3))
    fractions["nsp_secondary_structure_helix"] = float(np.around(q3.count("H") / n, 3))
    fractions["nsp_disordered"] = float(
        np.around(int((disorder >= DISORDER_THRESHOLD).sum()) / n, 3))

    missing = [name for name in FEATURE_NAMES if name not in fractions]
    if missing:
        raise AggregationError(f"aggregation did not produce {missing}")
    return fractions, notes


def feature_vector(fractions: dict[str, float]) -> list[float]:
    """The 54 features in the frozen order."""
    return [float(fractions[name]) for name in FEATURE_NAMES]


def asa_sum_normalized(asa_sum: float, uniprot_mass: float) -> float:
    """``asa_sum / Mass``, the 55th NetSurfP feature, exactly as the authors compute it.

    The divisor is UniProt's integer mass in daltons. It is neither BioPython's molecular
    weight nor the release's normalized ``mass`` column; that was established by dividing the
    release's own ``asa_sum`` by its ``asa_sum_normalized`` and recovering integer masses.
    """
    if not np.isfinite(uniprot_mass) or uniprot_mass <= 0:
        raise AggregationError(f"mass must be a positive finite number, got {uniprot_mass!r}")
    return float(asa_sum) / float(uniprot_mass)

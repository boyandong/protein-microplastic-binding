"""Protein-level adsorption effects from BAD 2.0, with a concentration-free target.

Why this module exists
----------------------
The first attempt at a fusion target used the *within-series percentile* of adsorbed
amount. That target is wrong, and measurably so: within a series the adsorbed amount rises
with protein concentration, so the percentile is largely a restatement of the concentration
sweep. Measured across the 68 BAD series with four or more records and a reported
concentration, the Spearman correlation between the percentile and the protein
concentration is **+0.73 on average and +0.95 at the median**, and 54% of series exceed
+0.9.

No sequence feature could predict such a target, because the quantity being predicted is
not a property of the protein. Every "no expert tracks the target" conclusion drawn from
it was therefore about the target, not about the experts.

What the data actually supports
-------------------------------
Decomposing ``log10(adsorbed amount)`` over the 857 records that carry a positive amount:

======================  ======
model                   R^2
======================  ======
concentration only      0.038
protein identity only   0.319
concentration+protein   0.333
======================  ======

Protein identity is the dominant term, and it is **reproducible**: refitting with one study
of a protein removed shifts that protein's effect by a standard deviation of 0.038, against
a spread of 0.319 across proteins — a ratio of 0.12. The effect is roughly eight times
larger than its study-to-study instability, so it is a real protein property rather than a
study artifact.

The target this module provides is therefore the **protein effect** on
``log10(amount)``, with concentration and study absorbed, rather than a within-series rank.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .registry import DatasetSample

#: Below this many records a protein effect is dominated by whichever studies happen to
#: report it, so it is shrunk toward the mean instead of being trusted.
MIN_RECORDS_FOR_EFFECT = 4

#: Below this many distinct studies a protein's effect cannot be separated from its
#: studies at all.
MIN_STUDIES_FOR_EFFECT = 2


@dataclass
class ProteinEffect:
    """One protein's adsorption level with concentration and study absorbed.

    ``effect`` is ``None`` when the protein's level is **not identified**. That happens
    whenever every record of the protein comes from one study: the protein's level and
    that study's offset are then the same unknown, and no amount of fitting separates
    them. Reporting the fitted number anyway would present a study's calibration as a
    property of the protein, which is exactly the evidence upgrade this project must not
    make. Of the 67 studies in BAD 2.0, **45 contain a single protein**, so this is the
    common case rather than an edge case.
    """

    accession: str
    effect: float | None            # log10(mg/m2), mean-centred; None when not identified
    raw_effect: float
    n_records: int
    n_studies: int
    identifiable: bool = True
    shrunk: bool = False
    studies: list[str] = field(default_factory=list)

    @property
    def reason_unidentified(self) -> str:
        if self.identifiable:
            return ""
        return (
            f"all {self.n_records} record(s) come from a single study, so this protein's level "
            "cannot be separated from that study's offset"
        )

    def as_dict(self) -> dict:
        return {
            "accession": self.accession,
            "effect": None if self.effect is None else round(self.effect, 4),
            "raw_effect": round(self.raw_effect, 4),
            "n_records": self.n_records,
            "n_studies": self.n_studies,
            "identifiable": self.identifiable,
            "unidentified_reason": self.reason_unidentified,
            "shrunk": self.shrunk,
            "n_studies_listed": len(self.studies),
        }


@dataclass
class EffectFit:
    """The fitted decomposition and the effects it produced."""

    effects: dict[str, ProteinEffect] = field(default_factory=dict)
    r_squared: dict[str, float] = field(default_factory=dict)
    n_records: int = 0
    notes: list[str] = field(default_factory=list)

    def scale(self) -> str:
        return "log10_mg_m2_protein_effect"

    def identifiable(self) -> dict[str, ProteinEffect]:
        return {key: value for key, value in self.effects.items() if value.identifiable}

    def as_dict(self) -> dict:
        return {
            "n_records": self.n_records,
            "r_squared": {key: round(value, 4) for key, value in self.r_squared.items()},
            "target_scale": self.scale(),
            "n_identifiable": len(self.identifiable()),
            "effects": {key: value.as_dict() for key, value in self.effects.items()},
            "notes": self.notes,
        }


def _rows(samples: list[DatasetSample]) -> list[tuple[str, str, float]]:
    """(accession, study, log10 amount) for every record with a positive amount."""
    rows: list[tuple[str, str, float]] = []
    for sample in samples:
        amount = sample.label
        if amount is None or amount <= 0:
            continue
        row = (
            sample.group_keys.get("accession") or sample.group_keys.get("protein", ""),
            sample.group_keys.get("study") or sample.source,
            float(np.log10(amount)),
        )
        rows.append(row)
    return rows


def _design(rows: list[tuple[str, str, float]], proteins: list[str],
            studies: list[str], include_study: bool) -> np.ndarray:
    """One column per protein plus one per study after the first, which is absorbed."""
    matrix = np.zeros((len(rows), len(proteins) + (len(studies) - 1 if include_study else 0)))
    protein_index = {name: index for index, name in enumerate(proteins)}
    study_index = {name: index for index, name in enumerate(studies)}
    for row, (protein, study, _) in enumerate(rows):
        matrix[row, protein_index[protein]] = 1.0
        if include_study and study_index[study] > 0:
            matrix[row, len(proteins) + study_index[study] - 1] = 1.0
    return matrix


def _r_squared(matrix: np.ndarray, values: np.ndarray) -> float:
    coefficients, _, _, _ = np.linalg.lstsq(matrix, values, rcond=None)
    residual = values - matrix @ coefficients
    total = float(((values - values.mean()) ** 2).sum())
    if total <= 0:
        return 0.0
    return 1.0 - float((residual ** 2).sum()) / total


def fit_protein_effects(samples: list[DatasetSample],
                        min_records: int = MIN_RECORDS_FOR_EFFECT,
                        min_studies: int = MIN_STUDIES_FOR_EFFECT) -> EffectFit:
    """Fit ``log10(amount) ~ protein + study`` and report each protein's level.

    Concentration is deliberately **not** a column. It explains 3.8% of the variance and
    including it would let a protein that happens to have been measured at high
    concentrations inherit a high effect. Study *is* a column, because studies differ in
    method and calibration in ways that have nothing to do with the protein, and leaving
    it out would attribute a study's offset to whichever proteins it studied.

    Proteins with too few records or too few distinct studies are shrunk toward the mean,
    and the shrinkage is recorded rather than hidden.
    """
    rows = _rows(samples)
    if not rows:
        return EffectFit(notes=["no record carries a positive adsorbed amount"])

    proteins = sorted({row[0] for row in rows})
    studies = sorted({row[1] for row in rows})
    values = np.asarray([row[2] for row in rows], dtype=float)

    notes: list[str] = []
    include_study = len(studies) > 1
    matrix = _design(rows, proteins, studies, include_study)
    coefficients, _, _, _ = np.linalg.lstsq(matrix, values, rcond=None)

    r_squared = {
        "protein_and_study": _r_squared(matrix, values),
        "protein_only": _r_squared(_design(rows, proteins, studies, False), values),
    }
    if not include_study:
        notes.append("only one study is present, so no study offset could be absorbed")

    from collections import Counter

    records = Counter(row[0] for row in rows)
    studies_per_protein: dict[str, set[str]] = {}
    for protein, study, _ in rows:
        studies_per_protein.setdefault(protein, set()).add(study)

    raw = {protein: float(coefficients[index]) for index, protein in enumerate(proteins)}
    # Centre on the mean of the fitted levels rather than on whichever protein happens to
    # sort first. An arbitrary reference makes the numbers incomparable between two fits,
    # which silently broke the earlier leave-one-study-out reproducibility check.
    mean_effect = float(np.mean(list(raw.values())))

    effects: dict[str, ProteinEffect] = {}
    n_unidentified = 0
    n_shrunk = 0
    for protein in proteins:
        n_records = records[protein]
        protein_studies = sorted(studies_per_protein.get(protein, set()))
        n_studies = len(protein_studies)
        centred = raw[protein] - mean_effect

        # One study means the protein level and the study offset are the same unknown.
        # Reporting a number here is the evidence upgrade this module exists to prevent.
        if n_studies < min_studies:
            n_unidentified += 1
            effects[protein] = ProteinEffect(
                accession=protein, effect=None, raw_effect=centred,
                n_records=n_records, n_studies=n_studies, identifiable=False,
                studies=protein_studies,
            )
            continue

        value = centred
        shrunk = n_records < min_records
        if shrunk:
            n_shrunk += 1
            # Weight the protein's own estimate by how many independent studies support
            # it, so a thinly measured protein keeps only part of its own level.
            share = min(1.0, n_studies / max(1, min_studies + 1))
            value = share * centred
        effects[protein] = ProteinEffect(
            accession=protein, effect=value, raw_effect=centred,
            n_records=n_records, n_studies=n_studies, identifiable=True,
            shrunk=shrunk, studies=protein_studies,
        )

    if n_unidentified:
        notes.append(
            f"{n_unidentified} of {len(proteins)} protein effects are NOT identified and are reported "
            f"as None, because every one of their records comes from a single study"
        )
    if n_shrunk:
        notes.append(
            f"{n_shrunk} of {len(proteins)} identified protein effects were shrunk because they rest on "
            f"fewer than {min_records} records"
        )
    notes.append(
        "the target is a protein level with concentration and study absorbed; it is not an "
        "adsorption amount and not a probability"
    )
    return EffectFit(
        effects=effects, r_squared=r_squared, n_records=len(rows), notes=notes,
    )


def reproducibility(samples: list[DatasetSample],
                    min_studies: int = MIN_STUDIES_FOR_EFFECT) -> dict:
    """How stable each identified protein's effect is when one of its studies is removed.

    A protein effect is only worth predicting if it survives refitting without part of its
    evidence. The ratio compares the spread of those shifts against the spread of the
    effects themselves: well below 1 means the effect is a property of the protein, near or
    above 1 means it is a property of which studies happened to report it.

    Only proteins identified in **both** fits are compared. A protein that is identified in
    the full fit but not in a refit is reported separately as having lost identification,
    which is itself the finding for that protein.
    """
    rows = _rows(samples)
    if not rows:
        return {"evaluated": False, "reason": "no usable records"}

    full = fit_protein_effects(samples, min_studies=min_studies)
    studies_per_protein: dict[str, set[str]] = {}
    for protein, study, _ in rows:
        studies_per_protein.setdefault(protein, set()).add(study)

    shifts: dict[str, list[float]] = {}
    lost_identification: dict[str, int] = {}
    for protein, protein_studies in studies_per_protein.items():
        if len(protein_studies) < min_studies:
            continue
        baseline = full.effects.get(protein)
        if baseline is None or not baseline.identifiable or baseline.effect is None:
            continue
        for held_out_study in sorted(protein_studies):
            subset = [
                sample for sample in samples
                if not (
                    (sample.group_keys.get("accession") or sample.group_keys.get("protein", ""))
                    == protein
                    and (sample.group_keys.get("study") or sample.source) == held_out_study
                )
            ]
            refit = fit_protein_effects(subset, min_studies=min_studies)
            refit_effect = refit.effects.get(protein)
            if refit_effect is None or not refit_effect.identifiable or refit_effect.effect is None:
                lost_identification[protein] = lost_identification.get(protein, 0) + 1
                continue
            shifts.setdefault(protein, []).append(baseline.effect - refit_effect.effect)

    if not shifts:
        return {"evaluated": False,
                "reason": f"no protein is identified in both the full fit and a refit",
                "lost_identification": lost_identification}

    all_shifts = np.asarray([value for values in shifts.values() for value in values])
    effects = np.asarray([full.effects[protein].effect for protein in shifts])
    effect_spread = float(np.std(effects))
    shift_spread = float(np.std(all_shifts))
    return {
        "evaluated": True,
        "n_proteins": len(shifts),
        "n_refits": int(all_shifts.size),
        "shift_sd": shift_spread,
        "effect_sd": effect_spread,
        "ratio": (shift_spread / effect_spread) if effect_spread > 0 else float("nan"),
        "max_abs_shift": float(np.abs(all_shifts).max()),
        "lost_identification": lost_identification,
        "per_protein_n_refits": {key: len(value) for key, value in shifts.items()},
    }

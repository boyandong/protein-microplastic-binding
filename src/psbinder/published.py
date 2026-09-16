"""Experimental evidence retrieval and assessment.

**This module never decides the answer.** It finds published measurements and
says how well they match the query. The model-only prediction is produced
elsewhere, without access to any outcome label, and :mod:`psbinder.conflict`
compares the two.

Why the override was removed: a published result is evidence, not a truth label.
Conditions always differ, methods carry bias, studies can be wrong, and the most
interesting signal this project can produce is a *disagreement* between an
independent model and a measurement. If the measurement were allowed to replace
the prediction, that signal would be destroyed and the experiment could no longer
serve as independent validation.
"""

from __future__ import annotations

from pathlib import Path

from .observations import Observation, load_observation_records, source_of

# Matching tolerances. Explicit rather than hidden inside one similarity score,
# because "closely matched conditions" is a claim that has to be defensible.
PH_TOLERANCE_CLOSE = 0.5
PH_TOLERANCE_LOOSE = 1.5
IONIC_STRENGTH_RATIO_CLOSE = 3.0
IONIC_STRENGTH_RATIO_LOOSE = 10.0
TEMPERATURE_TOLERANCE_CLOSE = 5.0
TEMPERATURE_TOLERANCE_LOOSE = 15.0
PROTEIN_IDENTITY_CLOSE = 0.90
PROTEIN_IDENTITY_LOOSE = 0.60

FUNCTIONAL_GROUP_EQUIVALENT = {
    "none": {"none", "unmodified", "plain", "bare"},
    "sulfate": {"sulfate", "sulphate", "sulfonated", "sulphonate", "sulfonate"},
    "carboxyl": {"carboxyl", "carboxylic", "cooh", "carboxylate"},
    "amine": {"amine", "amino", "nh2"},
    "hydroxyl": {"hydroxyl", "hydroxy", "oh", "oxidised", "oxidized"},
}

MATCH_LABELS = ("exact", "close", "loose", "mismatch", "unknown")


def _normalise_group(value: str) -> str:
    text = (value or "").strip().lower()
    for canonical, aliases in FUNCTIONAL_GROUP_EQUIVALENT.items():
        if text == canonical or text in aliases:
            return canonical
    return text


def load_observations(path: str | Path) -> list[Observation]:
    """Load curated observations. Kept as a thin alias for the schema loader."""
    return load_observation_records(path)


def _match_protein(observation: Observation, identity: dict, sequence: str) -> tuple[str, str]:
    accession = (identity.get("accession") or "").upper()
    record_accession = observation.protein_accession.upper()
    if accession and record_accession and accession == record_accession:
        return "exact", f"accession {accession}"
    record_sequence = observation.protein_sequence.upper()
    if record_sequence and sequence:
        from .protein_retrieval import local_align

        alignment = local_align(sequence, record_sequence)
        cover = alignment["coverage"]
        identity_fraction = alignment["identity"]
        detail = (
            f"sequence identity {identity_fraction * 100:.0f}% over {cover * 100:.0f}% of the query"
        )
        if cover >= 0.9 and identity_fraction >= PROTEIN_IDENTITY_CLOSE:
            return "close", detail
        if cover >= 0.6 and identity_fraction >= PROTEIN_IDENTITY_LOOSE:
            return "loose", detail
        return "mismatch", detail
    if record_accession:
        return "unknown", f"observation protein {record_accession} could not be compared"
    return "unknown", "no comparable protein identifier"


def _match_surface(observation: Observation, surface) -> tuple[str, str]:
    polymer_match = observation.polymer == (surface.polymer or "").upper()
    observed_group = _normalise_group(observation.functional_group)
    query_group = _normalise_group(surface.functional_group)
    group_match = observed_group == query_group
    if not polymer_match:
        return "mismatch", f"{observation.polymer or '?'} vs {surface.polymer}"
    if not group_match:
        return "mismatch", f"functional group {observed_group or '?'} vs {query_group or '?'}"
    observed_form = (observation.surface_form or "").lower()
    query_form = (surface.form or "").lower()
    detail = f"{surface.polymer}/{query_group or 'unspecified'}"
    if observed_form and query_form:
        if observed_form == query_form:
            return "exact", detail + f"/{query_form}"
        return "close", detail + f"; form {observed_form} vs {query_form}"
    return "close", detail + "; form not specified on both sides"


def _match_conditions(observation: Observation, environment) -> tuple[str, str]:
    observed = observation.conditions
    details: list[str] = []
    worst = "exact"
    order = {"exact": 0, "close": 1, "loose": 2, "unknown": 3, "mismatch": 4}

    def downgrade(level: str) -> None:
        nonlocal worst
        if order[level] > order[worst]:
            worst = level

    observed_ph = observed.get("ph")
    if observed_ph is None or environment.ph is None:
        downgrade("unknown")
        details.append("pH not stated on one side")
    else:
        delta = abs(float(observed_ph) - float(environment.ph))
        details.append(f"dpH {delta:.2f}")
        if delta <= PH_TOLERANCE_CLOSE:
            pass
        elif delta <= PH_TOLERANCE_LOOSE:
            downgrade("loose")
        else:
            downgrade("mismatch")

    observed_ionic = observed.get("ionic_strength_m")
    if observed_ionic is None or environment.ionic_strength_m is None:
        downgrade("unknown")
        details.append("ionic strength not stated on one side")
    else:
        low, high = sorted((float(observed_ionic), float(environment.ionic_strength_m)))
        ratio = high / low if low > 0 else float("inf")
        details.append(f"I ratio {ratio:.1f}x")
        if ratio <= IONIC_STRENGTH_RATIO_CLOSE:
            pass
        elif ratio <= IONIC_STRENGTH_RATIO_LOOSE:
            downgrade("loose")
        else:
            downgrade("mismatch")

    observed_temperature = observed.get("temperature_c")
    if observed_temperature is not None and environment.temperature_c is not None:
        delta = abs(float(observed_temperature) - float(environment.temperature_c))
        details.append(f"dT {delta:.0f} C")
        if delta > TEMPERATURE_TOLERANCE_LOOSE:
            downgrade("mismatch")
        elif delta > TEMPERATURE_TOLERANCE_CLOSE:
            downgrade("loose")
    if not observed:
        downgrade("unknown")
    return worst, "; ".join(details) or "no conditions supplied"


def rank_observations(
    observations: list[Observation],
    identity: dict,
    sequence: str,
    surface,
    environment,
) -> list[Observation]:
    """Attach per-axis match verdicts and return the observations worth reporting.

    Nothing is dropped that could inform the comparison; a mismatched protein or
    surface is still returned so the report can say "a study exists but it is a
    different system". Only the caller decides what to display.
    """
    for observation in observations:
        protein_match, protein_detail = _match_protein(observation, identity, sequence)
        surface_match, surface_detail = _match_surface(observation, surface)
        condition_match, condition_detail = _match_conditions(observation, environment)
        observation.conditions["_protein_match"] = protein_match
        observation.conditions["_surface_match"] = surface_match
        observation.conditions["_condition_match"] = condition_match
        observation.conditions["_protein_detail"] = protein_detail
        observation.conditions["_surface_detail"] = surface_detail
        observation.conditions["_condition_detail"] = condition_detail
    observations.sort(key=lambda item: -item.match_score())
    return observations


def match_observations(
    observations: list[Observation],
    identity: dict,
    sequence: str,
    surface,
    environment,
    presets_directory: str | Path | None = None,
) -> list[Observation]:
    """Backwards-compatible name for :func:`rank_observations`."""
    del presets_directory
    return rank_observations(observations, identity, sequence, surface, environment)


def is_closely_matched(observation: Observation) -> bool:
    """True when protein, surface and conditions all match closely.

    This is a statement about the *evidence*, and it is deliberately named so it
    can never be confused with a model decision.
    """
    matches = observation.conditions
    return (
        matches.get("_protein_match") in ("exact", "close")
        and matches.get("_surface_match") in ("exact", "close")
        and matches.get("_condition_match") in ("exact", "close")
    )


def closest_observation(observations: list[Observation]) -> Observation | None:
    if not observations:
        return None
    return max(observations, key=lambda item: item.match_score())


def summarise_matches(observations: list[Observation]) -> list[dict]:
    return [
        {
            "observation_id": item.observation_id,
            "protein_label": item.protein_label,
            "surface_label": (
                f"{item.polymer}/{item.functional_group}/{item.surface_form or 'unspecified'}"
            ),
            "targets": [target.as_dict() for target in item.targets],
            "protein_match": item.conditions.get("_protein_match", "unknown"),
            "surface_match": item.conditions.get("_surface_match", "unknown"),
            "condition_match": item.conditions.get("_condition_match", "unknown"),
            "match_score": item.match_score(),
            "closely_matched": is_closely_matched(item),
            "split": item.split,
            "review_status": item.review_status,
            "citation": item.citation,
            "url": item.source_url,
            "quality": item.quality.as_dict(),
            "details": {
                "protein": item.protein_detail,
                "surface": item.surface_detail,
                "condition": item.condition_detail,
            },
        }
        for item in observations
    ]


__all__ = [
    "Observation",
    "load_observations",
    "match_observations",
    "rank_observations",
    "is_closely_matched",
    "closest_observation",
    "summarise_matches",
    "source_of",
]

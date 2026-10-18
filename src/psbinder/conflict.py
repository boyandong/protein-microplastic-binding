"""Model <-> evidence conflict analysis.

When an independent model-only prediction and a published measurement disagree,
the disagreement is the most valuable thing the system can produce. This module
enumerates the *possible* reasons for it, axis by axis, using only what is known
about the query and the study.

Wording discipline: every entry is phrased as a possible explanation or a likely
contributor, never as a cause. Nothing here is evidence of error in either the
model or the study.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .models import Environment, PlasticSurface
from .observations import Observation

# Ordinal scale used only to compare a rating with a reported outcome.
RATING_VALUE = {
    "Very Low": 0.0, "Low": 1.0, "Low\u2013Medium": 2.0, "Medium": 3.0,
    "Medium\u2013High": 4.0, "High": 5.0, "Very High": 6.0,
}

OUTCOME_VALUE = {
    "non_adsorbing": 0.5,
    "weak": 1.5,
    "adsorbing": 4.0,
    "strong": 5.0,
    "unknown": None,
}

AGREEMENT_THRESHOLD = 1.5      # ordinal units


@dataclass
class DisagreementDriver:
    axis: str
    observation: str
    possible_explanation: str
    confidence: str = "possible"
    detail: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "axis": self.axis,
            "observation": self.observation,
            "possible_explanation": self.possible_explanation,
            "confidence": self.confidence,
            "detail": self.detail,
        }


@dataclass
class ConflictAnalysis:
    model_rating: str
    model_probability: float | None
    comparable_evidence: list[dict] = field(default_factory=list)
    agreement: str = "no_evidence"
    agreement_detail: str = ""
    disagreement_magnitude: float | None = None
    drivers: list[DisagreementDriver] = field(default_factory=list)
    unverifiable: list[str] = field(default_factory=list)
    evidence_informed_assessment: str = "Unknown"
    basis: str = ""
    main_uncertainty: str = ""
    next_experiment: str = ""
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "model_rating": self.model_rating,
            "model_probability": self.model_probability,
            "comparable_evidence": self.comparable_evidence,
            "agreement": self.agreement,
            "agreement_detail": self.agreement_detail,
            "disagreement_magnitude": self.disagreement_magnitude,
            "possible_disagreement_drivers": [item.as_dict() for item in self.drivers],
            "could_not_be_checked": self.unverifiable,
            "evidence_informed_assessment": self.evidence_informed_assessment,
            "basis": self.basis,
            "main_uncertainty": self.main_uncertainty,
            "most_informative_next_experiment": self.next_experiment,
            "notes": self.notes,
        }


def _binding_label(observation: Observation) -> tuple[str, float | None, str]:
    target = observation.target("binding")
    if target is None:
        return "unknown", None, "the study does not report a binding endpoint"
    value = OUTCOME_VALUE.get(target.qualitative_label)
    detail = target.detail or target.qualitative_label
    if target.is_quantitative:
        detail += f" ({target.value} {target.unit})"
    return target.qualitative_label, value, detail


def _condition_pairs(observation: Observation, surface: PlasticSurface,
                     environment: Environment) -> list[tuple[str, str, str]]:
    """(axis, observation text, query text) for each comparable condition."""
    observed = observation.conditions
    pairs: list[tuple[str, str, str]] = []
    pairs.append(("plastic chemistry",
                  f"{observation.polymer}/{observation.functional_group}",
                  f"{surface.polymer}/{surface.functional_group}"))
    pairs.append(("surface form",
                  observation.surface_form or "not stated",
                  surface.form or "not stated"))
    pairs.append(("particle size",
                  f"{observation.particle_diameter_nm} nm" if observation.particle_diameter_nm else "not stated",
                  f"{surface.particle_diameter_nm} nm" if surface.particle_diameter_nm else "not stated"))
    pairs.append(("pH",
                  str(observed.get("ph", "not stated")),
                  str(environment.ph if environment.ph is not None else "not stated")))
    pairs.append(("ionic strength",
                  str(observed.get("ionic_strength_m", "not stated")),
                  str(environment.ionic_strength_m if environment.ionic_strength_m is not None else "not stated")))
    pairs.append(("protein concentration",
                  str(observed.get("protein_concentration_mg_ml", "not stated")),
                  str(environment.protein_concentration_mg_ml
                      if environment.protein_concentration_mg_ml is not None else "not stated")))
    pairs.append(("plastic concentration",
                  str(observed.get("plastic_concentration_mg_ml", "not stated")),
                  str(environment.plastic_concentration_mg_ml
                      if environment.plastic_concentration_mg_ml is not None else "not stated")))
    pairs.append(("incubation time",
                  str(observed.get("incubation_time_h", "not stated")),
                  str(environment.incubation_time_h if environment.incubation_time_h is not None else "not stated")))
    pairs.append(("solvent",
                  str(observed.get("solvent", "not stated")),
                  str(environment.solvent)))
    return pairs


def analyse_conflict(
    model_only,
    observations: list[Observation],
    surface: PlasticSurface,
    environment: Environment,
) -> ConflictAnalysis:
    """Compare the model-only assessment with the retrieved evidence."""
    rating = model_only.rating
    model_value = RATING_VALUE.get(rating)

    comparable: list[dict] = []
    for observation in observations:
        label, value, detail = _binding_label(observation)
        if label == "unknown":
            continue
        comparable.append({
            "observation_id": observation.observation_id,
            "reported": label,
            "detail": detail,
            "citation": observation.citation,
            "split": observation.split,
            "review_status": observation.review_status,
            "match": {
                "protein": observation.conditions.get("_protein_match", "unknown"),
                "surface": observation.conditions.get("_surface_match", "unknown"),
                "condition": observation.conditions.get("_condition_match", "unknown"),
            },
            "quality_score": observation.quality.score(),
            "ordinal_value": value,
        })

    if not comparable:
        return ConflictAnalysis(
            model_rating=rating,
            model_probability=model_only.model_score,
            agreement="no_evidence",
            agreement_detail="no published observation with a binding endpoint matched this query",
            evidence_informed_assessment=rating,
            basis="model-only prediction; no experimental evidence was retrieved",
            main_uncertainty=(
                "no independent measurement is available for this protein/surface/condition combination"
            ),
            next_experiment=(
                "measure binding for this exact system, and record pH, ionic strength, protein and plastic "
                "concentration, particle size and surface chemistry so the result is comparable"
            ),
            notes=["the model-only prediction stands alone and must be reported as such"],
        )

    # Agreement is judged against the closest-matching study.
    closest = max(
        (item for item in comparable),
        key=lambda item: (
            {"exact": 2, "close": 1, "loose": 0, "unknown": 0, "mismatch": -1}.get(item["match"]["condition"], 0)
            + {"exact": 2, "close": 1, "loose": 0, "unknown": 0, "mismatch": -1}.get(item["match"]["surface"], 0)
            + {"exact": 2, "close": 1, "loose": 0, "unknown": 0, "mismatch": -1}.get(item["match"]["protein"], 0)
        ),
    )
    magnitude = None
    if model_value is not None and closest["ordinal_value"] is not None:
        magnitude = abs(model_value - closest["ordinal_value"])
    if magnitude is None:
        agreement = "not_comparable"
        detail = "the model rating or the reported outcome could not be placed on a common ordinal scale"
    elif magnitude <= AGREEMENT_THRESHOLD:
        agreement = "agree"
        detail = (
            f"model says {rating}, closest study reports {closest['reported']} "
            f"(ordinal gap {magnitude:.1f})"
        )
    else:
        agreement = "disagree"
        detail = (
            f"model says {rating}, closest study reports {closest['reported']} "
            f"(ordinal gap {magnitude:.1f})"
        )

    drivers: list[DisagreementDriver] = []
    unverifiable: list[str] = []

    if agreement == "disagree":
        observation = next(item for item in observations if item.observation_id == closest["observation_id"])
        # axis 1: protein identity
        protein_match = closest["match"]["protein"]
        if protein_match not in ("exact",):
            drivers.append(DisagreementDriver(
                axis="protein identity",
                observation=f"study protein matched the query as '{protein_match}'",
                possible_explanation=(
                    "the study measured a related but not identical protein, so sequence or surface-composition "
                    "differences could contribute to the disagreement"
                ),
            ))
        # axis 2-3: structure confidence and coverage
        stars = model_only.structure_stars
        if stars <= 3:
            drivers.append(DisagreementDriver(
                axis="structure confidence",
                observation=f"structure evidence is {model_only.structure_grade} ({stars}/5 stars)",
                possible_explanation=(
                    "the exposure terms come from a lower-confidence or partial structure, so the contact patch "
                    "the model used may not represent the real surface"
                ),
            ))
        # axis 4-6: plastic chemistry and geometry
        for axis, observed_text, query_text in _condition_pairs(observation, surface, environment):
            if observed_text.strip().lower() in ("not stated", "none", "") or query_text.strip().lower() in ("not stated", "none", ""):
                unverifiable.append(axis)
                continue
            if observed_text.strip().lower() != query_text.strip().lower():
                drivers.append(DisagreementDriver(
                    axis=axis,
                    observation=f"study: {observed_text}; query: {query_text}",
                    possible_explanation=(
                        f"the two systems differ in {axis}, which is a plausible contributor to the "
                        "disagreement rather than a like-for-like test"
                    ),
                    detail={"study": observed_text, "query": query_text},
                ))
        # axis 7: assay endpoint and what it actually measures
        target = observation.target("binding")
        if target is not None and target.measurement_type in ("qualitative", "unknown"):
            drivers.append(DisagreementDriver(
                axis="assay endpoint",
                observation=f"study endpoint: {target.measurement_type}",
                possible_explanation=(
                    "'no detectable adsorption' is a statement about the detection limit of a method, not "
                    "necessarily about zero adsorption; a planar film offers little surface area and a small "
                    "adsorbed amount can be invisible"
                ),
                confidence="likely",
            ))
        if observation.quality.score() is not None and observation.quality.score() < 0.6:
            drivers.append(DisagreementDriver(
                axis="evidence quality",
                observation=f"study quality score {observation.quality.score():.2f}",
                possible_explanation=(
                    "the study reports limited controls, replicates or condition detail, which weakens it as a "
                    "reference point without implying it is wrong"
                ),
            ))
        # axis 8: concentration vs available surface area
        if environment.plastic_concentration_mg_ml is None and surface.form == "film":
            drivers.append(DisagreementDriver(
                axis="protein to surface-area ratio",
                observation="the query supplies no plastic concentration; a planar film area was assumed",
                possible_explanation=(
                    "the amount of surface offered per unit protein is a first-order control on how much can "
                    "adsorb, and it is not known precisely here"
                ),
            ))
        if observation.review_status == "unreviewed":
            drivers.append(DisagreementDriver(
                axis="curation status",
                observation=f"the observation is marked '{observation.review_status}'",
                possible_explanation=(
                    "the recorded conditions have not been checked against the primary source, so a "
                    "transcription difference cannot be excluded"
                ),
                confidence="likely",
            ))

    evidence_informed = rating
    basis = "model-only prediction"
    if agreement == "agree":
        basis = (
            f"model-only prediction ({rating}) and the closest study ({closest['reported']}) point the "
            "same way; the agreement is reported without merging the two"
        )
    elif agreement == "disagree":
        evidence_informed = "Unresolved"
        basis = (
            f"model-only prediction ({rating}) and the closest study ({closest['reported']}) disagree by "
            f"{magnitude:.1f} ordinal units; neither is privileged, and the drivers above are the candidate "
            "explanations to test"
        )
    elif agreement == "not_comparable":
        basis = "the two results could not be placed on a common scale"

    main_uncertainty = (
        "the source of the model/evidence disagreement: surface chemistry, ionic strength, detection limit "
        "and curation status are all unresolved"
        if agreement == "disagree"
        else "no independent measurement is available for this system"
        if agreement == "no_evidence"
        else "the agreement rests on a single closest study"
    )

    next_experiment = _next_experiment(agreement, closest, observations, surface, environment)

    return ConflictAnalysis(
        model_rating=rating,
        model_probability=model_only.model_score,
        comparable_evidence=comparable,
        agreement=agreement,
        agreement_detail=detail,
        disagreement_magnitude=magnitude,
        drivers=drivers,
        unverifiable=sorted(set(unverifiable)),
        evidence_informed_assessment=evidence_informed,
        basis=basis,
        main_uncertainty=main_uncertainty,
        next_experiment=next_experiment,
        notes=[
            "drivers are possible explanations, not established causes",
            "the evidence-informed assessment does not overwrite the model-only prediction",
        ],
    )


def _next_experiment(agreement: str, closest: dict, observations: list[Observation],
                     surface: PlasticSurface, environment: Environment) -> str:
    if agreement == "disagree":
        return (
            "vary one axis at a time against the same protein and the same plastic chemistry: an ionic-strength "
            "titration at fixed surface chemistry separates a surface-charge effect from a salt-screening "
            "effect, and it is the cheapest test that can discriminate between the candidate drivers"
        )
    if agreement == "no_evidence":
        return (
            "measure this exact system with a quantitative assay and full condition metadata; that single "
            "measurement is worth more than any further modelling here"
        )
    return (
        "repeat the measurement in an independent laboratory, and add a second plastic chemistry to test "
        "whether the agreement generalises beyond one surface"
    )

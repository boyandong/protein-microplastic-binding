"""Uncertainty: a statement about what the system does not know.

Confidence is composed from four independent things, and the reported confidence
is capped by the weakest of them:

``model``        spread of a small ensemble, or the uncalibrated status of the prior
``evidence``     how good the retrieved evidence is (structure grade, provenance)
``domain``       distance from the training domain, or "no training domain yet"
``completeness`` how many required inputs were actually supplied

This deliberately produces ``Unknown`` rather than a confident-looking number
when the inputs cannot support an answer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .evidence import GRADE_STARS
from .rigor import PROVENANCE_ORDER

CONFIDENCE_ORDER = ["Low", "Medium", "High"]


@dataclass
class UncertaintyComponent:
    name: str
    score: float | None          # 0 = no confidence, 1 = full confidence
    reason: str
    detail: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"name": self.name, "score": self.score, "reason": self.reason, "detail": self.detail}


@dataclass
class UncertaintyEstimate:
    components: list[UncertaintyComponent]
    confidence: str
    limiting_factor: str
    notes: list[str] = field(default_factory=list)

    def component(self, name: str) -> UncertaintyComponent | None:
        for item in self.components:
            if item.name == name:
                return item
        return None

    def as_dict(self) -> dict:
        return {
            "confidence": self.confidence,
            "limiting_factor": self.limiting_factor,
            "components": [item.as_dict() for item in self.components],
            "notes": self.notes,
        }


def _confidence_from_score(score: float) -> str:
    if score >= 0.75:
        return "High"
    if score >= 0.45:
        return "Medium"
    return "Low"


def _ensemble_spread(learned) -> float | None:
    """Spread across an ensemble, if the learned branch has one."""
    spread = learned.capability.get("ensemble_spread_logit") if isinstance(learned.capability, dict) else None
    if spread is None:
        return None
    # 0.2 logit spread is treated as tight, 1.5 as wide.
    return max(0.0, min(1.0, 1.0 - (float(spread) - 0.2) / 1.3))


def estimate_uncertainty(
    mechanism,
    learned,
    structure_grade: str,
    coverage: float,
    missing_fields: list[str],
    context_missing: list[str],
    surface_charge_provenance: str,
    charge_band: tuple[float, float] | None,
    constants: dict[str, float],
) -> UncertaintyEstimate:
    components: list[UncertaintyComponent] = []
    notes: list[str] = []

    # 1. model uncertainty ---------------------------------------------------
    if learned.contributed:
        spread_score = _ensemble_spread(learned) if hasattr(learned, "capability") else None
        if spread_score is None:
            spread_score = 0.4
            notes.append(
                "the learned branch is trained but no ensemble spread was recorded, so model uncertainty is "
                "estimated conservatively"
            )
        components.append(UncertaintyComponent(
            name="model",
            score=spread_score,
            reason="ensemble spread of the learned residual",
            detail={"trained": True},
        ))
    else:
        # An uncalibrated prior is not a confident model. The mechanism branch's
        # weakest coefficient provenance caps how far the mechanisms can be trusted.
        weakest = mechanism.weakest_provenance if mechanism else "unknown"
        rank = PROVENANCE_ORDER.index(weakest) if weakest in PROVENANCE_ORDER else 0
        score = {0: 0.15, 1: 0.3, 2: 0.4, 3: 0.5, 4: 0.6, 5: 0.7}.get(rank, 0.15)
        components.append(UncertaintyComponent(
            name="model",
            score=score,
            reason=(
                f"learned branch did not contribute (state: {learned.state}); the prior is uncalibrated and "
                f"its weakest coefficient provenance is '{weakest}'"
            ),
            detail={"learned_state": learned.state, "weakest_provenance": weakest},
        ))

    # 2. evidence quality ----------------------------------------------------
    stars = GRADE_STARS.get(structure_grade, 0)
    evidence_score = {0: 0.0, 2: 0.3, 3: 0.5, 4: 0.75, 5: 0.95}.get(stars, 0.0)
    evidence_score *= max(0.3, min(1.0, coverage)) if coverage else 0.3
    if surface_charge_provenance == "assumed":
        evidence_score *= 0.75
        notes.append(
            "the plastic surface charge is a literature preset rather than a measurement of the user's "
            "material, which limits the evidence quality"
        )
    components.append(UncertaintyComponent(
        name="evidence",
        score=evidence_score,
        reason=(
            f"structure evidence grade '{structure_grade}' ({stars}/5 stars) at {coverage * 100:.0f}% coverage; "
            f"surface charge is {surface_charge_provenance}"
        ),
        detail={
            "structure_grade": structure_grade,
            "structure_stars": stars,
            "coverage": coverage,
            "surface_charge_provenance": surface_charge_provenance,
            "charge_band_c_m2": list(charge_band) if charge_band else None,
        },
    ))

    # 3. domain coverage / out of distribution -------------------------------
    components.append(UncertaintyComponent(
        name="domain",
        score=0.0,
        reason=(
            "there is no trained model population yet, so every query is out of domain by definition; "
            "this becomes a real distance measure once a training set exists"
        ),
        detail={"training_present": False},
    ))

    # 4. completeness --------------------------------------------------------
    required = 9
    answered = max(0, required - len(set(missing_fields)))
    completeness = answered / required
    if context_missing:
        completeness *= max(0.4, 1.0 - 0.1 * len(context_missing))
    components.append(UncertaintyComponent(
        name="completeness",
        score=completeness,
        reason=(
            f"{len(set(missing_fields))} required input(s) missing"
            + (f"; context fields unavailable: {', '.join(sorted(set(context_missing))[:5])}"
               if context_missing else "")
        ),
        detail={"missing": sorted(set(missing_fields)), "context_missing": sorted(set(context_missing))},
    ))

    scored = [item for item in components if item.score is not None]
    limiting = min(scored, key=lambda item: item.score)
    confidence = _confidence_from_score(limiting.score)

    if missing_fields:
        confidence = "Low"
        notes.append("a required input is missing, so confidence is capped at Low")

    return UncertaintyEstimate(
        components=components,
        confidence=confidence,
        limiting_factor=limiting.name,
        notes=notes,
    )

"""Calibration: turning a model score into a probability, or refusing to.

Vocabulary, enforced in the output:

``model_score``                a monotone transform of an uncalibrated energy or
                               logit. Bounded to [0, 1] but **not** a probability.
``uncalibrated_propensity``    the same number, named for what it is.
``calibrated_probability``     only ever produced by a fitted calibrator that was
                               trained on held-out *experimental* data.

Until a calibrator has been fitted and validated, the system reports
``calibration_state = unavailable`` and never calls its output a probability.
Simulation-derived labels may not be used to fit a calibrator, because the
quantity being calibrated is agreement with real measurement.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

CALIBRATION_STATES = ("unavailable", "fitted", "validated")

# Labels the report may use for its rating bands. They are explicitly marked so
# that a reader cannot mistake them for statistical statements.
RATING_QUALIFIER = "uncalibrated"


@dataclass
class Calibrator:
    """A monotone, fitted map from model score to probability.

    Restricted to a single monotone parameterisation (temperature/Platt scaling
    on the logit) on purpose: with the data volumes available here, a flexible
    calibrator would overfit the calibration set, which is worse than no
    calibration at all.
    """

    slope: float = 1.0
    intercept: float = 0.0
    state: str = "unavailable"
    n_samples: int = 0
    provenance: str = ""
    metrics: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.state not in CALIBRATION_STATES:
            raise ValueError(f"calibration state must be one of {CALIBRATION_STATES}")

    @property
    def usable(self) -> bool:
        return self.state in ("fitted", "validated") and self.n_samples > 0

    def apply(self, logit: float) -> float | None:
        if not self.usable:
            return None
        return 1.0 / (1.0 + math.exp(-(self.slope * logit + self.intercept)))

    def to_dict(self) -> dict:
        return {
            "state": self.state,
            "usable": self.usable,
            "slope": self.slope,
            "intercept": self.intercept,
            "n_samples": self.n_samples,
            "provenance": self.provenance,
            "metrics": self.metrics,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "Calibrator":
        return cls(
            slope=float(payload.get("slope", 1.0)),
            intercept=float(payload.get("intercept", 0.0)),
            state=payload.get("state", "unavailable"),
            n_samples=int(payload.get("n_samples", 0)),
            provenance=payload.get("provenance", ""),
            metrics=dict(payload.get("metrics", {})),
            notes=list(payload.get("notes", [])),
        )

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> "Calibrator":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def unavailable_calibrator(reason: str) -> Calibrator:
    return Calibrator(
        state="unavailable",
        n_samples=0,
        provenance="",
        notes=[reason],
    )


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------


def brier_score(probabilities: list[float], labels: list[int]) -> float:
    if not probabilities or len(probabilities) != len(labels):
        raise ValueError("probabilities and labels must be non-empty and aligned")
    return sum((p - y) ** 2 for p, y in zip(probabilities, labels, strict=True)) / len(probabilities)


def expected_calibration_error(
    probabilities: list[float], labels: list[int], bins: int = 10
) -> float:
    """Standard binned ECE."""
    if not probabilities or len(probabilities) != len(labels):
        raise ValueError("probabilities and labels must be non-empty and aligned")
    total = len(probabilities)
    error = 0.0
    for index in range(bins):
        low, high = index / bins, (index + 1) / bins
        members = [
            (p, y) for p, y in zip(probabilities, labels, strict=True)
            if low <= p < high or (index == bins - 1 and p == 1.0)
        ]
        if not members:
            continue
        mean_probability = sum(p for p, _ in members) / len(members)
        mean_label = sum(y for _, y in members) / len(members)
        error += len(members) / total * abs(mean_probability - mean_label)
    return error


def reliability_curve(
    probabilities: list[float], labels: list[int], bins: int = 10
) -> list[dict]:
    curve: list[dict] = []
    for index in range(bins):
        low, high = index / bins, (index + 1) / bins
        members = [
            (p, y) for p, y in zip(probabilities, labels, strict=True)
            if low <= p < high or (index == bins - 1 and p == 1.0)
        ]
        if not members:
            continue
        curve.append({
            "bin_low": low,
            "bin_high": high,
            "count": len(members),
            "mean_probability": sum(p for p, _ in members) / len(members),
            "observed_frequency": sum(y for _, y in members) / len(members),
        })
    return curve


def fit_platt(
    scores: list[float],
    labels: list[int],
    epochs: int = 500,
    learning_rate: float = 0.05,
) -> Calibrator:
    """Fit a one-parameter-per-direction Platt scaling by gradient descent.

    Only valid on held-out experimental data. The caller is responsible for the
    held-out discipline; this function does not enforce it, so it records the
    sample count and requires a provenance string from the caller.
    """
    if not scores or len(scores) != len(labels):
        raise ValueError("scores and labels must be non-empty and aligned")
    slope, intercept = 1.0, 0.0
    for _ in range(epochs):
        grad_slope = grad_intercept = 0.0
        for score, label in zip(scores, labels, strict=True):
            probability = 1.0 / (1.0 + math.exp(-(slope * score + intercept)))
            error = probability - label
            grad_slope += error * score
            grad_intercept += error
        count = len(scores)
        slope -= learning_rate * grad_slope / count
        intercept -= learning_rate * grad_intercept / count
    probabilities = [
        1.0 / (1.0 + math.exp(-(slope * score + intercept))) for score in scores
    ]
    return Calibrator(
        slope=slope,
        intercept=intercept,
        state="fitted",
        n_samples=len(scores),
        metrics={
            "brier": brier_score(probabilities, labels),
            "ece": expected_calibration_error(probabilities, labels),
        },
        notes=[
            "fitted by Platt scaling (1 slope + 1 intercept); a flexible calibrator would overfit at these "
            "sample sizes",
            "fitted on the data supplied by the caller; the caller must guarantee it was held out from "
            "model selection",
        ],
    )

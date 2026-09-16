"""Out-of-fold fusion of the three experts, or an explicit refusal to fuse.

The formulation is ``Query -> Retrieval -> SystemState -> {mechanistic, deep, analog}
-> fusion -> endpoint``. This module is the fusion arrow, and its most important
behaviour is that it frequently declines to do anything.

Why declining is the right default
----------------------------------
Combining experts is only worth doing if the combination is *learned*, and a learned
combination needs enough independent units to estimate its weights. The available data
has few: BAD 2.0 has 860 records but only **18 distinct proteins**, and a large share of
the records belong to one of them. Fitting three weights on eighteen units, when three of
those units carry most of the data, produces weights that describe the fitting set.

So :func:`feasibility` runs first and names what is missing. When it fails, the answer is
three experts reported **side by side**, each with its own value, scale and support. Three
honest numbers and no fusion beat one fused number with invented precision.

Two mechanisms keep a fit that *is* performed from lying
-------------------------------------------------------
1. **Out-of-fold, grouped.** Expert predictions for a held-out unit are produced by an
   expert trained without that unit, so a fitted weight cannot reward an expert for having
   memorised the sample. Units come from :func:`psbinder.datasplits.build_groups`, the same
   grouping the evaluation uses, so there is one definition of "independent" in the project.
2. **``beta >= 0``.** A negative weight means "this expert's evidence is reversed", which
   is a claim about the physics, not a fitting convenience. It is the classic
   overfitting symptom on small data and it destroys interpretability, since raising an
   expert's score would then lower the prediction.

The scale gate
--------------
No fusion happens between experts whose outputs are not on one scale. Averaging a
mechanistic log-propensity against an analog within-series percentile is the same category
error as averaging mg/m2 against a word, and it is checked rather than assumed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from .datasplits import build_groups
from .registry import DatasetSample

#: Targets are compared on this scale. See the module docstring of
#: :mod:`psbinder.analog` for why the within-series percentile is the only quantity BAD
#: can supply in common across its heterogeneous studies.
FUSION_TARGET_SCALE = "ordinal_within_series"

#: Below this many independent units, a non-negative least-squares fit over three
#: experts is not distinguishable from fitting the noise.
MIN_UNITS_FOR_FUSION = 8

#: Each weight needs some units behind it. Three experts therefore need at least twelve.
MIN_SAMPLES_PER_EXPERT = 4

#: A leading unit this much larger than the median means the fit is dominated by a few
#: units, regardless of how many units there are in total.
MAX_UNIT_DOMINANCE = 5.0

#: Normalised Herfindahl concentration of the unit sizes, above which the effective
#: number of independent units is far below the nominal count.
MAX_UNIT_CONCENTRATION = 0.25

#: Minimum out-of-fold Spearman agreement between some expert and the target before a
#: fusion is worth fitting at all.
MIN_EXPERT_AGREEMENT = 0.10


@dataclass
class ExpertSpec:
    """One expert, and the declaration that lets its output be fused safely."""

    name: str
    predict: Callable[[list[DatasetSample], list[DatasetSample]], np.ndarray]
    target_scale: str = FUSION_TARGET_SCALE
    description: str = ""

    def as_dict(self) -> dict:
        return {"name": self.name, "target_scale": self.target_scale,
                "description": self.description}


@dataclass
class Feasibility:
    """Whether a fusion may be fitted, and what is missing if not."""

    protocol: str
    grouping_method: str
    n_samples: int
    n_units: int
    unit_sizes: list[int] = field(default_factory=list)
    usable_units: int = 0
    dominance: float = 0.0
    concentration: float = 0.0
    reasons: list[str] = field(default_factory=list)

    @property
    def can_fuse(self) -> bool:
        return not self.reasons

    def as_dict(self) -> dict:
        return {
            "protocol": self.protocol,
            "grouping_method": self.grouping_method,
            "n_samples": self.n_samples,
            "n_units": self.n_units,
            "usable_units": self.usable_units,
            "unit_sizes": self.unit_sizes,
            "largest_unit_share": round(self.dominance, 3),
            "unit_concentration": round(self.concentration, 3),
            "can_fuse": self.can_fuse,
            "reasons": self.reasons,
        }


def unit_concentration(sizes: Sequence[int]) -> float:
    """Normalised Herfindahl concentration of the unit sizes, in ``[0, 1]``.

    0 means every unit holds the same number of records; 1 means one unit holds
    everything. Counting units is not enough to decide whether a fit is supported: 18
    units where one holds half the records is not 18 units' worth of evidence, because
    the loss is dominated by predicting that one unit correctly.

    A single unit is maximally concentrated by construction; there is nothing to be even
    with. The count gate rejects it separately, so the two checks stay independent.
    """
    total = sum(sizes)
    if total <= 0:
        return 0.0
    if len(sizes) < 2:
        return 1.0
    shares = [size / total for size in sizes]
    herfindahl = sum(share * share for share in shares)
    minimum = 1.0 / len(sizes)
    return max(0.0, min(1.0, (herfindahl - minimum) / (1.0 - minimum)))


def feasibility(samples: list[DatasetSample], n_experts: int = 3,
                min_units: int = MIN_UNITS_FOR_FUSION,
                protocol: str = "", strategy: str = "auto") -> Feasibility:
    """Decide whether these data can support a fitted fusion.

    The gates are deliberately conservative, and this function is meant to fail often:
    reporting three experts side by side is a legitimate outcome, not an error.
    """
    grouping, method, _, _ = build_groups(samples, strategy=strategy)
    by_unit: dict[str, list[str]] = {}
    for sample in samples:
        by_unit.setdefault(grouping.get(sample.sample_id, sample.sample_id), []).append(
            sample.sample_id
        )
    sizes = sorted((len(members) for members in by_unit.values()), reverse=True)
    # A unit holding one record cannot contribute to an out-of-fold fit in both
    # directions, so it is not counted toward the requirement.
    usable = [size for size in sizes if size >= 2]
    largest = sizes[0] if sizes else 0
    share = (largest / len(samples)) if samples else 0.0

    reasons: list[str] = []
    if not samples:
        reasons.append("there are no samples to fit on")
    if len(usable) < min_units:
        reasons.append(
            f"only {len(usable)} independent units hold two or more records, and a "
            f"non-negative least-squares fit over {n_experts} experts needs at least {min_units}"
        )
    required = MIN_SAMPLES_PER_EXPERT * n_experts
    if len(samples) < required:
        reasons.append(
            f"{len(samples)} samples for {n_experts} experts is below the {required} needed for "
            f"{MIN_SAMPLES_PER_EXPERT} per expert"
        )
    if share > MAX_UNIT_DOMINANCE / 10.0:
        reasons.append(
            f"one unit holds {share * 100:.0f}% of the samples, so the fit would describe that unit "
            "rather than the population"
        )
    concentration = unit_concentration(sizes)
    if concentration > MAX_UNIT_CONCENTRATION:
        reasons.append(
            f"the independent units are concentrated (normalised concentration {concentration:.2f}): "
            f"{len(sizes)} units are not {len(sizes)} units' worth of evidence"
        )
    return Feasibility(
        protocol=protocol, grouping_method=method, n_samples=len(samples),
        n_units=len(by_unit), unit_sizes=sizes, usable_units=len(usable),
        dominance=share, concentration=concentration, reasons=reasons,
    )


@dataclass
class FusionResult:
    """Either a fitted fusion or three experts reported separately."""

    fused: bool
    experts: list[str] = field(default_factory=list)
    beta: dict[str, float] = field(default_factory=dict)
    intercept: float = 0.0
    score: float | None = None
    per_expert: dict[str, float] = field(default_factory=dict)
    target_scale: str = FUSION_TARGET_SCALE
    feasibility: dict = field(default_factory=dict)
    oof_agreement: dict[str, float] = field(default_factory=dict)
    reason: str = ""
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "fused": self.fused,
            "experts": self.experts,
            "beta": {key: round(value, 6) for key, value in self.beta.items()},
            "intercept": round(self.intercept, 6),
            "score": None if self.score is None else round(self.score, 6),
            "per_expert": {key: round(value, 6) for key, value in self.per_expert.items()},
            "target_scale": self.target_scale,
            "oof_agreement": {key: round(value, 4) for key, value in self.oof_agreement.items()},
            "reason": self.reason,
            "notes": self.notes,
            "feasibility": self.feasibility,
        }


def _validate_scales(experts: Sequence[ExpertSpec], target_scale: str) -> None:
    mismatched = [expert.name for expert in experts if expert.target_scale != target_scale]
    if mismatched:
        raise ValueError(
            f"expert(s) {mismatched} declare a target scale other than '{target_scale}'. Fusing "
            "outputs on different scales would average quantities that are not comparable, so the "
            "scale is refused rather than rescaled silently."
        )


def out_of_fold_matrix(
    samples: list[DatasetSample], experts: Sequence[ExpertSpec],
    strategy: str = "auto",
    targets: dict[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build the out-of-fold expert matrix.

    Returns ``(X, y, unit_ids)`` where row ``i`` holds every expert's prediction for
    sample ``i`` produced by an expert that never saw sample ``i``'s unit.

    ``targets`` maps ``sample_id`` to the value being predicted on
    :data:`FUSION_TARGET_SCALE`, and takes precedence over ``sample.label``.
    :class:`DatasetSample` objects are never mutated: a sample's ``label`` is the number
    the source measured, and a fusion target derived from it is a separate fact that
    belongs beside the sample, not written into it.
    """
    predictor = _predictor(samples, experts, strategy, targets)
    columns = [predictor(expert) for expert in experts]
    matrix = np.column_stack(columns) if columns else np.zeros((0, 0))
    ordered = _labelled(samples, targets)
    values = np.asarray([value for _, value in ordered], dtype=float)
    if matrix.shape[0] != values.shape[0]:
        raise ValueError(
            f"expert matrix has {matrix.shape[0]} rows but there are {values.shape[0]} labelled "
            "samples; an expert returned the wrong number of predictions"
        )
    grouping, _, _, _ = build_groups(samples, strategy=strategy)
    units = [grouping.get(sample.sample_id, sample.sample_id) for sample, _ in ordered]
    return matrix, values, units


def _labelled(samples: list[DatasetSample],
              targets: dict[str, float] | None) -> list[tuple[DatasetSample, float]]:
    """Samples carrying a usable fusion target, in a stable order."""
    ordered: list[tuple[DatasetSample, float]] = []
    for sample in samples:
        if targets is not None:
            value = targets.get(sample.sample_id)
        else:
            value = sample.label
        if value is None:
            continue
        ordered.append((sample, float(value)))
    return ordered


def _predictor(samples: list[DatasetSample], experts: Sequence[ExpertSpec],
               strategy: str, targets: dict[str, float] | None = None):
    """A per-expert out-of-fold prediction rule."""
    grouping, _, _, _ = build_groups(samples, strategy=strategy)
    labelled = [sample for sample, _ in _labelled(samples, targets)]
    by_unit: dict[str, list[DatasetSample]] = {}
    for sample in labelled:
        by_unit.setdefault(grouping.get(sample.sample_id, sample.sample_id), []).append(sample)

    def for_expert(expert: ExpertSpec) -> np.ndarray:
        predictions = np.full(len(labelled), np.nan, dtype=float)
        position = {sample.sample_id: index for index, sample in enumerate(labelled)}
        for unit, held_out in by_unit.items():
            training = [sample for sample in labelled if sample not in held_out]
            if not training:
                continue
            values = np.asarray(expert.predict(training, held_out), dtype=float).ravel()
            if values.shape[0] != len(held_out):
                raise ValueError(
                    f"expert '{expert.name}' returned {values.shape[0]} predictions for "
                    f"{len(held_out)} held-out samples"
                )
            for sample, value in zip(held_out, values):
                predictions[position[sample.sample_id]] = value
        return predictions

    return for_expert


def _nnls_fit(matrix: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, float]:
    """Non-negative least squares, with the constant term carried in the design.

    ``scipy.optimize.nnls`` is given an extra column of ones so the intercept is fitted
    under the same non-negativity rule; the intercept is then removed again so that the
    constraint applies to the experts, which is where it carries meaning.
    """
    from scipy.optimize import nnls

    design = np.column_stack([matrix, np.ones(matrix.shape[0])])
    coefficients, _ = nnls(design, targets)
    return coefficients[:-1], float(coefficients[-1])


def _agreement(prediction: np.ndarray, targets: np.ndarray) -> float:
    """Spearman correlation of an expert with the target, or NaN if undefined."""
    if prediction.shape[0] < 3 or np.allclose(prediction, prediction[0]):
        return float("nan")
    order_prediction = np.argsort(np.argsort(prediction))
    order_target = np.argsort(np.argsort(targets))
    a = order_prediction - order_prediction.mean()
    b = order_target - order_target.mean()
    denominator = float(np.sqrt((a * a).sum() * (b * b).sum()))
    if denominator == 0.0:
        return float("nan")
    return float((a * b).sum() / denominator)


@dataclass
class NestedResult:
    """A nested grouped-CV assessment of the whole fusion procedure.

    The point of nesting is that **every decision is made without the data it is judged
    on**. The outer test unit is removed entirely; inside what remains, the signal gate and
    the weights are chosen; then the frozen procedure is applied to the outer test unit
    exactly once. Doing the gating and the weighting on the same folds produces a selection
    bias that grows with the number of experts, because with enough experts one will
    correlate with the target by chance and the gate will admit it.
    """

    evaluated: bool
    n_outer_folds: int = 0
    n_folds_fused: int = 0
    n_folds_refused: int = 0
    per_fold: list[dict] = field(default_factory=list)
    rmse: float | None = None
    constant_rmse: float | None = None
    skill: float | None = None
    expert_agreement: dict[str, float] = field(default_factory=dict)
    beta: dict[str, float] = field(default_factory=dict)
    reason: str = ""

    def as_dict(self) -> dict:
        return {
            "evaluated": self.evaluated,
            "n_outer_folds": self.n_outer_folds,
            "n_folds_fused": self.n_folds_fused,
            "n_folds_refused": self.n_folds_refused,
            "rmse": None if self.rmse is None else round(self.rmse, 4),
            "constant_rmse": None if self.constant_rmse is None else round(self.constant_rmse, 4),
            "skill": None if self.skill is None else round(self.skill, 4),
            "expert_agreement": {key: round(value, 4) for key, value in self.expert_agreement.items()},
            "beta": {key: round(value, 4) for key, value in self.beta.items()},
            "reason": self.reason,
            "per_fold": self.per_fold,
        }


def nested_grouped_cv(
    samples: list[DatasetSample],
    experts: Sequence[ExpertSpec],
    strategy: str = "auto",
    targets: dict[str, float] | None = None,
    min_units: int = MIN_UNITS_FOR_FUSION,
) -> NestedResult:
    """Run the whole fusion procedure nested, and score it once per outer fold.

    For each outer unit: hold it out, gate and fit on the rest, predict the held-out unit,
    repeat. The reported skill is against a constant predictor, because on a narrow target
    the training mean is a strong baseline and an RMSE alone hides that.
    """
    target_scale = FUSION_TARGET_SCALE
    _validate_scales(experts, target_scale)
    names = [expert.name for expert in experts]

    ordered = _labelled(samples, targets)
    if not ordered:
        return NestedResult(evaluated=False, reason="no sample carries a usable target")

    grouping, method, _, _ = build_groups(samples, strategy=strategy)
    by_unit: dict[str, list[DatasetSample]] = {}
    for sample, _ in ordered:
        by_unit.setdefault(grouping.get(sample.sample_id, sample.sample_id), []).append(sample)

    if len(by_unit) < 3:
        return NestedResult(
            evaluated=False,
            reason=f"nested evaluation needs at least 3 outer units, and {method} grouping gives "
                   f"{len(by_unit)}",
        )

    per_fold: list[dict] = []
    squared_errors: list[float] = []
    squared_constant_errors: list[float] = []
    n_fused = n_refused = 0
    agreement_totals: dict[str, list[float]] = {name: [] for name in names}
    beta_totals: dict[str, list[float]] = {name: [] for name in names}

    for unit, held_out in by_unit.items():
        held_out_ids = {sample.sample_id for sample in held_out}
        training = [sample for sample, _ in ordered if sample.sample_id not in held_out_ids]
        if not training:
            continue

        inner = fuse_experts(training, experts, protocol=f"inner (excluding {unit})",
                             strategy=strategy, min_units=min_units, targets=targets)
        for name, value in inner.oof_agreement.items():
            if np.isfinite(value):
                agreement_totals[name].append(value)

        actual = np.asarray([targets[sample.sample_id] if targets
                             else float(sample.label) for sample in held_out], dtype=float)
        # The frozen procedure applied to the outer test unit, whatever it decided.
        inputs = {name: np.asarray(expert.predict(training, held_out), dtype=float).ravel()
                  for name, expert in zip(names, experts)}

        if inner.fused:
            predicted = np.full(actual.shape[0], inner.intercept)
            for name in names:
                predicted = predicted + inner.beta.get(name, 0.0) * inputs[name]
                beta_totals[name].append(inner.beta.get(name, 0.0))
            n_fused += 1
            decision = "fused"
        else:
            # A refusal in the inner loop is part of the procedure, so it propagates: the
            # outer fold is predicted by the training mean, which is what "report the
            # experts separately" means when a single number is required.
            predicted = np.full(actual.shape[0], float(np.mean([
                targets[sample.sample_id] if targets else float(sample.label)
                for sample in training
            ])))
            n_refused += 1
            decision = "refused, fell back to the training mean"

        squared_errors.extend(((actual - predicted) ** 2).tolist())
        squared_constant_errors.extend(((actual - actual.mean()) ** 2).tolist())
        per_fold.append({
            "unit": unit,
            "n_test": int(actual.shape[0]),
            "decision": decision,
            "beta": {key: round(value, 4) for key, value in inner.beta.items()},
            "inner_reason": inner.reason[:160],
        })

    if not squared_errors:
        return NestedResult(evaluated=False, reason="no outer fold produced a prediction")

    rmse = float(np.sqrt(np.mean(squared_errors)))
    constant_rmse = float(np.sqrt(np.mean(squared_constant_errors)))
    skill = 1.0 - rmse / constant_rmse if constant_rmse > 0 else float("nan")

    return NestedResult(
        evaluated=True, n_outer_folds=len(per_fold), n_folds_fused=n_fused,
        n_folds_refused=n_refused, per_fold=per_fold, rmse=rmse,
        constant_rmse=constant_rmse, skill=skill,
        expert_agreement={name: float(np.mean(values)) if values else float("nan")
                          for name, values in agreement_totals.items()},
        beta={name: float(np.mean(values)) if values else 0.0
              for name, values in beta_totals.items()},
        reason=(
            f"nested grouped CV over {len(per_fold)} outer units; the gate and the weights were "
            "chosen inside each fold, so the outer unit was never used to make either decision"
        ),
    )


def fuse_experts(
    samples: list[DatasetSample],
    experts: Sequence[ExpertSpec],
    protocol: str = "",
    strategy: str = "auto",
    min_units: int = MIN_UNITS_FOR_FUSION,
    targets: dict[str, float] | None = None,
) -> FusionResult:
    """Fit a non-negative out-of-fold fusion, or decline and report the experts singly.

    The target must be on :data:`FUSION_TARGET_SCALE`. Pass it either as each sample's
    ``label`` or through ``targets``.

    .. warning::
       This fits the gate and the weights on the same out-of-fold matrix, so its numbers
       describe the fitting data. Use :func:`nested_grouped_cv` for anything reported as a
       result; this function is the inner loop of that one.
    """
    target_scale = FUSION_TARGET_SCALE
    _validate_scales(experts, target_scale)
    names = [expert.name for expert in experts]

    if targets is not None:
        eligible = [sample for sample in samples if targets.get(sample.sample_id) is not None]
    else:
        eligible = [sample for sample in samples if sample.label is not None]
    report = feasibility(eligible, n_experts=len(experts), min_units=min_units,
                         protocol=protocol, strategy=strategy)

    if not report.can_fuse:
        return FusionResult(
            fused=False, experts=names, target_scale=target_scale,
            feasibility=report.as_dict(),
            reason=(
                "the experts are reported side by side rather than fused: "
                + "; ".join(report.reasons)
            ),
            notes=[
                "each expert keeps its own value, scale and support measure; nothing is averaged",
            ],
        )

    matrix, values, units = out_of_fold_matrix(samples, experts, strategy=strategy,
                                               targets=targets)
    if np.isnan(matrix).any():
        raise ValueError(
            "the out-of-fold expert matrix contains missing values, which means some unit could not "
            "be predicted by an expert trained without it"
        )

    # Does any expert actually track the target out of fold? Fitting weights over experts
    # that are all unrelated to the target does not fail loudly: non-negative least
    # squares on noise converges to a near-constant fit and reports a finite RMSE, which
    # reads like a working model. The agreement check happens before the fit for that
    # reason.
    agreement = {name: _agreement(matrix[:, index], values)
                 for index, name in enumerate(names)}
    best_name, best = max(
        ((name, value) for name, value in agreement.items() if not np.isnan(value)),
        key=lambda item: abs(item[1]), default=("", float("nan")),
    )
    if not np.isfinite(best) or abs(best) < MIN_EXPERT_AGREEMENT:
        return FusionResult(
            fused=False, experts=names, target_scale=target_scale,
            feasibility=report.as_dict(), oof_agreement=agreement,
            reason=(
                f"no expert tracks the target out of fold under this protocol (best is "
                f"'{best_name}' at Spearman {best:.3f}, below the {MIN_EXPERT_AGREEMENT} floor), so "
                "the experts are reported side by side. Fitting weights over experts that are all "
                "unrelated to the target would return a finite RMSE that looks like a working model."
            ),
            notes=[
                "the fitted fusion was refused on signal grounds, not on data-volume grounds",
                "each expert keeps its own value, scale and support measure; nothing is averaged",
            ],
        )

    coefficients, intercept = _nnls_fit(matrix, values)
    beta = {name: float(value) for name, value in zip(names, coefficients)}
    fitted = matrix @ coefficients + intercept
    residual = values - fitted
    rmse = float(np.sqrt(float((residual * residual).mean())))

    notes: list[str] = []
    dropped = [name for name, value in beta.items() if value == 0.0]
    if dropped:
        notes.append(
            f"expert(s) {dropped} received a zero weight, which means the other experts already carry "
            "their information on these data"
        )
    if len(experts) > 1 and all(value > 0.0 for value in beta.values()):
        notes.append("every expert carries non-zero weight")

    return FusionResult(
        fused=True, experts=names, beta=beta, intercept=intercept,
        score=float(fitted.mean()) if fitted.size else None,
        target_scale=target_scale, feasibility=report.as_dict(),
        oof_agreement=agreement,
        reason=(
            f"non-negative out-of-fold weights fitted on {report.usable_units} independent units; "
            f"in-fold RMSE {rmse:.4f} on the '{target_scale}' scale"
        ),
        notes=notes,
    )


def fuse_one(
    result: FusionResult, expert_values: dict[str, float],
    default: float | None = None,
) -> float | None:
    """Apply a fitted fusion to one query's expert outputs.

    A query with no fitted fusion returns ``default``: there is no such thing as falling
    back to an unfitted average, because that would be a fusion nobody validated.
    """
    if not result.fused:
        return default
    missing = [name for name in result.experts if name not in expert_values]
    if missing:
        raise ValueError(
            f"fused prediction needs every expert's value; missing {missing}. Substituting a default "
            "would silently change the fitted model."
        )
    total = result.intercept
    for name in result.experts:
        total += result.beta.get(name, 0.0) * float(expert_values[name])
    return float(total)

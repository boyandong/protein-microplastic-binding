"""Stage 1 evaluation semantics: within-fold rank correlation against a permutation null.

Why not a pooled out-of-fold correlation
----------------------------------------
Each fold produces its own fitted model, ``f^(-k)``. Their intercepts and output scales
differ, and the fold-level structure of the target differs too. Concatenating the held-out
predictions and correlating once therefore ranks proteins partly by *which fold they came
from* — an ordering no model produced. During Stage 0 this was not hypothetical: on the
amine contrast the concatenated statistic was −0.087 while every per-fold value was
positive, and it credited a train-mean control with +0.245 even though that control cannot
rank anything at all.

The endpoint
------------
The primary observation is one number per fold::

    rho_k = spearman(y_test_k, yhat_test_k)

summarised by the pre-declared, test-size-weighted mean::

    rho_bar = sum_k n_k * rho_k / sum_k n_k

Every ``rho_k`` is reported alongside it. The question Stage 1 asks is whether ``rho_k > 0``
recurs across independent held-out clusters, not whether one pooled scalar looks large.

What each baseline is for
-------------------------
A constant predictor has no ranking, so its rank correlation is **undefined** — reported as
``None``, never as 0.0, because 0.0 would claim a measurement that was never made. The
training mean is the natural baseline for *error*, so it is used for RMSE. Rank signal is
tested against a label permutation null recomputed with the identical fold structure.

No custom re-ranking or fold-standardisation is applied. The statistics are fixed here,
before Stage 1 runs, so that no transformation can be chosen after seeing a result.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def rankdata(values: np.ndarray) -> np.ndarray:
    """Average ranks, ties shared. Matches ``scipy.stats.rankdata(method='average')``."""
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=float)
    sorted_values = values[order]
    index = 0
    while index < values.size:
        end = index
        while end + 1 < values.size and sorted_values[end + 1] == sorted_values[index]:
            end += 1
        ranks[order[index:end + 1]] = 0.5 * (index + end) + 1.0
        index = end + 1
    return ranks


def spearman(first, second) -> float | None:
    """Spearman rho with ties averaged, or None when either side is constant.

    ``None`` is the honest answer for a constant arm: with no ranking there is no rank
    correlation to measure, and returning 0.0 would record a number that was never
    computed.
    """
    a = np.asarray(first, dtype=float)
    b = np.asarray(second, dtype=float)
    if a.size != b.size or a.size < 3:
        return None
    ra, rb = rankdata(a), rankdata(b)
    if float(ra.std()) <= 1e-12 or float(rb.std()) <= 1e-12:
        return None
    aa, bb = ra - ra.mean(), rb - rb.mean()
    denominator = float(np.sqrt((aa * aa).sum() * (bb * bb).sum()))
    if denominator <= 0.0:
        return None
    value = float((aa * bb).sum() / denominator)
    return value if np.isfinite(value) else None


def rmse(predictions, targets) -> float:
    a = np.asarray(predictions, dtype=float)
    b = np.asarray(targets, dtype=float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


@dataclass
class FoldResult:
    fold: int
    n_test: int
    rho: float | None
    rmse: float
    rmse_mean_baseline: float
    predictions: list = field(default_factory=list)
    targets: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "fold": self.fold,
            "n_test": self.n_test,
            "rho": self.rho,
            "rho_defined": self.rho is not None,
            "rmse": round(self.rmse, 6),
            "rmse_mean_baseline": round(self.rmse_mean_baseline, 6),
            "rmse_skill": (
                round(1.0 - self.rmse / self.rmse_mean_baseline, 6)
                if self.rmse_mean_baseline > 0 else None
            ),
        }


@dataclass
class Evaluation:
    """One arm's per-fold result, with the pre-declared summary."""

    arm: str
    folds: list[FoldResult] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def defined_rho(self) -> list[float]:
        return [fold.rho for fold in self.folds if fold.rho is not None]

    @property
    def aggregate_rho(self) -> float | None:
        """Test-size-weighted mean of the defined per-fold rho values."""
        pairs = [(fold.n_test, fold.rho) for fold in self.folds if fold.rho is not None]
        if not pairs:
            return None
        weights = sum(weight for weight, _ in pairs)
        if weights <= 0:
            return None
        return float(sum(weight * value for weight, value in pairs) / weights)

    @property
    def unweighted_mean_rho(self) -> float | None:
        values = self.defined_rho
        return float(np.mean(values)) if values else None

    @property
    def rho_spread(self) -> float | None:
        values = self.defined_rho
        return float(np.std(values, ddof=1)) if len(values) > 1 else None

    @property
    def positive_folds(self) -> int:
        return sum(1 for value in self.defined_rho if value > 0)

    def as_dict(self) -> dict:
        return {
            "arm": self.arm,
            "primary_metric": "within-fold Spearman rho",
            "aggregate_rho": self.aggregate_rho,
            "aggregate_definition": "sum_k n_k * rho_k / sum_k n_k over folds with a defined rho",
            "per_fold_rho": [fold.rho for fold in self.folds],
            "n_folds_with_defined_rho": len(self.defined_rho),
            "unweighted_mean_rho": self.unweighted_mean_rho,
            "rho_spread": self.rho_spread,
            "positive_folds": self.positive_folds,
            "folds": [fold.as_dict() for fold in self.folds],
            "notes": self.notes,
        }


def evaluate_folds(fold_payloads: list[dict], arm: str = "treatment") -> Evaluation:
    """Build an Evaluation from per-fold prediction/target pairs.

    ``fold_payloads`` items are ``{"fold", "test_idx", "predictions", "targets"}``. The
    mean baseline is the training mean, which the caller supplies as part of the
    predictions of the control arm; here it is recomputed per fold from the targets so
    the RMSE comparison is like-for-like even if only one arm is passed.
    """
    evaluation = Evaluation(arm=arm)
    for payload in fold_payloads:
        predictions = np.asarray(payload["predictions"], dtype=float)
        targets = np.asarray(payload["targets"], dtype=float)
        if predictions.size == 0:
            continue
        mean_baseline = float(targets.mean())
        evaluation.folds.append(FoldResult(
            fold=int(payload["fold"]),
            n_test=int(predictions.size),
            rho=spearman(predictions, targets),
            rmse=rmse(predictions, targets),
            rmse_mean_baseline=rmse(np.full(targets.size, mean_baseline), targets),
            predictions=[float(v) for v in predictions],
            targets=[float(v) for v in targets],
        ))
    if not evaluation.defined_rho:
        evaluation.notes.append(
            "no fold yielded a defined rho: the arm is constant within every fold, so it "
            "ranks nothing. RMSE is still reported; the rank endpoint is undefined"
        )
    return evaluation


def permutation_null(fold_rhos_per_permutation: list[list[float | None]],
                     n_tests: list[int]) -> dict:
    """Summarise a permutation null built with the identical fold structure.

    The caller supplies, for each permutation, the per-fold rho values it obtained after
    shuffling the labels, and the fold sizes. The null statistic is aggregated with the
    same test-size weighting as the observed one, so the comparison is like-for-like.
    """
    null_values: list[float] = []
    for per_fold in fold_rhos_per_permutation:
        pairs = [(size, value) for size, value in zip(n_tests, per_fold, strict=False)
                 if value is not None]
        if not pairs:
            continue
        weights = sum(weight for weight, _ in pairs)
        if weights > 0:
            null_values.append(sum(weight * value for weight, value in pairs) / weights)
    array = np.asarray(null_values, dtype=float)
    if array.size == 0:
        return {"n_permutations": 0, "values": [], "note": "no permutation produced a defined value"}
    return {
        "n_permutations": int(array.size),
        "values": [float(v) for v in array],
        "mean": float(array.mean()),
        "sd": float(array.std(ddof=1)) if array.size > 1 else None,
        "percentile_95": float(np.percentile(array, 95)),
        "max": float(array.max()),
    }


def exceeds_null(observed: float | None, null: dict) -> bool | None:
    """The pre-declared primary test: does the observed statistic clear the null's 95th?"""
    if observed is None or not null.get("values"):
        return None
    return bool(observed > null["percentile_95"])


def stability(observed: Evaluation) -> dict:
    """The fold-direction condition. Not a significance test — a description.

    A result carried by one fold, or one whose folds disagree in sign, is reported as
    such rather than summarised away by the aggregate.
    """
    values = observed.defined_rho
    if not values:
        return {"evaluable": False, "reason": "no defined per-fold rho"}
    positive = sum(1 for value in values if value > 0)
    largest = max(values)
    total = sum(values)
    return {
        "evaluable": True,
        "n_folds": len(values),
        "positive_folds": positive,
        "all_folds_positive": positive == len(values),
        "majority_positive": positive > len(values) / 2,
        "spread": float(np.std(values, ddof=1)) if len(values) > 1 else None,
        "largest_fold_share_of_total": (largest / total) if total != 0 else None,
        "carried_by_one_fold": bool(
            len(values) > 1 and total > 0 and largest / total > 0.6
        ),
    }

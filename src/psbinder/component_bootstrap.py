"""Paired, component-level bootstrap for comparing two representations.

The question Stage 1F-B asks is a *paired* one:

    D = weighted_rho(representation A) - weighted_rho(representation B)

on the same proteins, the same folds and the same held-out targets. The only
difference between the two arms is the feature matrix.

Why the resampling unit is the homology component
-------------------------------------------------

Proteins inside one component are, by construction of the split, similar enough in
sequence that they are held out together. Their errors are therefore not
independent, and resampling proteins individually would treat 271 correlated
observations as 271 independent ones, narrowing the interval for a reason that has
nothing to do with the data. The component is the unit the split already respects,
so it is the unit the interval must respect too.

The algorithm, frozen before any Stage 1F-B result exists
---------------------------------------------------------

For each of ``B`` draws:

1. for every held-out fold, resample that fold's *components* with replacement,
   keeping the fold's component count fixed;
2. take the resampled components' member proteins, with their held-out targets and
   **both** arms' predictions, so the pairing is preserved exactly;
3. recompute each fold's rank correlation for both arms on the same resampled rows;
4. aggregate with the pre-declared test-size weighting, using the resampled sizes;
5. record ``D`` and each arm's aggregate.

The percentile interval is reported for ``D`` and for each arm. Nothing here forms
a hypothesis test: no p-value is produced, and the interval is described as a
percentile bootstrap interval, not as a confidence statement with a nominal
coverage guarantee. A fold whose resample yields an undefined rank correlation —
a constant resampled target, or fewer than three rows — is dropped from that draw's
aggregation exactly as the point estimate drops it, and the number of draws that
lost every fold is reported rather than hidden.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .stage1_evaluation import spearman

#: Draw count, fixed by the mandate before any Stage 1F-B result exists.
N_BOOTSTRAP_DRAWS = 5000

#: Percentiles reported. 2.5/97.5 is the 95% percentile interval.
DEFAULT_CI_PERCENTILES = (2.5, 97.5)


class BootstrapError(ValueError):
    """The bootstrap was asked for something undefined."""


@dataclass(frozen=True)
class FoldPairs:
    """One held-out fold's proteins, their component, target and two predictions."""

    fold: int
    component_ids: np.ndarray
    targets: np.ndarray
    predictions_a: np.ndarray
    predictions_b: np.ndarray

    @property
    def n(self) -> int:
        return int(self.targets.size)

    def unique_components(self) -> np.ndarray:
        return np.unique(self.component_ids)


def build_fold_pairs(payload: dict, proteins: list[str], component_of: dict[str, str],
                     predictions_a: np.ndarray, predictions_b: np.ndarray) -> FoldPairs:
    """Assemble a fold's paired rows from a probe payload and a shared protein order."""
    test_idx = np.asarray(payload["test_idx"], dtype=int)
    component_ids = np.asarray([component_of[proteins[i]] for i in test_idx], dtype=object)
    return FoldPairs(
        fold=int(payload["fold"]),
        component_ids=component_ids,
        targets=np.asarray(payload["targets"], dtype=float),
        predictions_a=np.asarray(predictions_a, dtype=float),
        predictions_b=np.asarray(predictions_b, dtype=float),
    )


def weighted_aggregate(pairs: list[tuple[int, float | None]]) -> float | None:
    """``sum_k n_k * rho_k / sum_k n_k`` over entries with a defined rho.

    The same aggregation the Stage 1 protocol froze, so a bootstrap draw and the
    point estimate are summarised by one rule and not two.
    """
    defined = [(size, value) for size, value in pairs if value is not None]
    if not defined:
        return None
    total = sum(size for size, _ in defined)
    if total <= 0:
        return None
    return float(sum(size * value for size, value in defined) / total)


def evaluate_pairs(pairs: list[FoldPairs], arm: str = "a") -> dict:
    """Point estimate for one arm: every per-fold rho plus the weighted aggregate."""
    per_fold: list[dict] = []
    aggregate_input: list[tuple[int, float | None]] = []
    for fold in pairs:
        predictions = fold.predictions_a if arm == "a" else fold.predictions_b
        value = spearman(predictions, fold.targets)
        per_fold.append({"fold": fold.fold, "n_test": fold.n, "rho": value,
                         "n_components": int(fold.unique_components().size)})
        aggregate_input.append((fold.n, value))
    return {"per_fold": per_fold,
            "weighted_aggregate": weighted_aggregate(aggregate_input),
            "n_folds_with_defined_rho": sum(1 for _, value in aggregate_input
                                            if value is not None)}


def _resample_indices(fold: FoldPairs, rng: np.random.Generator) -> np.ndarray:
    """Component-level resample of one fold, preserving member proteins."""
    components = fold.unique_components()
    chosen = rng.choice(components.size, size=components.size, replace=True)
    positions = [np.flatnonzero(fold.component_ids == components[j]) for j in chosen]
    return np.concatenate(positions)


def paired_component_bootstrap(pairs_a: list[FoldPairs], pairs_b: list[FoldPairs],
                               n_draws: int = N_BOOTSTRAP_DRAWS, seed: int = 0,
                               percentiles: tuple[float, float] = DEFAULT_CI_PERCENTILES) -> dict:
    """Percentile bootstrap interval for ``D = aggregate_a - aggregate_b``.

    ``pairs_a`` and ``pairs_b`` must describe the same folds and the same proteins in
    the same order; that is checked rather than assumed, because a silent misalignment
    would produce a plausible-looking interval for a comparison that was never made.
    """
    if len(pairs_a) != len(pairs_b):
        raise BootstrapError(f"fold count differs: {len(pairs_a)} vs {len(pairs_b)}")
    if n_draws <= 0:
        raise BootstrapError("n_draws must be positive")
    for left, right in zip(pairs_a, pairs_b, strict=True):
        if left.fold != right.fold:
            raise BootstrapError(f"fold labels differ: {left.fold} vs {right.fold}")
        if not np.array_equal(left.component_ids, right.component_ids):
            raise BootstrapError(f"fold {left.fold}: component ids are not aligned")
        if not np.array_equal(left.targets, right.targets):
            raise BootstrapError(f"fold {left.fold}: targets are not aligned")

    rng = np.random.default_rng(seed)
    draws_a: list[float] = []
    draws_b: list[float] = []
    draws_d: list[float] = []
    skipped = 0

    for _ in range(n_draws):
        aggregate_input_a: list[tuple[int, float | None]] = []
        aggregate_input_b: list[tuple[int, float | None]] = []
        for left, right in zip(pairs_a, pairs_b, strict=True):
            index = _resample_indices(left, rng)
            targets = left.targets[index]
            value_a = spearman(left.predictions_a[index], targets)
            value_b = spearman(right.predictions_b[index], targets)
            size = int(index.size)
            aggregate_input_a.append((size, value_a))
            aggregate_input_b.append((size, value_b))
        value_a = weighted_aggregate(aggregate_input_a)
        value_b = weighted_aggregate(aggregate_input_b)
        if value_a is None or value_b is None:
            skipped += 1
            continue
        draws_a.append(value_a)
        draws_b.append(value_b)
        draws_d.append(value_a - value_b)

    point_a = evaluate_pairs(pairs_a, "a")
    point_b = evaluate_pairs(pairs_b, "b")
    observed_d = (
        None if point_a["weighted_aggregate"] is None or point_b["weighted_aggregate"] is None
        else point_a["weighted_aggregate"] - point_b["weighted_aggregate"]
    )

    def interval(values: list[float]) -> dict:
        array = np.asarray(values, dtype=float)
        if array.size == 0:
            return {"low": None, "high": None, "n_used": 0}
        low, high = np.percentile(array, percentiles)
        return {"low": float(low), "high": float(high), "n_used": int(array.size)}

    array_d = np.asarray(draws_d, dtype=float)
    return {
        "unit": "homology component, resampled within held-out fold",
        "n_draws_requested": int(n_draws),
        "n_draws_used": int(array_d.size),
        "n_draws_skipped": int(skipped),
        "seed": int(seed),
        "percentiles": list(percentiles),
        "point_estimate": {
            "aggregate_a": point_a["weighted_aggregate"],
            "aggregate_b": point_b["weighted_aggregate"],
            "D": observed_d,
            "per_fold_a": point_a["per_fold"],
            "per_fold_b": point_b["per_fold"],
        },
        "D": {
            "mean": float(array_d.mean()) if array_d.size else None,
            "sd": float(array_d.std(ddof=1)) if array_d.size > 1 else None,
            "ci": interval(draws_d),
            "fraction_above_zero": (
                float((array_d > 0).mean()) if array_d.size else None),
            "values": [float(v) for v in draws_d],
        },
        "aggregate_a": interval(draws_a),
        "aggregate_b": interval(draws_b),
        "note": (
            "percentile bootstrap interval, not a hypothesis test and not a coverage "
            "guarantee; D is paired because both arms' predictions are taken on the same "
            "resampled rows"
        ),
    }


def classify_difference(result: dict) -> dict:
    """Apply the mandate's pre-frozen reading of ``D``.

    A: the interval for D excludes zero on the positive side.
    B: the interval contains zero — the data do not support an advantage.
    C: the interval excludes zero on the negative side.

    The wording of each verdict is fixed here, before any measurement, so that it
    cannot be softened or strengthened after seeing D.
    """
    interval = result.get("D", {}).get("ci", {})
    low, high = interval.get("low"), interval.get("high")
    if low is None or high is None:
        return {"verdict": "UNDEFINED",
                "statement": "no bootstrap draw produced a defined difference"}
    if low > 0:
        return {
            "verdict": "A",
            "statement": ("ESM representation contains transferable information beyond the "
                          "mature literature descriptor baseline"),
        }
    if high < 0:
        return {
            "verdict": "C",
            "statement": ("the mature literature descriptor baseline is better on this "
                          "branch; the ESM representation is not rescued"),
        }
    return {
        "verdict": "B",
        "statement": ("Current data do not support an ESM-specific advantage beyond mature "
                      "protein descriptors."),
    }

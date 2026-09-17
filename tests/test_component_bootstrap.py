"""The paired component bootstrap: unit, pairing, validation, and its frozen reading.

The bootstrap produces the interval that Stage 1F-B's verdict depends on, so the
things that could silently invalidate it are tested here rather than argued in prose:
that the resampling unit really is the homology component, that the two arms are
resampled on identical rows, that a misalignment raises instead of producing a
plausible number, and that the interval is not dressed up as a hypothesis test.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from psbinder import component_bootstrap as CB  # noqa: E402


def _fold(fold: int, components: list[str], targets, predictions_a, predictions_b) -> CB.FoldPairs:
    return CB.FoldPairs(
        fold=fold,
        component_ids=np.asarray(components, dtype=object),
        targets=np.asarray(targets, dtype=float),
        predictions_a=np.asarray(predictions_a, dtype=float),
        predictions_b=np.asarray(predictions_b, dtype=float),
    )


def _two_folds(seed: int = 0, with_signal: bool = True):
    rng = np.random.default_rng(seed)
    folds = []
    for fold in range(2):
        components = [f"f{fold}c{i // 3}" for i in range(12)]
        targets = rng.normal(size=12)
        noise = rng.normal(size=12)
        predictions_a = targets + 0.1 * noise if with_signal else noise
        predictions_b = noise
        folds.append(_fold(fold, components, targets, predictions_a, predictions_b))
    return folds


# ---------------------------------------------------------------------------
# the resampling unit
# ---------------------------------------------------------------------------


def test_resampling_takes_whole_components():
    fold = _fold(0, ["c1", "c2", "c2", "c2"], [1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4])
    rng = np.random.default_rng(0)
    observed = {int(CB._resample_indices(fold, rng).size) for _ in range(200)}
    # Two components of sizes 1 and 3, drawn with replacement: 1+1, 1+3 or 3+3 rows.
    # Never 5, and never a size that could only come from splitting a component.
    assert observed <= {2, 4, 6}
    assert observed == {2, 4, 6}


def test_a_fold_with_one_component_is_reproduced_exactly_by_every_draw():
    """Component resampling of a single component can only return that component."""
    fold = _fold(0, ["only"] * 8, np.arange(8.0), np.arange(8.0), np.arange(8.0))
    rng = np.random.default_rng(1)
    for _ in range(50):
        index = CB._resample_indices(fold, rng)
        assert index.size == 8
        assert sorted(index.tolist()) == list(range(8))


def test_resampling_never_mixes_rows_from_different_components():
    fold = _fold(0, ["a", "a", "b", "b", "c"], [1, 2, 3, 4, 5], [1, 2, 3, 4, 5], [1, 2, 3, 4, 5])
    rng = np.random.default_rng(2)
    for _ in range(100):
        index = set(CB._resample_indices(fold, rng).tolist())
        # Each component is all-in or all-out.
        for component_positions in ({0, 1}, {2, 3}, {4}):
            assert component_positions <= index or not (component_positions & index)


# ---------------------------------------------------------------------------
# pairing and alignment
# ---------------------------------------------------------------------------


def test_identical_arms_produce_a_difference_of_exactly_zero_in_every_draw():
    rng = np.random.default_rng(3)
    folds = []
    for fold in range(2):
        targets = rng.normal(size=12)
        predictions = rng.normal(size=12)
        folds.append(_fold(fold, [f"c{i // 3}" for i in range(12)], targets,
                           predictions, predictions.copy()))
    result = CB.paired_component_bootstrap(folds, folds, n_draws=200, seed=7)
    assert result["point_estimate"]["D"] == pytest.approx(0.0)
    assert result["D"]["values"]
    assert all(value == pytest.approx(0.0) for value in result["D"]["values"])


def test_misaligned_folds_raise():
    folds_a = _two_folds()
    folds_b = _two_folds()
    broken = list(folds_b)
    broken[0] = _fold(99, broken[0].component_ids, broken[0].targets,
                      broken[0].predictions_a, broken[0].predictions_b)
    with pytest.raises(CB.BootstrapError):
        CB.paired_component_bootstrap(folds_a, broken, n_draws=10, seed=0)


def test_misaligned_components_raise():
    folds_a = _two_folds()
    folds_b = _two_folds()
    broken = list(folds_b)
    components = np.asarray(["zzz"] * broken[1].n, dtype=object)
    broken[1] = _fold(1, components, broken[1].targets,
                      broken[1].predictions_a, broken[1].predictions_b)
    with pytest.raises(CB.BootstrapError):
        CB.paired_component_bootstrap(folds_a, broken, n_draws=10, seed=0)


def test_misaligned_targets_raise():
    folds_a = _two_folds()
    folds_b = _two_folds()
    broken = list(folds_b)
    broken[0] = _fold(0, broken[0].component_ids, np.zeros(broken[0].n),
                      broken[0].predictions_a, broken[0].predictions_b)
    with pytest.raises(CB.BootstrapError):
        CB.paired_component_bootstrap(folds_a, broken, n_draws=10, seed=0)


def test_a_different_number_of_folds_raises():
    folds_a = _two_folds()
    with pytest.raises(CB.BootstrapError):
        CB.paired_component_bootstrap(folds_a, folds_a[:1], n_draws=10, seed=0)


def test_zero_draws_raises():
    folds = _two_folds()
    with pytest.raises(CB.BootstrapError):
        CB.paired_component_bootstrap(folds, folds, n_draws=0, seed=0)


# ---------------------------------------------------------------------------
# the statistic
# ---------------------------------------------------------------------------


def test_weighted_aggregate_matches_the_pre_declared_formula():
    pairs = [(10, 0.5), (30, -0.1), (5, None)]
    expected = (10 * 0.5 + 30 * -0.1) / 40
    assert CB.weighted_aggregate(pairs) == pytest.approx(expected)


def test_weighted_aggregate_is_none_when_nothing_is_defined():
    assert CB.weighted_aggregate([(3, None), (4, None)]) is None
    assert CB.weighted_aggregate([]) is None


def test_point_estimate_reports_every_per_fold_value():
    folds = _two_folds()
    result = CB.paired_component_bootstrap(folds, folds, n_draws=20, seed=0)
    assert [row["fold"] for row in result["point_estimate"]["per_fold_a"]] == [0, 1]
    assert all(row["n_components"] == 4 for row in result["point_estimate"]["per_fold_a"])


def test_interval_brackets_the_point_estimate_most_of_the_time():
    folds_a = _two_folds()
    rng = np.random.default_rng(11)
    folds_b = []
    for fold in folds_a:
        folds_b.append(_fold(fold.fold, fold.component_ids, fold.targets,
                             rng.normal(size=fold.n), rng.normal(size=fold.n)))
    result = CB.paired_component_bootstrap(folds_a, folds_b, n_draws=500, seed=5)
    low = result["D"]["ci"]["low"]
    high = result["D"]["ci"]["high"]
    assert low <= high
    assert low <= result["D"]["mean"] <= high


def test_a_strong_signal_produces_an_interval_that_excludes_zero():
    folds_a = _two_folds(with_signal=True)
    rng = np.random.default_rng(12)
    folds_b = []
    for fold in folds_a:
        folds_b.append(_fold(fold.fold, fold.component_ids, fold.targets,
                             rng.normal(size=fold.n), rng.normal(size=fold.n)))
    result = CB.paired_component_bootstrap(folds_a, folds_b, n_draws=300, seed=5)
    assert result["D"]["ci"]["low"] > 0
    assert CB.classify_difference(result)["verdict"] == "A"


def test_the_interval_centres_on_zero_when_neither_arm_carries_information():
    """Two arms of pure noise are exchangeable, so the interval must straddle zero.

    Note that ``_two_folds`` is *not* usable here: its two columns are ``targets + noise``
    and ``noise``, so passing the same fold object as both arms would compare a signal
    against a non-signal. The two arms have to be built separately.
    """
    rng = np.random.default_rng(20)
    folds_a, folds_b = [], []
    for fold in range(4):
        size = 30
        targets = rng.normal(size=size)
        components = [f"f{fold}c{i // 3}" for i in range(size)]
        folds_a.append(_fold(fold, components, targets,
                             rng.normal(size=size), rng.normal(size=size)))
        folds_b.append(_fold(fold, components, targets,
                             rng.normal(size=size), rng.normal(size=size)))

    result = CB.paired_component_bootstrap(folds_a, folds_b, n_draws=500, seed=5)
    assert result["D"]["ci"]["low"] <= 0.0 <= result["D"]["ci"]["high"]
    assert CB.classify_difference(result)["verdict"] == "B"


# ---------------------------------------------------------------------------
# determinism and honest reporting
# ---------------------------------------------------------------------------


def test_the_same_seed_reproduces_the_same_draws():
    folds_a = _two_folds()
    rng = np.random.default_rng(13)
    folds_b = [_fold(fold.fold, fold.component_ids, fold.targets,
                     rng.normal(size=fold.n), rng.normal(size=fold.n)) for fold in folds_a]
    first = CB.paired_component_bootstrap(folds_a, folds_b, n_draws=100, seed=99)
    second = CB.paired_component_bootstrap(folds_a, folds_b, n_draws=100, seed=99)
    assert first["D"]["values"] == second["D"]["values"]


def test_a_different_seed_gives_different_draws():
    folds_a = _two_folds()
    rng = np.random.default_rng(14)
    folds_b = [_fold(fold.fold, fold.component_ids, fold.targets,
                     rng.normal(size=fold.n), rng.normal(size=fold.n)) for fold in folds_a]
    first = CB.paired_component_bootstrap(folds_a, folds_b, n_draws=100, seed=1)
    second = CB.paired_component_bootstrap(folds_a, folds_b, n_draws=100, seed=2)
    assert first["D"]["values"] != second["D"]["values"]


def test_degenerate_draws_are_counted_and_not_hidden():
    tiny = _fold(0, ["a", "b"], [1.0, 2.0], [1.0, 2.0], [2.0, 1.0])
    result = CB.paired_component_bootstrap([tiny], [tiny], n_draws=50, seed=0)
    assert result["n_draws_requested"] == 50
    assert result["n_draws_used"] == 0
    assert result["n_draws_skipped"] == 50
    assert result["D"]["ci"] == {"low": None, "high": None, "n_used": 0}
    assert CB.classify_difference(result)["verdict"] == "UNDEFINED"


def test_the_result_is_not_dressed_up_as_a_hypothesis_test():
    folds = _two_folds()
    result = CB.paired_component_bootstrap(folds, folds, n_draws=20, seed=0)
    flat = repr(result).lower()
    assert "p_value" not in flat
    assert "p-value" not in flat
    assert "significant" not in flat
    assert "percentile bootstrap interval, not a hypothesis test" in result["note"]
    assert result["unit"] == "homology component, resampled within held-out fold"


def test_the_frozen_draw_count_and_percentiles():
    assert CB.N_BOOTSTRAP_DRAWS == 5000
    assert CB.DEFAULT_CI_PERCENTILES == (2.5, 97.5)


# ---------------------------------------------------------------------------
# the pre-frozen reading of D
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "low,high,expected",
    [(0.05, 0.31, "A"), (-0.31, -0.05, "C"), (-0.04, 0.22, "B"), (0.0, 0.22, "B")],
)
def test_classification_follows_the_interval(low, high, expected):
    result = {"D": {"ci": {"low": low, "high": high}}}
    assert CB.classify_difference(result)["verdict"] == expected


def test_the_b_verdict_never_says_the_esm_representation_failed():
    statement = CB.classify_difference({"D": {"ci": {"low": -0.04, "high": 0.2}}})["statement"]
    assert "do not support an ESM-specific advantage" in statement
    assert "failed" not in statement.lower()


def test_the_c_verdict_does_not_permit_a_rescue():
    statement = CB.classify_difference({"D": {"ci": {"low": -0.3, "high": -0.05}}})["statement"]
    assert "not rescued" in statement

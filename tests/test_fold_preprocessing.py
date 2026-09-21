"""The Stage 1F probe: train-fold-only scaling, and the frozen zero-variance rule.

Two claims are being pinned here.

**No scaling leakage.** The mean and the standard deviation may be computed from the
training fold and nowhere else. The test that matters is not "the code looks right"
but "changing the held-out rows cannot change the fitted statistics or the transformed
training rows".

**The zero-variance rule cannot affect any number.** A constant training column is
dropped. The alternative — leave it in as a constant zero, which is what a stock
``StandardScaler`` does — is shown numerically to give identical predictions under
this head, so the rule is a convention rather than a modelling choice.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from psbinder import fold_preprocessing as FP  # noqa: E402


def _toy(n: int = 40, d: int = 6, seed: int = 0):
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(n, d)) * rng.uniform(1.0, 50.0, size=d)
    targets = rng.normal(size=n)
    train = np.arange(0, n - 10)
    test = np.arange(n - 10, n)
    return matrix, targets, train, test


# ---------------------------------------------------------------------------
# leakage
# ---------------------------------------------------------------------------


def test_scaler_can_only_be_built_from_a_training_matrix():
    parameters = list(FP.FoldScaler.fit.__func__.__code__.co_varnames[
        :FP.FoldScaler.fit.__func__.__code__.co_argcount])
    assert parameters == ["cls", "train_x"]


def test_changing_the_held_out_rows_does_not_change_the_fitted_statistics():
    matrix, _, train, test = _toy()
    scaler = FP.FoldScaler.fit(matrix[train])

    altered = matrix.copy()
    altered[test] += 1000.0
    scaler_after = FP.FoldScaler.fit(altered[train])

    assert np.array_equal(scaler.mean, scaler_after.mean)
    assert np.array_equal(scaler.scale, scaler_after.scale)


def test_transforming_the_training_rows_is_unaffected_by_the_held_out_rows():
    matrix, _, train, test = _toy()
    scaler = FP.FoldScaler.fit(matrix[train])

    altered = matrix.copy()
    altered[test] = 0.0

    assert np.array_equal(scaler.transform(matrix)[train], scaler.transform(altered)[train])


def test_fitting_on_the_whole_matrix_gives_different_statistics():
    """If the fold-local fit were secretly global this would be equal."""
    matrix, _, train, _ = _toy()
    fold_local = FP.FoldScaler.fit(matrix[train])
    global_fit = FP.FoldScaler.fit(matrix)
    assert not np.allclose(fold_local.mean, global_fit.mean)


def test_each_fold_gets_its_own_scaler():
    matrix, targets, _, _ = _toy(n=50)
    fold_index = np.asarray([i % 5 for i in range(50)])
    payloads = FP.fit_predict_by_fold(matrix, targets, fold_index, folds=5)
    assert len(payloads) == 5
    means = [payload["scaler"].mean.copy() for payload in payloads]
    for i in range(len(means)):
        for j in range(i + 1, len(means)):
            assert not np.allclose(means[i], means[j])


def test_held_out_folds_are_disjoint_and_cover_every_row():
    matrix, targets, _, _ = _toy(n=50)
    fold_index = np.asarray([i % 5 for i in range(50)])
    payloads = FP.fit_predict_by_fold(matrix, targets, fold_index, folds=5)
    seen = np.concatenate([payload["test_idx"] for payload in payloads])
    assert sorted(seen.tolist()) == list(range(50))
    for payload in payloads:
        assert not set(payload["test_idx"]) & set(payload["train_idx"])
        assert set(payload["test_idx"]) | set(payload["train_idx"]) == set(range(50))


# ---------------------------------------------------------------------------
# the scaler itself
# ---------------------------------------------------------------------------


def test_scaler_matches_sklearn_standard_scaler():
    from sklearn.preprocessing import StandardScaler

    matrix, _, train, test = _toy()
    ours = FP.FoldScaler.fit(matrix[train])
    theirs = StandardScaler().fit(matrix[train])

    assert np.allclose(ours.mean, theirs.mean_)
    assert np.allclose(ours.scale, theirs.scale_)
    assert np.allclose(ours.transform(matrix[train]), theirs.transform(matrix[train]))
    assert np.allclose(ours.transform(matrix[test]), theirs.transform(matrix[test]))


def test_scaled_training_columns_have_zero_mean_and_unit_population_sd():
    matrix, _, train, _ = _toy()
    transformed = FP.FoldScaler.fit(matrix[train]).transform(matrix[train])
    assert np.allclose(transformed.mean(axis=0), 0.0, atol=1e-12)
    assert np.allclose(transformed.std(axis=0, ddof=0), 1.0, atol=1e-12)


def test_a_constant_training_column_is_dropped_and_recorded():
    matrix, _, train, test = _toy()
    matrix[:, 3] = 7.25
    scaler = FP.FoldScaler.fit(matrix[train])

    assert scaler.dropped == (3,)
    assert scaler.n_features_in == 6
    assert scaler.n_features_out == 5
    assert scaler.as_dict()["n_dropped_constant_features"] == 1
    assert scaler.transform(matrix[train]).shape == (train.size, 5)
    assert scaler.transform(matrix[test]).shape == (test.size, 5)


def test_dropping_a_constant_feature_is_equivalent_to_keeping_it_as_a_zero_column():
    """The rule is a convention, not a modelling choice: both treatments agree."""
    matrix, targets, train, test = _toy(n=60)
    matrix[:, 2] = 3.5
    alpha = 1.0

    predictions_dropped, scaler = FP.scaled_ridge_fit_predict(
        matrix, train, test, targets, alpha=alpha)
    assert scaler.dropped == (2,)

    mean = matrix[train].mean(axis=0)
    scale = matrix[train].std(axis=0, ddof=0)
    scale = scale.copy()
    scale[2] = 1.0  # the stock StandardScaler convention for a zero-variance column
    standardised = (matrix - mean) / scale
    assert np.allclose(standardised[:, 2], 0.0)

    predictions_kept = FP.ridge_fit_predict_unscaled(
        standardised, train, test, targets, alpha=alpha)

    assert np.allclose(predictions_dropped, predictions_kept, rtol=1e-9, atol=1e-11)


def test_a_feature_that_is_constant_only_in_the_held_out_fold_is_not_dropped():
    matrix, _, train, test = _toy()
    matrix[test, 4] = 2.0
    scaler = FP.FoldScaler.fit(matrix[train])
    assert scaler.dropped == ()
    transformed = scaler.transform(matrix)
    assert transformed.shape[1] == 6
    assert np.isfinite(transformed).all()


def test_scaler_is_deterministic():
    matrix, _, train, test = _toy()
    first = FP.FoldScaler.fit(matrix[train])
    second = FP.FoldScaler.fit(matrix[train])
    assert np.array_equal(first.mean, second.mean)
    assert np.array_equal(first.scale, second.scale)
    assert np.array_equal(first.transform(matrix), second.transform(matrix))


def test_scaler_rejects_degenerate_input():
    with pytest.raises(FP.ScalingError):
        FP.FoldScaler.fit(np.zeros((0, 3)))
    with pytest.raises(FP.ScalingError):
        FP.FoldScaler.fit(np.zeros(3))


def test_transform_rejects_a_matrix_with_the_wrong_width():
    matrix, _, train, _ = _toy()
    scaler = FP.FoldScaler.fit(matrix[train])
    with pytest.raises(FP.ScalingError):
        scaler.transform(np.zeros((4, matrix.shape[1] + 1)))


# ---------------------------------------------------------------------------
# the probe
# ---------------------------------------------------------------------------


def test_scaled_probe_matches_the_unscaled_stage1_head_on_standardised_input():
    """Once the training columns are centred and unit-scaled, scaling is a no-op."""
    matrix, targets, train, test = _toy(n=60)
    raw_mean = matrix[train].mean(axis=0)
    raw_scale = matrix[train].std(axis=0, ddof=0)
    standardised = (matrix - raw_mean) / raw_scale

    scaled, _ = FP.scaled_ridge_fit_predict(standardised, train, test, targets)
    unscaled = FP.ridge_fit_predict_unscaled(standardised, train, test, targets)
    assert np.allclose(scaled, unscaled, rtol=1e-9, atol=1e-11)


def test_probe_returns_finite_predictions_when_feature_scales_are_wild():
    """A 1e6 dynamic range across columns is exactly what the scaler is for."""
    matrix, targets, train, test = _toy(n=60)
    matrix[:, 0] *= 1.0e6
    matrix[:, 1] *= 1.0e-6
    predictions, _ = FP.scaled_ridge_fit_predict(matrix, train, test, targets)
    assert np.isfinite(predictions).all()
    assert predictions.size == test.size


def test_probe_is_deterministic():
    matrix, targets, train, test = _toy(n=60)
    first, _ = FP.scaled_ridge_fit_predict(matrix, train, test, targets)
    second, _ = FP.scaled_ridge_fit_predict(matrix, train, test, targets)
    assert np.array_equal(first, second)


def test_probe_alpha_is_the_frozen_value():
    assert FP.PROBE_ALPHA == 1.0


# ---------------------------------------------------------------------------
# scaling invariance: a fixed positive pre-scaling cannot change the result
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("factor", [2.0, 4563.0, 1.0 / 515598.2103, 1.0e-6, 1.0e6])
def test_standardised_features_are_invariant_to_a_positive_prescale(factor):
    """``(c*x - c*mu) / (c*sigma) == (x - mu) / sigma`` for any ``c > 0``.

    This is why the published ``length`` and ``molecular_weight`` divisors — the maxima over
    the Ouassil release cohort — cannot influence the probe: the train-fold scaler divides a
    constant straight back out.
    """
    matrix, _, train, test = _toy(n=60)
    scaled = matrix.copy()
    scaled[:, 0] *= factor

    plain = FP.FoldScaler.fit(matrix[train]).transform(matrix[test])
    rescaled = FP.FoldScaler.fit(scaled[train]).transform(scaled[test])
    assert np.allclose(plain, rescaled, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("factor", [2.0, 4563.0, 1.0 / 515598.2103])
def test_probe_predictions_are_invariant_to_a_positive_prescale_of_one_feature(factor):
    matrix, targets, train, test = _toy(n=60)
    scaled = matrix.copy()
    scaled[:, 0] *= factor

    plain, _ = FP.scaled_ridge_fit_predict(matrix, train, test, targets)
    rescaled, _ = FP.scaled_ridge_fit_predict(scaled, train, test, targets)
    assert np.allclose(plain, rescaled, rtol=1e-8, atol=1e-10)


def test_probe_predictions_are_invariant_to_prescalings_of_every_feature():
    """The release dividers act on two columns at once; both must cancel."""
    matrix, targets, train, test = _toy(n=60, d=6)
    factors = np.asarray([4563.0, 515598.2103, 1.0, 1.0, 0.5, 3.0])
    scaled = matrix * factors

    plain, _ = FP.scaled_ridge_fit_predict(matrix, train, test, targets)
    rescaled, _ = FP.scaled_ridge_fit_predict(scaled, train, test, targets)
    assert np.allclose(plain, rescaled, rtol=1e-8, atol=1e-10)


def test_the_invariance_holds_for_the_published_divisors_on_a_length_like_column():
    """A length-like column spanning 80..4542 divided by the release maximum of 4563."""
    rng = np.random.default_rng(7)
    lengths = rng.integers(80, 4543, size=80).astype(float)
    other = rng.normal(size=(80, 3))
    matrix = np.column_stack([lengths, other])

    divided = matrix.copy()
    divided[:, 0] = matrix[:, 0] / 4563.0

    train = np.arange(0, 60)
    test = np.arange(60, 80)
    targets = rng.normal(size=80)

    plain, _ = FP.scaled_ridge_fit_predict(matrix, train, test, targets)
    rescaled, _ = FP.scaled_ridge_fit_predict(divided, train, test, targets)
    assert np.allclose(plain, rescaled, rtol=1e-9, atol=1e-11)


def test_the_invariance_holds_for_a_negative_factor_too():
    """Any non-zero factor is absorbed, not only positive ones.

    A negated column standardises to the negated standardised column, and the ridge penalty
    depends on the weight squared, so the fitted weight simply flips sign and the predictions
    are unchanged. This was written as a falsification test first and failed, which is how the
    symmetry was noticed.
    """
    matrix, targets, train, test = _toy(n=60)
    flipped = matrix.copy()
    flipped[:, 0] *= -3.0

    plain, _ = FP.scaled_ridge_fit_predict(matrix, train, test, targets)
    negated, _ = FP.scaled_ridge_fit_predict(flipped, train, test, targets)
    assert np.allclose(plain, negated, rtol=1e-8, atol=1e-10)


def test_the_invariance_test_is_not_vacuous():
    """Guard against the invariance tests above measuring nothing.

    Permuting a column's values across rows leaves its mean and standard deviation untouched
    but destroys its relationship with the target, so the predictions must change. Unlike a
    rescaling — including a negative one, and including an additive shift — this is a
    transformation the probe cannot absorb, so a failure here would mean the earlier tests
    were passing for the wrong reason.
    """
    matrix, targets, train, test = _toy(n=60)
    permuted = matrix.copy()
    rng = np.random.default_rng(3)
    permuted[:, 0] = matrix[rng.permutation(matrix.shape[0]), 0]

    plain, _ = FP.scaled_ridge_fit_predict(matrix, train, test, targets)
    shuffled, _ = FP.scaled_ridge_fit_predict(permuted, train, test, targets)
    assert not np.allclose(plain, shuffled, rtol=1e-6, atol=1e-8)


def test_fit_predict_by_fold_reports_sizes_and_predictions():
    matrix, targets, _, _ = _toy(n=50)
    fold_index = np.asarray([i % 5 for i in range(50)])
    payloads = FP.fit_predict_by_fold(matrix, targets, fold_index, folds=5)
    for payload in payloads:
        assert payload["n_test"] == payload["predictions"].size
        assert payload["n_test"] == payload["targets"].size
        assert payload["n_test"] + payload["n_train"] == 50
        assert np.array_equal(payload["targets"], targets[payload["test_idx"]])

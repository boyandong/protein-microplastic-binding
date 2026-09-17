"""Stage 1 evaluation semantics: within-fold rho, its aggregation, and the controls.

The statistics here are frozen before Stage 1 runs, so these tests are the specification:
they pin the endpoint definition, the treatment of a constant arm, the aggregation rule,
and the rule that a result carried by one fold is reported as such.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from psbinder.stage1_evaluation import (  # noqa: E402
    Evaluation,
    FoldResult,
    evaluate_folds,
    exceeds_null,
    permutation_null,
    rankdata,
    rmse,
    spearman,
    stability,
)


class TestSpearman:
    def test_matches_a_hand_computed_case(self):
        assert spearman([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == pytest.approx(1.0)
        assert spearman([1, 2, 3, 4, 5], [5, 4, 3, 2, 1]) == pytest.approx(-1.0)

    def test_matches_scipy_on_random_and_tied_input(self):
        from scipy.stats import spearmanr

        rng = np.random.default_rng(0)
        for _ in range(20):
            a = rng.normal(size=30)
            b = a + rng.normal(scale=0.5, size=30)
            assert spearman(a, b) == pytest.approx(float(spearmanr(a, b).statistic), abs=1e-12)
        tied = np.array([1.0, 1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 5.0])
        other = rng.normal(size=tied.size)
        assert spearman(tied, other) == pytest.approx(
            float(spearmanr(tied, other).statistic), abs=1e-12)

    def test_a_constant_arm_has_no_rank_correlation(self):
        """None, not 0.0: a constant predictor did not score zero, it did not rank."""
        rng = np.random.default_rng(1)
        targets = rng.normal(size=25)
        assert spearman(np.full(25, 3.0), targets) is None
        assert spearman(targets, np.full(25, -1.0)) is None

    def test_too_few_points_is_undefined(self):
        assert spearman([1.0, 2.0], [2.0, 1.0]) is None

    def test_rankdata_matches_scipy(self):
        from scipy.stats import rankdata as scipy_rankdata

        rng = np.random.default_rng(2)
        for values in (np.full(10, 5.0), np.array([1.0, 1.0, 2.0, 3.0, 3.0]),
                       rng.normal(size=50)):
            assert rankdata(values) == pytest.approx(scipy_rankdata(values, method="average"))


class TestAggregation:
    def _evaluation(self, rhos, sizes):
        evaluation = Evaluation(arm="probe")
        for index, (rho, size) in enumerate(zip(rhos, sizes, strict=True)):
            evaluation.folds.append(FoldResult(
                fold=index, n_test=size, rho=rho, rmse=1.0, rmse_mean_baseline=1.0))
        return evaluation

    def test_the_aggregate_is_weighted_by_test_size(self):
        evaluation = self._evaluation([0.2, 0.8], [10, 30])
        assert evaluation.aggregate_rho == pytest.approx((10 * 0.2 + 30 * 0.8) / 40)
        assert evaluation.unweighted_mean_rho == pytest.approx(0.5)

    def test_undefined_folds_are_excluded_from_the_aggregate(self):
        evaluation = self._evaluation([0.4, None, 0.6], [10, 10, 20])
        assert evaluation.aggregate_rho == pytest.approx((10 * 0.4 + 20 * 0.6) / 30)
        assert evaluation.folds[1].as_dict()["rho_defined"] is False

    def test_an_all_undefined_arm_has_no_aggregate(self):
        evaluation = self._evaluation([None, None], [10, 10])
        assert evaluation.aggregate_rho is None
        assert evaluation.rho_spread is None


class TestMeanBaselineIsForRMSE:
    def test_a_constant_arm_reports_rmse_and_an_undefined_rho(self):
        targets = [1.0, 2.0, 3.0, 4.0]
        payloads = [{"fold": 0, "predictions": [2.5, 2.5, 2.5, 2.5], "targets": targets}]
        evaluation = evaluate_folds(payloads)
        fold = evaluation.folds[0]
        assert fold.rho is None
        assert fold.rmse > 0
        # The mean baseline for this fold is the constant 2.5, so skill is exactly zero.
        assert fold.rmse == pytest.approx(fold.rmse_mean_baseline)
        assert evaluation.notes and "constant within every fold" in evaluation.notes[0]

    def test_rmse_skill_is_positive_for_a_useful_arm(self):
        targets = [1.0, 2.0, 3.0, 4.0]
        payloads = [{"fold": 0, "predictions": [1.1, 2.1, 2.9, 4.1], "targets": targets}]
        fold = evaluate_folds(payloads).folds[0]
        assert fold.rmse < fold.rmse_mean_baseline
        assert fold.as_dict()["rmse_skill"] > 0

    def test_rmse_matches_the_definition(self):
        assert rmse([1.0, 2.0], [1.0, 4.0]) == pytest.approx(np.sqrt((0.0 + 4.0) / 2))


class TestPermutationNull:
    def test_the_null_is_aggregated_the_same_way_as_the_observation(self):
        n_tests = [10, 30]
        null = permutation_null([[0.1, 0.3], [0.2, 0.4]], n_tests)
        assert null["n_permutations"] == 2
        assert null["values"][0] == pytest.approx((10 * 0.1 + 30 * 0.3) / 40)
        assert null["values"][1] == pytest.approx((10 * 0.2 + 30 * 0.4) / 40)

    def test_undefined_permutations_are_dropped_not_zeroed(self):
        null = permutation_null([[None, 0.5], [0.1, 0.2]], [10, 30])
        assert null["n_permutations"] == 2
        assert null["values"][0] == pytest.approx(0.5)

    def test_an_empty_null_is_reported_as_such(self):
        null = permutation_null([], [10])
        assert null["n_permutations"] == 0

    def test_exceeding_the_null_requires_a_defined_observation(self):
        null = permutation_null([[0.1, 0.2], [0.15, 0.25]], [10, 30])
        assert exceeds_null(0.9, null) is True
        assert exceeds_null(-0.5, null) is False
        assert exceeds_null(None, null) is None

    def test_the_null_is_not_compared_against_zero_width(self):
        """A null of identical values still yields a 95th percentile, not a crash."""
        null = permutation_null([[0.0, 0.0], [0.0, 0.0]], [10, 30])
        assert null["percentile_95"] == pytest.approx(0.0)
        assert null["sd"] == pytest.approx(0.0)


class TestStability:
    def _evaluation(self, rhos):
        evaluation = Evaluation(arm="probe")
        for index, rho in enumerate(rhos):
            evaluation.folds.append(FoldResult(
                fold=index, n_test=50, rho=rho, rmse=1.0, rmse_mean_baseline=1.0))
        return evaluation

    def test_all_positive_folds_are_reported(self):
        report = stability(self._evaluation([0.2, 0.3, 0.4, 0.5, 0.6]))
        assert report["all_folds_positive"] is True
        assert report["majority_positive"] is True
        assert report["carried_by_one_fold"] is False

    def test_a_single_fold_dominating_is_flagged(self):
        report = stability(self._evaluation([0.9, 0.05, 0.05, 0.05, 0.05]))
        assert report["carried_by_one_fold"] is True

    def test_mixed_signs_are_visible(self):
        report = stability(self._evaluation([0.3, -0.2, 0.1, -0.4, 0.2]))
        assert report["all_folds_positive"] is False
        assert report["positive_folds"] == 3
        assert report["majority_positive"] is True

    def test_no_defined_folds_is_not_evaluable(self):
        report = stability(self._evaluation([None, None]))
        assert report["evaluable"] is False


class TestNoPooledConcatenationStatistic:
    def test_the_module_exposes_no_concatenated_endpoint(self):
        """The State-0 failure mode must not be available to call again.

        Concatenating held-out predictions across folds lets between-fold level
        differences drive the ranking, which produced a sign inversion on the amine
        contrast. The endpoint is per-fold; there is deliberately no helper that pools
        raw predictions into one rank correlation.
        """
        from psbinder import stage1_evaluation

        forbidden = [
            name for name in dir(stage1_evaluation)
            if "pooled" in name.lower() or "concatenat" in name.lower()
        ]
        assert forbidden == [], f"unexpected pooling helpers: {forbidden}"

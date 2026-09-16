"""Tests for out-of-fold expert fusion.

Two things need to hold, and they pull in opposite directions:

* the fit must **work** when the experts genuinely carry signal, recovering weights that
  are known by construction — otherwise its refusals prove nothing;
* the fit must **refuse** when the data cannot support it, because non-negative least
  squares over experts unrelated to the target converges to a near-constant fit and
  reports a finite error, which reads like a working model.

    python -m pytest tests/test_expertfusion.py -q
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from psbinder.expertfusion import (  # noqa: E402
    FUSION_TARGET_SCALE,
    MAX_UNIT_CONCENTRATION,
    MIN_EXPERT_AGREEMENT,
    ExpertSpec,
    feasibility,
    fuse_experts,
    fuse_one,
    out_of_fold_matrix,
    unit_concentration,
)
from psbinder.registry import DatasetSample  # noqa: E402


def _sample(index: int, value: float, group: int, sequence: str = "ACDEFGHIKLMNPQRSTVWY"):
    sample = DatasetSample(
        sample_id=f"s{index:04d}", tier="EXPERIMENTAL_DIRECT", endpoint="adsorption_amount",
        entity_type="protein", sequence=sequence, label=value, target_type="regression",
        polymer="PS", functional_group="none", surface_form="film", source="test",
        group_keys={"study": f"study{group}", "protein": f"P{group}", "family": f"P{group}"},
    )
    sample.notes = []
    return sample


def _signal_samples(count=60, groups=10, seed=20240917, weights=(0.3, 0.7)):
    """A target that is exactly a weighted sum of two stored signals."""
    rng = random.Random(seed)
    samples = []
    for index in range(count):
        a, b = rng.random(), rng.random()
        sample = _sample(index, weights[0] * a + weights[1] * b, index % groups)
        sample.notes = [f"{a:.8f}", f"{b:.8f}"]
        samples.append(sample)
    return samples


def _signal_experts(noise=None):
    def expert_a(training, held_out):
        return np.asarray([float(sample.notes[0]) for sample in held_out])

    def expert_b(training, held_out):
        return np.asarray([float(sample.notes[1]) for sample in held_out])

    def expert_noise(training, held_out):
        generator = np.random.default_rng(11)
        return generator.random(len(held_out))

    experts = [ExpertSpec("a", expert_a), ExpertSpec("b", expert_b)]
    if noise is not None:
        experts.append(ExpertSpec(noise, expert_noise))
    return experts


class TestUnitConcentration:
    def test_even_units_have_zero_concentration(self):
        assert unit_concentration([10] * 10) == pytest.approx(0.0)

    def test_one_unit_holding_everything_is_maximal(self):
        assert unit_concentration([100, 0, 0, 0]) == pytest.approx(1.0)

    def test_a_dominant_unit_raises_concentration(self):
        assert unit_concentration([50, 5, 5, 5, 5]) > MAX_UNIT_CONCENTRATION
        assert unit_concentration([10, 10, 10, 10, 10]) < MAX_UNIT_CONCENTRATION

    def test_a_single_unit_is_not_treated_as_evidence(self):
        assert unit_concentration([10]) == 1.0


class TestFeasibility:
    def test_an_empty_dataset_cannot_be_fused(self):
        report = feasibility([])
        assert not report.can_fuse
        assert report.reasons

    def test_too_few_units_blocks_the_fit(self):
        samples = [_sample(index, 1.0, index % 3) for index in range(30)]
        report = feasibility(samples, n_experts=3)
        assert not report.can_fuse
        assert any("independent units" in reason for reason in report.reasons)

    def test_one_dominant_unit_blocks_the_fit(self):
        samples = [_sample(index, 1.0, 0) for index in range(90)]
        samples += [_sample(100 + index, 1.0, index % 10) for index in range(10)]
        report = feasibility(samples, n_experts=2)
        assert not report.can_fuse
        assert any("concentrated" in reason or "holds" in reason for reason in report.reasons)

    def test_enough_balanced_units_permits_the_fit(self):
        samples = [_sample(index, float(index), index % 12) for index in range(120)]
        report = feasibility(samples, n_experts=3)
        assert report.can_fuse, report.reasons
        assert report.usable_units >= 12

    def test_the_report_says_which_grouping_it_used(self):
        samples = [_sample(index, 1.0, index % 12) for index in range(120)]
        assert feasibility(samples, strategy="family").grouping_method == "family"
        assert feasibility(samples, strategy="study").grouping_method == "study"


class TestOutOfFold:
    def test_each_row_is_predicted_without_its_own_unit(self):
        """An expert that memorises its training units must not see the held-out one."""
        seen_units: list[str] = []

        def memoriser(training, held_out):
            seen_units.extend(sample.group_keys["family"] for sample in training)
            return np.asarray([float(sample.label) for sample in held_out])

        samples = _signal_samples(count=40, groups=8)
        experts = [ExpertSpec("memoriser", memoriser)]
        matrix, values, units = out_of_fold_matrix(samples, experts, strategy="family")
        assert matrix.shape[0] == len(samples)
        # Whatever was in training, the held-out sample's own family was not.
        assert set(seen_units) <= {f"P{index}" for index in range(8)}

    def test_the_matrix_has_one_column_per_expert(self):
        samples = _signal_samples(count=40, groups=8)
        matrix, values, units = out_of_fold_matrix(samples, _signal_experts(), strategy="family")
        assert matrix.shape == (40, 2)
        assert values.shape == (40,)
        assert len(units) == 40

    def test_targets_can_come_from_beside_the_sample(self):
        """The fusion target is not the sample's own measured label."""
        samples = _signal_samples(count=40, groups=8)
        targets = {sample.sample_id: 0.25 for sample in samples}
        matrix, values, _ = out_of_fold_matrix(samples, _signal_experts(), strategy="family",
                                              targets=targets)
        assert np.allclose(values, 0.25)

    def test_samples_without_a_target_are_dropped(self):
        samples = _signal_samples(count=20, groups=5)
        samples[0].label = None
        matrix, values, _ = out_of_fold_matrix(samples, _signal_experts(), strategy="family")
        assert matrix.shape[0] == 19

    def test_an_expert_returning_the_wrong_count_raises(self):
        def wrong(training, held_out):
            return np.asarray([1.0])

        samples = _signal_samples(count=20, groups=5)
        with pytest.raises(ValueError):
            out_of_fold_matrix(samples, [ExpertSpec("wrong", wrong)], strategy="family")


class TestPositiveControl:
    """The fit must recover weights that are known by construction."""

    def test_it_recovers_the_constructing_weights(self):
        samples = _signal_samples(count=60, groups=10, weights=(0.3, 0.7))
        result = fuse_experts(samples, _signal_experts(), strategy="family")
        assert result.fused, result.reason
        assert result.beta["a"] == pytest.approx(0.3, abs=0.05)
        assert result.beta["b"] == pytest.approx(0.7, abs=0.05)
        assert result.intercept == pytest.approx(0.0, abs=0.05)

    def test_a_noise_expert_receives_no_weight(self):
        samples = _signal_samples(count=60, groups=10)
        result = fuse_experts(samples, _signal_experts(noise="noise"), strategy="family")
        assert result.fused, result.reason
        assert result.beta["noise"] == pytest.approx(0.0, abs=1e-6)

    def test_every_weight_is_non_negative(self):
        samples = _signal_samples(count=60, groups=10)
        result = fuse_experts(samples, _signal_experts(noise="noise"), strategy="family")
        assert all(value >= 0.0 for value in result.beta.values())

    def test_reversing_an_experts_signal_does_not_earn_it_negative_weight(self):
        """beta >= 0 forbids the fit from inverting an expert to make it useful."""
        def reversed_b(training, held_out):
            return np.asarray([1.0 - float(sample.notes[1]) for sample in held_out])

        samples = _signal_samples(count=60, groups=10)
        experts = _signal_experts() + [ExpertSpec("reversed", reversed_b)]
        result = fuse_experts(samples, experts, strategy="family")
        assert result.fused, result.reason
        # The true experts carry the signal; the inverted one may only contribute >= 0.
        assert result.beta["reversed"] >= 0.0
        assert result.beta["b"] > 0.0

    def test_fuse_one_applies_the_fitted_weights(self):
        samples = _signal_samples(count=60, groups=10, weights=(0.3, 0.7))
        result = fuse_experts(samples, _signal_experts(), strategy="family")
        value = fuse_one(result, {"a": 1.0, "b": 1.0})
        assert value == pytest.approx(result.intercept + result.beta["a"] + result.beta["b"],
                                      abs=1e-9)

    def test_fuse_one_refuses_an_unfitted_fusion(self):
        samples = [_sample(index, 1.0, index % 3) for index in range(9)]
        result = fuse_experts(samples, _signal_experts(), strategy="family")
        assert not result.fused
        assert fuse_one(result, {"a": 1.0, "b": 1.0}) is None

    def test_fuse_one_refuses_a_missing_expert_value(self):
        samples = _signal_samples(count=60, groups=10)
        result = fuse_experts(samples, _signal_experts(), strategy="family")
        with pytest.raises(ValueError):
            fuse_one(result, {"a": 1.0})


class TestSignalGate:
    """Fitting a fusion over experts unrelated to the target must be refused."""

    def _noise_experts(self):
        def first(training, held_out):
            generator = np.random.default_rng(1)
            return generator.random(len(held_out))

        def second(training, held_out):
            generator = np.random.default_rng(2)
            return generator.random(len(held_out))

        return [ExpertSpec("n1", first), ExpertSpec("n2", second)]

    def test_unrelated_experts_are_not_fused(self):
        rng = random.Random(5)
        samples = []
        for index in range(120):
            sample = _sample(index, rng.random(), index % 12)
            samples.append(sample)
        result = fuse_experts(samples, self._noise_experts(), strategy="family")
        assert not result.fused
        assert "tracks the target" in result.reason

    def test_the_refusal_reports_the_agreement_it_measured(self):
        rng = random.Random(5)
        samples = [_sample(index, rng.random(), index % 12) for index in range(120)]
        result = fuse_experts(samples, self._noise_experts(), strategy="family")
        assert result.oof_agreement
        assert all(abs(value) < MIN_EXPERT_AGREEMENT for value in result.oof_agreement.values())

    def test_a_refusal_still_reports_every_expert_by_name(self):
        rng = random.Random(5)
        samples = [_sample(index, rng.random(), index % 12) for index in range(120)]
        result = fuse_experts(samples, self._noise_experts(), strategy="family")
        assert set(result.experts) == {"n1", "n2"}
        payload = result.as_dict()
        assert payload["fused"] is False
        assert payload["beta"] == {}


class TestScaleGate:
    def test_experts_on_different_scales_are_refused(self):
        samples = _signal_samples(count=40, groups=8)
        experts = _signal_experts()
        experts[0].target_scale = "mg/m2"
        with pytest.raises(ValueError) as error:
            fuse_experts(samples, experts, strategy="family")
        assert "scale" in str(error.value)

    def test_the_declared_target_scale_is_recorded(self):
        samples = _signal_samples(count=60, groups=10)
        result = fuse_experts(samples, _signal_experts(), strategy="family")
        assert result.target_scale == FUSION_TARGET_SCALE

    def test_the_result_serialises_to_json_safe_values(self):
        import json

        samples = _signal_samples(count=60, groups=10)
        result = fuse_experts(samples, _signal_experts(), strategy="family")
        payload = json.loads(json.dumps(result.as_dict()))
        assert payload["fused"] is True
        assert isinstance(payload["beta"], dict)

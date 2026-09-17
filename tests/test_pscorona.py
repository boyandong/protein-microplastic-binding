"""Tests for the PS corona surface-response task and its identifiability limits.

The point of this module is what it refuses. A model that never sees `1000_+` must never be
asked to learn a size x charge interaction, and a matrix whose imputation is differential
across treatments must not be trained on the affected contrasts.

    python -m pytest tests/test_pscorona.py -q
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from psbinder.pscorona import (  # noqa: E402
    PARTICLE_STATES,
    TREATMENTS,
    VALLEY_HIGH,
    VALLEY_LOW,
    _low_mode_probability,
    assert_identifiable,
    dataset_card,
    parse_state,
    registered_contrast_delta,
    validate_card,
)

SOURCE = ROOT / "data" / "raw" / "ps_corona_brouwer_2024" / "12989_2024_563_MOESM2_ESM.xlsx"
requires_source = pytest.mark.skipif(
    not SOURCE.is_file(), reason="the PS corona workbook has not been retrieved"
)


class TestDesign:
    def test_four_particle_states_and_two_treatments(self):
        assert set(PARTICLE_STATES) == {"100_N", "100_+", "100_-", "1000_N"}
        assert set(TREATMENTS) == {"serum", "digested+serum"}

    def test_no_charged_state_exists_at_the_large_size(self):
        """The interaction is absent because these columns were never measured."""
        for state in PARTICLE_STATES:
            if state.startswith("1000"):
                assert state == "1000_N", state


class TestIdentifiability:
    def test_the_two_marginal_contrasts_are_allowed(self):
        assert_identifiable("100_N", "100_+")
        assert_identifiable("100_N", "100_-")
        assert_identifiable("100_N", "1000_N")

    def test_a_nonexistent_state_is_refused(self):
        with pytest.raises(ValueError) as error:
            assert_identifiable("100_N", "1000_+")
        assert "1000_+" in str(error.value)

    def test_a_confounded_contrast_is_refused(self):
        """Changing size and charge together cannot separate the two."""
        with pytest.raises(ValueError) as error:
            assert_identifiable("100_+", "1000_N")
        assert "confound" in str(error.value)

    def test_the_refusal_explains_the_empty_design_cell(self):
        with pytest.raises(ValueError) as error:
            assert_identifiable("100_N", "1000_-")
        message = str(error.value)
        assert "1000_+" in message or "1000_-" in message

    def test_a_contrast_needs_two_different_states(self):
        with pytest.raises(ValueError):
            assert_identifiable("100_N", "100_N")

    def test_an_unknown_state_is_refused(self):
        with pytest.raises(ValueError):
            assert_identifiable("100_N", "50_N")


class TestColumnParsing:
    def test_replicate_columns_map_to_their_state(self):
        assert parse_state("LFQ intensity Ser_100_1", "serum") == "100_N"
        assert parse_state("LFQ intensity Ser_100_pos_2", "serum") == "100_+"
        assert parse_state("LFQ intensity Ser_100_neg_3", "serum") == "100_-"
        assert parse_state("LFQ intensity Ser_1000_1", "serum") == "1000_N"

    def test_a_state_ending_in_a_digit_is_not_read_as_a_replicate(self):
        """'100_1' ends with '_1' but the '_1' is the replicate, not the state."""
        assert parse_state("LFQ intensity Ser_100_1", "serum") == "100_N"
        assert parse_state("LFQ intensity Ser_1000_3", "serum") == "1000_N"

    def test_the_digested_prefix_is_parsed_separately(self):
        assert parse_state("LFQ intensity DIG_SER_100_1", "digested+serum") == "100_N"
        assert parse_state("LFQ intensity DIG_SER_100_neg_2", "digested+serum") == "100_-"

    def test_annotation_columns_are_not_states(self):
        assert parse_state("T: Protein IDs", "serum") is None
        assert parse_state("N: Score", "serum") is None
        assert parse_state("C: Reverse", "serum") is None


class TestImputationStateIsUnknown:
    """The pre-imputation mask was never published, so no cell state is assertable.

    The low-mode indicator survives only as a sensitivity diagnostic. These tests exist
    to keep it from silently regaining the status of a fact about a cell.
    """

    def test_a_low_value_sits_in_the_suspected_low_mode(self):
        assert _low_mode_probability(17.0) == 1.0
        assert _low_mode_probability(VALLEY_LOW) == 1.0

    def test_a_high_value_sits_clear_of_the_low_mode(self):
        assert _low_mode_probability(30.0) == 0.0
        assert _low_mode_probability(VALLEY_HIGH) == 0.0

    def test_a_value_inside_the_valley_gets_partial_credit(self):
        midpoint = (VALLEY_LOW + VALLEY_HIGH) / 2
        indicator = _low_mode_probability(midpoint)
        assert 0.0 < indicator < 1.0
        assert indicator == pytest.approx(0.5, abs=0.05)

    def test_the_indicator_is_monotone_in_the_value(self):
        values = [VALLEY_LOW - 1, VALLEY_LOW, 21.5, 22.0, 22.5, VALLEY_HIGH, VALLEY_HIGH + 1]
        indicators = [_low_mode_probability(value) for value in values]
        assert indicators == sorted(indicators, reverse=True)

    def test_the_retired_name_is_not_a_probability_of_imputation(self):
        """The old name must not come back and must not be documented as a probability."""
        from psbinder import pscorona

        assert pscorona._low_mode_probability.__doc__ is not None
        assert "not an imputation probability" in pscorona._low_mode_probability.__doc__

    def test_the_card_declares_the_state_unknown_and_gives_the_reason(self):
        card = dataset_card()
        assert card["imputation"]["status"] == "unknown"
        assert card["imputation"]["cell_level_imputation_state"] == "unknown"
        assert "no pre-imputation mask" in card["imputation"]["reason"]
        assert card["imputation"]["low_mode_indicator_log2"] == [VALLEY_LOW, VALLEY_HIGH]

    def test_the_card_forbids_using_the_indicator_to_filter_the_primary_analysis(self):
        card = dataset_card()
        assert "MUST NOT filter the primary" in card["imputation"]["low_mode_indicator_use"]
        assert "is_imputed" in card["imputation"]["forbidden_fields"]

    def test_the_card_records_that_the_published_matrix_is_pre_imputed(self):
        card = dataset_card()
        assert "unrecoverable imputation" in card["imputation"]["published_matrix_caveat"]
        assert "not a claim of precise" in card["imputation"]["published_matrix_caveat"]


class TestContrastSign:
    """The sign of the registered label, pinned with hand-built values.

    Correlation cannot detect a sign error: a global flip changes the sign of rho and
    nothing else, so a reversed label produces a perfectly plausible number. The only
    defence is an arithmetic assertion on values whose answer is known by hand.
    """

    def test_a_more_abundant_modified_state_gives_a_positive_delta(self):
        delta = registered_contrast_delta(neutral=[10.0, 10.0, 10.0],
                                          modified=[12.0, 12.0, 12.0])
        assert delta > 0.0
        assert delta == pytest.approx(2.0)

    def test_a_less_abundant_modified_state_gives_a_negative_delta(self):
        delta = registered_contrast_delta(neutral=[12.0], modified=[10.0])
        assert delta == pytest.approx(-2.0)

    def test_an_unchanged_state_gives_exactly_zero(self):
        assert registered_contrast_delta(neutral=[10.0, 11.0], modified=[10.0, 11.0]) == 0.0

    def test_it_is_the_log_fold_change_of_the_geometric_means(self):
        """The inputs are log2 LFQ values, and the delta is the log2 fold-change.

        ``Delta = mean(log2 A) - mean(log2 B) = log2(GM(A)) - log2(GM(B))``, where the
        geometric means are taken over the *linear* intensities. So with log2 inputs of
        [12, 14] against [8, 10], the answer is 13 - 9 = 4. Writing ``log2(ratio)`` of
        the raw numbers instead compares a log-space difference with a linear-space
        logarithm; that mistake is why this test exists.
        """
        delta = registered_contrast_delta(neutral=[8.0, 10.0], modified=[12.0, 14.0])

        def mean_of_logs(values):
            return sum(values) / len(values)

        assert delta == pytest.approx(4.0)
        assert delta == pytest.approx(mean_of_logs([12.0, 14.0]) - mean_of_logs([8.0, 10.0]))
        # ... and the same number is the log2 ratio of the geometric mean intensities.
        linear = lambda logged: 2.0 ** logged            # noqa: E731
        gm_neutral = math.prod(linear(v) for v in (8.0, 10.0)) ** 0.5
        gm_modified = math.prod(linear(v) for v in (12.0, 14.0)) ** 0.5
        assert delta == pytest.approx(math.log2(gm_modified / gm_neutral))

    def test_average_of_logs_equals_log_of_geometric_mean(self):
        values = [3.0, 12.0, 27.0, 100.0, 0.5]
        mean_of_logs = sum(math.log2(value) for value in values) / len(values)
        gm = math.prod(values) ** (1.0 / len(values))
        assert mean_of_logs == pytest.approx(math.log2(gm))

    def test_the_transformation_is_a_perfect_anticorrelation_with_the_flip(self):
        """A global flip is invisible to rho except for its sign, which is why the
        arithmetic test above is the only thing that can catch it."""
        import numpy as np

        rng = np.random.default_rng(0)
        values = rng.normal(size=40)
        flipped = -values
        assert float(np.corrcoef(values, flipped)[0, 1]) == pytest.approx(-1.0)

    @requires_source
    def test_the_loader_matches_the_registered_orientation(self):
        """build_contrasts takes (state_a, state_b) and returns mean(a) - mean(b).

        The registered label is ``mean(modified) - mean(neutral)``, and the loader is
        called with the neutral state as ``state_a`` and the modified state as
        ``state_b``. So the loader's ``delta`` must equal the **negation** of the
        registered delta, and its ``registered_delta`` field must equal the registered
        delta itself. Asserting the relation rather than the sign keeps the orientation
        explicit: if the call order is ever swapped, this fails instead of silently
        flipping every label.
        """
        from psbinder.pscorona import build_contrasts

        dataset = build_contrasts(SOURCE, "serum", "100_N", "100_+")
        for contrast in dataset.contrasts[:20]:
            assert contrast.delta == pytest.approx(contrast.mean_a - contrast.mean_b)
            registered = registered_contrast_delta(
                neutral=[contrast.mean_a], modified=[contrast.mean_b]
            )
            assert registered == pytest.approx(-contrast.delta)
            assert contrast.registered_delta == pytest.approx(registered)


class TestCard:
    def test_the_card_validates(self):
        assert validate_card(dataset_card()) == []

    def test_the_endpoint_is_the_phenomenon_and_the_estimand_is_the_question(self):
        """Two axes. The endpoint stays corona abundance; the contrast is the estimand.

        Collapsing either way is wrong: a separate endpoint would claim a different
        physical phenomenon, and an alias would let absolute-level corona records be
        retrieved as analogs of a contrast.
        """
        card = dataset_card()
        assert card["endpoint"] == "corona_enrichment"
        assert card["estimand"] == "surface_response_contrast"
        assert "absolute corona abundance under one surface state" in card["not_an_estimand_for"]
        assert "supersedes_endpoint_label" not in card

    def test_the_card_records_the_contrast_definition(self):
        card = dataset_card()
        assert "mean(log2 LFQ)" in card["contrast_definition"]

    def test_the_card_forbids_the_empty_design_cell(self):
        card = dataset_card()
        assert any("size x charge" in item for item in card["not_identifiable"])
        assert "size_x_charge interaction" in card["forbidden_uses"]

    def test_the_card_forbids_pooling_with_human_data(self):
        card = dataset_card()
        assert any("human" in item for item in card["forbidden_uses"])
        assert card["species"] == ["Bos taurus", "Sus scrofa"]

    def test_the_card_forbids_the_differential_imputation_contrast(self):
        card = dataset_card()
        assert any("digested" in item for item in card["forbidden_uses"])

    def test_validation_catches_a_tampered_card(self):
        card = dataset_card()
        card["particle_states"] = list(PARTICLE_STATES) + ["1000_+"]
        problems = validate_card(card)
        assert problems and "1000_+" in problems[0]

    def test_validation_catches_a_definite_imputation_flag(self):
        card = dataset_card()
        card["imputation"]["status"] = "imputed"
        assert any("unknown" in problem for problem in validate_card(card))

    def test_validation_catches_a_stray_is_imputed_field(self):
        card = dataset_card()
        card["imputation"]["is_imputed"] = True
        assert any("is_imputed" in problem for problem in validate_card(card))

    def test_validation_catches_a_demoted_endpoint(self):
        """The contrast must not be registered as its own physical endpoint."""
        card = dataset_card()
        card["endpoint"] = "corona_surface_response"
        assert any("corona_enrichment" in problem for problem in validate_card(card))

    def test_validation_catches_a_missing_estimand(self):
        card = dataset_card()
        card["estimand"] = "absolute_level"
        assert any("surface_response_contrast" in problem for problem in validate_card(card))

    def test_validation_catches_a_missing_forbidden_use(self):
        card = dataset_card()
        card["forbidden_uses"] = [item for item in card["forbidden_uses"]
                                  if "human" not in item]
        assert validate_card(card)


@requires_source
class TestContrasts:
    def _build(self, a, b, treatment="serum"):
        from psbinder.pscorona import build_contrasts

        return build_contrasts(SOURCE, treatment, a, b)

    def test_each_marginal_contrast_covers_every_protein(self):
        for a, b in (("100_N", "100_+"), ("100_N", "100_-"), ("100_N", "1000_N")):
            dataset = self._build(a, b)
            assert dataset.n_proteins == 280, (a, b)

    def test_delta_is_a_difference_of_condition_means(self):
        dataset = self._build("100_N", "100_+")
        for contrast in dataset.contrasts:
            assert contrast.delta == pytest.approx(contrast.mean_a - contrast.mean_b, abs=1e-9)

    def test_the_low_mode_weight_is_a_weight_and_not_a_probability(self):
        """It lives in [0, 1] as a weight, and it is not a claim about any cell."""
        dataset = self._build("100_N", "100_+")
        for contrast in dataset.contrasts:
            assert 0.0 <= contrast.low_mode_weight <= 1.0
            assert contrast.as_dict()["imputation_state"] == "unknown"
            assert "is_imputed" not in contrast.as_dict()

    def test_the_abundance_flag_requires_all_six_replicates_above_the_low_mode(self):
        """This flag marks high-abundance contrasts, not verified measurements.

        The name says what it is. It is a sensitivity selector, and the test asserts the
        weaker claim it actually supports: six replicates clear of the suspected low mode.
        """
        dataset = self._build("100_N", "100_+")
        for contrast in dataset.contrasts:
            expected = (contrast.n_above_low_mode_a == 3
                        and contrast.n_above_low_mode_b == 3)
            assert contrast.all_replicates_above_low_mode is expected
            assert not hasattr(contrast, "high_confidence")
            assert not hasattr(contrast, "reliability")

    def test_the_digested_slice_is_refused(self):
        """Its imputation share is systematically higher, so it is not a training slice."""
        with pytest.raises(ValueError) as error:
            self._build("100_N", "100_+", treatment="digested+serum")
        assert "serum" in str(error.value)

    def test_every_contrast_carries_its_species(self):
        dataset = self._build("100_N", "100_+")
        species = {contrast.species for contrast in dataset.contrasts}
        assert species <= {"Bos taurus", "Sus scrofa"}

    def test_the_notes_state_that_this_is_not_a_charge_effect(self):
        dataset = self._build("100_N", "100_+")
        joined = " ".join(dataset.notes)
        assert "charge effect" in joined
        assert "surface chemistry" in joined

    def test_the_notes_state_that_a_contrast_cancels_the_baseline(self):
        dataset = self._build("100_N", "100_+")
        joined = " ".join(dataset.notes)
        assert "cancel" in joined

    def test_the_median_shift_is_near_zero_while_the_spread_is_large(self):
        """Surface state redistributes the corona rather than shifting it uniformly."""
        import statistics

        for a, b in (("100_N", "100_+"), ("100_N", "100_-"), ("100_N", "1000_N")):
            dataset = self._build(a, b)
            deltas = [contrast.delta for contrast in dataset.contrasts]
            assert abs(statistics.median(deltas)) < 1.0, (a, b)
            assert max(deltas) - min(deltas) > 5.0, (a, b)

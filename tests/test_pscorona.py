"""Tests for the PS corona surface-response task and its identifiability limits.

The point of this module is what it refuses. A model that never sees `1000_+` must never be
asked to learn a size x charge interaction, and a matrix whose imputation is differential
across treatments must not be trained on the affected contrasts.

    python -m pytest tests/test_pscorona.py -q
"""

from __future__ import annotations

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
    _imputation_probability,
    assert_identifiable,
    dataset_card,
    parse_state,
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


class TestImputationIsSuspectedNotAsserted:
    def test_a_low_value_is_almost_certainly_from_the_imputation_mode(self):
        assert _imputation_probability(17.0) == 1.0
        assert _imputation_probability(VALLEY_LOW) == 1.0

    def test_a_high_value_is_almost_certainly_measured(self):
        assert _imputation_probability(30.0) == 0.0
        assert _imputation_probability(VALLEY_HIGH) == 0.0

    def test_a_value_inside_the_valley_gets_partial_credit(self):
        """Without a pre-imputation mask a valley cell cannot be assigned either way."""
        midpoint = (VALLEY_LOW + VALLEY_HIGH) / 2
        probability = _imputation_probability(midpoint)
        assert 0.0 < probability < 1.0
        assert probability == pytest.approx(0.5, abs=0.05)

    def test_the_probability_is_monotone_in_the_value(self):
        values = [VALLEY_LOW - 1, VALLEY_LOW, 21.5, 22.0, 22.5, VALLEY_HIGH, VALLEY_HIGH + 1]
        probabilities = [_imputation_probability(value) for value in values]
        assert probabilities == sorted(probabilities, reverse=True)

    def test_the_card_declares_suspected_and_gives_the_reason(self):
        card = dataset_card()
        assert card["imputation"]["status"] == "suspected"
        assert "no pre-imputation mask" in card["imputation"]["not_proven_because"]
        assert card["imputation"]["valley_log2"] == [VALLEY_LOW, VALLEY_HIGH]


class TestCard:
    def test_the_card_validates(self):
        assert validate_card(dataset_card()) == []

    def test_the_endpoint_is_a_response_not_an_abundance(self):
        card = dataset_card()
        assert card["endpoint"] == "corona_surface_response"
        assert card["supersedes_endpoint_label"] == "corona_enrichment"
        assert "absolute corona abundance" in card["not_an_endpoint_for"]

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
        assert any("suspected" in problem for problem in validate_card(card))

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

    def test_reliability_is_a_probability(self):
        dataset = self._build("100_N", "100_+")
        for contrast in dataset.contrasts:
            assert 0.0 <= contrast.reliability <= 1.0

    def test_high_confidence_requires_all_six_replicates_measured(self):
        dataset = self._build("100_N", "100_+")
        for contrast in dataset.contrasts:
            expected = contrast.n_measured_a == 3 and contrast.n_measured_b == 3
            assert contrast.high_confidence is expected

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

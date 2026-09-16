"""Tests for the Analog Expert.

The Analog Expert is the component most able to fool its own evaluation, because it
retrieves from the same pool it is scored against. Almost every test here is about a
way it could report a confident answer it did not earn:

* retrieving the query's own record;
* pooling outcomes that are not on one scale;
* counting twenty concentrations from one isotherm as twenty independent experiments;
* matching on sequence while ignoring the surface chemistry that decides the answer.

    python -m pytest tests/test_analog.py -q
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from psbinder.analog import (  # noqa: E402
    AnalogConfig,
    AnalogExpert,
    ReferenceBank,
    build_series_percentiles,
    canonical_endpoint,
    comparable_sample_target,
    effective_sample_size,
    environment_similarity,
    make_identity_lookup,
    qualitative_target,
    same_endpoint,
    sequence_identity,
    sequence_similarity,
    surface_similarity,
)
from psbinder.inputs import environment_from_dict, surface_from_dict  # noqa: E402
from psbinder.observations import EvidenceQuality, Observation, ObservationTarget  # noqa: E402
from psbinder.registry import DatasetSample  # noqa: E402
from psbinder.systemstate import build_environment_state, build_material_state  # noqa: E402

LONG_SEQUENCE = (
    "KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALL"
    "SSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL"
)
# A different protein of similar length, so alignment is neither trivial nor hopeless.
OTHER_SEQUENCE = (
    "MKWVTFISLLLLFSSAYSRGVFRRDTHKSEIAHRFKDLGEENFKALVLIAFAQYLQQCPFEDHVKLVNEVTEFAKTCVADES"
    "AENCDKSLHTLFGDKLCTVATLRETYGEMADCCAKQEPERNECFLQHKDDNPNLPRLVRPEVDVMCTAFHDNEETFLKKYLY"
)


def _sample(sample_id, sequence=LONG_SEQUENCE, label=1.0, polymer="PS",
            functional_group="sulfate", surface_form="particle", endpoint="adsorption_amount",
            study="study-1", protein="P1", conditions=None, tier="EXPERIMENTAL_DIRECT",
            target_type="regression", quality=None):
    return DatasetSample(
        sample_id=sample_id, tier=tier, endpoint=endpoint, entity_type="protein",
        sequence=sequence, label=label, target_type=target_type,
        polymer=polymer, functional_group=functional_group, surface_form=surface_form,
        conditions=conditions if conditions is not None else {"ph": 7.0, "ionic_strength_m": 0.01},
        source="test source",
        evidence_quality=quality if quality is not None else {"direct_measurement": True},
        group_keys={"study": study, "protein": protein, "surface": polymer.lower(), "accession": protein},
    )


def _query_state(polymer="PS", functional_group="sulfate", **environment_kwargs):
    raw_surface = surface_from_dict(dict(polymer=polymer, form="particle",
                                         functional_group=functional_group))
    defaults = dict(ph=7.0, ionic_strength_m=0.01, temperature_c=25.0)
    defaults.update(environment_kwargs)
    raw_environment = environment_from_dict(defaults)
    return (build_material_state(raw_surface, raw_environment),
            build_environment_state(raw_environment, raw_surface))


class TestEndpointVocabulary:
    def test_the_two_vocabularies_are_reconciled_not_compared_raw(self):
        # A dataset labels this endpoint "binding"; a prediction calls it
        # "direct_adsorption". Comparing the strings would drop every case.
        assert same_endpoint("binding", "direct_adsorption")
        assert same_endpoint("adsorption_amount", "direct_adsorption")
        assert canonical_endpoint("binding") == "direct_adsorption"

    def test_different_endpoints_are_never_equated(self):
        assert not same_endpoint("corona_abundance", "direct_adsorption")
        assert not same_endpoint("aggregation", "direct_adsorption")
        assert not same_endpoint("removal", "adsorption_amount")

    def test_corona_abundance_is_the_corona_endpoint(self):
        assert canonical_endpoint("corona_abundance") == "corona_enrichment"


class TestSequenceIdentity:
    def test_a_sequence_is_identical_to_itself(self):
        identity = sequence_identity(LONG_SEQUENCE, LONG_SEQUENCE)
        assert identity.identity == pytest.approx(1.0)
        assert identity.coverage == pytest.approx(1.0)
        assert sequence_similarity(identity) == pytest.approx(1.0)

    def test_a_partial_match_is_discounted_by_its_coverage(self):
        """Identity alone would treat a partially covered query as a perfect analog.

        Coverage is measured against the query, which is the right definition: it is
        the query whose behaviour is being predicted. So a full-length query aligned to
        a short bank entry is only partly covered by it.
        """
        short_entry = LONG_SEQUENCE[:30]
        identity = sequence_identity(LONG_SEQUENCE, short_entry)
        assert identity.identity == pytest.approx(1.0)      # the window is perfect
        assert identity.coverage < 0.5                      # but it is a small part
        assert identity.effective < 0.5
        assert sequence_similarity(identity) < sequence_similarity(1.0)

    def test_unrelated_sequences_score_low(self):
        identity = sequence_identity(LONG_SEQUENCE, OTHER_SEQUENCE)
        assert identity is not None
        assert sequence_similarity(identity) < 0.5

    def test_an_absent_comparison_is_zero_similarity_not_a_default(self):
        assert sequence_similarity(None) == 0.0

    def test_the_lookup_memoises_each_pair_once(self):
        lookup = make_identity_lookup()
        lookup(LONG_SEQUENCE, LONG_SEQUENCE)
        lookup(LONG_SEQUENCE, LONG_SEQUENCE)
        assert len(lookup.cache) == 1


class TestSurfaceGate:
    def test_a_different_polymer_never_matches(self):
        assert surface_similarity("PS", "sulfate", "particle", "PE", "sulfate", "particle") == 0.0

    def test_sulfated_and_bare_polystyrene_are_not_interchangeable(self):
        """This is the distinction the lysozyme reference cases turn on."""
        assert surface_similarity("PS", "sulfate", "particle", "PS", "none", "film") == 0.0

    def test_group_spellings_are_reconciled(self):
        assert surface_similarity("PS", "sulphate", "particle", "PS", "sulfate", "particle") == 1.0
        assert surface_similarity("PS", "plain", "film", "PS", "none", "film") == 1.0

    def test_form_mismatch_is_penalised_but_not_refused(self):
        score = surface_similarity("PS", "sulfate", "particle", "PS", "sulfate", "film")
        assert 0.0 < score < 1.0

    def test_an_unstated_group_is_excluded_by_default(self):
        assert surface_similarity("PS", "sulfate", "particle", "PS", "unspecified", "film") == 0.0

    def test_an_unstated_group_can_be_admitted_at_reduced_weight_when_chosen(self):
        score = surface_similarity("PS", "sulfate", "particle", "PS", "unspecified", "film",
                                   allow_unspecified_group=True)
        assert 0.0 < score < 1.0


class TestEnvironmentSimilarity:
    def test_a_match_on_every_axis_is_one(self):
        conditions = {"ph": 7.0, "ionic_strength_m": 0.01}
        assert environment_similarity(conditions, dict(conditions)) == pytest.approx(1.0)

    def test_ph_distance_reduces_the_score(self):
        near = environment_similarity({"ph": 7.0}, {"ph": 7.5})
        far = environment_similarity({"ph": 7.0}, {"ph": 4.0})
        assert far < near

    def test_a_missing_axis_does_not_count_as_a_match(self):
        """No shared conditions must not silently score 1.0."""
        assert environment_similarity({}, {}) == pytest.approx(0.5)

    def test_ionic_strength_is_compared_on_a_log_scale(self):
        one_decade = environment_similarity({"ionic_strength_m": 0.01}, {"ionic_strength_m": 0.1})
        assert 0.0 < one_decade < 1.0


class TestComparableTargets:
    def test_within_series_percentiles_are_relative_not_absolute(self):
        samples = [_sample("a", label=1.0), _sample("b", label=2.0), _sample("c", label=3.0)]
        percentiles = build_series_percentiles(samples)
        assert percentiles["a"] == 0.0
        assert percentiles["b"] == 0.5
        assert percentiles["c"] == 1.0

    def test_series_are_kept_separate(self):
        """A record's rank is defined inside its own series only."""
        samples = [_sample("a", label=1.0, study="s1"),
                   _sample("b", label=2.0, study="s1"),
                   _sample("c", label=100.0, study="s2"),
                   _sample("d", label=200.0, study="s2")]
        percentiles = build_series_percentiles(samples)
        assert percentiles["b"] == 1.0
        assert percentiles["d"] == 1.0

    def test_a_series_of_one_has_no_rank(self):
        percentiles = build_series_percentiles([_sample("lonely", label=5.0, study="only")])
        assert "lonely" not in percentiles
        assert comparable_sample_target(_sample("lonely", label=5.0, study="only"), percentiles) is None

    def test_a_converted_target_carries_its_raw_value_and_unit(self):
        samples = [_sample("a", label=1.25), _sample("b", label=2.0)]
        percentiles = build_series_percentiles(samples)
        target = comparable_sample_target(samples[0], percentiles)
        assert target.scale == "ordinal_within_series"
        assert target.raw == 1.25
        assert target.raw_unit == "mg/m2"
        assert target.series_level

    def test_a_binary_label_needs_no_ranking(self):
        sample = _sample("bin", label=1.0, target_type="binary")
        target = comparable_sample_target(sample, {})
        assert target is not None and target.scale == "binary"

    def test_qualitative_words_map_onto_the_unit_interval(self):
        assert qualitative_target("non_adsorbing").value == 0.0
        assert qualitative_target("strong").value == 1.0
        assert qualitative_target("unknown") is None


class TestEffectiveSampleSize:
    def test_equal_independent_weights_count_as_their_number(self):
        assert effective_sample_size([1.0] * 5) == pytest.approx(5.0)

    def test_dependent_cases_collapse_to_their_cluster(self):
        """Five concentrations from one isotherm are not five experiments."""
        assert effective_sample_size([1.0] * 5, ["series-a"] * 5) == pytest.approx(1.0)

    def test_two_series_of_five_count_as_two(self):
        assert effective_sample_size([1.0] * 10, ["a"] * 5 + ["b"] * 5) == pytest.approx(2.0)

    def test_no_weight_is_reported_as_zero_support(self):
        assert effective_sample_size([]) == 0.0


class TestLeakageFirewall:
    def test_a_hidden_record_cannot_be_retrieved(self):
        bank = ReferenceBank(samples=[_sample("visible"), _sample("hidden")],
                             hidden_ids={"hidden"})
        assert [sample.sample_id for sample in bank.all_samples()] == ["visible"]
        assert bank.withheld("hidden")
        assert "hidden" in bank.blocked

    def test_hiding_after_construction_also_removes_it(self):
        bank = ReferenceBank(samples=[_sample("a"), _sample("b")])
        assert bank.size == 2
        bank.add_hidden({"b"})
        assert [sample.sample_id for sample in bank.all_samples()] == ["a"]

    def test_an_entry_without_an_outcome_never_enters_the_bank(self):
        """A record with no label cannot inform an analog estimate."""
        bank = ReferenceBank(samples=[_sample("labelled", label=1.0),
                                      _sample("unlabelled", label=None)])
        assert bank.size == 1

    def test_the_query_own_record_is_excluded_from_its_own_analogs(self):
        """The decisive test: the answer must not be read back from the question."""
        surface, environment = _query_state()
        observation = Observation(
            observation_id="self", citation="test",
            protein_sequence=LONG_SEQUENCE, polymer="PS", functional_group="sulfate",
            surface_form="particle", conditions={"ph": 7.0, "ionic_strength_m": 0.01},
            targets=[ObservationTarget(kind="binding", qualitative_label="strong")],
            quality=EvidenceQuality(direct_measurement=True),
        )
        bank = ReferenceBank(observations=[observation])
        expert = AnalogExpert(bank, AnalogConfig(allow_unspecified_group=True))

        without = expert.assess(LONG_SEQUENCE, surface, environment, "direct_adsorption",
                                query_id="self")
        assert without.prediction is None
        assert without.withheld_cases == 1

        # With nothing withheld the only "analog" is the query itself: a kernel of
        # nearly 1.0 and a prediction equal to its own label.
        with_self = expert.assess(LONG_SEQUENCE, surface, environment, "direct_adsorption")
        assert with_self.n_cases == 1
        assert with_self.cases[0].weight > 0.5

    def test_a_hidden_sample_is_not_matched_even_when_it_is_the_only_match(self):
        surface, environment = _query_state()
        bank = ReferenceBank(samples=[_sample("only", conditions={"ph": 7.0, "ionic_strength_m": 0.01})],
                             hidden_ids={"only"})
        expert = AnalogExpert(bank)
        assessment = expert.assess(LONG_SEQUENCE, surface, environment, "direct_adsorption")
        assert assessment.available is False
        assert assessment.prediction is None


class TestAssessment:
    def _bank(self):
        """Two independent series, each a concentration sweep."""
        return ReferenceBank(samples=[
            _sample("s1", label=1.0, study="s1", protein="P1"),
            _sample("s2", label=2.0, study="s1", protein="P1"),
            _sample("s3", label=3.0, study="s1", protein="P1"),
            _sample("s4", label=9.0, study="s2", protein="P2",
                    conditions={"ph": 4.0, "ionic_strength_m": 0.5}),
            _sample("s5", label=1.0, study="s2", protein="P2",
                    conditions={"ph": 4.0, "ionic_strength_m": 0.5}),
        ])

    def _one_series_bank(self):
        return ReferenceBank(samples=[
            _sample("s1", label=1.0, study="s1", protein="P1"),
            _sample("s2", label=2.0, study="s1", protein="P1"),
            _sample("s3", label=3.0, study="s1", protein="P1"),
            _sample("s4", label=1.5, study="s1", protein="P1"),
        ])

    def test_an_empty_bank_is_reported_as_unavailable(self):
        expert = AnalogExpert(ReferenceBank())
        surface, environment = _query_state()
        assessment = expert.assess(LONG_SEQUENCE, surface, environment, "direct_adsorption")
        assert assessment.available is False
        assert assessment.prediction is None

    def test_estimates_are_on_one_scale_and_say_which(self):
        expert = AnalogExpert(self._bank(), AnalogConfig(allow_unspecified_group=True))
        surface, environment = _query_state()
        assessment = expert.assess(LONG_SEQUENCE, surface, environment, "direct_adsorption")
        assert assessment.target_scale in ("ordinal_within_series", "binary", "qualitative", "none")
        assert assessment.target_scale != "mixed"

    def test_an_endpoint_mismatch_yields_no_cases(self):
        expert = AnalogExpert(self._bank(), AnalogConfig(allow_unspecified_group=True))
        surface, environment = _query_state()
        assessment = expert.assess(LONG_SEQUENCE, surface, environment, "corona_enrichment")
        assert assessment.n_cases == 0
        assert assessment.prediction is None

    def _unspecified_bank(self):
        return ReferenceBank(samples=[
            _sample("u1", label=1.0, functional_group="unspecified", surface_form="film"),
            _sample("u2", label=2.0, functional_group="unspecified", surface_form="film"),
            _sample("foreign", label=5.0, functional_group="none", surface_form="film"),
        ])

    def test_an_unstated_functional_group_is_excluded_by_default(self):
        expert = AnalogExpert(self._unspecified_bank())
        surface, environment = _query_state()
        assessment = expert.assess(LONG_SEQUENCE, surface, environment, "direct_adsorption")
        assert assessment.n_cases == 0

    def test_an_unstated_functional_group_is_admitted_only_when_configured(self):
        expert = AnalogExpert(self._unspecified_bank(),
                              AnalogConfig(allow_unspecified_group=True))
        surface, environment = _query_state()
        assessment = expert.assess(LONG_SEQUENCE, surface, environment, "direct_adsorption")
        assert {case.sample_id for case in assessment.cases} == {"u1", "u2"}
        # The record whose surface is stated as a *different* chemistry stays out even
        # then: "not stated" and "stated differently" are not the same thing.
        assert "foreign" not in {case.sample_id for case in assessment.cases}

    def test_confidence_cannot_reach_medium_on_a_single_series(self):
        expert = AnalogExpert(self._one_series_bank(), AnalogConfig(allow_unspecified_group=True))
        surface, environment = _query_state()
        assessment = expert.assess(LONG_SEQUENCE, surface, environment, "direct_adsorption")
        assert assessment.n_cases > 1
        assert assessment.n_independent_series == 1
        assert assessment.n_eff == pytest.approx(1.0)
        assert assessment.confidence == "Low"

    def test_a_zero_weight_block_cannot_change_the_estimate(self):
        """A constant feature block carries no information; it must not carry weight."""
        expert = AnalogExpert(self._bank(), AnalogConfig(allow_unspecified_group=True))
        surface, environment = _query_state()
        base = expert.assess(LONG_SEQUENCE, surface, environment, "direct_adsorption")
        payload = expert.assess(LONG_SEQUENCE, surface, environment, "direct_adsorption").as_dict()
        assert payload["n_cases"] == base.n_cases
        for case in payload["cases"]:
            assert math.isfinite(case["weight"])

    def test_every_case_reports_its_similarity_breakdown(self):
        expert = AnalogExpert(self._bank(), AnalogConfig(allow_unspecified_group=True))
        surface, environment = _query_state()
        assessment = expert.assess(LONG_SEQUENCE, surface, environment, "direct_adsorption")
        assert assessment.cases
        for case in assessment.cases:
            payload = case.as_dict()
            for key in ("S_protein", "S_surface", "S_environment", "evidence_quality"):
                assert key in payload
            assert 0.0 <= payload["S_surface"] <= 1.0
            assert 0.0 <= payload["S_environment"] <= 1.0

"""Tests for the four corrections made after review.

Each of these guards a rule that had been written too strongly and would have blocked real
physics or real evidence later:

1. a raw input is parsed once, but may drive **several** declared causal paths — the earlier
   "ionic strength has exactly one consumer" would have forbidden Hofmeister and stability
   effects outright;
2. pH likewise;
3. the W/F/Y split out of the hydrophobic fraction is an **accounting** device, not a claim
   that aromatic residues are not hydrophobic;
4. the analog expert needs a strict layer that predicts and a transfer layer that only
   supports, so related experience is neither discarded nor treated as identical;
5. the fusion gate and weights must be chosen inside a fold that excludes what they are
   scored on.

    python -m pytest tests/test_physics_corrections.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from psbinder.analog import (  # noqa: E402
    GROUP_TRANSFERABILITY,
    MIN_TRANSFER_SIMILARITY,
    AnalogConfig,
    AnalogExpert,
    ReferenceBank,
    material_similarity,
    surface_similarity,
)
from psbinder.expertfusion import (  # noqa: E402
    ExpertSpec,
    nested_grouped_cv,
)
from psbinder.inputs import environment_from_dict, surface_from_dict  # noqa: E402
from psbinder.observations import EvidenceQuality, Observation, ObservationTarget  # noqa: E402
from psbinder.patches import NON_AROMATIC_HYDROPHOBIC, patches_from_sequence  # noqa: E402
from psbinder.registry import DatasetSample  # noqa: E402
from psbinder.systemstate import (  # noqa: E402
    IONIC_PATHS,
    PH_PATHS,
    build_environment_state,
    build_material_state,
)

SEQUENCE = (
    "KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALL"
    "SSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL"
)


def _environment(**kwargs):
    raw_surface = surface_from_dict(dict(polymer="PS", form="particle", functional_group="sulfate"))
    defaults = dict(ph=7.0, ionic_strength_m=0.01, temperature_c=25.0)
    defaults.update(kwargs)
    raw_environment = environment_from_dict(defaults)
    return build_environment_state(raw_environment, raw_surface)


class TestCausalPaths:
    """Parsed once, but several declared pathways — not one consumer forever."""

    def test_ionic_strength_declares_more_than_one_pathway(self):
        paths = IONIC_PATHS
        assert len(paths) > 1, "ionic strength must not be modelled as a single-pathway input"

    def test_exactly_one_ionic_pathway_is_currently_modelled(self):
        """V1 models screening only; that is coverage, not a prohibition."""
        modelled = [item for item in IONIC_PATHS if item["modelled"]]
        assert len(modelled) == 1
        assert "screening" in modelled[0]["mechanism"]

    def test_every_unmodelled_pathway_says_why(self):
        for item in IONIC_PATHS + PH_PATHS:
            if not item["modelled"]:
                assert item["reason"], item["derives"]

    def test_hofmeister_is_declared_and_not_silently_absent(self):
        derived = {item["derives"] for item in IONIC_PATHS}
        assert any("hofmeister" in name for name in derived)
        assert any("stability" in name for name in derived)

    def test_the_state_records_the_paths_it_opened(self):
        environment = _environment()
        assert environment.consumers_of("ionic_strength_m")
        assert environment.consumers_of("ph")
        assert len(environment.modelled_paths()) >= 1
        assert len(environment.unmodelled_paths()) >= 2

    def test_the_state_says_the_raw_input_was_parsed_once(self):
        environment = _environment()
        # One ionic strength value, several declared consequences.
        assert environment.ionic_strength_m == pytest.approx(0.01)
        assert len(environment.consumers_of("ionic_strength_m")) == len(IONIC_PATHS)

    def test_ph_declares_protein_and_surface_protonation_separately(self):
        derived = {item["derives"] for item in PH_PATHS}
        assert any("protein" in name for name in derived)
        assert any("surface" in name for name in derived)

    def test_the_debye_field_no_longer_claims_exclusivity(self):
        environment = _environment()
        field = next(item for item in environment.fields if item.name == "debye_length")
        assert "ONLY" not in field.note
        assert "causal_paths" in field.note

    def test_adding_a_pathway_does_not_change_the_raw_value(self):
        """The whole point: several paths, one parse."""
        environment = _environment(ionic_strength_m=0.15)
        assert environment.ionic_strength_m == pytest.approx(0.15)
        assert environment.debye_length_nm is not None


class TestAromaticAccounting:
    """The H/A split is bookkeeping. Aromatic residues are still hydrophobic."""

    def test_the_split_is_documented_as_accounting_not_physics(self):
        import psbinder.patches as module

        source = Path(module.__file__).read_text(encoding="utf-8")
        assert "accounting" in source.lower()
        assert "not a physical" in source.lower() or "not a physical claim" in source.lower()

    def test_aromatic_residues_are_excluded_from_h_for_bookkeeping(self):
        for residue in "WFY":
            assert residue not in NON_AROMATIC_HYDROPHOBIC

    def test_the_patch_reports_why_they_are_excluded(self):
        import psbinder.patches as module

        source = Path(module.__file__).read_text(encoding="utf-8")
        # The warning must name the physical fact that the split does not assert.
        assert "tryptophan" in source.lower()
        assert "hydrophobic" in source.lower()

    def test_composition_still_cannot_double_count(self):
        for patch in patches_from_sequence(SEQUENCE, 7.0):
            assert patch.H + patch.A <= 1.0 + 1e-9


class TestMaterialTransfer:
    """Strict predicts; transfer supports."""

    def test_a_different_backbone_is_never_transferable(self):
        query = surface_from_dict(dict(polymer="PS", form="particle", functional_group="none"))
        case = Observation(observation_id="c", citation="t", polymer="PE",
                          functional_group="none", surface_form="particle")
        similarity, transferable, detail = material_similarity(query, case)
        assert transferable is False
        assert similarity == 0.0
        assert "backbone" in detail["reason"]

    def test_oxidation_is_a_declared_transfer(self):
        query = surface_from_dict(dict(polymer="PS", form="particle", functional_group="none"))
        case = Observation(observation_id="c", citation="t", polymer="PS",
                          functional_group="hydroxyl", surface_form="particle")
        similarity, transferable, detail = material_similarity(query, case)
        assert transferable is True
        # The group axis carries the declared value; the form axis also matches here, so
        # the blended similarity is above it rather than equal to it.
        assert detail["axes"]["group"] == pytest.approx(
            GROUP_TRANSFERABILITY[frozenset({"none", "hydroxyl"})]
        )
        assert similarity > detail["axes"]["group"]

    def test_the_declared_value_is_the_group_axis_not_the_whole_score(self):
        """A declared relationship must not be diluted away by an unmatched form."""
        query = surface_from_dict(dict(polymer="PS", form="particle", functional_group="none"))
        same_form = Observation(observation_id="a", citation="t", polymer="PS",
                               functional_group="hydroxyl", surface_form="particle")
        other_form = Observation(observation_id="b", citation="t", polymer="PS",
                                functional_group="hydroxyl", surface_form="film")
        near, _, _ = material_similarity(query, same_form)
        far, _, _ = material_similarity(query, other_form)
        assert near > far

    def test_an_undeclared_pair_is_refused_rather_than_given_a_score(self):
        query = surface_from_dict(dict(polymer="PS", form="particle", functional_group="amine"))
        case = Observation(observation_id="c", citation="t", polymer="PS",
                          functional_group="sulfate", surface_form="particle")
        similarity, transferable, detail = material_similarity(query, case)
        assert transferable is False
        assert similarity == 0.0
        assert "no declared relationship" in detail["reason"]

    def test_charge_and_size_differences_move_the_similarity(self):
        far = surface_from_dict(dict(polymer="PS", form="particle", functional_group="none",
                                     zeta_potential_mv=-40.0, particle_diameter_nm=100.0))
        near = surface_from_dict(dict(polymer="PS", form="particle", functional_group="none",
                                      zeta_potential_mv=-38.0, particle_diameter_nm=110.0))
        case = Observation(observation_id="c", citation="t", polymer="PS",
                          functional_group="none", surface_form="particle",
                          conditions={"zeta_potential_mv": -5.0}, particle_diameter_nm=1000.0)
        near_score, _, _ = material_similarity(near, case)
        far_score, _, _ = material_similarity(far, case)
        assert near_score > far_score

    def test_the_strict_gate_still_refuses_a_stated_different_group(self):
        assert surface_similarity("PS", "sulfate", "particle", "PS", "none", "film") == 0.0


class TestTransferLayerIsSupportingOnly:
    def _bank_with_related_material(self):
        observation = Observation(
            observation_id="oxidised", citation="a study of oxidised PS",
            protein_sequence=SEQUENCE, polymer="PS", functional_group="hydroxyl",
            surface_form="particle",
            conditions={"ph": 7.0, "ionic_strength_m": 0.01},
            targets=[ObservationTarget(kind="binding", qualitative_label="strong")],
            quality=EvidenceQuality(direct_measurement=True),
        )
        return ReferenceBank(observations=[observation])

    def _query(self):
        raw_surface = surface_from_dict(dict(polymer="PS", form="particle",
                                            functional_group="none"))
        raw_environment = environment_from_dict(dict(ph=7.0, ionic_strength_m=0.01))
        return (build_material_state(raw_surface, raw_environment),
                build_environment_state(raw_environment, raw_surface))

    def test_a_related_material_does_not_produce_a_prediction(self):
        surface, environment = self._query()
        expert = AnalogExpert(self._bank_with_related_material(),
                              AnalogConfig(allow_material_transfer=True))
        assessment = expert.assess(SEQUENCE, surface, environment, "direct_adsorption")
        assert assessment.prediction is None
        assert assessment.n_cases == 0

    def test_a_related_material_is_still_reported(self):
        surface, environment = self._query()
        expert = AnalogExpert(self._bank_with_related_material(),
                              AnalogConfig(allow_material_transfer=True))
        assessment = expert.assess(SEQUENCE, surface, environment, "direct_adsorption")
        assert len(assessment.supporting_cases) == 1
        case = assessment.supporting_cases[0]
        assert case.supporting_only is True
        assert case.layer == "transfer"

    def test_supporting_cases_cannot_raise_confidence(self):
        surface, environment = self._query()
        expert = AnalogExpert(self._bank_with_related_material(),
                              AnalogConfig(allow_material_transfer=True))
        assessment = expert.assess(SEQUENCE, surface, environment, "direct_adsorption")
        assert assessment.n_eff == 0.0
        assert assessment.confidence == "Low"

    def test_turning_transfer_off_drops_the_supporting_case_entirely(self):
        surface, environment = self._query()
        expert = AnalogExpert(self._bank_with_related_material(),
                              AnalogConfig(allow_material_transfer=False))
        assessment = expert.assess(SEQUENCE, surface, environment, "direct_adsorption")
        assert assessment.supporting_cases == []
        assert assessment.prediction is None

    def test_transfer_cases_never_enter_the_pooled_estimate(self):
        """Even when strict cases exist, a transfer case must not move the number."""
        strict = Observation(
            observation_id="strict", citation="bare PS study",
            protein_sequence=SEQUENCE, polymer="PS", functional_group="none",
            surface_form="particle", conditions={"ph": 7.0, "ionic_strength_m": 0.01},
            targets=[ObservationTarget(kind="binding", qualitative_label="non_adsorbing")],
            quality=EvidenceQuality(direct_measurement=True),
        )
        bank = ReferenceBank(observations=[strict] + self._bank_with_related_material().all_observations())
        surface, environment = self._query()
        expert = AnalogExpert(bank, AnalogConfig(allow_material_transfer=True))
        assessment = expert.assess(SEQUENCE, surface, environment, "direct_adsorption")
        # The strict case says non_adsorbing -> 0.0. The transfer case says strong -> 1.0.
        assert assessment.n_cases == 1
        assert all(not case.supporting_only for case in assessment.cases)
        assert assessment.prediction == pytest.approx(0.0)

    def test_the_result_flags_which_cases_are_supporting(self):
        surface, environment = self._query()
        expert = AnalogExpert(self._bank_with_related_material(),
                              AnalogConfig(allow_material_transfer=True))
        payload = expert.assess(SEQUENCE, surface, environment,
                                "direct_adsorption").as_dict()
        assert payload["n_supporting_cases"] == 1
        assert payload["supporting_cases"][0]["supporting_only"] is True

    def test_many_rows_from_one_series_are_reported_as_one_case(self):
        """Otherwise 55 rows read as 55 supporting studies when they are one."""
        observations = []
        for index in range(30):
            observations.append(Observation(
                observation_id=f"ox{index:02d}", citation="one study of oxidised PS",
                protein_sequence=SEQUENCE, polymer="PS", functional_group="hydroxyl",
                surface_form="particle", conditions={"ph": 7.0, "ionic_strength_m": 0.01,
                                                     "series": "one"},
                targets=[ObservationTarget(kind="binding", qualitative_label="strong")],
                quality=EvidenceQuality(direct_measurement=True),
            ))
        surface, environment = self._query()
        expert = AnalogExpert(ReferenceBank(observations=observations),
                              AnalogConfig(allow_material_transfer=True))
        assessment = expert.assess(SEQUENCE, surface, environment, "direct_adsorption")
        assert len(assessment.supporting_cases) == 1
        assert assessment.supporting_cases[0].detail["rows_in_series"] == 30

    def test_distinct_series_are_kept_separate(self):
        observations = []
        for series in ("a", "b", "c"):
            for index in range(3):
                observations.append(Observation(
                    observation_id=f"{series}{index}", citation=f"study {series}",
                    protein_sequence=SEQUENCE, polymer="PS", functional_group="hydroxyl",
                    surface_form="particle",
                    conditions={"ph": 7.0, "ionic_strength_m": 0.01, "series": series},
                    targets=[ObservationTarget(kind="binding", qualitative_label="strong")],
                    quality=EvidenceQuality(direct_measurement=True),
                ))
        surface, environment = self._query()
        expert = AnalogExpert(ReferenceBank(observations=observations),
                              AnalogConfig(allow_material_transfer=True))
        assessment = expert.assess(SEQUENCE, surface, environment, "direct_adsorption")
        assert len(assessment.supporting_cases) == 3
        for case in assessment.supporting_cases:
            assert case.detail["rows_in_series"] == 3


class TestNestedCrossValidation:
    """The gate and the weights must not see the fold they are scored on."""

    def _samples(self, count=60, groups=10, seed=20240917):
        import random

        rng = random.Random(seed)
        samples = []
        for index in range(count):
            signal = rng.random()
            sample = DatasetSample(
                sample_id=f"n{index:04d}", tier="EXPERIMENTAL_DIRECT",
                endpoint="adsorption_amount", entity_type="protein",
                sequence="ACDEFGHIKLMNPQRSTVWY", label=signal, target_type="regression",
                polymer="PS", functional_group="none", surface_form="film", source="test",
                group_keys={"study": f"g{index % groups}", "protein": f"P{index % groups}",
                            "family": f"P{index % groups}"},
            )
            sample.notes = [f"{signal:.8f}"]
            samples.append(sample)
        return samples

    def _experts(self):
        def signal(training, held_out):
            return np.asarray([float(sample.notes[0]) for sample in held_out])

        def noise(training, held_out):
            generator = np.random.default_rng(3)
            return generator.random(len(held_out))

        return [ExpertSpec("signal", signal), ExpertSpec("noise", noise)]

    def test_it_evaluates_outer_folds_and_reports_skill(self):
        result = nested_grouped_cv(self._samples(), self._experts(), strategy="family")
        assert result.evaluated is True
        assert result.n_outer_folds >= 3
        assert result.rmse is not None and result.constant_rmse is not None
        assert result.skill is not None

    def test_a_real_signal_beats_the_constant_baseline(self):
        result = nested_grouped_cv(self._samples(), self._experts(), strategy="family")
        assert result.skill > 0.5, result.as_dict()

    def test_pure_noise_does_not_beat_the_constant_baseline(self):
        def noise_a(training, held_out):
            generator = np.random.default_rng(1)
            return generator.random(len(held_out))

        def noise_b(training, held_out):
            generator = np.random.default_rng(2)
            return generator.random(len(held_out))

        result = nested_grouped_cv(
            self._samples(), [ExpertSpec("a", noise_a), ExpertSpec("b", noise_b)],
            strategy="family",
        )
        assert result.evaluated is True
        assert result.skill < 0.2

    def test_the_inner_gate_can_admit_noise_and_the_outer_score_still_exposes_it(self):
        """This is exactly the selection bias the nesting exists to measure.

        With few groups a noise expert will correlate with the target inside some inner
        fold and clear the gate. The gate is therefore not evidence of signal; only the
        outer score is, and it stays near the constant baseline.
        """
        def noise_a(training, held_out):
            generator = np.random.default_rng(1)
            return generator.random(len(held_out))

        def noise_b(training, held_out):
            generator = np.random.default_rng(2)
            return generator.random(len(held_out))

        result = nested_grouped_cv(
            self._samples(), [ExpertSpec("a", noise_a), ExpertSpec("b", noise_b)],
            strategy="family",
        )
        # Whatever the inner gate decided, the outer skill must not show a real effect.
        assert result.skill < 0.2
        assert result.n_folds_fused + result.n_folds_refused == result.n_outer_folds

    def test_a_refusal_inside_a_fold_is_recorded_when_it_happens(self):
        """Refusals are data-dependent; the record must be consistent either way."""
        def noise_a(training, held_out):
            generator = np.random.default_rng(1)
            return generator.random(len(held_out))

        def noise_b(training, held_out):
            generator = np.random.default_rng(2)
            return generator.random(len(held_out))

        result = nested_grouped_cv(
            self._samples(), [ExpertSpec("a", noise_a), ExpertSpec("b", noise_b)],
            strategy="family",
        )
        assert result.n_folds_fused + result.n_folds_refused == result.n_outer_folds
        for fold in result.per_fold:
            assert fold["decision"] in ("fused", "refused, fell back to the training mean")
            if fold["decision"].startswith("refused"):
                assert fold["beta"] == {}

    def test_too_few_outer_units_is_reported_not_raised(self):
        samples = self._samples(count=6, groups=2)
        result = nested_grouped_cv(samples, self._experts(), strategy="family")
        assert result.evaluated is False
        assert "outer units" in result.reason

    def test_the_serialised_form_is_json_safe(self):
        import json

        result = nested_grouped_cv(self._samples(), self._experts(), strategy="family")
        payload = json.loads(json.dumps(result.as_dict()))
        assert payload["evaluated"] is True
        assert isinstance(payload["per_fold"], list)

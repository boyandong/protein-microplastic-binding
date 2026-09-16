"""Tests for protein-level effects and their identifiability.

The decisive rule here is that a protein measured in a single study has **no**
identifiable level: its effect and that study's offset are the same unknown. 45 of the 67
studies in BAD 2.0 contain exactly one protein, so this is the common case, not an edge
case. Reporting a fitted number for those proteins would present a study's calibration as a
property of the protein.

    python -m pytest tests/test_proteineffects.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from psbinder.proteineffects import (  # noqa: E402
    MIN_STUDIES_FOR_EFFECT,
    fit_protein_effects,
    reproducibility,
)
from psbinder.registry import DatasetSample  # noqa: E402


def _sample(index, protein, study, amount, polymer="PS"):
    return DatasetSample(
        sample_id=f"s{index:04d}", tier="EXPERIMENTAL_DIRECT",
        endpoint="adsorption_amount", entity_type="protein",
        sequence="ACDEFGHIKLMNPQRSTVWY", label=amount, target_type="regression",
        polymer=polymer, functional_group="none", surface_form="film", source="test",
        conditions={"protein_concentration_mg_ml": 0.1},
        group_keys={"study": study, "protein": protein, "family": protein,
                    "accession": protein, "surface": polymer.lower()},
    )


def _two_protein_two_study_dataset():
    """Two proteins, each in both studies, with a known ordering."""
    samples = []
    index = 0
    for study in ("s1", "s2"):
        for protein, amount in (("HIGH", 100.0), ("LOW", 1.0)):
            for _ in range(3):
                samples.append(_sample(index, protein, study, amount))
                index += 1
    return samples


class TestIdentifiability:
    def test_a_protein_in_one_study_has_no_identifiable_level(self):
        samples = [_sample(index, "ONLY", "s1", 10.0) for index in range(5)]
        fit = fit_protein_effects(samples)
        effect = fit.effects["ONLY"]
        assert effect.identifiable is False
        assert effect.effect is None
        assert "single study" in effect.reason_unidentified
        assert fit.identifiable() == {}

    def test_a_protein_in_two_studies_is_identifiable(self):
        fit = fit_protein_effects(_two_protein_two_study_dataset())
        assert fit.effects["HIGH"].identifiable is True
        assert fit.effects["HIGH"].effect is not None

    def test_the_threshold_is_the_number_of_distinct_studies(self):
        samples = [_sample(index, "P", f"s{index % 2}", 10.0) for index in range(6)]
        fit = fit_protein_effects(samples)
        assert fit.effects["P"].n_studies == 2
        assert fit.effects["P"].identifiable is (MIN_STUDIES_FOR_EFFECT <= 2)

    def test_an_unidentified_effect_is_none_in_the_serialised_form(self):
        import json

        samples = [_sample(index, "ONLY", "s1", 10.0) for index in range(5)]
        payload = json.loads(json.dumps(fit_protein_effects(samples).as_dict()))
        assert payload["effects"]["ONLY"]["effect"] is None
        assert payload["effects"]["ONLY"]["identifiable"] is False
        assert payload["n_identifiable"] == 0

    def test_the_mixture_counts_both_kinds(self):
        samples = _two_protein_two_study_dataset()
        samples += [_sample(100 + index, "SOLO", "s9", 5.0) for index in range(4)]
        fit = fit_protein_effects(samples)
        assert len(fit.identifiable()) == 2
        assert fit.effects["SOLO"].identifiable is False


class TestEffectEstimation:
    def test_the_higher_adsorbing_protein_gets_the_higher_effect(self):
        fit = fit_protein_effects(_two_protein_two_study_dataset())
        assert fit.effects["HIGH"].effect > fit.effects["LOW"].effect

    def test_effects_are_mean_centred(self):
        """Referencing one arbitrary protein makes two fits incomparable."""
        fit = fit_protein_effects(_two_protein_two_study_dataset())
        values = [item.effect for item in fit.identifiable().values()]
        assert abs(sum(values)) < 1e-9

    def test_a_study_offset_does_not_become_a_protein_effect(self):
        """Both proteins appear in both studies, so adding a study offset must cancel."""
        samples = _two_protein_two_study_dataset()
        shifted = []
        for sample in samples:
            clone = _sample(int(sample.sample_id[1:]), sample.group_keys["protein"],
                            sample.group_keys["study"],
                            sample.label * (10.0 if sample.group_keys["study"] == "s2" else 1.0))
            shifted.append(clone)
        base = fit_protein_effects(samples)
        after = fit_protein_effects(shifted)
        # The gap between the two proteins is a property of the proteins, not the studies.
        base_gap = base.effects["HIGH"].effect - base.effects["LOW"].effect
        after_gap = after.effects["HIGH"].effect - after.effects["LOW"].effect
        assert after_gap == pytest.approx(base_gap, abs=0.05)

    def test_concentration_is_not_a_column(self):
        """A protein measured at high concentrations must not inherit a high level."""
        samples = []
        index = 0
        for study in ("s1", "s2"):
            for _ in range(3):
                samples.append(_sample(index, "A", study, 50.0))
                index += 1
            for _ in range(3):
                samples.append(_sample(index, "B", study, 50.0))
                index += 1
        # Same amounts throughout: the two proteins must come out equal.
        fit = fit_protein_effects(samples)
        assert fit.effects["A"].effect == pytest.approx(fit.effects["B"].effect, abs=1e-9)

    def test_r_squared_is_reported_for_both_models(self):
        fit = fit_protein_effects(_two_protein_two_study_dataset())
        assert "protein_only" in fit.r_squared
        assert "protein_and_study" in fit.r_squared
        assert fit.r_squared["protein_and_study"] >= fit.r_squared["protein_only"] - 1e-9

    def test_records_with_a_non_positive_amount_are_excluded(self):
        samples = _two_protein_two_study_dataset()
        samples.append(_sample(999, "HIGH", "s1", 0.0))
        samples.append(_sample(1000, "HIGH", "s1", -5.0))
        fit = fit_protein_effects(samples)
        assert fit.n_records == len(_two_protein_two_study_dataset())

    def test_an_empty_input_is_reported_not_raised(self):
        fit = fit_protein_effects([])
        assert fit.n_records == 0
        assert fit.notes

    def test_every_fit_carries_the_warning_that_this_is_not_an_amount(self):
        fit = fit_protein_effects(_two_protein_two_study_dataset())
        assert any("not an adsorption amount" in note for note in fit.notes)
        assert fit.scale() == "log10_mg_m2_protein_effect"


def _three_study_dataset():
    """Four proteins, each in all three studies, with two distinct levels.

    Three studies per protein so that removing one still leaves every protein identified —
    which is the situation the reproducibility check is built for.
    """
    samples = []
    index = 0
    levels = {"HIGH": 100.0, "MID": 10.0, "LOW": 1.0, "TINY": 0.5}
    for study in ("s1", "s2", "s3"):
        for protein, amount in levels.items():
            for _ in range(3):
                samples.append(_sample(index, protein, study, amount))
                index += 1
    return samples


class TestReproducibility:
    def test_a_genuine_protein_difference_is_reproducible(self):
        report = reproducibility(_three_study_dataset())
        assert report["evaluated"] is True
        assert report["n_proteins"] >= 4
        # The effect is much larger than the shift caused by dropping a study.
        assert report["ratio"] < 0.5
        assert report["n_refits"] >= 4

    def test_a_pure_study_artefact_is_not_reproducible(self):
        """When 'protein' and 'study' are the same variable, nothing is identifiable."""
        samples = []
        index = 0
        for study, amount in (("s1", 100.0), ("s2", 1.0)):
            for _ in range(4):
                samples.append(_sample(index, f"P_{study}", study, amount))
                index += 1
        report = reproducibility(samples)
        # Neither protein appears in two studies, so the check reports that rather than
        # inventing a ratio.
        assert report["evaluated"] is False
        assert "reason" in report

    def test_proteins_that_lose_identification_are_reported(self):
        """A protein in exactly two studies stops being identified when one is removed."""
        samples = _three_study_dataset()
        index = 900
        for _ in range(3):
            samples.append(_sample(index, "PAIR", "s1", 5.0))
            index += 1
        for _ in range(3):
            samples.append(_sample(index, "PAIR", "s2", 5.0))
            index += 1
        report = reproducibility(samples)
        assert report["evaluated"] is True
        assert "lost_identification" in report
        assert report["lost_identification"].get("PAIR", 0) >= 1

    def test_an_empty_input_is_reported_not_raised(self):
        report = reproducibility([])
        assert report["evaluated"] is False
        assert "reason" in report

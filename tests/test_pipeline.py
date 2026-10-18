"""Offline tests for the mechanism branch, layers, alignment and evidence matching.

No test in this file touches the network.
"""

import tempfile
import unittest
from pathlib import Path

from psbinder.conflict import analyse_conflict
from psbinder.environment import debye_length_nm, ionic_strength_from_composition, parse_buffer
from psbinder.geometry import APOLAR, AROMATIC, HYDROPHOBIC, net_charge, residue_charge
from psbinder.inputs import environment_from_dict, load_config, read_proteins, surface_from_dict
from psbinder.layers import rating_from_index
from psbinder.mechanism import build_mechanism_prediction, coefficient_documentation
from psbinder.models import Environment, PlasticSurface
from psbinder.observations import load_observation_records
from psbinder.pipeline import constants_from_config, predict
from psbinder.plastic import (
    PRESETS,
    charge_density_from_potential,
    potential_from_charge_density,
    resolve_surface_charge,
    specific_area_from_diameter,
    surface_potential_mv,
)
from psbinder.protein_retrieval import local_align, material_evidence
from psbinder.published import is_closely_matched, rank_observations
from psbinder.rigor import Value, weakest_provenance
from psbinder.structio import parse_pdb, sequence_from_residues
from psbinder.surface import analyse_exposure, patch_composition

ROOT = Path(__file__).resolve().parents[1]
STRUCTURE = ROOT / "structures" / "2LYZ.pdb"
CONFIG = ROOT / "config" / "ps_v2.json"
OBSERVATIONS = ROOT / "data" / "published_observations.jsonl"

SURFACE_PLAIN = {"polymer": "PS", "form": "film", "functional_group": "none",
                 "water_contact_angle_deg": 90.0}
SURFACE_SULFATE = {"polymer": "PS", "form": "particle", "functional_group": "sulfate",
                   "particle_diameter_nm": 100.0}
FULL_CONDITIONS = {
    "ph": 7.0, "ionic_strength_m": 0.01, "temperature_c": 25.0,
    "protein_concentration_mg_ml": 0.1, "plastic_concentration_mg_ml": 0.1,
    "incubation_time_h": 18.0, "solution_volume_ml": 1.0,
}


def lysozyme_record():
    record = read_proteins(ROOT / "inputs" / "query_002.fasta")[0]
    record.structure_path = str(STRUCTURE)
    return record


def lysozyme_analysis(ph: float = 7.0):
    residues, source = parse_pdb(STRUCTURE)
    return analyse_exposure(residues, source, ph)


class AlignmentTests(unittest.TestCase):
    def test_identical_sequences_score_one(self):
        result = local_align("ACDEFGHIKL", "ACDEFGHIKL")
        self.assertAlmostEqual(result["identity"], 1.0)
        self.assertAlmostEqual(result["coverage"], 1.0)

    def test_fragment_maps_into_longer_relative(self):
        result = local_align("ACDEFGHIKL", "MMMMACDEFGHIKLMMMM")
        self.assertAlmostEqual(result["identity"], 1.0)
        self.assertEqual(int(result["subject_start"]), 4)
        self.assertEqual(int(result["subject_end"]), 14)

    def test_partial_match_reports_partial_coverage(self):
        result = local_align("ACDEFGHIKL", "ACDEFMMMMM")
        self.assertLess(result["coverage"], 0.6)
        self.assertGreater(result["coverage"], 0.0)

    def test_repetitive_sequence_aligns_locally(self):
        result = local_align("QQQQQQQQQQACDEFGHIKLQQQQQQQQQQ", "PPPPPPPPPPACDEFGHIKLPPPPPPPPPP")
        self.assertAlmostEqual(result["identity"], 1.0)
        self.assertGreaterEqual(result["coverage"], 0.3)

    def test_no_overlap_gives_zero(self):
        result = local_align("WWWWW", "DDDDD")
        self.assertEqual(result["identity"], 0.0)
        self.assertEqual(result["coverage"], 0.0)


class StructureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.residues, cls.source = parse_pdb(STRUCTURE)

    def test_lysozyme_structure_parses(self):
        self.assertEqual(len(self.residues), 129)
        self.assertEqual(sequence_from_residues(self.residues)[:4], "KVFG")

    def test_sasa_matches_published_magnitude(self):
        analysis = analyse_exposure(self.residues, self.source, 7.0)
        self.assertGreater(analysis.total_asa, 5500.0)
        self.assertLess(analysis.total_asa, 8000.0)

    def test_buried_aromatics_are_recognised(self):
        composition = patch_composition(analyse_exposure(self.residues, self.source, 7.0))
        self.assertLess(composition["aromatic_residues_exposed"], composition["aromatic_residues_total"])
        self.assertLess(composition["aromatic_residue_exposure"], 0.5)

    def test_contact_clusters_are_local_not_whole_surface(self):
        analysis = analyse_exposure(self.residues, self.source, 7.0)
        self.assertGreater(len(analysis.contact_clusters), 1)
        largest = max(patch.hydrophobic_area + patch.aromatic_area for patch in analysis.contact_clusters)
        self.assertLess(largest, analysis.hydrophobic_asa)

    def test_exposure_analysis_is_deterministic(self):
        first = analyse_exposure(parse_pdb(STRUCTURE)[0], self.source, 7.0)
        second = analyse_exposure(parse_pdb(STRUCTURE)[0], self.source, 7.0)
        self.assertAlmostEqual(first.total_asa, second.total_asa, places=6)


class ResidueSetTests(unittest.TestCase):
    """The aliphatic and aromatic sets differ in price per A^2, so they must not overlap."""

    def test_hydrophobic_and_aromatic_are_disjoint(self):
        self.assertEqual(HYDROPHOBIC & AROMATIC, set())
        self.assertEqual(APOLAR, HYDROPHOBIC | AROMATIC)

    def test_contact_clusters_use_the_full_apolar_set(self):
        analysis = lysozyme_analysis()
        for cluster in analysis.contact_clusters:
            for residue in cluster.residues:
                self.assertIn(residue, APOLAR)


class ChargeTests(unittest.TestCase):
    def test_lysozyme_is_more_positive_at_low_ph(self):
        sequence = read_proteins(ROOT / "inputs" / "query_002.fasta")[0].sequence
        self.assertGreater(net_charge(sequence, 4.8), net_charge(sequence, 7.0))
        self.assertGreater(net_charge(sequence, 7.0), 5.0)

    def test_residue_charge_titration(self):
        self.assertAlmostEqual(residue_charge("K", 7.0), 1.0 / (1.0 + 10 ** (7.0 - 10.5)), places=6)


class SurfaceChargeTests(unittest.TestCase):
    def test_grahame_round_trip(self):
        charge = -0.0035
        self.assertAlmostEqual(
            charge_density_from_potential(potential_from_charge_density(charge, 0.01), 0.01),
            charge, places=12,
        )

    def test_presets_are_internally_consistent(self):
        for key, preset in PRESETS.items():
            with self.subTest(preset=key):
                potential = surface_potential_mv(preset["charge_density_c_m2"], 0.001)
                self.assertLess(
                    abs(potential - preset["zeta_mv"]), 25.0,
                    f"{key}: charge density gives {potential:.0f} mV but zeta is {preset['zeta_mv']:.0f} mV",
                )

    def test_supplied_charge_density_wins_over_preset(self):
        surface = PlasticSurface(polymer="PS", form="film", functional_group="none",
                                 surface_charge_density_c_m2=-0.02)
        resolved = resolve_surface_charge(
            surface, Environment(ph=7.0, ionic_strength_m=0.01, temperature_c=25.0)
        )
        self.assertAlmostEqual(resolved["value"], -0.02)
        self.assertEqual(resolved["source"], "supplied surface charge density")

    def test_preset_is_labelled_rather_than_treated_as_a_measurement(self):
        surface = PlasticSurface(polymer="PS", form="film", functional_group="none")
        resolved = resolve_surface_charge(
            surface, Environment(ph=7.0, ionic_strength_m=0.001, temperature_c=25.0)
        )
        self.assertTrue(resolved["is_preset"])
        self.assertIn("preset", resolved["source"])
        self.assertNotIn("zeta", resolved["source"])

    def test_specific_area_of_spheres(self):
        self.assertAlmostEqual(specific_area_from_diameter(100.0), 57.14, places=1)


class EnvironmentTests(unittest.TestCase):
    def test_debye_length_matches_known_values(self):
        self.assertAlmostEqual(debye_length_nm(0.001), 9.61, places=1)
        self.assertAlmostEqual(debye_length_nm(0.1), 0.96, places=1)

    def test_ionic_strength_estimated_from_buffer_text(self):
        parsed = parse_buffer("10 mM phosphate buffer, 150 mM NaCl")
        self.assertGreater(parsed["estimated_ionic_strength_m"], 0.1)

    def test_salt_written_before_the_name_is_parsed(self):
        parsed = parse_buffer("NaCl 150 mM in water")
        self.assertAlmostEqual(parsed["estimated_ionic_strength_m"], 0.15, places=6)

    def test_divalent_salt_counts_more(self):
        self.assertGreater(
            parse_buffer("1 mM MgCl2")["estimated_ionic_strength_m"],
            parse_buffer("1 mM NaCl")["estimated_ionic_strength_m"],
        )

    def test_ionic_strength_not_invented_when_unknown(self):
        result = ionic_strength_from_composition(Environment(ph=7.0, buffer="proprietary buffer X"))
        self.assertIsNone(result["value"])
        self.assertEqual(result["source"], "unavailable")


class MechanismBranchTests(unittest.TestCase):
    def test_contributions_are_named_and_signed(self):
        mechanism = build_mechanism_prediction(
            lysozyme_analysis(),
            PlasticSurface(polymer="PS", form="particle", functional_group="sulfate",
                           particle_diameter_nm=100.0),
            Environment(**FULL_CONDITIONS),
            constants_from_config(load_config(CONFIG)),
        )
        names = {item.name for item in mechanism.contributions}
        for expected in ("aliphatic_contact", "aromatic_contact", "hydrogen_bond_potential",
                         "electrostatic_interaction", "charge_complementarity",
                         "interfacial_dielectric", "reduced_screening_self_energy"):
            self.assertIn(expected, names)
        contact = mechanism.term("aliphatic_contact")
        penalty = mechanism.term("interfacial_dielectric")
        self.assertLess(contact.value, 0.0)      # favours adsorption
        self.assertGreater(penalty.value, 0.0)   # opposes it

    def test_aromatic_anchoring_is_not_double_counted(self):
        mechanism = build_mechanism_prediction(
            lysozyme_analysis(),
            PlasticSurface(polymer="PS", form="particle", functional_group="sulfate",
                           particle_diameter_nm=100.0),
            Environment(**FULL_CONDITIONS),
            constants_from_config(load_config(CONFIG)),
        )
        self.assertEqual(mechanism.term("aromatic_anchoring").value, 0.0)
        summed = sum(item.value for item in mechanism.contributions)
        self.assertAlmostEqual(summed, mechanism.total_kt, places=9)

    def test_every_coefficient_declares_its_provenance(self):
        for entry in coefficient_documentation():
            self.assertIn(entry["provenance"], ("measured", "definition", "fitted", "literature",
                                                "assumed", "unknown"))
            self.assertTrue(entry["source"])

    def test_unknown_when_no_structure(self):
        mechanism = build_mechanism_prediction(
            None,
            PlasticSurface(polymer="PS", form="film", functional_group="none"),
            Environment(**FULL_CONDITIONS),
            constants_from_config(load_config(CONFIG)),
        )
        self.assertEqual(mechanism.rating, "Unknown")
        self.assertIsNone(mechanism.prior_score)
        self.assertTrue(mechanism.notes)


class WeakestProvenanceTests(unittest.TestCase):
    def test_weakest_link_is_reported(self):
        values = [
            Value(name="a", value=1.0, provenance="literature"),
            Value(name="b", value=1.0, provenance="assumed"),
        ]
        self.assertEqual(weakest_provenance(values), "assumed")

    def test_measured_values_do_not_degrade_the_result(self):
        values = [
            Value(name="a", value=1.0, provenance="measured"),
            Value(name="b", value=1.0, provenance="literature"),
        ]
        self.assertEqual(weakest_provenance(values), "literature")

    def test_negligible_terms_are_ignored(self):
        values = [
            Value(name="a", value=1.0, provenance="literature"),
            Value(name="b", value=1e-9, provenance="assumed"),
        ]
        self.assertEqual(weakest_provenance(values, min_abs_value=1e-6), "literature")

    def test_dimensionless_bookkeeping_can_be_excluded(self):
        values = [
            Value(name="a", value=1.0, provenance="literature"),
            Value(name="ratio", value=2.25, provenance="assumed"),
        ]
        self.assertEqual(weakest_provenance(values, max_abs_value=1.5), "literature")


class EvidenceMatchingTests(unittest.TestCase):
    def test_observation_file_is_valid_and_cited(self):
        records = load_observation_records(OBSERVATIONS)
        self.assertGreaterEqual(len(records), 2)
        for record in records:
            self.assertTrue(record.citation)
            self.assertTrue(record.targets)

    def test_matching_is_reported_per_axis(self):
        record = read_proteins(ROOT / "inputs" / "query_002.fasta")[0]
        matched = rank_observations(
            load_observation_records(OBSERVATIONS),
            {"accession": "P00698"},
            record.sequence,
            surface_from_dict(SURFACE_PLAIN),
            environment_from_dict({"ph": 4.8, "ionic_strength_m": 0.001, "temperature_c": 25.0,
                                   "protein_concentration_mg_ml": 5.0, "incubation_time_h": 18.0}),
        )
        self.assertTrue(matched)
        closest = matched[0]
        self.assertEqual(closest.conditions["_protein_match"], "exact")
        self.assertEqual(closest.conditions["_surface_match"], "exact")
        self.assertEqual(closest.conditions["_condition_match"], "exact")
        self.assertTrue(is_closely_matched(closest))

    def test_loose_condition_match_is_not_close(self):
        record = read_proteins(ROOT / "inputs" / "query_002.fasta")[0]
        matched = rank_observations(
            load_observation_records(OBSERVATIONS),
            {"accession": "P00698"},
            record.sequence,
            surface_from_dict(SURFACE_PLAIN),
            environment_from_dict({"ph": 9.5, "ionic_strength_m": 0.5, "temperature_c": 25.0}),
        )
        for observation in matched:
            self.assertFalse(is_closely_matched(observation))

    def test_different_surface_is_a_mismatch(self):
        record = read_proteins(ROOT / "inputs" / "query_002.fasta")[0]
        matched = rank_observations(
            load_observation_records(OBSERVATIONS),
            {"accession": "P00698"},
            record.sequence,
            surface_from_dict({"polymer": "PE", "form": "film", "functional_group": "none"}),
            environment_from_dict({"ph": 4.8, "ionic_strength_m": 0.001, "temperature_c": 25.0}),
        )
        for observation in matched:
            self.assertEqual(observation.conditions["_surface_match"], "mismatch")

    def test_observation_without_provenance_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "obs.jsonl"
            path.write_text(
                '{"observation_id": "x", "protein": {}, "surface": {}, "conditions": {}}\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "citation"):
                load_observation_records(path)


class MaterialEvidenceTests(unittest.TestCase):
    def test_repeat_unit_available_but_conditional_properties_are_not(self):
        evidence = material_evidence("PS")
        self.assertEqual(evidence.repeat_unit, "C8H8")
        self.assertTrue(evidence.aromatic)
        self.assertIn("deliberately not filled", evidence.provenance["zeta_potential"])

    def test_unknown_polymer_is_reported_not_guessed(self):
        evidence = material_evidence("UNOBTAINIUM")
        self.assertEqual(evidence.repeat_unit, "")
        self.assertTrue(evidence.notes)


class LegacyPredictTests(unittest.TestCase):
    """The v0.2 layer API is still used by the sensitivity sweep, so it must keep working."""

    def test_rating_bands_are_monotonic(self):
        order = ["Very Low", "Low", "Low\u2013Medium", "Medium", "Medium\u2013High", "High", "Very High"]
        indices = [0.02, 0.12, 0.25, 0.40, 0.55, 0.70, 0.90]
        self.assertEqual([rating_from_index(value) for value in indices], order)
        self.assertEqual(rating_from_index(None), "Unknown")

    def test_unknown_when_structure_missing(self):
        prediction = predict(
            read_proteins(ROOT / "inputs" / "query_002.fasta")[0],
            surface_from_dict(SURFACE_PLAIN),
            environment_from_dict(FULL_CONDITIONS),
            load_config(CONFIG),
            structure_dir=None,
        )
        self.assertEqual(prediction.final_rating, "Unknown")
        self.assertTrue(any("structure" in item.lower() for item in prediction.missing_information))

    def test_ionic_strength_changes_the_answer(self):
        record = lysozyme_record()
        surface = surface_from_dict(SURFACE_SULFATE)
        totals = []
        for ionic in (0.001, 0.1):
            prediction = predict(
                record, surface,
                environment_from_dict({**FULL_CONDITIONS, "ionic_strength_m": ionic}),
                load_config(CONFIG),
            )
            totals.append(prediction.interaction.total_interaction_kt)
        self.assertNotAlmostEqual(totals[0], totals[1], places=3)

    def test_surface_chemistry_changes_the_answer(self):
        record = lysozyme_record()
        environment = environment_from_dict(FULL_CONDITIONS)
        config = load_config(CONFIG)
        plain = predict(record, surface_from_dict(SURFACE_PLAIN), environment, config)
        sulfate = predict(record, surface_from_dict(SURFACE_SULFATE), environment, config)
        self.assertNotAlmostEqual(
            plain.interaction.total_interaction_kt, sulfate.interaction.total_interaction_kt, places=2
        )


class ConflictAnalyzerTests(unittest.TestCase):
    def test_agreement_when_model_and_study_point_the_same_way(self):
        from psbinder.analysis import ModelOnlyAssessment

        record = read_proteins(ROOT / "inputs" / "query_002.fasta")[0]
        observations = load_observation_records(OBSERVATIONS)
        matched = rank_observations(
            observations, {"accession": "P00698"}, record.sequence,
            surface_from_dict(SURFACE_SULFATE), environment_from_dict(FULL_CONDITIONS),
        )
        stub = ModelOnlyAssessment(
            protein_id=record.protein_id,
            mechanism=build_mechanism_prediction(
                lysozyme_analysis(), surface_from_dict(SURFACE_SULFATE),
                Environment(**FULL_CONDITIONS), constants_from_config(load_config(CONFIG)),
            ),
            learned=type("L", (), {"contributed": False, "state": "insufficient_data",
                                   "residual_logit": 0.0, "capability": {}})(),
            final_logit=0.0, model_score=0.9, calibrated_probability=None, calibration={}, rating="Very High",
            rating_qualifier="uncalibrated",
            confidence="Low", uncertainty=None, fusion={}, structure_stars=5,
            structure_grade="exact_experimental",
        )
        conflict = analyse_conflict(
            stub, matched, surface_from_dict(SURFACE_SULFATE), environment_from_dict(FULL_CONDITIONS)
        )
        self.assertEqual(conflict.agreement, "agree")
        self.assertEqual(conflict.evidence_informed_assessment, "Very High")

    def test_disagreement_lists_drivers_and_does_not_resolve(self):
        from psbinder.analysis import ModelOnlyAssessment

        record = read_proteins(ROOT / "inputs" / "query_002.fasta")[0]
        conditions = {"ph": 4.8, "ionic_strength_m": 0.001, "temperature_c": 25.0,
                      "protein_concentration_mg_ml": 5.0, "incubation_time_h": 18.0}
        matched = rank_observations(
            load_observation_records(OBSERVATIONS), {"accession": "P00698"}, record.sequence,
            surface_from_dict(SURFACE_PLAIN), environment_from_dict(conditions),
        )
        stub = ModelOnlyAssessment(
            protein_id=record.protein_id,
            mechanism=build_mechanism_prediction(
                lysozyme_analysis(4.8), surface_from_dict(SURFACE_PLAIN),
                Environment(**conditions), constants_from_config(load_config(CONFIG)),
            ),
            learned=type("L", (), {"contributed": False, "state": "insufficient_data",
                                   "residual_logit": 0.0, "capability": {}})(),
            final_logit=0.0, model_score=0.85, calibrated_probability=None, calibration={}, rating="Very High",
            rating_qualifier="uncalibrated",
            confidence="Low", uncertainty=None, fusion={}, structure_stars=5,
            structure_grade="exact_experimental",
        )
        conflict = analyse_conflict(
            stub, matched, surface_from_dict(SURFACE_PLAIN), environment_from_dict(conditions)
        )
        self.assertEqual(conflict.agreement, "disagree")
        self.assertEqual(conflict.evidence_informed_assessment, "Unresolved")
        self.assertTrue(conflict.drivers)
        for driver in conflict.drivers:
            self.assertNotIn("because", driver.possible_explanation.lower())
        self.assertIn("possible", conflict.notes[0])

    def test_no_evidence_leaves_the_model_prediction_standing(self):
        from psbinder.analysis import ModelOnlyAssessment

        stub = ModelOnlyAssessment(
            protein_id="x",
            mechanism=build_mechanism_prediction(
                lysozyme_analysis(), surface_from_dict(SURFACE_PLAIN),
                Environment(**FULL_CONDITIONS), constants_from_config(load_config(CONFIG)),
            ),
            learned=type("L", (), {"contributed": False, "state": "insufficient_data",
                                   "residual_logit": 0.0, "capability": {}})(),
            final_logit=0.0, model_score=0.7, calibrated_probability=None, calibration={}, rating="High",
            rating_qualifier="uncalibrated",
            confidence="Low", uncertainty=None, fusion={},
        )
        conflict = analyse_conflict(
            stub, [], surface_from_dict(SURFACE_PLAIN), environment_from_dict(FULL_CONDITIONS)
        )
        self.assertEqual(conflict.agreement, "no_evidence")
        self.assertEqual(conflict.evidence_informed_assessment, "High")


if __name__ == "__main__":
    unittest.main()

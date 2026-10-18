"""Tests for calibration semantics, the dataset registry, and branch gating.

The rules these tests protect were all learned the hard way in this project:

* a bounded model score is not a probability until it has been calibrated on
  held-out experimental data;
* every label carries where it came from, and a weak negative is not a verified
  non-binder;
* a missing structure disables the structure branch, not the whole assessment.

No test here touches the network.
"""

import unittest
from pathlib import Path

from psbinder.analysis import MIN_COVERAGE_FOR_PREDICTION, model_only_predict
from psbinder.calibration import (
    Calibrator,
    brier_score,
    expected_calibration_error,
    fit_platt,
    reliability_curve,
    unavailable_calibrator,
)
from psbinder.datasplits import (
    assign_splits,
    audit_registry,
    check_split_leakage,
    sequence_clusters,
)
from psbinder.evidence import EvidenceBundle, StructureEvidence
from psbinder.inputs import environment_from_dict, load_config, read_proteins, surface_from_dict
from psbinder.mechanism import build_sequence_prediction
from psbinder.pipeline import constants_from_config
from psbinder.registry import (
    TIER_RULES,
    DatasetRegistry,
    DatasetSample,
    assert_label_use_is_legal,
)

ROOT = Path(__file__).resolve().parents[1]
STRUCTURE = ROOT / "structures" / "2LYZ.pdb"
CONFIG = ROOT / "config" / "ps_v2.json"
CONDITIONS = {"ph": 7.0, "ionic_strength_m": 0.01, "temperature_c": 25.0,
              "protein_concentration_mg_ml": 0.1, "plastic_concentration_mg_ml": 0.1,
              "incubation_time_h": 18.0, "solution_volume_ml": 1.0}
SURFACE = {"polymer": "PS", "form": "particle", "functional_group": "sulfate",
           "particle_diameter_mm": None, "particle_diameter_nm": 100.0}


def lysozyme_record():
    record = read_proteins(ROOT / "inputs" / "query_002.fasta")[0]
    record.structure_path = str(STRUCTURE)
    return record


class CalibrationNamingTests(unittest.TestCase):
    def test_model_score_is_not_reported_as_a_probability(self):
        assessment = model_only_predict(
            lysozyme_record(), surface_from_dict(SURFACE), environment_from_dict(CONDITIONS),
            load_config(CONFIG),
        )
        self.assertIsNotNone(assessment.model_score)
        self.assertIsNone(assessment.calibrated_probability)
        self.assertEqual(assessment.calibration["state"], "unavailable")
        payload = assessment.as_dict()
        self.assertEqual(payload["model_score_label"], "uncalibrated_propensity")
        self.assertEqual(payload["rating_qualifier"], "uncalibrated")
        self.assertNotIn("final_probability", payload)

    def test_fusion_block_never_claims_a_probability(self):
        assessment = model_only_predict(
            lysozyme_record(), surface_from_dict(SURFACE), environment_from_dict(CONDITIONS),
            load_config(CONFIG),
        )
        self.assertEqual(assessment.fusion["model_score_label"], "uncalibrated_propensity")
        self.assertIn("NOT a probability", assessment.fusion["note"])

    def test_unavailable_calibrator_refuses_to_apply(self):
        calibrator = unavailable_calibrator("no data")
        self.assertFalse(calibrator.usable)
        self.assertIsNone(calibrator.apply(1.5))

    def test_fitted_calibrator_is_used_when_supplied(self):
        calibrator = Calibrator(slope=2.0, intercept=-1.0, state="fitted", n_samples=50,
                                provenance="unit test")
        self.assertTrue(calibrator.usable)
        self.assertIsNotNone(calibrator.apply(1.0))
        assessment = model_only_predict(
            lysozyme_record(), surface_from_dict(SURFACE), environment_from_dict(CONDITIONS),
            load_config(CONFIG), calibrator=calibrator,
        )
        self.assertIsNotNone(assessment.calibrated_probability)
        self.assertEqual(assessment.calibration["state"], "fitted")

    def test_calibrator_round_trip(self):
        import tempfile

        calibrator = Calibrator(slope=1.5, intercept=0.2, state="fitted", n_samples=10,
                                provenance="unit test", metrics={"brier": 0.2})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cal.json"
            calibrator.save(path)
            restored = Calibrator.load(path)
        self.assertAlmostEqual(restored.slope, 1.5)
        self.assertAlmostEqual(restored.intercept, 0.2)
        self.assertEqual(restored.state, "fitted")

    def test_invalid_calibration_state_is_rejected(self):
        with self.assertRaises(ValueError):
            Calibrator(state="probably")


class CalibrationMetricTests(unittest.TestCase):
    def test_brier_and_ece_of_a_perfect_forecast(self):
        probabilities = [1.0, 0.0, 1.0, 0.0]
        labels = [1, 0, 1, 0]
        self.assertAlmostEqual(brier_score(probabilities, labels), 0.0)
        self.assertAlmostEqual(expected_calibration_error(probabilities, labels), 0.0)

    def test_overconfident_and_wrong_forecast_has_worse_metrics(self):
        labels = [1, 0, 1, 0]
        # Confidently wrong, not confidently right.
        self.assertGreater(brier_score([0.99, 0.99, 0.01, 0.01], labels),
                           brier_score([0.6, 0.4, 0.6, 0.4], labels))
        self.assertGreater(expected_calibration_error([0.99, 0.99, 0.01, 0.01], labels),
                           expected_calibration_error([0.6, 0.4, 0.6, 0.4], labels))

    def test_reliability_curve_covers_non_empty_bins(self):
        curve = reliability_curve([0.05, 0.15, 0.9, 0.95], [0, 0, 1, 1], bins=10)
        self.assertTrue(curve)
        self.assertEqual(sum(item["count"] for item in curve), 4)

    def test_platt_fit_improves_a_miscalibrated_score(self):
        scores = [-2.0, -1.0, 1.0, 2.0, -1.5, 1.5]
        labels = [0, 0, 1, 1, 0, 1]
        calibrator = fit_platt(scores, labels, epochs=800, learning_rate=0.1)
        self.assertTrue(calibrator.usable)
        self.assertGreater(calibrator.slope, 0)
        self.assertIn("brier", calibrator.metrics)

    def test_mismatched_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            brier_score([0.5], [1, 0])


class RegistryTierTests(unittest.TestCase):
    def test_every_tier_declares_its_use_rules(self):
        for tier, rules in TIER_RULES.items():
            for key in ("train_allowed", "calibration_allowed", "external_validation_allowed",
                        "description"):
                self.assertIn(key, rules, tier)

    def test_simulation_labels_cannot_calibrate(self):
        sample = DatasetSample(
            sample_id="sim1", tier="SIMULATION", endpoint="affinity", entity_type="peptide",
            sequence="ACDEFGHIKL", label=1.0, polymer="PET", source="unit test",
        )
        self.assertTrue(sample.train_allowed)
        self.assertFalse(sample.calibration_allowed)
        self.assertFalse(sample.external_validation_allowed)

    def test_weak_negative_is_not_a_verified_non_binder(self):
        sample = DatasetSample(
            sample_id="neg1", tier="WEAK_NEGATIVE", endpoint="binding", entity_type="peptide",
            sequence="ACDEFGHIKL", label=0.0, polymer="PS", source="unit test",
        )
        self.assertTrue(sample.train_allowed)
        self.assertFalse(sample.calibration_allowed)
        self.assertIn("NOT an experimentally verified non-binder", sample.rules["description"])

    def test_only_experimental_tiers_may_calibrate(self):
        allowed = [tier for tier, rules in TIER_RULES.items() if rules["calibration_allowed"]]
        self.assertEqual(sorted(allowed), ["EXPERIMENTAL_DIRECT", "OWN_EXPERIMENT"])

    def test_guard_blocks_illegal_use(self):
        samples = [
            DatasetSample(sample_id="s", tier="SIMULATION", endpoint="affinity",
                          entity_type="peptide", sequence="AAA", label=1.0,
                          polymer="PET", source="unit test"),
        ]
        assert_label_use_is_legal(samples, "train")
        with self.assertRaisesRegex(ValueError, "may not be used for calibration"):
            assert_label_use_is_legal(samples, "calibration")

    def test_a_sample_without_a_source_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "source is required"):
            DatasetSample(sample_id="x", tier="SIMULATION", endpoint="affinity",
                          entity_type="peptide", sequence="AAA", polymer="PET", source="")

    def test_unknown_tier_is_rejected(self):
        with self.assertRaises(ValueError):
            DatasetSample(sample_id="x", tier="GUESSWORK", endpoint="affinity",
                          entity_type="peptide", sequence="AAA", polymer="PET", source="s")

    def test_registry_round_trip(self):
        import tempfile

        registry = DatasetRegistry()
        registry.register("unit", {"source": "unit test", "rows": 1})
        registry.add([DatasetSample(sample_id="a", tier="EXPERIMENTAL_DIRECT",
                                    endpoint="binding", entity_type="protein",
                                    sequence="ACDEF", label=1.0, polymer="PS",
                                    source="unit test")])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "registry.json"
            registry.to_json(path)
            restored = DatasetRegistry.from_json(path)
        self.assertEqual(len(restored.samples), 1)
        self.assertEqual(restored.samples[0].tier, "EXPERIMENTAL_DIRECT")
        self.assertEqual(restored.by_tier(), {"EXPERIMENTAL_DIRECT": 1})


class SplitTests(unittest.TestCase):
    def _samples(self, count=60, families=6):
        return [
            DatasetSample(
                sample_id=f"s{i}", tier="SIMULATION", endpoint="affinity", entity_type="peptide",
                sequence=("ACDEFGHIKL" if i % 7 else "ACDEFGHIKM") + "W" * (i % 3),
                label=float(i % 2), polymer="PET", source=f"study{i % 3}",
                group_keys={"family": f"fam{i % families}", "study": f"study{i % 3}"},
            )
            for i in range(count)
        ]

    def test_sequence_disjoint_split_has_no_duplicate_across_splits(self):
        samples = self._samples()
        result = assign_splits(samples, strategy="family", sequence_disjoint=True)
        problems = check_split_leakage(samples, result)
        self.assertFalse([p for p in problems if p.startswith("GROUP LEAKAGE")], problems)
        self.assertFalse([p for p in problems if p.startswith("NOT SEQUENCE-DISJOINT")], problems)

    def test_non_disjoint_split_says_so(self):
        samples = self._samples()
        result = assign_splits(samples, strategy="family", sequence_disjoint=False)
        self.assertFalse(result.sequence_disjoint)
        self.assertTrue(any("measures condition generalisation" in n for n in result.notes))

    def test_family_grouping_is_recorded(self):
        samples = self._samples()
        result = assign_splits(samples, strategy="family")
        self.assertEqual(result.method, "family")
        self.assertIn("family", result.grouping_keys)

    def test_few_units_produces_a_degenerate_warning(self):
        # Two units for three splits: at least one split must come out empty.
        samples = [
            DatasetSample(sample_id=f"s{i}", tier="SIMULATION", endpoint="affinity",
                          entity_type="peptide", sequence=f"ACDEFGHIK{'LM'[i % 2]}",
                          label=float(i % 2), polymer="PET", source="s",
                          group_keys={"family": "one", "study": f"study{i % 2}"})
            for i in range(6)
        ]
        result = assign_splits(samples, strategy="study")
        self.assertEqual(len(result.groups), 2)
        self.assertTrue(result.degenerate)
        self.assertTrue(any("at least one split is empty" in note for note in result.notes), result.notes)

    def test_plenty_of_units_is_not_degenerate(self):
        result = assign_splits(self._samples(60, families=20), strategy="family")
        self.assertFalse(result.degenerate)

    def test_identical_sequences_cluster_together(self):
        samples = [
            DatasetSample(sample_id="a", tier="SIMULATION", endpoint="affinity",
                          entity_type="peptide", sequence="ACDEFGHIKL", label=1.0,
                          polymer="PS", source="s"),
            DatasetSample(sample_id="b", tier="SIMULATION", endpoint="affinity",
                          entity_type="peptide", sequence="ACDEFGHIKL", label=0.0,
                          polymer="PS", source="s"),
            DatasetSample(sample_id="c", tier="SIMULATION", endpoint="affinity",
                          entity_type="peptide", sequence="WWWWWWWWWW", label=1.0,
                          polymer="PS", source="s"),
        ]
        assignment, _sizes = sequence_clusters(samples)
        self.assertEqual(assignment["a"], assignment["b"])
        self.assertNotEqual(assignment["a"], assignment["c"])

    def test_clustering_does_not_depend_on_input_order(self):
        """Greedy clustering is order dependent unless the order is canonical.

        A dataset handed to the splitter in a different order must produce the same
        partition. Otherwise the same input yields two different folds depending on
        the caller, and a held-out metric stops being reproducible.
        """
        samples = [
            DatasetSample(sample_id=f"p{i}", tier="SIMULATION", endpoint="affinity",
                          entity_type="peptide",
                          sequence=f"ACDEFGHIKL{['M', 'W', 'Y', 'V', 'T'][i % 5]}"
                                   f"{'ACDEF'[:i % 5]}",
                          label=float(i % 2), polymer="PS", source="s")
            for i in range(10)
        ]
        forward, _ = sequence_clusters(samples)
        backward, _ = sequence_clusters(list(reversed(samples)))

        def partition(assignment):
            groups: dict[str, set[str]] = {}
            for sample_id, cluster in assignment.items():
                groups.setdefault(cluster, set()).add(sample_id)
            return sorted(sorted(members) for members in groups.values())

        self.assertEqual(partition(forward), partition(backward))

    def test_cached_and_uncached_clustering_agree(self):
        from psbinder.datasplits import _CLUSTER_CACHE, cached_sequence_clusters

        samples = [
            DatasetSample(sample_id=f"p{i}", tier="SIMULATION", endpoint="affinity",
                          entity_type="peptide", sequence=f"ACDEFGHIKL{'MWYVT'[i % 5]}",
                          label=float(i % 2), polymer="PS", source="s")
            for i in range(10)
        ]
        _CLUSTER_CACHE.clear()
        direct, _ = sequence_clusters(samples)
        cached, _ = cached_sequence_clusters(samples)
        _CLUSTER_CACHE.clear()
        self.assertEqual(direct, cached)

    def test_the_length_guard_is_symmetric(self):
        """It must not depend on which sequence is visited first.

        The guard compares against the shorter sequence, so argument order cannot change
        the decision. This is a regression test: an earlier form compared against whichever
        sequence happened to be visited first.
        """
        from psbinder.datasplits import _length_guard_allows

        for left, right in ((100, 199), (139, 233), (100, 300), (50, 50), (20, 400)):
            with self.subTest(left=left, right=right):
                self.assertEqual(_length_guard_allows("A" * left, "A" * right),
                                 _length_guard_allows("A" * right, "A" * left))

    def test_the_length_guard_rejects_what_cannot_reach_half_coverage(self):
        from psbinder.datasplits import _length_guard_allows

        self.assertFalse(_length_guard_allows("A" * 100, "A" * 500))
        self.assertFalse(_length_guard_allows("A" * 100, "A" * 300))
        self.assertFalse(_length_guard_allows("", "A" * 100))

    def test_the_length_guard_documents_a_known_false_rejection(self):
        """A fragment of a longer protein is currently rejected — finding S1.

        The PS-corona set contains a pair at 89% identity over 79% coverage whose lengths
        are 139 and 233. The shipped guard rejects that pair before alignment, so the two
        proteins can land in different folds. This test asserts the *current* behaviour so
        the defect cannot be forgotten or silently changed; when the alignment cost makes
        the correct bound affordable, this test must be updated to expect True and the
        audit re-run.
        """
        from psbinder.datasplits import _length_guard_allows

        self.assertFalse(_length_guard_allows("A" * 139, "A" * 233),
                         "the guard now accepts this pair: update the test and re-run "
                         "tools/stage1_protocol.py before trusting the split")

    def test_the_prefilter_threshold_is_pinned_with_its_known_limitation(self):
        """0.20 is retained only because the alignment cost is prohibitive — finding S1.

        Calibration showed it admits 63 of ~15,000 length-eligible pairs on the real protein
        set. Lowering it to 0.02 needs a faster `local_align`; until then it is pinned here
        so the defect is visible rather than assumed away.
        """
        from psbinder.datasplits import KMER_PREFILTER

        self.assertEqual(KMER_PREFILTER, 0.20)

    def test_bad_fractions_are_rejected(self):
        with self.assertRaises(ValueError):
            assign_splits(self._samples(10), fractions={"train": 0.5, "test": 0.2})


class AuditTests(unittest.TestCase):
    def _registry(self):
        registry = DatasetRegistry()
        registry.register("peptides", {"source": "unit test", "tier": "SIMULATION"})
        registry.add([
            DatasetSample(sample_id="p1", tier="SIMULATION", endpoint="affinity",
                          entity_type="peptide", sequence="ACDEFGHIKL", label=1.0,
                          polymer="PET", source="paper A"),
            DatasetSample(sample_id="p2", tier="SIMULATION", endpoint="affinity",
                          entity_type="peptide", sequence="ACDEFGHIKM", label=0.2,
                          polymer="PET", source="paper A"),
            DatasetSample(sample_id="n1", tier="WEAK_NEGATIVE", endpoint="binding",
                          entity_type="peptide", sequence="YYYYYYYYYY", label=0.0,
                          polymer="PS", source="paper B"),
        ])
        return registry

    def test_audit_reports_tiers_and_lengths(self):
        audit = audit_registry(self._registry())
        self.assertEqual(audit["total_samples"], 3)
        self.assertEqual(audit["by_tier"]["SIMULATION"], 2)
        self.assertEqual(audit["sequence_length"]["min"], 10)

    def test_audit_states_what_the_data_cannot_support(self):
        audit = audit_registry(self._registry())
        joined = " ".join(audit["must_not_be_used_for"]).lower()
        self.assertIn("calibration", joined)
        self.assertIn("non-binder", joined)

    def test_audit_reports_missing_conditions(self):
        audit = audit_registry(self._registry())
        self.assertEqual(audit["missing_conditions"]["ph"], 3)

    def test_audit_reports_duplicate_sequences(self):
        registry = self._registry()
        registry.add([DatasetSample(sample_id="dup", tier="SIMULATION", endpoint="affinity",
                                    entity_type="peptide", sequence="ACDEFGHIKL", label=1.0,
                                    polymer="PET", source="paper A")])
        audit = audit_registry(registry)
        self.assertEqual(audit["duplicate_sequences"]["n_duplicate_sequences"], 1)


class BranchGatingTests(unittest.TestCase):
    """Missing structure disables the structure branch, not the assessment."""

    def test_sequence_branch_runs_without_a_structure(self):
        constants = constants_from_config(load_config(CONFIG))
        prediction = build_sequence_prediction("ACDEFGHIKLNPQRSTVWY", 7.0, constants)
        self.assertIn(prediction.rating, ("Weak", "Possible", "Likely"))
        self.assertTrue(prediction.notes)

    def test_sequence_branch_orders_composition_sensibly(self):
        constants = constants_from_config(load_config(CONFIG))

        def index(sequence):
            prediction = build_sequence_prediction(sequence, 7.0, constants)
            return next(c.index for c in prediction.contributions
                        if c.name == "sequence_propensity_index")

        self.assertGreater(index("WFYWFYWFYWFY"), index("DEDEDEDEDE"))
        self.assertGreater(index("A" * 40), index("D" * 40))

    def test_sequence_branch_produces_no_probability(self):
        prediction = build_sequence_prediction("ACDEFGHIKL", 7.0,
                                               constants_from_config(load_config(CONFIG)))
        self.assertIsNone(prediction.prior_score)
        self.assertTrue(any("no probability" in note for note in prediction.notes))

    def test_low_coverage_disables_only_the_structure_branch(self):
        bundle = EvidenceBundle(query_sequence="")
        bundle.structure = StructureEvidence(
            grade="partial_homolog", identifier="6S3F", path=str(STRUCTURE),
            coverage=0.2, sequence_identity=0.7, template_region="22-61",
        )
        self.assertLess(bundle.structure.coverage, MIN_COVERAGE_FOR_PREDICTION)
        assessment = model_only_predict(
            lysozyme_record(), surface_from_dict(SURFACE), environment_from_dict(CONDITIONS),
            load_config(CONFIG), evidence_bundle=bundle,
        )
        self.assertEqual(assessment.structure_branch_state, "unavailable")
        self.assertEqual(assessment.sequence_branch_state, "available")
        # The sequence heuristic is a prior, not a studied model, so it must not
        # carry the overall assessment.
        self.assertEqual(assessment.rating, "Unresolved")
        self.assertEqual(assessment.overall_state, "unresolved")
        self.assertIsNone(assessment.model_score)
        self.assertIn(assessment.sequence_branch.rating, ("Weak", "Possible", "Likely"))
        self.assertEqual(assessment.confidence, "Low")

    def test_missing_plastic_charge_does_not_silence_the_assessment(self):
        assessment = model_only_predict(
            lysozyme_record(),
            surface_from_dict({"polymer": "UNOBTAINIUM", "form": "film",
                               "functional_group": "unknown"}),
            environment_from_dict(CONDITIONS), load_config(CONFIG),
        )
        self.assertEqual(
            assessment.branch_capabilities["plastic_environment"]["state"], "partial"
        )
        self.assertIsNotNone(assessment.rating)

    def test_branch_capabilities_are_always_reported(self):
        assessment = model_only_predict(
            lysozyme_record(), surface_from_dict(SURFACE), environment_from_dict(CONDITIONS),
            load_config(CONFIG),
        )
        for key in ("sequence_heuristic_prior", "structure_supported", "deep_sequence_model",
                    "plastic_environment", "overall_assessment"):
            self.assertIn(key, assessment.branch_capabilities)
            self.assertIn("state", assessment.branch_capabilities[key])

    def test_directly_supplied_structure_is_not_graded_as_exact(self):
        assessment = model_only_predict(
            lysozyme_record(), surface_from_dict(SURFACE), environment_from_dict(CONDITIONS),
            load_config(CONFIG),
        )
        self.assertEqual(assessment.structure_grade, "local_file")
        self.assertLess(assessment.structure_stars, 5)


class ESMWorkerTests(unittest.TestCase):
    """Capability reporting only; the model itself is exercised by tools/."""

    def test_environment_report_is_honest_when_the_venv_is_absent(self):
        from psbinder.esm_worker import WorkerConfig, environment_report

        report = environment_report(WorkerConfig(python=Path("D:/definitely-not-a-python")))
        self.assertFalse(report["isolated_python_exists"])
        self.assertIn("error", report)

    def test_backend_capability_reflects_the_environment(self):
        from psbinder.embeddings import build_embedder

        embedder, capability = build_embedder("esm")
        self.assertIn(capability.state, ("available", "unavailable"))
        if capability.state == "unavailable":
            self.assertIsNone(embedder)
            self.assertTrue(capability.reason)
        else:
            self.assertIsNotNone(embedder)
            self.assertTrue(capability.detail.get("model_name"))

    def test_unknown_backend_is_refused(self):
        from psbinder.embeddings import build_embedder

        embedder, capability = build_embedder("magic")
        self.assertIsNone(embedder)
        self.assertEqual(capability.state, "not_implemented")


if __name__ == "__main__":
    unittest.main()

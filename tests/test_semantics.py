"""Tests for the corrected architecture.

These tests exist because the design was wrong before and must not regress:

* experimental evidence must not override the model,
* the model-only path must not be able to read a published outcome label,
* binding, aggregation and removal must stay separate endpoints,
* a partial homolog structure must not be treated as the whole protein,
* missing plastic surface data must be reported, not defaulted,
* training data and independent evidence must not be the same records.

No test here touches the network.
"""

import json
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from psbinder.analysis import (
    ModelOnlyAssessment,
    full_analysis,
    insufficient_data_model,
    model_only_predict,
)
from psbinder.deepbranch import (
    MODEL_STATE_INSUFFICIENT_DATA,
    MODEL_STATE_TRAINED,
    DeepModel,
    MLP,
    fuse,
    train_mlp,
)
from psbinder.embeddings import (
    ENCODER_VERSION,
    EmbeddingCache,
    StructuralEmbedder,
    context_vector,
    per_residue_matrix,
)
from psbinder.inputs import environment_from_dict, load_config, read_proteins, surface_from_dict
from psbinder.ledger import build_ledger
from psbinder.observations import (
    Observation,
    ObservationTarget,
    assert_no_split_leakage,
    load_observation_records,
)
from psbinder.published import rank_observations
from psbinder.rigor import Capability, probe_embedding_backends
from psbinder.uncertainty import estimate_uncertainty

ROOT = Path(__file__).resolve().parents[1]
STRUCTURE = ROOT / "structures" / "2LYZ.pdb"
CONFIG = ROOT / "config" / "ps_v2.json"
OBSERVATIONS = ROOT / "data" / "published_observations.jsonl"

CONDITIONS_A = {"ph": 4.8, "ionic_strength_m": 0.001, "temperature_c": 25.0,
                "protein_concentration_mg_ml": 5.0, "incubation_time_h": 18.0,
                "solvent": "D2O"}
SURFACE_PLAIN = {"polymer": "PS", "form": "film", "functional_group": "none",
                 "water_contact_angle_deg": 90.0}


def lysozyme_record():
    record = read_proteins(ROOT / "inputs" / "query_002.fasta")[0]
    record.structure_path = str(STRUCTURE)
    return record


class EvidenceDoesNotOverrideTests(unittest.TestCase):
    """The central correction: evidence is assessed, never substituted."""

    def test_model_only_rating_does_not_depend_on_the_evidence_file(self):
        config = load_config(CONFIG)
        record = lysozyme_record()
        surface = surface_from_dict(SURFACE_PLAIN)
        environment = environment_from_dict(CONDITIONS_A)

        without = model_only_predict(record, surface, environment, config)
        observations = load_observation_records(OBSERVATIONS)
        with_evidence = full_analysis(
            record, surface, environment, config,
            observations=observations,
            structure_dir=ROOT / "structures" / "fetched",
        )
        self.assertEqual(without.rating, with_evidence.model_only.rating)
        self.assertAlmostEqual(
            without.model_score or 0.0,
            with_evidence.model_only.model_score or 0.0,
            places=9,
        )

    def test_a_matching_non_adsorbing_study_does_not_turn_the_model_low(self):
        config = load_config(CONFIG)
        record = lysozyme_record()
        surface = surface_from_dict(SURFACE_PLAIN)
        environment = environment_from_dict(CONDITIONS_A)
        observations = load_observation_records(OBSERVATIONS)

        model_only = model_only_predict(record, surface, environment, config)
        analysis = full_analysis(
            record, surface, environment, config,
            observations=observations, structure_dir=ROOT / "structures" / "fetched",
        )
        reported = [t for o in analysis.evidence for t in o.targets if t.kind == "binding"]
        self.assertTrue(reported)
        self.assertTrue(any(t.qualitative_label == "non_adsorbing" for t in reported))
        # The model has not been told about the observation and keeps its own answer.
        self.assertNotEqual(analysis.model_only.rating, "Low")
        self.assertEqual(analysis.synthesis["model_only_assessment"], model_only.rating)
        self.assertEqual(analysis.synthesis["evidence_informed_assessment"], "Unresolved")

    def test_both_assessments_are_always_present_in_the_output(self):
        config = load_config(CONFIG)
        analysis = full_analysis(
            lysozyme_record(), surface_from_dict(SURFACE_PLAIN),
            environment_from_dict(CONDITIONS_A), config,
            observations=load_observation_records(OBSERVATIONS),
            structure_dir=ROOT / "structures" / "fetched",
        )
        payload = analysis.as_dict()
        self.assertIn("model_only_assessment", payload)
        self.assertIn("experimental_evidence", payload)
        self.assertIn("model_evidence_comparison", payload)
        self.assertIsNotNone(payload["model_only_assessment"]["rating"])


class ModelOnlyIsolationTests(unittest.TestCase):
    """The model-only path must not be able to read an outcome label."""

    def test_model_only_predict_has_no_observation_parameter(self):
        import inspect

        signature = inspect.signature(model_only_predict)
        forbidden = [name for name in signature.parameters
                     if "observation" in name.lower() or "outcome" in name.lower()
                     or "label" in name.lower()]
        self.assertEqual(forbidden, [], f"model_only_predict must not accept {forbidden}")

    def test_poisoned_evidence_bundle_cannot_change_the_prediction(self):
        """Even if a bundle carried a fake outcome, the prediction must not move."""
        config = load_config(CONFIG)
        record = lysozyme_record()
        surface = surface_from_dict(SURFACE_PLAIN)
        environment = environment_from_dict(CONDITIONS_A)

        clean = model_only_predict(record, surface, environment, config)

        bundle = _bundle_with_poisoned_observation()
        poisoned = model_only_predict(record, surface, environment, config, evidence_bundle=bundle)

        self.assertEqual(clean.rating, poisoned.rating)
        self.assertAlmostEqual(clean.model_score, poisoned.model_score, places=9)

    def test_module_does_not_import_observation_types_at_runtime(self):
        """A weak but real structural check: no Observation object is constructed in analysis."""
        source = (ROOT / "src" / "psbinder" / "analysis.py").read_text(encoding="utf-8")
        body = source.split("def full_analysis", 1)[0]
        self.assertNotIn(".targets", body)
        self.assertNotIn("qualitative_label", body)


def _bundle_with_poisoned_observation():
    from psbinder.evidence import EvidenceBundle, ExperimentObservation

    bundle = EvidenceBundle(query_sequence="")
    bundle.experiments = [
        ExperimentObservation(
            observation_id="poison",
            protein_label="lysozyme",
            surface_label="PS",
            outcome_label="non_adsorbing",
            outcome_detail="a fabricated label that must be ignored by the model-only path",
            protein_match="exact", surface_match="exact", condition_match="exact",
        )
    ]
    return bundle


class EndpointSeparationTests(unittest.TestCase):
    def test_binding_does_not_imply_removal(self):
        observation = Observation(
            observation_id="x", citation="test",
            targets=[ObservationTarget(kind="binding", qualitative_label="strong")],
        )
        self.assertIsNotNone(observation.target("binding"))
        self.assertIsNone(observation.target("removal"))
        self.assertFalse(observation.has_target("removal"))

    def test_targets_cannot_merge_endpoints(self):
        observation = Observation(
            observation_id="x", citation="test",
            targets=[
                ObservationTarget(kind="binding", qualitative_label="strong"),
                ObservationTarget(kind="removal", qualitative_label="non_adsorbing"),
            ],
        )
        self.assertEqual(observation.target("binding").qualitative_label, "strong")
        self.assertEqual(observation.target("removal").qualitative_label, "non_adsorbing")

    def test_invalid_endpoint_kind_is_rejected(self):
        with self.assertRaises(ValueError):
            ObservationTarget(kind="adsorption_and_removal")

    def test_curated_observations_declare_their_endpoints(self):
        for observation in load_observation_records(OBSERVATIONS):
            for target in observation.targets:
                self.assertIn(target.kind, ("binding", "aggregation", "removal"))


class SplitProvenanceTests(unittest.TestCase):
    def test_leakage_across_splits_is_detected(self):
        records = [
            Observation(observation_id="a", citation="c1", split="train",
                        protein_accession="P1", polymer="PS", functional_group="none", surface_form="film"),
            Observation(observation_id="b", citation="c2", split="test",
                        protein_accession="P1", polymer="PS", functional_group="none", surface_form="film"),
        ]
        problems = assert_no_split_leakage(records)
        self.assertTrue(problems)
        self.assertIn("P1", problems[0])

    def test_distinct_systems_do_not_trigger_a_warning(self):
        records = [
            Observation(observation_id="a", citation="c1", split="train",
                        protein_accession="P1", polymer="PS", functional_group="none", surface_form="film"),
            Observation(observation_id="b", citation="c2", split="test",
                        protein_accession="P2", polymer="PS", functional_group="none", surface_form="film"),
        ]
        self.assertEqual(assert_no_split_leakage(records), [])

    def test_diagnostic_cases_are_kept_outside_training(self):
        records = load_observation_records(OBSERVATIONS)
        for record in records:
            self.assertIn(record.split, ("external", "test", "validation", "train", "unassigned"))
        lysozyme = [r for r in records if r.protein_accession == "P00698"]
        self.assertTrue(lysozyme)
        for record in lysozyme:
            self.assertNotEqual(record.split, "train")

    def test_invalid_split_is_rejected(self):
        with self.assertRaises(ValueError):
            Observation(observation_id="x", citation="c", split="holdout")


class PartialHomologTests(unittest.TestCase):
    def test_low_coverage_never_becomes_exact_evidence(self):
        from psbinder.evidence import GRADE_STARS, StructureEvidence
        from psbinder.protein_retrieval import _grade_pdb_evidence

        evidence = StructureEvidence(identifier="X", coverage=0.28, sequence_identity=0.73)
        _grade_pdb_evidence(evidence)
        self.assertEqual(evidence.grade, "partial_homolog")
        self.assertLess(GRADE_STARS[evidence.grade], GRADE_STARS["exact_experimental"])

    def test_low_coverage_disables_the_structure_branch_but_not_the_assessment(self):
        """A partly covered structure must not silence the whole system.

        The corrected rule: the structure branch is unavailable, the sequence
        branch still reports its ordinal band, no probability is produced, and
        confidence is capped at Low. A blanket Unknown would refuse to assess
        most natural proteins, which have no reliable structure at all.
        """
        from psbinder.analysis import MIN_COVERAGE_FOR_PREDICTION, model_only_predict
        from psbinder.evidence import EvidenceBundle, StructureEvidence

        self.assertGreater(MIN_COVERAGE_FOR_PREDICTION, 0.28)
        config = load_config(CONFIG)
        bundle = EvidenceBundle(query_sequence="")
        bundle.structure = StructureEvidence(
            grade="partial_homolog", identifier="6S3F", path=str(STRUCTURE),
            coverage=0.28, sequence_identity=0.73, template_region="22-61",
        )
        analysis = model_only_predict(
            lysozyme_record(), surface_from_dict(SURFACE_PLAIN),
            environment_from_dict(CONDITIONS_A), config, evidence_bundle=bundle,
        )
        self.assertEqual(analysis.structure_branch_state, "unavailable")
        self.assertEqual(analysis.sequence_branch_state, "available")
        # Corrected semantics: the heuristic's band is its own opinion, and the
        # system-level verdict stays Unresolved without a studied branch.
        self.assertEqual(analysis.rating, "Unresolved")
        self.assertIsNone(analysis.model_score)
        self.assertIn(analysis.sequence_branch.rating, ("Weak", "Possible", "Likely"))
        self.assertEqual(analysis.confidence, "Low")
        self.assertIsNone(analysis.calibrated_probability)
        self.assertTrue(any("coverage" in item.lower() for item in analysis.missing_information))
        self.assertTrue(analysis.mechanism.contributions)

    def test_coverage_is_carried_into_the_model_and_the_confidence(self):
        config = load_config(CONFIG)
        analysis = model_only_predict(
            lysozyme_record(), surface_from_dict(SURFACE_PLAIN),
            environment_from_dict(CONDITIONS_A), config,
        )
        self.assertIsNotNone(analysis.structure_grade)
        evidence = analysis.uncertainty.component("evidence")
        self.assertIn("coverage", evidence.detail)


class MissingSurfaceDataTests(unittest.TestCase):
    def test_an_unknown_polymer_is_not_silently_defaulted(self):
        config = load_config(CONFIG)
        record = lysozyme_record()
        analysis = model_only_predict(
            record,
            surface_from_dict({"polymer": "UNOBTAINIUM", "form": "film", "functional_group": "unknown"}),
            environment_from_dict(CONDITIONS_A),
            config,
        )
        joined = " ".join(analysis.missing_information).lower()
        self.assertIn("surface charge", joined)

    def test_missing_condition_fields_are_listed_and_cap_confidence(self):
        config = load_config(CONFIG)
        analysis = model_only_predict(
            lysozyme_record(),
            surface_from_dict({"polymer": "PS", "form": "film", "functional_group": "none"}),
            environment_from_dict({"ph": 7.0}),
            config,
        )
        self.assertIn("ionic strength", analysis.missing_information)
        self.assertEqual(analysis.confidence, "Low")

    def test_preset_surface_charge_lowers_the_evidence_component(self):
        measured = surface_from_dict({**SURFACE_PLAIN, "surface_charge_density_c_m2": -0.0015})
        preset = surface_from_dict(SURFACE_PLAIN)
        mechanism = build_stub_mechanism()
        common = dict(
            learned=_untrained_learned(), structure_grade="exact_experimental", coverage=1.0,
            missing_fields=[], context_missing=[], charge_band=None,
            constants=load_config(CONFIG).get("constants", {}),
        )
        measured_estimate = estimate_uncertainty(
            mechanism=mechanism, surface_charge_provenance="measured", **common
        )
        preset_estimate = estimate_uncertainty(
            mechanism=mechanism, surface_charge_provenance="assumed", **common
        )
        self.assertLess(
            preset_estimate.component("evidence").score,
            measured_estimate.component("evidence").score,
        )


def build_stub_mechanism():
    from psbinder.mechanism import build_mechanism_prediction

    return build_mechanism_prediction(
        None, None, None, {}, evidence_grade="none"
    ) if False else _stub_mechanism()


def _stub_mechanism():
    from psbinder.mechanism import MechanismPrediction

    return MechanismPrediction(
        contributions=[], total_kt=-1.0, prior_logit=0.5, prior_score=0.6,
        rating="Medium", confidence="Low", weakest_provenance="assumed",
    )


def _untrained_learned():
    from psbinder.deepbranch import LearnedResult

    return LearnedResult(state=MODEL_STATE_INSUFFICIENT_DATA, capability={})


def _resize_head(head: MLP, input_dim: int) -> MLP:
    """Re-fit a trained head onto a wider input for a unit test.

    Only used in tests: the head is padded with zero weights so the behaviour of
    the extra context columns is neutral.
    """
    resized = MLP(input_dim=input_dim, hidden_dim=head.hidden_dim, seed=0)
    resized.w1[: head.w1.shape[0]] = head.w1
    resized.b1 = head.b1
    resized.w2 = head.w2
    resized.b2 = head.b2
    return resized


class LearnedBranchTests(unittest.TestCase):
    def test_backends_are_probed_and_reported(self):
        capabilities = probe_embedding_backends()
        self.assertIn("structural", capabilities)
        self.assertEqual(capabilities["structural"].state, "available")
        # torch is not installed here, so the language-model backends must say so.
        self.assertIn(capabilities["esm"].state, ("available", "unavailable"))
        if capabilities["esm"].state == "unavailable":
            self.assertIn("torch", capabilities["esm"].reason)

    def test_structural_backend_is_deterministic_and_cached(self):
        record = lysozyme_record()
        from psbinder.structio import parse_pdb
        from psbinder.surface import analyse_exposure

        residues, source = parse_pdb(STRUCTURE)
        analysis = analyse_exposure(residues, source, 7.0)
        embedder = StructuralEmbedder(dimension=64)
        first = embedder.encode(record.sequence, analysis)
        second = embedder.encode(record.sequence, analysis)
        np.testing.assert_allclose(first, second)
        self.assertEqual(first.shape, (64,))

    def test_embedding_cache_round_trip(self):
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            cache = EmbeddingCache(Path(directory))
            key = EmbeddingCache.key("ACDEF", "structural", 8)
            self.assertIsNone(cache.get(key))
            cache.put(key, np.arange(8, dtype=float), {"backend": "structural"})
            restored = cache.get(key)
            np.testing.assert_allclose(restored, np.arange(8, dtype=float))
            self.assertEqual(cache.hits, 1)

    def test_cache_key_changes_with_encoder_version_inputs(self):
        base = EmbeddingCache.key("ACDEF", "structural", 8)
        self.assertNotEqual(base, EmbeddingCache.key("ACDEFG", "structural", 8))
        self.assertNotEqual(base, EmbeddingCache.key("ACDEF", "esm", 8))
        self.assertNotEqual(base, EmbeddingCache.key("ACDEF", "structural", 16))
        self.assertTrue(ENCODER_VERSION)

    def test_untrained_branch_contributes_exactly_zero(self):
        model = insufficient_data_model()
        self.assertEqual(model.state, MODEL_STATE_INSUFFICIENT_DATA)
        prior_logit = 1.234
        learned = _untrained_learned()
        final_logit, probability = fuse(prior_logit, learned)
        self.assertAlmostEqual(final_logit, prior_logit)
        self.assertAlmostEqual(probability, 1 / (1 + np.exp(-prior_logit)), places=9)

    def test_residual_is_bounded_by_lambda_max(self):
        rng = np.random.default_rng(0)
        features = rng.normal(size=(40, 6))
        targets = (features[:, 0] > 0).astype(float)
        head, history = train_mlp(features, targets, hidden_dim=8, epochs=80, seed=1, learning_rate=0.1)
        self.assertLess(history["final_loss"], history["initial_loss"])
        surface = surface_from_dict(SURFACE_PLAIN)
        environment = environment_from_dict(CONDITIONS_A)
        embedding_dim = 6
        _context, context_names, _missing = context_vector(surface, environment, {})
        model = DeepModel(
            state=MODEL_STATE_TRAINED, backend="structural",
            embedding_dim=embedding_dim, hidden_dim=8, lambda_max=1.0,
            # The head is fitted on embedding + context, so its input width is
            # the sum of the two. Getting this wrong must fail loudly.
            head=_resize_head(head, embedding_dim + len(context_names)),
            feature_mean=np.zeros(embedding_dim + len(context_names)),
            feature_std=np.ones(embedding_dim + len(context_names)),
            training={"n_samples": 40, "splits": "none (unit test)"},
        )
        from psbinder.deepbranch import evaluate_learned_branch

        for _ in range(5):
            result = evaluate_learned_branch(
                model, rng.normal(size=embedding_dim), surface, environment, {},
                capability={"state": "available"},
            )
            self.assertLessEqual(abs(result.residual_logit), 1.0 + 1e-9)

    def test_mismatched_head_is_refused_rather_than_broadcast(self):
        from psbinder.deepbranch import evaluate_learned_branch

        model = DeepModel(state=MODEL_STATE_TRAINED, backend="structural",
                          embedding_dim=4, hidden_dim=4, lambda_max=1.0)
        model.head = MLP(input_dim=999, hidden_dim=4, seed=0)
        model.feature_mean = np.zeros(999)
        model.feature_std = np.ones(999)
        result = evaluate_learned_branch(
            model, np.zeros(4), surface_from_dict(SURFACE_PLAIN),
            environment_from_dict(CONDITIONS_A), {}, capability={"state": "available"},
        )
        self.assertFalse(result.contributed)
        self.assertTrue(any("expects" in note for note in result.notes))

    def test_trained_branch_can_flip_the_final_prediction(self):
        """The residual pathway must be real, not decorative."""
        from psbinder.deepbranch import evaluate_learned_branch

        surface = surface_from_dict(SURFACE_PLAIN)
        environment = environment_from_dict(CONDITIONS_A)
        embedding = np.array([0.1, 0.2])
        _context, context_names, _missing = context_vector(surface, environment, {})
        width = embedding.shape[0] + len(context_names)

        model = DeepModel(state=MODEL_STATE_TRAINED, lambda_max=3.0, hidden_dim=4,
                          embedding_dim=2, backend="structural")
        model.head = MLP(input_dim=width, hidden_dim=4, seed=0)
        model.head.w1 = np.zeros((width, 4))
        model.head.b1 = np.zeros(4)
        model.head.w2 = np.full((4, 1), 5.0)
        model.head.b2 = np.array([5.0])
        model.feature_mean = np.zeros(width)
        model.feature_std = np.ones(width)

        learned = evaluate_learned_branch(
            model, embedding, surface, environment, {}, capability={"state": "available"},
        )
        self.assertTrue(learned.contributed)
        self.assertGreater(learned.residual_logit, 0.5)
        _logit, probability = fuse(0.0, learned)
        self.assertGreater(probability, 0.5)

    def test_context_exposes_the_protein_to_surface_area_ratio(self):
        vector, names, missing = context_vector(
            surface_from_dict(SURFACE_PLAIN), environment_from_dict(CONDITIONS_A), {}
        )
        self.assertEqual(vector.shape[0], len(names))
        self.assertIn("protein_to_plastic_mass_ratio__log10", names)

    def test_missing_context_is_flagged_rather_than_zeroed_silently(self):
        vector, names, missing = context_vector(
            surface_from_dict(SURFACE_PLAIN), environment_from_dict({"ph": 7.0}), {}
        )
        self.assertIn("ionic_strength_m", missing)
        self.assertIn("ionic_strength_m__missing", names)

    def test_per_residue_matrix_shape(self):
        from psbinder.structio import parse_pdb
        from psbinder.surface import analyse_exposure

        residues, source = parse_pdb(STRUCTURE)
        analysis = analyse_exposure(residues, source, 7.0)
        matrix = per_residue_matrix(lysozyme_record().sequence, analysis)
        self.assertEqual(matrix.shape[0], 129)


class UncertaintyTests(unittest.TestCase):
    def test_unknown_inputs_force_low_confidence(self):
        estimate = estimate_uncertainty(
            mechanism=_stub_mechanism(), learned=_untrained_learned(),
            structure_grade="exact_experimental", coverage=1.0,
            missing_fields=["ionic strength"], context_missing=[],
            surface_charge_provenance="measured", charge_band=None, constants={},
        )
        self.assertEqual(estimate.confidence, "Low")
        self.assertTrue(any("missing" in note for note in estimate.notes))

    def test_components_are_reported_separately(self):
        estimate = estimate_uncertainty(
            mechanism=_stub_mechanism(), learned=_untrained_learned(),
            structure_grade="exact_experimental", coverage=1.0,
            missing_fields=[], context_missing=[],
            surface_charge_provenance="measured", charge_band=None, constants={},
        )
        names = {item.name for item in estimate.components}
        self.assertEqual(names, {"model", "evidence", "domain", "completeness"})
        self.assertIn(estimate.limiting_factor, names)

    def test_no_training_data_means_out_of_domain(self):
        estimate = estimate_uncertainty(
            mechanism=_stub_mechanism(), learned=_untrained_learned(),
            structure_grade="exact_experimental", coverage=1.0,
            missing_fields=[], context_missing=[],
            surface_charge_provenance="measured", charge_band=None, constants={},
        )
        self.assertEqual(estimate.component("domain").score, 0.0)


class LedgerTests(unittest.TestCase):
    def test_every_coefficient_is_in_the_ledger(self):
        ledger = build_ledger()
        names = {entry["name"] for entry in ledger["entries"]}
        for expected in ("hydrophobic_kt_per_a2", "aromatic_kt_per_a2", "prior_midpoint_kt",
                         "learned_residual_head"):
            self.assertIn(expected, names)

    def test_ledger_states_that_nothing_is_fitted(self):
        ledger = build_ledger()
        self.assertEqual(ledger["fitted_coefficients"], [])
        self.assertIn("no coefficient", ledger["warning"])

    def test_every_entry_has_a_source(self):
        for entry in build_ledger()["entries"]:
            self.assertTrue(entry["source"], entry["name"])


class ReportTests(unittest.TestCase):
    def test_required_sections_are_present(self):
        from psbinder.report_v3 import render_analysis_text

        config = load_config(CONFIG)
        analysis = full_analysis(
            lysozyme_record(), surface_from_dict(SURFACE_PLAIN),
            environment_from_dict(CONDITIONS_A), config,
            observations=load_observation_records(OBSERVATIONS),
            structure_dir=ROOT / "structures" / "fetched",
        )
        text = render_analysis_text(
            analysis, surface=surface_from_dict(SURFACE_PLAIN),
            environment=environment_from_dict(CONDITIONS_A),
        )
        for section in ("MODEL-ONLY ASSESSMENT", "Known-mechanism prediction",
                        "Deep-model correction", "Final model-only score",
                        "PROTEIN EVIDENCE", "PLASTIC / SURFACE", "ENVIRONMENT",
                        "EXPERIMENTAL EVIDENCE", "MODEL <-> EVIDENCE COMPARISON",
                        "FINAL SYNTHESIS"):
            self.assertIn(section, text, section)
        self.assertIn("not modified by the", text)


if __name__ == "__main__":
    unittest.main()

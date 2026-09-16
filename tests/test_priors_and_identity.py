"""Tests for endpoint-specific priors and the corrected BAD identity model.

The rules these protect were each learned from a measured failure:

* a prior that is anti-correlated with an endpoint must not be a mandatory baseline;
* a PDB chain is not the adsorbate, and coverage of a reference structure must not
  gate the sequence branch;
* an inapplicable prior is reported as inapplicable, never as a zero-valued block.

No test here touches the network; the BAD identity tests read a cached resolution
file when one is present and skip otherwise.
"""

import json
import math
import unittest
from pathlib import Path

from psbinder.bad_sequences import (
    MIN_COVERAGE_FOR_STRUCTURE_BRANCH,
    SEQUENCE_POLICY,
    ResolvedSequence,
    summarise,
)
from psbinder.priors import (
    DECLARATIONS,
    corona_competition_terms,
    declaration_for,
    describe_all,
    direct_contact_terms,
    fusion_policy,
    prior_terms,
)

ROOT = Path(__file__).resolve().parents[1]
BAD_RESOLUTION = ROOT / "outputs" / "bad2_evaluation" / "sequence_resolution.json"


class PriorDeclarationTests(unittest.TestCase):
    def test_direct_adsorption_has_an_applicable_prior(self):
        spec = declaration_for("direct_adsorption")
        self.assertTrue(spec.applicable)
        self.assertEqual(spec.prior, "direct_contact")

    def test_corona_does_not_reuse_the_direct_contact_prior(self):
        spec = declaration_for("corona_enrichment")
        self.assertEqual(spec.prior, "corona_competition")
        self.assertNotEqual(spec.prior, declaration_for("direct_adsorption").prior)

    def test_corona_declaration_records_why_it_is_different(self):
        spec = declaration_for("corona_enrichment")
        self.assertIn("competitive", spec.rationale)
        self.assertIn("abundance", " ".join(spec.missing_inputs))

    def test_corona_declaration_records_the_measurement_that_forced_the_split(self):
        spec = declaration_for("corona_enrichment")
        self.assertIn("0.32", spec.evidence)

    def test_removal_and_aggregation_have_no_prior(self):
        for endpoint in ("removal", "aggregation"):
            spec = declaration_for(endpoint)
            self.assertFalse(spec.applicable)
            self.assertEqual(spec.prior, "none")
            self.assertTrue(spec.rationale)

    def test_unknown_endpoint_gets_no_prior_rather_than_a_default(self):
        spec = declaration_for("something_new")
        self.assertFalse(spec.applicable)
        self.assertEqual(spec.prior, "none")

    def test_every_declaration_has_a_rationale(self):
        for spec in DECLARATIONS.values():
            self.assertTrue(spec.rationale, spec.endpoint)
            self.assertIn(spec.prior, ("direct_contact", "corona_competition", "none"))


class PriorComputationTests(unittest.TestCase):
    def test_inapplicable_endpoint_returns_no_terms_and_not_a_number(self):
        terms, propensity = prior_terms("removal", "ACDEFGHIKL")
        self.assertEqual(terms, {})
        self.assertTrue(math.isnan(propensity))

    def test_direct_contact_terms_are_composition_based(self):
        terms = direct_contact_terms("WFYWFYWFYWFY", 7.0)
        self.assertGreater(terms["aromatic_fraction"], 0.9)
        self.assertGreater(terms["apolar_fraction"], 0.9)

    def test_direct_contact_ranks_apolar_above_charged(self):
        _t1, apolar = prior_terms("direct_adsorption", "AILMFWYVAILMFWY")
        _t2, charged = prior_terms("direct_adsorption", "DEDEDEDEDEDEDE")
        self.assertGreater(apolar, charged)

    def test_corona_prior_uses_different_terms_than_the_direct_prior(self):
        direct = set(direct_contact_terms("ACDEFGHIKLMNPQRSTVWY", 7.0))
        corona = set(corona_competition_terms("ACDEFGHIKLMNPQRSTVWY"))
        self.assertNotEqual(direct, corona)
        self.assertIn("log_length", corona)
        self.assertNotIn("mean_hydropathy", corona)

    def test_corona_prior_sees_no_aromatic_burial_term(self):
        """The direct prior fails on corona precisely because it is built on contact."""
        terms = corona_competition_terms("WFYWFYWFYWFY")
        self.assertNotIn("aromatic_fraction", terms)
        self.assertIn("hydrophobic_fraction", terms)

    def test_corona_prior_prefers_a_larger_protein(self):
        _t1, small = prior_terms("corona_enrichment", "A" * 50)
        _t2, large = prior_terms("corona_enrichment", "A" * 900)
        self.assertGreater(large, small)


class FusionPolicyTests(unittest.TestCase):
    def test_removal_is_prior_free(self):
        policy = fusion_policy("removal")
        self.assertEqual(policy["fusion"], "prior_free")
        self.assertEqual(policy["prior_used"], "none")

    def test_direct_adsorption_prior_is_optional_not_mandatory(self):
        policy = fusion_policy("direct_adsorption")
        self.assertEqual(policy["fusion"], "prior_optional_additive_or_residual")
        self.assertIn("empirical question", policy["note"])

    def test_policy_states_why_a_mandatory_baseline_is_wrong(self):
        self.assertIn("disproved", fusion_policy("removal")["note"])

    def test_describe_all_covers_every_declared_endpoint(self):
        described = {item["endpoint"] for item in describe_all()}
        self.assertEqual(described, set(DECLARATIONS))


class BadIdentityModelTests(unittest.TestCase):
    """Identity, sequence and structure evidence must not be conflated."""

    def test_sequence_policy_is_the_canonical_sequence(self):
        self.assertEqual(SEQUENCE_POLICY, "canonical_sequence")

    def test_model_sequence_is_canonical_even_when_the_structure_is_a_fragment(self):
        resolved = ResolvedSequence(
            pdb_id="1CHO",
            canonical_sequence="A" * 245,
            reference_structure_sequence="A" * 13,
            structure_coverage=0.05,
        )
        self.assertEqual(len(resolved.model_sequence), 245)
        self.assertFalse(resolved.structure_branch_available)
        self.assertTrue(resolved.is_fragmentary_reference)

    def test_structure_coverage_gates_only_the_structure_branch(self):
        resolved = ResolvedSequence(
            pdb_id="X", canonical_sequence="M" * 300,
            reference_structure_sequence="M" * 100, structure_coverage=0.33,
        )
        self.assertFalse(resolved.structure_branch_available)
        self.assertEqual(len(resolved.model_sequence), 300)

    def test_adequate_coverage_keeps_the_structure_branch(self):
        resolved = ResolvedSequence(
            pdb_id="X", canonical_sequence="M" * 300,
            reference_structure_sequence="M" * 300,
            structure_coverage=MIN_COVERAGE_FOR_STRUCTURE_BRANCH,
        )
        self.assertTrue(resolved.structure_branch_available)

    def test_a_construct_is_kept_separate_from_the_canonical_sequence(self):
        resolved = ResolvedSequence(
            pdb_id="X", canonical_sequence="ABCDE" * 60,
            actual_construct="ABCDE" * 40, actual_construct_source="stated by the source",
        )
        self.assertEqual(resolved.model_sequence, "ABCDE" * 60)
        self.assertEqual(resolved.actual_construct, "ABCDE" * 40)

    def test_as_dict_separates_identity_from_structure(self):
        resolved = ResolvedSequence(
            pdb_id="2LYZ", adsorbate_identity="Lysozyme",
            canonical_sequence="K" * 147, uniprot_accession="P00698",
            reference_structure_sequence="K" * 129, structure_coverage=0.88,
        )
        payload = resolved.as_dict()
        self.assertEqual(payload["sequence_policy"], "canonical_sequence")
        self.assertEqual(payload["adsorbate_identity"], "Lysozyme")
        self.assertIsInstance(payload["reference_structure"], dict)
        self.assertEqual(payload["reference_structure"]["pdb_id"], "2LYZ")
        self.assertEqual(payload["canonical_sequence"], "K" * 147)
        self.assertNotEqual(payload["canonical_sequence"],
                            payload["reference_structure"]["sequence"])


@unittest.skipUnless(BAD_RESOLUTION.is_file(), "BAD resolution output is not present")
class BadResolutionOutputTests(unittest.TestCase):
    """Assert the recorded output actually has the separation it claims."""

    @classmethod
    def setUpClass(cls):
        cls.resolved = json.loads(BAD_RESOLUTION.read_text(encoding="utf-8"))
        cls.summary = summarise(cls.resolved)

    def test_all_eighteen_proteins_are_present(self):
        accessions = {v.get("uniprot_accession") for v in self.resolved.values()
                      if v.get("uniprot_accession")}
        self.assertEqual(len(accessions), 18, sorted(accessions))

    def test_every_entry_has_a_canonical_sequence_or_an_explicit_error(self):
        for key, value in self.resolved.items():
            if not value.get("canonical_sequence"):
                self.assertTrue(value.get("error"), key)

    def test_identity_and_structure_are_recorded_separately(self):
        for value in self.resolved.values():
            if not value.get("canonical_sequence"):
                continue
            self.assertIn("reference_structure", value)
            self.assertIn("sequence_policy", value)
            self.assertEqual(value["sequence_policy"], "canonical_sequence")
            structure = value["reference_structure"]
            # The structure's own sequence is allowed to differ from the canonical one.
            if structure.get("sequence") and value.get("canonical_sequence"):
                self.assertGreaterEqual(len(value["canonical_sequence"]), 1)

    def test_fragmentary_references_do_not_remove_the_sequence(self):
        fragmentary = [v for v in self.resolved.values()
                       if (v.get("reference_structure") or {}).get("coverage_of_canonical") is not None
                       and v["reference_structure"]["coverage_of_canonical"] < 0.5]
        self.assertTrue(fragmentary, "expected at least one fragmentary reference structure")
        for value in fragmentary:
            self.assertTrue(value.get("canonical_sequence"))
            self.assertFalse(value.get("structure_branch_available"))


if __name__ == "__main__":
    unittest.main()

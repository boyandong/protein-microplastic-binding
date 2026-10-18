"""Tests for the dataset loaders.

These run against the real downloaded files when they are present and are skipped
otherwise, so the suite still works on a machine without the raw data. They assert
the properties that matter scientifically: the counts, the label tiers, and the
refusal to call weak negatives anything else.
"""

import unittest
from pathlib import Path

from psbinder.datasets import (
    BAD2_PROVENANCE,
    PEPBD_PROVENANCE,
    PSBINDER_PROVENANCE,
    classify_surface,
    load_bad2,
    load_pepbd,
    load_psbinder,
)
from psbinder.registry import TIER_RULES

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

has_psbinder = (RAW / "psbinder" / "positive.txt").is_file()
has_bad2 = (RAW / "bad2_molecularsense" / "am4c06759_si_001.xlsx").is_file()
has_pepbd = (RAW / "pepbd" / "Data__PET.xlsx").is_file()

# Workbooks are large and reading one dominates the runtime, so each dataset is
# loaded once per process and shared across tests.
_PSBINDER_CACHE: list = []
_BAD2_CACHE: list = []
_PEPBD_CACHE: dict = {}


def psbinder_data():
    if not _PSBINDER_CACHE:
        _PSBINDER_CACHE.extend(load_psbinder())
    return _PSBINDER_CACHE[0], _PSBINDER_CACHE[1]


def bad2_data():
    if not _BAD2_CACHE:
        _BAD2_CACHE.extend(load_bad2())
    return _BAD2_CACHE[0], _BAD2_CACHE[1]


def pepbd_data(limit: int = 25):
    if limit not in _PEPBD_CACHE:
        _PEPBD_CACHE[limit] = load_pepbd(limit_per_polymer=limit, count_rows_first=False)
    return _PEPBD_CACHE[limit]


@unittest.skipUnless(has_psbinder, "PSBinder raw files are not present")
class PSBinderLoaderTests(unittest.TestCase):
    def setUp(self):
        self.samples, self.report = psbinder_data()

    def test_counts_match_the_paper(self):
        self.assertEqual(len(self.samples), 208)
        self.assertEqual(self.report.counts_by_tier["PHAGE_DISPLAY_POSITIVE"], 104)
        self.assertEqual(self.report.counts_by_tier["WEAK_NEGATIVE"], 104)

    def test_positives_and_negatives_do_not_overlap(self):
        positive = {s.sequence for s in self.samples if s.label == 1.0}
        negative = {s.sequence for s in self.samples if s.label == 0.0}
        self.assertEqual(positive & negative, set())

    def test_negatives_are_tiered_as_weak_not_as_verified(self):
        for sample in self.samples:
            if sample.label == 0.0:
                self.assertEqual(sample.tier, "WEAK_NEGATIVE")
                self.assertFalse(sample.calibration_allowed)
                self.assertFalse(sample.external_validation_allowed)
                self.assertIn("NOT an experimentally verified non-binder",
                              TIER_RULES[sample.tier]["description"])

    def test_positives_cannot_calibrate_either(self):
        for sample in self.samples:
            if sample.label == 1.0:
                self.assertEqual(sample.tier, "PHAGE_DISPLAY_POSITIVE")
                self.assertFalse(sample.calibration_allowed)

    def test_every_sample_cites_its_source(self):
        for sample in self.samples:
            self.assertTrue(sample.source)
            self.assertIn("BioMed Research International", sample.source)

    def test_lengths_are_not_all_twelve(self):
        lengths = {len(s.sequence) for s in self.samples}
        self.assertGreater(len(lengths), 1)
        self.assertIn(38, lengths)


@unittest.skipUnless(has_bad2, "BAD 2.0 workbook is not present")
class BAD2LoaderTests(unittest.TestCase):
    def setUp(self):
        self.samples, self.report = bad2_data()

    def test_record_count_from_the_published_file(self):
        # The paper claims 865; the file contains 860 usable rows. The loader
        # reports what the file contains and says so.
        self.assertEqual(len(self.samples), 860)
        self.assertTrue(any("865" in note for note in self.report.notes))

    def test_records_are_experimental_direct_and_quantitative(self):
        for sample in self.samples:
            self.assertEqual(sample.tier, "EXPERIMENTAL_DIRECT")
            self.assertEqual(sample.endpoint, "adsorption_amount")
            self.assertTrue(sample.calibration_allowed)
            self.assertIsNotNone(sample.label)

    def test_surfaces_are_flat_films_not_microplastics(self):
        for sample in self.samples:
            self.assertEqual(sample.surface_form, "film")
        polymer_classes = {s.polymer for s in self.samples}
        self.assertIn("PS", polymer_classes)
        self.assertIn("PE", polymer_classes)
        self.assertNotIn("PLA", polymer_classes)

    def test_no_microplastic_surface_is_silently_claimed(self):
        joined = " ".join(str(sample.notes) for sample in self.samples).lower()
        self.assertNotIn("microplastic", joined.replace("not microplastic data", ""))

    def test_conditions_are_present_for_most_records(self):
        with_ph = sum(1 for s in self.samples if s.conditions.get("ph") is not None)
        self.assertGreater(with_ph, 0.8 * len(self.samples))

    def test_grouping_keys_prevent_splitting_one_protein(self):
        for sample in self.samples:
            self.assertTrue(sample.group_keys.get("study"))
            self.assertTrue(sample.group_keys.get("family"))

    def test_sequences_are_absent_and_that_is_recorded(self):
        self.assertTrue(all(not s.sequence for s in self.samples))
        self.assertTrue(any("sequences are not included" in note for note in self.report.notes))


@unittest.skipUnless(has_pepbd, "PepBD workbooks are not present")
class PepBDLoaderTests(unittest.TestCase):
    def test_subsample_is_deterministic_and_all_twelve_mers(self):
        first, report = pepbd_data(25)
        second, _ = pepbd_data(25)
        self.assertEqual([s.sample_id for s in first], [s.sample_id for s in second])
        self.assertTrue(all(len(s.sequence) == 12 for s in first))
        self.assertEqual(len(first), 100)

    def test_labels_are_simulation_tier(self):
        samples, _ = pepbd_data(25)
        for sample in samples:
            self.assertEqual(sample.tier, "SIMULATION")
            self.assertEqual(sample.target_type, "regression")
            self.assertFalse(sample.calibration_allowed)
            self.assertFalse(sample.external_validation_allowed)

    def test_random_coil_rows_are_filtered(self):
        samples, _ = pepbd_data(25)
        for sample in samples:
            self.assertNotIn(sample.sequence, ("Sequence", "Short", "NET_E"))

    def test_file_row_counts_are_reported(self):
        _samples, report = pepbd_data(25)
        joined = " ".join(report.notes)
        for polymer in ("PE", "PP", "PS", "PET"):
            self.assertIn(polymer, joined)


class ProvenanceContractTests(unittest.TestCase):
    def test_every_provenance_block_has_a_citation_and_a_label_definition(self):
        for block in (PSBINDER_PROVENANCE, BAD2_PROVENANCE, PEPBD_PROVENANCE):
            self.assertTrue(block.get("citation") or block.get("method_citation"))
            self.assertTrue(block.get("url"))

    def test_bad2_provenance_warns_that_it_is_not_microplastic_data(self):
        self.assertIn("NOT a microplastics dataset", BAD2_PROVENANCE["scope_warning"])

    def test_pepbd_provenance_states_the_label_definition(self):
        self.assertIn("dG_MM/GBSA", PEPBD_PROVENANCE["label_definition"])


class SurfaceClassificationTests(unittest.TestCase):
    def test_polymer_films_are_recognised(self):
        self.assertEqual(classify_surface("Poly(tetrafluorethylene)"), "PTFE")
        self.assertEqual(classify_surface("Polystyrene"), "PS")
        self.assertEqual(classify_surface("Poly(N-isopropylacrylamide)"), "PNIPAM")

    def test_non_polymer_surfaces_are_not_forced_into_a_polymer_class(self):
        self.assertEqual(classify_surface("Silica"), "silica")
        self.assertEqual(classify_surface("Gold"), "gold")

    def test_unknown_surface_is_unclassified_rather_than_guessed(self):
        self.assertEqual(classify_surface("some proprietary coating"), "unclassified")


if __name__ == "__main__":
    unittest.main()

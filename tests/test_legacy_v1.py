"""Tests for the V1 legacy ranker, kept because the V1 path must stay reproducible."""

import json
import unittest
from pathlib import Path

from psbinder.features import window_features
from psbinder.inputs import read_proteins
from psbinder.scoring import _standard_window_feature_factory, rank_proteins, select_experimental_panel

ROOT = Path(__file__).resolve().parents[1]


class V1LegacyTests(unittest.TestCase):
    def test_fast_window_features_match_reference(self):
        sequence = "MSTNPKPQRITFVGGNWKMNGRKQSLGELIGTLNAAK"
        fast = _standard_window_feature_factory(sequence, 7.0)
        expected = window_features(sequence[7:28], 7.0)
        actual = fast(7, 21)
        for key in expected:
            self.assertAlmostEqual(actual[key], expected[key], places=10, msg=key)

    def test_invalid_sequence_is_rejected(self):
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.fasta"
            path.write_text(">bad\nACD123\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid sequence"):
                read_proteins(path)

    def test_v1_ranking_still_produces_tiers(self):
        records = read_proteins(ROOT / "examples" / "demo.fasta")
        config = json.loads((ROOT / "config" / "ps_v1.json").read_text(encoding="utf-8"))
        ranked = rank_proteins(records, config)
        self.assertEqual(len(ranked), 10)
        positions = {item.record.protein_id: item.rank for item in ranked}
        self.assertLess(positions["demo_aromatic_positive"], positions["demo_acidic"])
        self.assertTrue(all(item.hotspots for item in ranked))

    def test_v1_panel_has_requested_size_and_roles(self):
        records = read_proteins(ROOT / "examples" / "demo.fasta")
        config = json.loads((ROOT / "config" / "ps_v1.json").read_text(encoding="utf-8"))
        panel = select_experimental_panel(rank_proteins(records, config), 8)
        self.assertEqual(len(panel), 8)
        self.assertEqual(len({item.record.protein_id for item in panel}), 8)
        self.assertTrue(all(item.panel_role for item in panel))


if __name__ == "__main__":
    unittest.main()

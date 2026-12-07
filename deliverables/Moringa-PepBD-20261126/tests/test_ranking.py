"""Regression tests for interruption recovery and portable verification."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from psbinder.ranking import rank_arm
from psbinder.ranking_io import fasta_records, shard_digest_path
from psbinder.ranking_verify import verify


class FixtureScorer:
    np = np

    def __init__(self):
        self.calls = 0

    def score(self, sequences):
        self.calls += 1
        return np.zeros((len(sequences), 3), dtype=np.float32)


def test_shard_recovery_and_corruption_detection(tmp_path):
    proteins = {"GHIKLM": ["second"], "ACDEFG": ["first"]}
    scorer = FixtureScorer()
    rank_arm(scorer, proteins, "proteins", tmp_path)
    assert scorer.calls == 1
    shard = tmp_path / "proteins" / "00000.npz"
    complete = tmp_path / "proteins_complete.json"
    complete.unlink()
    rank_arm(scorer, proteins, "proteins", tmp_path)
    assert scorer.calls == 1

    # An interrupted write can leave a shard before its digest is committed.
    complete.unlink()
    shard_digest_path(shard).unlink()
    rank_arm(scorer, proteins, "proteins", tmp_path)
    assert scorer.calls == 2
    verify(tmp_path, proteins, "proteins", checksummed=True)

    with np.load(shard, allow_pickle=False) as archived:
        sequences = archived["seq"]
    np.savez_compressed(shard, seq=sequences, score=np.ones((2, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify(tmp_path, proteins, "proteins", checksummed=True)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        rank_arm(scorer, proteins, "proteins", tmp_path)
    assert scorer.calls == 2


def test_empty_peptide_view_and_large_source_metadata(tmp_path):
    proteins = {"ACDEFG": ["a" * 140_000]}
    scorer = FixtureScorer()
    for kind in ("proteins", "peptides"):
        rank_arm(scorer, proteins, kind, tmp_path)
        verify(tmp_path, proteins, kind, checksummed=True)
    assert scorer.calls == 1


def test_fasta_rejects_non_ascii_sequence_before_normalizing(tmp_path):
    fasta = tmp_path / "demo.fasta"
    fasta.write_text(">synthetic\nACDEFGß\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid FASTA sequence"):
        fasta_records(fasta)

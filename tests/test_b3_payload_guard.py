"""The NetSurfP payload guard: a malformed FASTA must never cost a submission slot.

The service rate-limits submissions and refuses with `Service submission limit reached`
without a `Retry-After`, and eight jobs were consumed during transport debugging. Spending
another slot on a payload the service would reject anyway is therefore a real cost, so the
payload is validated locally first. These tests pin both directions: well-formed input passes
and each documented way of being malformed is caught.

The rules come from the service's own example page: no empty lines, every sequence named
immediately after `>` with nothing in between, amino-acid input only.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import stage1f_b3_submit as S  # noqa: E402

GOOD = ">m0000_A\nACDEFGHIKL\n>m0001_B\nMNPQRSTVWY\n"


def problems(text: str, n: int = 2, residues: int = 20) -> list[str]:
    return S.validate_fasta(text, n, residues)


def test_a_well_formed_payload_passes():
    assert problems(GOOD) == []


def test_a_single_trailing_newline_is_not_an_empty_line():
    """A file ending in one newline is normal; the frozen payloads all end that way."""
    assert problems(GOOD) == []
    assert GOOD.endswith("\n")


def test_a_blank_line_at_the_end_is_rejected():
    """Two trailing newlines are a blank line, which the service documents as unacceptable."""
    assert any("empty line" in problem for problem in problems(GOOD + "\n"))


def test_a_blank_line_between_records_is_rejected():
    assert any("empty line" in problem for problem in problems(">a\nACD\n\n>b\nEFG\n", 2, 6))


def test_a_record_count_mismatch_is_rejected():
    assert any("expected 3" in problem for problem in problems(GOOD, 3, 20))


def test_a_residue_count_mismatch_is_rejected():
    assert any("expected 99" in problem for problem in problems(GOOD, 2, 99))


def test_an_unexpected_residue_is_rejected():
    assert any("alphabet" in problem for problem in problems(">a\nACDZ\n", 1, 4))


def test_the_ambiguous_residue_is_allowed():
    """Three of the 271 sequences carry an X, so X must not be rejected."""
    assert problems(">a\nACDX\n", 1, 4) == []


def test_a_header_with_a_space_is_rejected():
    """The service accepts a bare name after '>'; anything else is not its documented form."""
    assert any("bare token" in problem for problem in problems(">a b\nACD\n", 1, 3))


def test_an_empty_record_name_is_rejected():
    assert any("empty name" in problem for problem in problems(">\nACD\n", 1, 3))


def test_a_sequence_line_longer_than_60_is_rejected():
    long_line = "A" * 61
    assert any("60 characters" in problem for problem in problems(f">a\n{long_line}\n", 1, 61))


def test_the_frozen_batches_all_pass_the_guard():
    """The real payloads must clear the guard, or a slot would be spent on nothing."""
    import json

    plan = json.loads((ROOT / "outputs/stage1f/b3/batch_plan.json").read_text(encoding="utf-8"))
    assert plan["batches"]
    for batch in plan["batches"]:
        text = (ROOT / batch["fasta_path"]).read_text(encoding="utf-8")
        assert S.validate_fasta(text, batch["n_sequences"], batch["total_residues"]) == [], \
            batch["batch_id"]


@pytest.mark.parametrize("batch_index", [0, 1, 2])
def test_each_frozen_batch_header_is_url_safe(batch_index):
    """NetSurfP embeds the header in the per-record URL path, so it must survive a URL."""
    import json
    import re

    plan = json.loads((ROOT / "outputs/stage1f/b3/batch_plan.json").read_text(encoding="utf-8"))
    headers = plan["batches"][batch_index]["fasta_headers"]
    for header in headers:
        assert re.fullmatch(r"m\d{4}_[A-Z0-9]+", header), header

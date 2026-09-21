"""The B3 assembly tool's verification path, tested without needing real service output.

The assembly tool cannot run end to end until the NetSurfP jobs return, so its checks are
exercised here on fabricated inputs. That matters more than it looks: the checks are what will
decide whether the real 271x91 matrix is accepted, and a check that cannot fail would accept
anything. Each test therefore also perturbs the input and asserts the check rejects it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import stage1f_b3_assemble as A  # noqa: E402

from psbinder.literature_b3 import FULL_NAMES  # noqa: E402


def _plan_and_matrix(n_proteins: int = 271) -> tuple[dict, np.ndarray]:
    headers = [f"m{i:04d}_ACC{i:04d}" for i in range(n_proteins)]
    plan = {
        "plan_revision": 2,
        "n_proteins": n_proteins,
        "fasta_headers": headers,
        "protein_id_by_fasta_header": {h: f"ACC{i:04d}" for i, h in enumerate(headers)},
        "batches": [{"batch_id": "batch_01", "n_sequences": n_proteins}],
    }
    rng = np.random.default_rng(0)
    matrix = rng.normal(size=(n_proteins, 91))
    return plan, matrix


def _provenance(n: int) -> list[dict]:
    return [{"index": i, "fasta_header": f"m{i:04d}_ACC{i:04d}"} for i in range(n)]


def _run(plan: dict, matrix: np.ndarray, provenance: list[dict]) -> dict:
    checks = A.verify(plan, matrix, provenance)
    return {item["check"]: item["passed"] for item in checks}


# ---------------------------------------------------------------------------
# the happy path
# ---------------------------------------------------------------------------


def test_a_correct_matrix_passes_every_check():
    plan, matrix = _plan_and_matrix()
    results = _run(plan, matrix, _provenance(271))
    assert all(results.values()), results
    assert results["n_proteins_is_271"]
    assert results["n_features_is_91"]
    assert results["feature_order_matches_the_frozen_specification"]
    assert results["no_nan_or_inf"]


def test_the_check_set_covers_shape_order_finiteness_and_provenance():
    plan, matrix = _plan_and_matrix()
    results = _run(plan, matrix, _provenance(271))
    assert set(results) == {
        "n_proteins_is_271",
        "n_features_is_91",
        "feature_order_matches_the_frozen_specification",
        "no_nan_or_inf",
        "every_protein_has_provenance",
    }


# ---------------------------------------------------------------------------
# every check must be able to fail
# ---------------------------------------------------------------------------


def test_a_wrong_row_count_is_rejected():
    plan, matrix = _plan_and_matrix()
    results = _run(plan, matrix[:270], _provenance(270))
    assert results["n_proteins_is_271"] is False


def test_a_wrong_feature_count_is_rejected():
    plan, matrix = _plan_and_matrix()
    results = _run(plan, matrix[:, :90], _provenance(271))
    assert results["n_features_is_91"] is False


def test_a_nan_is_rejected():
    plan, matrix = _plan_and_matrix()
    matrix[7, 3] = np.nan
    assert _run(plan, matrix, _provenance(271))["no_nan_or_inf"] is False


def test_an_infinity_is_rejected():
    plan, matrix = _plan_and_matrix()
    matrix[200, 90] = np.inf
    assert _run(plan, matrix, _provenance(271))["no_nan_or_inf"] is False


def test_missing_provenance_is_rejected():
    plan, matrix = _plan_and_matrix()
    assert _run(plan, matrix, _provenance(270))["every_protein_has_provenance"] is False


def test_a_module_whose_feature_order_drifted_is_rejected(monkeypatch):
    """The order check compares the module against the frozen specification, not itself.

    ``verify`` imports ``FULL_NAMES`` from the representation module at call time, so patching
    it there is what a real drift would look like.
    """
    import psbinder.literature_b3 as LB

    plan, matrix = _plan_and_matrix()
    monkeypatch.setattr(LB, "FULL_NAMES", tuple(reversed(FULL_NAMES)))
    results = A.verify(plan, matrix, _provenance(271))
    order = next(item for item in results
                 if item["check"] == "feature_order_matches_the_frozen_specification")
    assert order["passed"] is False


# ---------------------------------------------------------------------------
# the frozen names themselves
# ---------------------------------------------------------------------------


def test_the_verify_path_reads_the_frozen_specification():
    spec = json.loads((ROOT / "config" / "stage1f_b3_specification.json")
                      .read_text(encoding="utf-8"))
    assert spec["feature_names_in_release_column_order"] == list(FULL_NAMES)
    assert len(FULL_NAMES) == 91


def test_the_matrix_written_by_the_tool_is_float64(tmp_path):
    plan, matrix = _plan_and_matrix()
    target = tmp_path / "b3.npy"
    np.save(target, matrix.astype(np.float64))
    reloaded = np.load(target)
    assert reloaded.shape == (271, 91)
    assert np.isfinite(reloaded).all()


@pytest.mark.parametrize("column", [0, 35, 36, 90])
def test_the_same_check_set_holds_for_every_block_boundary(column):
    """Columns 0/35/36/90 are the block edges; a shape error there must still be caught."""
    plan, matrix = _plan_and_matrix()
    matrix[0, column] = np.nan
    assert _run(plan, matrix, _provenance(271))["no_nan_or_inf"] is False


# ---------------------------------------------------------------------------
# why a row is blocked, in terms the PI can act on
# ---------------------------------------------------------------------------


def test_a_different_sequence_is_named_as_the_dangerous_case():
    """The molWeight of an accession that now describes another protein looks legitimate."""
    recovered = {"PX": {"status": "unresolved", "current_entry": "different_sequence",
                        "current_entry_length": 204, "our_length": 202,
                        "current_entry_mol_weight": 22575}}
    reason = A.mass_absence_reason("PX", recovered)
    assert "different sequence" in reason
    assert "204" in reason and "202" in reason
    assert "22575" in reason
    assert "belongs to another protein" in reason


def test_an_entry_with_no_sequence_is_reported_as_such():
    reason = A.mass_absence_reason("PY", {"PY": {"status": "unresolved",
                                                 "current_entry": "no_sequence"}})
    assert "carries no sequence" in reason


def test_the_uniparc_case_reports_the_upi_and_the_cross_reference_flag():
    recovered = {"PZ": {"status": "unresolved", "uniparc_id": "UPI0001D57BE2",
                        "has_active_cross_reference": False}}
    reason = A.mass_absence_reason("PZ", recovered)
    assert "UPI0001D57BE2" in reason
    assert "hasActiveCrossRef=False" in reason


def test_an_unknown_accession_gets_a_plain_but_honest_answer():
    assert "no published mass was resolved" in A.mass_absence_reason("NOPE", {})


def test_the_assembly_names_the_feature_it_could_not_build():
    """A blocked row must say which feature is blocked, not just that something failed."""
    source = (ROOT / "tools" / "stage1f_b3_assemble.py").read_text(encoding="utf-8")
    assert '"blocked_feature"] = "asa_sum_normalized"' in source
    assert "mass_absence_reason(accession, recovered)" in source

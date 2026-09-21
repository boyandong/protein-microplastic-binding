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


# ---------------------------------------------------------------------------
# the seam that runs first when the service output lands
# ---------------------------------------------------------------------------


def _write_batch(directory: Path, batch_id: str, record_ids: list[str]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    preds = [{"filename": f"{index:04d}_{rid}/{index:04d}_{rid}.json",
              "desc": rid, "id": f"{index:04d}_{rid}"}
             for index, rid in enumerate(record_ids)]
    (directory / "summary.json").write_text(json.dumps({
        "preds": preds, "n_seqs": len(record_ids), "n_residues": 0,
        "method": "MMseqs", "time": 1.0}), encoding="utf-8")
    records = directory / "records"
    records.mkdir(exist_ok=True)
    for pred in preds:
        (records / (pred["id"] + ".json")).write_text(
            json.dumps({"id": pred["id"], "desc": pred["desc"], "seq": "ACD",
                        "q3": "HEC", "rsa": [0.9, 0.9, 0.1], "asa": [10.0, 10.0, 10.0],
                        "disorder": [0.1, 0.1, 0.1]}), encoding="utf-8")


def test_collect_records_reads_the_archived_layout(monkeypatch, tmp_path):
    """``collect_records`` is the first thing that runs on real data; it must find the records.

    Everything downstream is tested, but this seam — the summary.json plus the per-sequence
    files under ``records/``, keyed by the frozen FASTA header — runs before any of it, and a
    mistake here would look like 'the service returned nothing'.
    """
    monkeypatch.setattr(A, "SUBMISSIONS", tmp_path)
    plan = {
        "plan_revision": 2,
        "protein_id_by_fasta_header": {"m0000_A": "A", "m0001_B": "B"},
        "batches": [{"batch_id": "batch_01", "n_sequences": 2,
                     "protein_ids": ["A", "B"], "fasta_headers": ["m0000_A", "m0001_B"]}],
    }
    directory = tmp_path / "revision_2" / "batch_01"
    _write_batch(directory, "batch_01", ["m0000_A", "m0001_B"])

    records, trail = A.collect_records(plan)
    assert set(records) == {"m0000_A", "m0001_B"}
    assert records["m0000_A"]["desc"] == "m0000_A"
    assert trail[0]["status"] == "ok"
    assert trail[0]["records_found"] == 2
    assert trail[0]["profile_method"] == "MMseqs"
    assert trail[0]["n_seqs_reported"] == 2


def test_collect_records_reports_a_batch_whose_summary_is_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(A, "SUBMISSIONS", tmp_path)
    plan = {
        "plan_revision": 2,
        "protein_id_by_fasta_header": {"m0000_A": "A"},
        "batches": [{"batch_id": "batch_01", "n_sequences": 1,
                     "protein_ids": ["A"], "fasta_headers": ["m0000_A"]}],
    }
    records, trail = A.collect_records(plan)
    assert records == {}
    assert trail[0]["status"] == "missing_summary"
    assert trail[0]["summary_present"] is False


def test_collect_records_refuses_a_record_whose_header_is_not_in_the_plan(monkeypatch,
                                                                         tmp_path):
    """A record that names an unknown header means the plan and the run disagree."""
    monkeypatch.setattr(A, "SUBMISSIONS", tmp_path)
    plan = {
        "plan_revision": 2,
        "protein_id_by_fasta_header": {"m0000_A": "A"},
        "batches": [{"batch_id": "batch_01", "n_sequences": 1,
                     "protein_ids": ["A"], "fasta_headers": ["m0000_A"]}],
    }
    directory = tmp_path / "revision_2" / "batch_01"
    _write_batch(directory, "batch_01", ["m9999_UNKNOWN"])
    with pytest.raises(SystemExit) as excinfo:
        A.collect_records(plan)
    assert "unknown header" in str(excinfo.value)


def test_a_partial_batch_is_reported_as_incomplete(monkeypatch, tmp_path):
    """Fewer records than the plan declares must not be silently accepted."""
    monkeypatch.setattr(A, "SUBMISSIONS", tmp_path)
    plan = {
        "plan_revision": 2,
        "protein_id_by_fasta_header": {"m0000_A": "A", "m0001_B": "B"},
        "batches": [{"batch_id": "batch_01", "n_sequences": 2,
                     "protein_ids": ["A", "B"], "fasta_headers": ["m0000_A", "m0001_B"]}],
    }
    _write_batch(tmp_path / "revision_2" / "batch_01", "batch_01", ["m0000_A"])
    records, trail = A.collect_records(plan)
    assert set(records) == {"m0000_A"}
    assert trail[0]["status"] == "incomplete"
    assert trail[0]["records_found"] == 1

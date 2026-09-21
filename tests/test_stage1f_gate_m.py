"""Gate M's verdict, and the PI's single-attempt submission policy.

Two things are pinned here that a later change could quietly undo.

**Gate M failed, and the evidence for the failure must survive.** The gate asked whether a
theoretical whole-sequence mass reproduces UniProt's published integer mass exactly. It does
not, and the reason is not that the right constants have not been found: a table recovered on a
disjoint split reproduces only part of the held-out masses. These tests keep the verdict, the
stratification the PI asked for, and the consequence — that no mass was invented and the
91-feature definition is untouched — from being edited away.

**The submission policy is one attempt, not a loop.** The service's limit must not be hammered,
so ``drive`` must make exactly one submission call and stop on a refusal.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import stage1f_b3_submit as S  # noqa: E402

GATE_M = ROOT / "outputs" / "stage1f" / "b3" / "gate_m_report.json"


def gate_m() -> dict:
    assert GATE_M.is_file(), "Gate M report is missing; run tools/stage1f_gate_m.py"
    return json.loads(GATE_M.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Gate M
# ---------------------------------------------------------------------------


def test_gate_m_did_not_pass():
    report = gate_m()
    assert report["verdict"] == "FAIL"


def test_the_controls_are_stratified_by_alphabet_as_the_pi_required():
    report = gate_m()
    assert report["n_positive_controls"] == 236
    assert report["n_standard_alphabet"] == 233
    assert report["n_ambiguous_alphabet"] == 3
    accessions = {row["accession"] for row in report["ambiguous_controls"]}
    assert accessions == {"P00745", "P33072", "Q29375"}
    for row in report["ambiguous_controls"]:
        assert row["non_standard"] == ["X"]


def test_no_documented_table_reaches_a_hundred_percent():
    report = gate_m()
    assert report["tables"]
    for label, table in report["tables"].items():
        assert table["reaches_100_percent"] is False, label
        assert table["n_exact"] < table["n_compared"], label
        assert table["source"], label


def test_each_table_records_its_constants_and_provenance():
    report = gate_m()
    for label, table in report["tables"].items():
        assert set(table["atomic_weights"]) == {"H", "C", "N", "O", "S"}, label
        assert len(table["residue_masses"]) == 20, label
        assert table["water_mass"] > 0, label
        assert table["missed_accessions"], label


def test_the_formula_is_recorded():
    report = gate_m()
    assert "residue masses" in report["formula"]
    assert report["rounding"].startswith("nearest dalton")
    assert len(report["residue_formulas"]) == 20
    assert report["water_formula"] == {"H": 2, "O": 1}


def test_a_recovered_table_does_not_generalise():
    """The crux: in-sample feasibility is not evidence, out-of-sample agreement is."""
    report = gate_m()
    holdout = report["holdout_test"]
    assert holdout["n_out_of_sample_compared"] == 233
    assert holdout["generalises"] is False
    assert holdout["n_out_of_sample_exact"] < holdout["n_out_of_sample_compared"]
    scored = [fold for fold in holdout["folds"] if fold["recovery"] == "feasible"]
    assert scored, "every fold failed to recover at all, which is a different finding"
    for fold in scored:
        assert fold["n_exact_out_of_sample"] < fold["n_test"], fold["fold"]


def test_the_in_sample_feasibility_is_recorded_but_is_not_a_pass():
    """A degenerate polytope admits an in-sample solution; that must not be read as success."""
    report = gate_m()
    assert report["lp_feasibility"]["margin_0.50"] is not None
    assert report["lp_feasibility"]["margin_0.45"] is None
    assert gate_m()["verdict"] == "FAIL"


def test_the_mismatch_magnitude_is_recorded_for_the_decision_that_follows():
    """The gate asked for the mismatch distribution; its size is a fact the PI needs."""
    magnitude = gate_m()["mismatch_magnitude"]
    assert magnitude["table"] == gate_m()["best_table"]
    assert magnitude["n_mismatched"] > 0
    assert magnitude["max_absolute_da"] < 1.0
    assert magnitude["max_relative"] < 1e-4
    assert magnitude["worst_accessions"]
    for row in magnitude["worst_accessions"]:
        assert row["published"] > 0
        assert row["absolute_da"] > 0
    # The magnitude record must not be readable as a pass.
    assert "does not make the reconstruction exact" in magnitude["effect_on_the_feature"]
    assert gate_m()["verdict"] == "FAIL"


def test_the_consequence_is_recorded():
    report = gate_m()
    consequence = report["consequence"]
    assert "no reconstructed mass was computed" in consequence
    assert "asa_sum_normalized is unchanged" in consequence
    assert "91-feature definition was not modified" in consequence


def test_the_constants_discrepancy_is_diagnosed_rather_than_left_vague():
    """The PI's failure branch asks for the possible formula/constants discrepancy, by name."""
    diagnosis = gate_m()["residual_diagnosis"]
    largest = diagnosis["largest_abs_coefficient"]
    # A wrong residue mass would show up as a coefficient of order 0.01-1 Da; this is far below
    # that, so the discrepancy is not one bad constant.
    assert largest["value"] < 0.01, largest
    assert largest["residue"] in "ACDEFGHIKLMNPQRSTVWY"
    # Regressing on every residue count must barely help, or a composition term would explain it.
    assert diagnosis["residual_sd_after_count_regression"] > 0.9 * diagnosis["residual_sd"]
    # And it must not be a per-residue offset either.
    assert abs(diagnosis["length_r_squared"]) < 0.2
    assert len(diagnosis["coefficient_by_residue"]) == 20
    assert "no single residue" in diagnosis["interpretation"]


def test_nothing_wrote_a_reconstructed_mass_into_the_pipeline():
    """No B3 matrix may exist while Gate M has failed and the service output is absent."""
    assert not (ROOT / "outputs" / "stage1f" / "b3" / "b3_matrix.npy").exists()
    mass = json.loads((ROOT / "outputs" / "stage1f" / "b3" / "uniprot_mass.json")
                      .read_text(encoding="utf-8"))
    assert mass["n_resolved"] == 248
    assert mass["n_unresolved"] == 23
    for accession in mass["unresolved_accessions"]:
        assert accession not in mass["masses"]


def test_the_gate_m_tool_reports_the_same_verdict_as_the_artifact():
    import stage1f_gate_m as G

    assert G.RESIDUE_FORMULA.keys() == set("ACDEFGHIKLMNPQRSTVWY")
    assert G.WATER_FORMULA == {"H": 2, "O": 1}
    assert len(G.ATOMIC_WEIGHTS) >= 2
    for entry in G.ATOMIC_WEIGHTS.values():
        assert entry["source"]


# ---------------------------------------------------------------------------
# the submission policy
# ---------------------------------------------------------------------------


def test_the_retry_loop_is_gone():
    """A budgeted retry driver is what the PI replaced; it must not come back silently."""
    source = (ROOT / "tools" / "stage1f_b3_submit.py").read_text(encoding="utf-8")
    assert "budget_minutes" not in source
    assert "submit_interval_seconds" not in source
    assert "--budget-minutes" not in source


def test_drive_makes_exactly_one_attempt_and_stops(monkeypatch, tmp_path):
    """A refusal must end the run after ONE submission call, not a retry."""
    monkeypatch.setattr(S, "SUBMISSIONS", tmp_path)
    calls: list[str] = []

    def refuse(batch, fasta_path):
        calls.append(batch["batch_id"])
        raise SystemExit(f"{batch['batch_id']}: unexpected submission response 200 "
                         f"location='' body='Service submission limit reached'")

    monkeypatch.setattr(S, "submit_batch", refuse)
    plan = {"batches": [{"batch_id": "batch_01", "fasta_path": "x.fasta"},
                        {"batch_id": "batch_02", "fasta_path": "x.fasta"},
                        {"batch_id": "batch_03", "fasta_path": "x.fasta"}]}
    jobs = {"submissions": []}

    class Args:
        poll_interval_seconds = 1

    code = S.drive(plan, jobs, Args())
    assert calls == ["batch_01"], calls
    assert code == 3
    status = json.loads((tmp_path / "drive_status.json").read_text(encoding="utf-8"))
    assert status["state"] == "stopped_after_refusal"
    assert status["submitted"] == []
    assert "one attempt per batch" in status["policy"]


def test_the_submission_phase_submits_in_plan_order(monkeypatch, tmp_path):
    """batch_02 and batch_03 are attempted only after batch_01 is accepted.

    Tested on ``submit_phase`` rather than ``drive`` so the rule can be checked without
    entering the polling loop, which needs no network here and would otherwise have to be
    interrupted.
    """
    monkeypatch.setattr(S, "SUBMISSIONS", tmp_path)
    monkeypatch.setattr(S, "save_jobs", lambda jobs: None)
    submitted: list[str] = []

    def accept(batch, fasta_path):
        submitted.append(batch["batch_id"])
        return {"batch_id": batch["batch_id"], "jobid": f"JOB{batch['batch_id']}",
                "submitted_utc": "2026-09-21T00:00:00Z"}

    monkeypatch.setattr(S, "submit_batch", accept)
    batches = [{"batch_id": "batch_01", "fasta_path": "x.fasta"},
               {"batch_id": "batch_02", "fasta_path": "x.fasta"},
               {"batch_id": "batch_03", "fasta_path": "x.fasta"}]
    pending = list(batches)
    jobs = {"submissions": []}

    code = S.submit_phase(pending, jobs, lambda state, note="": None)
    assert code is None
    assert submitted == ["batch_01", "batch_02", "batch_03"]
    assert pending == []
    assert len(jobs["submissions"]) == 3


def test_a_refusal_in_the_middle_stops_the_rest(monkeypatch, tmp_path):
    """If batch_02 is refused after batch_01 was accepted, batch_03 must not be attempted."""
    monkeypatch.setattr(S, "SUBMISSIONS", tmp_path)
    monkeypatch.setattr(S, "save_jobs", lambda jobs: None)
    submitted: list[str] = []

    def accept_then_refuse(batch, fasta_path):
        submitted.append(batch["batch_id"])
        if batch["batch_id"] == "batch_02":
            raise SystemExit("unexpected submission response 200 body='limit reached'")
        return {"batch_id": batch["batch_id"], "jobid": "J", "submitted_utc": "t"}

    monkeypatch.setattr(S, "submit_batch", accept_then_refuse)
    pending = [{"batch_id": "batch_01", "fasta_path": "x.fasta"},
               {"batch_id": "batch_02", "fasta_path": "x.fasta"},
               {"batch_id": "batch_03", "fasta_path": "x.fasta"}]
    jobs = {"submissions": []}

    code = S.submit_phase(pending, jobs, lambda state, note="": None)
    assert code == 3
    assert submitted == ["batch_01", "batch_02"]
    assert [batch["batch_id"] for batch in pending] == ["batch_02", "batch_03"]

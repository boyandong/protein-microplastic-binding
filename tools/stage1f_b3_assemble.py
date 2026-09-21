"""Assemble the 91D B3 matrix from the archived NetSurfP-2.0 output.

Reads only what the submission driver archived: the frozen batch plan, the recorded jobs, the
raw per-sequence records, and the UniProt masses. It writes the matrix, a per-protein
provenance table, and an audit trail that maps every raw record to its row and its 91 columns.

Nothing here reads an outcome. The tool's inputs are sequences, service output and UniProt
metadata; there is no contrast, no target and no prediction.

Usage::

    python tools/stage1f_b3_assemble.py --check    # report readiness, write nothing
    python tools/stage1f_b3_assemble.py            # assemble and verify
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

B3 = ROOT / "outputs" / "stage1f" / "b3"
SUBMISSIONS = B3 / "submissions"
PLAN_PATH = B3 / "batch_plan.json"
MASS_PATH = B3 / "uniprot_mass.json"
MATRIX_PATH = B3 / "b3_matrix.npy"
REPORT_PATH = B3 / "b3_assembly_report.json"

SPEC_PATH = ROOT / "config" / "stage1f_b3_specification.json"


def load_plan() -> dict:
    return json.loads(PLAN_PATH.read_text(encoding="utf-8"))


def load_masses() -> dict:
    return json.loads(MASS_PATH.read_text(encoding="utf-8"))


def attempt_directory(batch_id: str) -> Path:
    plan = load_plan()
    return SUBMISSIONS / f"revision_{plan.get('plan_revision', 1)}" / batch_id


def collect_records(plan: dict) -> tuple[dict[str, dict], list[dict]]:
    """Header -> raw NetSurfP record, plus a per-batch audit trail."""
    records: dict[str, dict] = {}
    trail: list[dict] = []
    header_of = plan["protein_id_by_fasta_header"]

    for batch in plan["batches"]:
        directory = attempt_directory(batch["batch_id"])
        summary_path = directory / "summary.json"
        entry = {"batch_id": batch["batch_id"], "summary_present": summary_path.is_file()}
        if not summary_path.is_file():
            entry["status"] = "missing_summary"
            trail.append(entry)
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        entry.update({
            "n_seqs_reported": summary.get("n_seqs"),
            "n_residues_reported": summary.get("n_residues"),
            "profile_method": summary.get("method"),
            "service_seconds": summary.get("time"),
        })
        found = 0
        for pred in summary.get("preds", []):
            file_path = directory / "records" / (pred["id"].replace("/", "_") + ".json")
            if not file_path.is_file():
                continue
            record = json.loads(file_path.read_text(encoding="utf-8"))
            desc = str(record.get("desc", ""))
            if desc not in header_of:
                raise SystemExit(f"raw record names an unknown header: {desc!r}")
            records[desc] = record
            found += 1
        entry["records_found"] = found
        entry["status"] = "ok" if found == batch["n_sequences"] else "incomplete"
        trail.append(entry)

    return records, trail


def verify(plan: dict, matrix: np.ndarray, provenance: list[dict]) -> list[dict]:
    from psbinder.literature_b3 import FULL_NAMES

    checks: list[dict] = []

    def record(name: str, passed: bool, detail: str = "") -> None:
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    expected_names = spec["feature_names_in_release_column_order"]

    record("n_proteins_is_271", matrix.shape[0] == 271, str(matrix.shape))
    record("n_features_is_91", matrix.shape[1] == 91, str(matrix.shape))
    record("feature_order_matches_the_frozen_specification",
           list(FULL_NAMES) == expected_names)
    record("no_nan_or_inf", bool(np.isfinite(matrix).all()))
    record("every_protein_has_provenance",
           len(provenance) == matrix.shape[0], f"{len(provenance)} rows")
    return checks


def mass_absence_reason(accession: str, recovered: dict) -> str:
    """Why this accession has no published mass, in the terms the PI has to decide in.

    A bare "no mass" is not enough to act on. The cases are different, and one of them is
    dangerous: an accession whose entry now describes a *different* sequence carries a molWeight
    that looks legitimate and belongs to another protein.
    """
    record = recovered.get(accession, {})
    current = record.get("current_entry")
    if current == "different_sequence":
        return (f"the entry now under this accession describes a different sequence "
                f"({record.get('current_entry_length')} residues against our "
                f"{record.get('our_length')}), so its molWeight "
                f"{record.get('current_entry_mol_weight')} belongs to another protein")
    if current == "no_sequence":
        return "the entry now under this accession carries no sequence"
    if record.get("status") == "unresolved":
        return ("no live UniProtKB entry carries this sequence "
                f"(UniParc {record.get('uniParcId', record.get('uniparc_id', 'unknown'))}, "
                f"hasActiveCrossRef={record.get('has_active_cross_reference')})")
    return "no published mass was resolved for this accession"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="report readiness, write nothing")
    args = parser.parse_args()

    from psbinder import netsurfp_aggregation as NA
    from psbinder.literature_b3 import assemble_row

    plan = load_plan()
    masses = load_masses()
    group_to_accession = masses["group_id_to_primary_accession"]
    mass_by_accession = masses["masses"]
    recovered = masses.get("demerged_recovery", {})

    def mass_source(accession: str) -> str:
        record = recovered.get(accession, {})
        if record.get("status") == "resolved":
            return f"uniparc_crossref:{record.get('mass_from')}"
        return "uniprotkb" if accession in mass_by_accession else "absent"

    sequences = json.loads((ROOT / "outputs/stage0/resolved_sequences.json")
                           .read_text(encoding="utf-8"))["by_protein_id"]

    records, trail = collect_records(plan)
    print(f"batches             : {len(plan['batches'])}")
    for entry in trail:
        print(f"  {entry['batch_id']}: {entry.get('status')} "
              f"records={entry.get('records_found', 0)} "
              f"method={entry.get('profile_method')}")
    print(f"records collected   : {len(records)} of {plan['n_proteins']}")

    missing = [header for header in plan["protein_id_by_fasta_header"] if header not in records]
    if missing:
        print(f"\nNOT READY: {len(missing)} protein(s) have no raw record yet")
        for header in missing[:5]:
            print(f"  {header} -> {plan['protein_id_by_fasta_header'][header]}")
        if args.check:
            return 2

    rows: list[list[float]] = []
    provenance: list[dict] = []
    masked_rows: list[dict] = []
    nonstandard_exposed: list[dict] = []
    failures: list[dict] = []

    header_of = plan["protein_id_by_fasta_header"]

    for batch in plan["batches"]:
        directory = attempt_directory(batch["batch_id"])
        summary_path = directory / "summary.json"
        entry = {"batch_id": batch["batch_id"], "summary_present": summary_path.is_file()}
        if not summary_path.is_file():
            entry["status"] = "missing_summary"
            trail.append(entry)
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        entry.update({
            "n_seqs_reported": summary.get("n_seqs"),
            "n_residues_reported": summary.get("n_residues"),
            "profile_method": summary.get("method"),
            "service_seconds": summary.get("time"),
        })
        found = 0
        for pred in summary.get("preds", []):
            file_path = directory / "records" / (pred["id"].replace("/", "_") + ".json")
            if not file_path.is_file():
                continue
            record = json.loads(file_path.read_text(encoding="utf-8"))
            desc = str(record.get("desc", ""))
            if desc not in header_of:
                raise SystemExit(f"raw record names an unknown header: {desc!r}")
            records[desc] = record
            found += 1
        entry["records_found"] = found
        entry["status"] = "ok" if found == batch["n_sequences"] else "incomplete"
        trail.append(entry)

    return records, trail


def verify(plan: dict, matrix: np.ndarray, provenance: list[dict]) -> list[dict]:
    from psbinder.literature_b3 import FULL_NAMES

    checks: list[dict] = []

    def record(name: str, passed: bool, detail: str = "") -> None:
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    expected_names = spec["feature_names_in_release_column_order"]

    record("n_proteins_is_271", matrix.shape[0] == 271, str(matrix.shape))
    record("n_features_is_91", matrix.shape[1] == 91, str(matrix.shape))
    record("feature_order_matches_the_frozen_specification",
           list(FULL_NAMES) == expected_names)
    record("no_nan_or_inf", bool(np.isfinite(matrix).all()))
    record("every_protein_has_provenance",
           len(provenance) == matrix.shape[0], f"{len(provenance)} rows")
    return checks


def mass_absence_reason(accession: str, recovered: dict) -> str:
    """Why this accession has no published mass, in the terms the PI has to decide in.

    A bare "no mass" is not enough to act on. The cases are different, and one of them is
    dangerous: an accession whose entry now describes a *different* sequence carries a molWeight
    that looks legitimate and belongs to another protein.
    """
    record = recovered.get(accession, {})
    current = record.get("current_entry")
    if current == "different_sequence":
        return (f"the entry now under this accession describes a different sequence "
                f"({record.get('current_entry_length')} residues against our "
                f"{record.get('our_length')}), so its molWeight "
                f"{record.get('current_entry_mol_weight')} belongs to another protein")
    if current == "no_sequence":
        return "the entry now under this accession carries no sequence"
    if record.get("status") == "unresolved":
        return ("no live UniProtKB entry carries this sequence "
                f"(UniParc {record.get('uniParcId', record.get('uniparc_id', 'unknown'))}, "
                f"hasActiveCrossRef={record.get('has_active_cross_reference')})")
    return "no published mass was resolved for this accession"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="report readiness, write nothing")
    args = parser.parse_args()

    from psbinder import netsurfp_aggregation as NA
    from psbinder.literature_b3 import assemble_row

    plan = load_plan()
    masses = load_masses()
    group_to_accession = masses["group_id_to_primary_accession"]
    mass_by_accession = masses["masses"]
    recovered = masses.get("demerged_recovery", {})

    def mass_source(accession: str) -> str:
        record = recovered.get(accession, {})
        if record.get("status") == "resolved":
            return f"uniparc_crossref:{record.get('mass_from')}"
        return "uniprotkb" if accession in mass_by_accession else "absent"

    sequences = json.loads((ROOT / "outputs/stage0/resolved_sequences.json")
                           .read_text(encoding="utf-8"))["by_protein_id"]

    records, trail = collect_records(plan)
    print(f"batches             : {len(plan['batches'])}")
    for entry in trail:
        print(f"  {entry['batch_id']}: {entry.get('status')} "
              f"records={entry.get('records_found', 0)} "
              f"method={entry.get('profile_method')}")
    print(f"records collected   : {len(records)} of {plan['n_proteins']}")

    missing = [header for header in plan["protein_id_by_fasta_header"] if header not in records]
    if missing:
        print(f"\nNOT READY: {len(missing)} protein(s) have no raw record yet")
        for header in missing[:5]:
            print(f"  {header} -> {plan['protein_id_by_fasta_header'][header]}")
        if args.check:
            return 2

    rows: list[list[float]] = []
    provenance: list[dict] = []
    masked_rows: list[dict] = []
    nonstandard_exposed: list[dict] = []
    failures: list[dict] = []

    def mass_absence_reason(accession: str) -> str:
        """Why this accession has no published mass, in the terms the PI has to decide in.

        A bare 'no mass' is not enough to act on. The three cases are different: an accession
        whose entry now describes a *different* sequence is the dangerous one, because its
        molWeight looks legitimate and belongs to another protein.
        """
        record = recovered.get(accession, {})
        current = record.get("current_entry")
        if current == "different_sequence":
            return (f"the entry now under this accession describes a different sequence "
                    f"({record.get('current_entry_length')} residues against our "
                    f"{record.get('our_length')}), so its molWeight "
                    f"{record.get('current_entry_mol_weight')} belongs to another protein")
        if current == "no_sequence":
            return "the entry now under this accession carries no sequence"
        if record.get("status") == "unresolved":
            return ("no live UniProtKB entry carries this sequence "
                    f"(UniParc {record.get('uniparc_id', 'unknown')}, "
                    f"hasActiveCrossRef={record.get('has_active_cross_reference')})")
        return "no published mass was resolved for this accession"

    header_of = plan["protein_id_by_fasta_header"]
    for index, header in enumerate(plan["fasta_headers"]):
        group_id = header_of[header]
        sequence = sequences[group_id]
        accession = group_to_accession[group_id]
        mass = mass_by_accession.get(accession)
        try:
            fractions, notes = NA.aggregate_record(records[header])
            row, n_masked = assemble_row(sequence, fractions, mass)
        except Exception as exc:  # noqa: BLE001
            failure = {"index": index, "fasta_header": header, "group_id": group_id,
                       "primary_accession": accession,
                       "error": f"{type(exc).__name__}: {exc}"}
            if mass is None:
                failure["blocked_feature"] = "asa_sum_normalized"
                failure["why"] = mass_absence_reason(accession, recovered)
                failure["sequence_length"] = len(sequence)
            failures.append(failure)
            continue
        rows.append(row)
        provenance.append({
            "index": index,
            "fasta_header": header,
            "group_id": group_id,
            "primary_accession": accession,
            "uniprot_mass": mass,
            "mass_source": mass_source(accession),
            "netsurfp_id": records[header].get("id"),
            "netsurfp_record": f"{attempt_directory('')}".replace("\\", "/"),
            "n_residues_sequenced": len(sequence),
            "n_residues_predicted": len(str(records[header].get("seq", ""))),
            "sequence_matches_sequence_length": (
                len(sequence) == len(str(records[header].get("seq", "")))),
            "n_masked_nonstandard": n_masked,
        })
        if n_masked:
            masked_rows.append({"group_id": group_id, "n_masked": n_masked})
        if notes.nonstandard_exposed:
            nonstandard_exposed.append({"group_id": group_id,
                                        "residues": notes.nonstandard_exposed})

    print(f"rows assembled      : {len(rows)}")
    if failures:
        print(f"\nAGGREGATION FAILURES: {len(failures)}")
        for item in failures[:10]:
            print(f"  {item['group_id']}: {item['error']}")

    if args.check:
        return 0 if not failures else 3

    matrix = np.asarray(rows, dtype=np.float64)
    print()
    checks = verify(plan, matrix, provenance)

    B3.mkdir(parents=True, exist_ok=True)
    np.save(MATRIX_PATH, matrix)
    payload = {
        "stage": "MORINGA-STAGE1F-A2-B3-ASSEMBLY",
        "outcome_read": False,
        "provenance_note": ("Ouassil-2022 method-faithful 91D literature representation "
                            "generated with the current official NetSurfP-2.0 service."),
        "not_a_claim": "this is not an exact historical 2022 runtime reproduction",
        "shape": [int(matrix.shape[0]), int(matrix.shape[1])],
        "fingerprint_sha256_24": __import__("hashlib").sha256(
            np.ascontiguousarray(matrix, dtype=np.float64).tobytes()).hexdigest()[:24],
        "batch_trail": trail,
        "n_records_collected": len(records),
        "aggregation_failures": failures,
        "masked_nonstandard_sequences": masked_rows,
        "nonstandard_residues_among_exposed": nonstandard_exposed,
        "provenance": provenance,
        "checks": checks,
        "apparatus_ok": all(c["passed"] for c in checks) and not failures,
    }
    REPORT_PATH.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {MATRIX_PATH.relative_to(ROOT)}  {matrix.shape}")
    print(f"wrote {REPORT_PATH.relative_to(ROOT)}")
    return 0 if payload["apparatus_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

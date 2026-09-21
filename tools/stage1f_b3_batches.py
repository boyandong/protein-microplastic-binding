"""Freeze the 271-protein FASTA and the label-blind batch plan for NetSurfP-2.0.

The official DTU NetSurfP-2.0 service accepts at most **100 sequences or 100,000
residues** per submission, and chooses its profile method by sequence count: fewer than
10 sequences uses HHblits, 10 or more uses MMseqs. Both facts are printed on the service
page and both constrain the batch plan.

The plan therefore has to satisfy, for every batch:

* ``10 <= n_sequences <= 100``
* ``sum(sequence lengths) <= 100000``
* no final batch smaller than 10 sequences, so that no sequence is processed by HHblits
  and the profile method is uniform across the whole representation

Batch membership depends only on the frozen protein order and on sequence length. No
outcome is read, and nothing in this tool can read one: it takes a protein list and a
sequence mapping and returns batches of protein identifiers.

The plan is written once and treated as append-only. Re-running with an identical
computation is a no-op; re-running with a *different* result refuses to overwrite the
frozen plan, because a silently changed batch plan would invalidate every recorded
submission.

Usage::

    python tools/stage1f_b3_batches.py
    python tools/stage1f_b3_batches.py --check     # verify only, write nothing
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

STAGE0 = ROOT / "outputs" / "stage0"
STAGE1 = ROOT / "outputs" / "stage1"
OUT = ROOT / "outputs" / "stage1f" / "b3"

#: Frozen constants of the plan. Changing either invalidates every recorded submission.
MAX_SEQUENCES_PER_BATCH = 100
MAX_RESIDUES_PER_BATCH = 100_000
MIN_SEQUENCES_PER_BATCH = 10
BATCH_ALGORITHM = "contiguous-balanced-v2"
BATCH_ALGORITHM_DESCRIPTION = (
    "k = max(ceil(n/100), ceil(total_residues/100000)); k is increased until the worst "
    "block fits the residue cap; the frozen protein order is cut into k contiguous blocks "
    "whose sizes differ by at most one, with the larger blocks first. FASTA headers are "
    "m{index:04d}_{primary_accession}, which is URL-safe and collision-free."
)

#: Header prefix for the FASTA records. The group id of two proteins contains ``;`` and
#: ``|`` (a primary accession concatenated with contaminant accessions), and those
#: characters are unsafe both in a URL path — NetSurfP returns each record as
#: ``<jobid>/<index>_<header>/<index>_<header>.json``, which has to be fetched back — and
#: as a join key. Every record therefore gets a generated, URL-safe header, and the
#: mapping to the group id is frozen alongside the plan.
HEADER_PREFIX = "m"


def header_for(index: int, group_id: str, primary: dict[str, str]) -> str:
    return f"{HEADER_PREFIX}{index:04d}_{primary.get(group_id, group_id)}"


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def load_proteins_and_sequences() -> tuple[list[str], dict[str, str]]:
    """The 271 eligible groups and their sequences, in the frozen order."""
    identity = json.loads((STAGE1 / "identity_report.json").read_text(encoding="utf-8"))
    resolved = json.loads((STAGE0 / "resolved_sequences.json")
                          .read_text(encoding="utf-8"))["by_protein_id"]
    eligible = {item["group_id"]: resolved[item["group_id"]]
                for item in identity["included"] if item["group_id"] in resolved}
    return sorted(eligible), eligible


def fasta_text(proteins: list[str], sequences: dict[str, str],
               header_of: dict[str, str] | None = None) -> str:
    """One record per protein.

    The header is the generated URL-safe identifier (or the protein id when no map is
    given). NetSurfP echoes the header back verbatim in each record's ``desc`` and embeds
    it in the per-record filename, so it has to survive a URL path unchanged.
    """
    lines: list[str] = []
    for protein in proteins:
        header = header_of[protein] if header_of else protein
        lines.append(f">{header}")
        sequence = sequences[protein]
        for start in range(0, len(sequence), 60):
            lines.append(sequence[start:start + 60])
    return "\n".join(lines) + "\n"


def plan_batches(proteins: list[str], sequences: dict[str, str]) -> list[list[str]]:
    """Cut the frozen order into contiguous blocks that satisfy every service limit."""
    total = sum(len(sequences[p]) for p in proteins)
    k = max(math.ceil(len(proteins) / MAX_SEQUENCES_PER_BATCH),
            math.ceil(total / MAX_RESIDUES_PER_BATCH))
    while True:
        base, extra = divmod(len(proteins), k)
        sizes = [base + 1] * extra + [base] * (k - extra)
        if all(size >= MIN_SEQUENCES_PER_BATCH for size in sizes):
            batches, cursor = [], 0
            for size in sizes:
                batches.append(proteins[cursor:cursor + size])
                cursor += size
            if all(sum(len(sequences[p]) for p in batch) <= MAX_RESIDUES_PER_BATCH
                   for batch in batches):
                return batches
        k += 1
        if k > len(proteins) // MIN_SEQUENCES_PER_BATCH:
            raise RuntimeError("no batch plan satisfies the service limits")


def build_plan() -> dict:
    proteins, sequences = load_proteins_and_sequences()
    batch_lists = plan_batches(proteins, sequences)

    identity = json.loads((STAGE1 / "identity_report.json").read_text(encoding="utf-8"))
    primary = {group["group_id"]: (group.get("accessions") or [group["group_id"]])[0]
               for group in identity["included"]}

    header_of = {protein: header_for(index, protein, primary)
                 for index, protein in enumerate(proteins)}
    whole_fasta = fasta_text(proteins, sequences, header_of)

    batches = []
    for index, members in enumerate(batch_lists, start=1):
        text = fasta_text(members, sequences, header_of)
        batches.append({
            "batch_id": f"batch_{index:02d}",
            "protein_ids": members,
            "fasta_headers": [header_of[p] for p in members],
            "n_sequences": len(members),
            "total_residues": sum(len(sequences[p]) for p in members),
            "min_sequence_length": min(len(sequences[p]) for p in members),
            "max_sequence_length": max(len(sequences[p]) for p in members),
            "fasta_sha256": sha256_bytes(text.encode("utf-8")),
            "fasta_path": f"outputs/stage1f/b3/batches/{index:02d}.fasta",
            "profile_method_expected": "MMseqs (n_sequences well above the 10 boundary)",
        })

    return {
        "stage": "MORINGA-STAGE1F-A2-NETSURFP-BATCH-PLAN",
        "plan_revision": 2,
        "revision_note": (
            "revision 1 used the raw group id as the FASTA header. Two group ids contain "
            "';' and '|' because they concatenate a primary accession with contaminant "
            "accessions, and NetSurfP embeds the header in the per-record URL path. "
            "Revision 2 switches to m{index:04d}_{primary_accession} and freezes the "
            "mapping. No valid submission had been made under revision 1: the three jobs "
            "created then used the wrong multipart field and ran on the filename instead "
            "of the sequences, and are recorded as invalid attempts."
        ),
        "purpose": ("freeze the FASTA and the batch assignment before any submission, so "
                    "the mapping from raw NetSurfP output back to proteins is auditable"),
        "outcome_read": False,
        "service_limits": {
            "max_sequences_per_batch": MAX_SEQUENCES_PER_BATCH,
            "max_residues_per_batch": MAX_RESIDUES_PER_BATCH,
            "min_sequences_per_batch": MIN_SEQUENCES_PER_BATCH,
            "profile_method_rule": ("fewer than 10 sequences uses HHblits; 10 or more uses "
                                    "MMseqs"),
            "source": "https://services.healthtech.dtu.dk/services/NetSurfP-2.0/",
        },
        "batch_construction": {
            "algorithm": BATCH_ALGORITHM,
            "description": BATCH_ALGORITHM_DESCRIPTION,
            "label_blind": True,
            "inputs_used": ["frozen protein order", "sequence length"],
        },
        "protein_order": "sorted(group_id)",
        "n_proteins": len(proteins),
        "protein_ids": proteins,
        "fasta_header_prefix": HEADER_PREFIX,
        "fasta_header_format": "m{index:04d}_{primary_accession}",
        "fasta_headers": [header_of[p] for p in proteins],
        "protein_id_by_fasta_header": {header_of[p]: p for p in proteins},
        "total_residues": sum(len(sequences[p]) for p in proteins),
        "fasta_path": "outputs/stage1f/b3/proteins.fasta",
        "fasta_sha256": sha256_bytes(whole_fasta.encode("utf-8")),
        "n_batches": len(batches),
        "batches": batches,
        "_fasta_text": whole_fasta,
        "_batch_texts": {f"{i:02d}": fasta_text(members, sequences, header_of)
                         for i, members in enumerate(batch_lists, start=1)},
    }


def verify_plan(plan: dict) -> list[dict]:
    checks: list[dict] = []

    def record(name: str, passed: bool, detail: str = "") -> None:
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    record("n_proteins_is_271", plan["n_proteins"] == 271, str(plan["n_proteins"]))

    ids = plan["protein_ids"]
    record("protein_order_is_sorted", ids == sorted(ids))
    record("protein_ids_unique", len(set(ids)) == len(ids))

    flat: list[str] = []
    for batch in plan["batches"]:
        flat.extend(batch["protein_ids"])
    record("batches_partition_the_proteins", sorted(flat) == sorted(ids),
           f"{len(flat)} in batches, {len(ids)} proteins")
    record("batches_are_disjoint",
           len(flat) == len(set(flat)), f"{len(set(flat))} distinct")

    record("every_batch_has_at_least_10_sequences",
           all(b["n_sequences"] >= MIN_SEQUENCES_PER_BATCH for b in plan["batches"]),
           str([b["n_sequences"] for b in plan["batches"]]))
    record("every_batch_has_at_most_100_sequences",
           all(b["n_sequences"] <= MAX_SEQUENCES_PER_BATCH for b in plan["batches"]),
           str([b["n_sequences"] for b in plan["batches"]]))
    record("every_batch_fits_100000_residues",
           all(b["total_residues"] <= MAX_RESIDUES_PER_BATCH for b in plan["batches"]),
           str([b["total_residues"] for b in plan["batches"]]))
    record("no_sub_10_final_batch",
           plan["batches"][-1]["n_sequences"] >= MIN_SEQUENCES_PER_BATCH,
           f"final batch has {plan['batches'][-1]['n_sequences']}")
    record("all_batches_use_mmseqs_by_construction",
           all(b["n_sequences"] >= 10 for b in plan["batches"]))

    return checks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="verify an existing plan without writing anything")
    args = parser.parse_args()

    plan_path = OUT / "batch_plan.json"
    if args.check:
        if not plan_path.is_file():
            print(f"no plan at {plan_path}")
            return 1
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        print(f"verifying {plan_path.relative_to(ROOT)}")
        checks = verify_plan(plan)
        ok = all(c["passed"] for c in checks)
        print(f"\nplan_ok: {ok}")
        return 0 if ok else 1

    plan = build_plan()
    print("NetSurfP-2.0 batch plan")
    print(f"  proteins        : {plan['n_proteins']}")
    print(f"  total residues  : {plan['total_residues']}")
    print(f"  batches         : {plan['n_batches']}")
    for batch in plan["batches"]:
        print(f"    {batch['batch_id']}  n={batch['n_sequences']:>3}  "
              f"residues={batch['total_residues']:>6}  "
              f"len {batch['min_sequence_length']}..{batch['max_sequence_length']}")
    print()
    checks = verify_plan(plan)

    if plan_path.is_file():
        existing = json.loads(plan_path.read_text(encoding="utf-8"))
        unchanged = (existing.get("fasta_sha256") == plan["fasta_sha256"]
                     and [b["fasta_sha256"] for b in existing["batches"]]
                     == [b["fasta_sha256"] for b in plan["batches"]])
        if unchanged:
            print("\nrecomputed plan is identical to the frozen one; nothing to write")
            return 0
        if existing.get("plan_revision") == plan["plan_revision"]:
            print("\nREFUSING to overwrite the frozen plan: the recomputed hashes differ at "
                  "the same revision. Every recorded submission is keyed to the frozen "
                  "plan, so a changed plan invalidates them.")
            return 1
        # A revision bump is an explicit, recorded change. Archive revision 1 rather than
        # deleting it: the invalid submissions made under it are keyed to those files.
        archive = OUT / f"revision_{existing.get('plan_revision', 1)}"
        archive.mkdir(parents=True, exist_ok=True)
        (archive / "batch_plan.json").write_bytes(plan_path.read_bytes())
        for old in (OUT / "proteins.fasta",):
            if old.is_file():
                (archive / old.name).write_bytes(old.read_bytes())
        old_batches = OUT / "batches"
        if old_batches.is_dir():
            (archive / "batches").mkdir(exist_ok=True)
            for path in old_batches.glob("*.fasta"):
                (archive / "batches" / path.name).write_bytes(path.read_bytes())
        print(f"\narchived revision {existing.get('plan_revision', 1)} under "
              f"{archive.relative_to(ROOT)}")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "batches").mkdir(parents=True, exist_ok=True)

    frozen = {key: value for key, value in plan.items() if not key.startswith("_")}
    (OUT / "proteins.fasta").write_text(plan["_fasta_text"], encoding="utf-8", newline="")
    for name, text in plan["_batch_texts"].items():
        (OUT / "batches" / f"{name}.fasta").write_text(text, encoding="utf-8", newline="")
    plan_path.write_text(json.dumps(frozen, indent=1, ensure_ascii=False), encoding="utf-8")

    print(f"\nwrote {plan_path.relative_to(ROOT)}  revision {plan['plan_revision']}")
    print(f"wrote {(OUT / 'proteins.fasta').relative_to(ROOT)}  "
          f"sha256 {plan['fasta_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

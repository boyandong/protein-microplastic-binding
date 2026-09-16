from __future__ import annotations

import csv
import re
from pathlib import Path

from .models import ProteinRecord


VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")
AMBIGUOUS_AA = set("BJOUXZ")
WHITESPACE = re.compile(r"\s+")


def clean_sequence(value: str) -> str:
    return WHITESPACE.sub("", (value or "")).upper().replace("*", "")


def validate_sequence(sequence: str, context: str) -> None:
    invalid = sorted(set(sequence) - VALID_AA - AMBIGUOUS_AA)
    if invalid:
        raise ValueError(f"{context}: invalid sequence character(s): {', '.join(invalid)}")
    if not any(aa in VALID_AA for aa in sequence):
        raise ValueError(f"{context}: sequence contains no standard amino-acid residues")


def _parse_feasibility(value: str | None) -> float | None:
    if value is None or not str(value).strip():
        return None
    result = float(value)
    if not 0.0 <= result <= 1.0:
        raise ValueError("feasibility must be between 0 and 1")
    return result


def read_fasta(path: Path) -> list[ProteinRecord]:
    records: list[ProteinRecord] = []
    header: str | None = None
    chunks: list[str] = []

    def flush() -> None:
        nonlocal header, chunks
        if header is None:
            return
        parts = [part.strip() for part in header.split("|")]
        parts += [""] * (4 - len(parts))
        sequence = clean_sequence("".join(chunks))
        if not sequence:
            raise ValueError(f"Empty sequence for FASTA record: {parts[0]}")
        validate_sequence(sequence, f"FASTA record {parts[0]}")
        records.append(
            ProteinRecord(
                protein_id=parts[0],
                name=parts[1],
                uniprot_id=parts[2],
                organism=parts[3],
                sequence=sequence,
            )
        )

    with path.open("r", encoding="utf-8-sig") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                flush()
                header, chunks = line[1:].strip(), []
            else:
                if header is None:
                    raise ValueError("FASTA sequence found before first header")
                chunks.append(line)
    flush()
    return records


def read_delimited(path: Path) -> list[ProteinRecord]:
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    records: list[ProteinRecord] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        required = {"protein_id", "sequence"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing required column(s): {', '.join(sorted(missing))}")
        for row_number, row in enumerate(reader, start=2):
            protein_id = (row.get("protein_id") or "").strip()
            sequence = clean_sequence(row.get("sequence") or "")
            if not protein_id or not sequence:
                raise ValueError(f"Row {row_number}: protein_id and sequence are required")
            validate_sequence(sequence, f"Row {row_number}")
            construct_sequence = clean_sequence(row.get("construct_sequence") or "")
            if construct_sequence:
                validate_sequence(construct_sequence, f"Row {row_number} construct_sequence")
            records.append(
                ProteinRecord(
                    protein_id=protein_id,
                    name=(row.get("name") or "").strip(),
                    uniprot_id=(row.get("uniprot_id") or "").strip(),
                    organism=(row.get("organism") or "").strip(),
                    source_type=(row.get("source_type") or "natural protein").strip(),
                    sequence=sequence,
                    construct_sequence=construct_sequence,
                    prior_evidence=(row.get("prior_evidence") or "unknown").strip(),
                    feasibility=_parse_feasibility(row.get("feasibility")),
                )
            )
    return records


def read_proteins(path: str | Path) -> list[ProteinRecord]:
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix in {".fa", ".faa", ".fasta", ".fas"}:
        records = read_fasta(source)
    elif suffix in {".csv", ".tsv"}:
        records = read_delimited(source)
    else:
        raise ValueError("Input must be FASTA, CSV, or TSV")
    if not records:
        raise ValueError("Input contains no protein records")
    ids = [record.protein_id for record in records]
    duplicates = sorted({protein_id for protein_id in ids if ids.count(protein_id) > 1})
    if duplicates:
        raise ValueError(f"Duplicate protein_id values: {', '.join(duplicates[:10])}")
    return records

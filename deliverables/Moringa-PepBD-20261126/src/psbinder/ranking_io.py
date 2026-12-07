"""Input and file formats shared by the ranking command and verifier."""

from collections import defaultdict
from hashlib import file_digest
import json
from pathlib import Path

AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")
KINDS = ("proteins", "peptides")
COLUMNS = (
    "rank", "sequence", "length", "mean_PS_score", "seed0", "seed1", "seed2",
    "contains_C_or_P", "contains_X", "source_ids_or_id_position",
)
TOP_COUNT = 30
FORMAT_VERSION = 2


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_json(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"Invalid JSON in {path.name}.") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path.name}.")
    return payload


def write_json(path: Path, payload) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def require_sha256(path: Path, expected: str) -> None:
    if sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}.")


def shard_digest_path(path: Path) -> Path:
    return path.with_suffix(".sha256")


def check_shard_digest(path: Path) -> None:
    require_sha256(path, shard_digest_path(path).read_text(encoding="ascii").strip())


def fasta_records(path: Path) -> dict[str, list[str]]:
    records = defaultdict(list)
    identifier = None
    lines = []

    def add_record() -> None:
        sequence = "".join(lines).removesuffix("*")
        if not sequence or not sequence.isascii() or set(sequence.upper()) - (AMINO_ACIDS | {"X"}):
            raise ValueError(f"Invalid FASTA sequence for {identifier!r}.")
        records[sequence.upper()].append(identifier)

    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if identifier is not None:
                    add_record()
                fields = line[1:].split()
                if not fields:
                    raise ValueError("Empty FASTA header.")
                identifier = fields[0]
                lines = []
            elif identifier is None:
                raise ValueError("Expected a FASTA header before the first sequence.")
            else:
                lines.append(line)
    if identifier is None:
        raise ValueError("The FASTA file contains no records.")
    add_record()
    return dict(records)


def windows(proteins):
    seen = set()
    for sequence in proteins:
        for offset in range(len(sequence) - 11):
            peptide = sequence[offset:offset + 12]
            if "X" not in peptide and peptide not in seen:
                seen.add(peptide)
                yield peptide


def source_labels(proteins, sequences, kind):
    if kind == "proteins":
        return {sequence: proteins[sequence] for sequence in sequences}
    origins = defaultdict(list)
    for full, identifiers in proteins.items():
        for sequence in sequences:
            if sequence in full:
                origins[sequence].extend(
                    f"{identifier}:{offset + 1}"
                    for identifier in identifiers
                    for offset in range(len(full) - 11)
                    if full.startswith(sequence, offset)
                )
    return origins


def csv_row(rank, sequence, mean, scores, labels):
    sources = ";".join(labels)
    if sources.startswith(("=", "+", "-", "@")):
        sources = "'" + sources
    return (rank, sequence, len(sequence), mean, *scores, bool(set(sequence) & {"C", "P"}), "X" in sequence, sources)

"""Input parsing: protein records, plastic surface descriptors, environment.

CSV input may carry the plastic-surface and environment columns directly, so a
single table can describe many protein x surface x condition experiments.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from .models import Environment, PlasticSurface, ProteinRecord

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")
AMBIGUOUS_AA = set("BJOUXZ")
WHITESPACE = re.compile(r"\s+")

PROTEIN_COLUMNS = {
    "protein_id", "sequence", "name", "uniprot_id", "organism", "source_type",
    "construct_sequence", "prior_evidence", "feasibility", "structure_path",
}

SURFACE_COLUMNS = {
    "plastic_label", "polymer", "surface_form", "functional_group",
    "particle_diameter_nm", "specific_area_m2_per_g",
    "titratable_group_density_nm2", "surface_charge_density_c_m2",
    "zeta_potential_mv", "water_contact_angle_deg", "aged", "supplier",
}

ENVIRONMENT_COLUMNS = {
    "ph", "ionic_strength_m", "temperature_c", "protein_concentration_mg_ml",
    "plastic_concentration_mg_ml", "incubation_time_h", "buffer", "solvent",
    "solution_volume_ml", "available_surface_area_m2",
}


def clean_sequence(value: str) -> str:
    return WHITESPACE.sub("", (value or "")).upper().replace("*", "")


def validate_sequence(sequence: str, context: str) -> None:
    invalid = sorted(set(sequence) - VALID_AA - AMBIGUOUS_AA)
    if invalid:
        raise ValueError(f"{context}: invalid sequence character(s): {', '.join(invalid)}")
    if not any(aa in VALID_AA for aa in sequence):
        raise ValueError(f"{context}: sequence contains no standard amino-acid residues")


def _float(value: object, context: str) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"na", "n/a", "none", "null", "unknown", "?"}:
        return None
    try:
        return float(text)
    except ValueError as exc:
        raise ValueError(f"{context}: cannot parse '{text}' as a number") from exc


def _bool(value: object) -> bool | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text:
        return None
    if text in {"1", "true", "yes", "y", "aged", "oxidized"}:
        return True
    if text in {"0", "false", "no", "n", "fresh", "pristine"}:
        return False
    return None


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
        parts += [""] * (5 - len(parts))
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
                structure_path=parts[4],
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
                    structure_path=(row.get("structure_path") or "").strip(),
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


def surface_from_row(row: dict[str, str], override: PlasticSurface | None = None) -> PlasticSurface | None:
    """Build a surface descriptor from CSV columns, if any are present."""
    if override is not None:
        return override
    if not any(column in row and str(row[column]).strip() for column in SURFACE_COLUMNS):
        return None
    get = lambda column: (row.get(column) or "").strip()  # noqa: E731
    functional_group = get("functional_group").lower() or "none"
    return PlasticSurface(
        label=get("plastic_label") or "PS_unspecified",
        polymer=get("polymer").upper() or "PS",
        form=(get("surface_form").lower() or None),
        functional_group=functional_group,
        particle_diameter_nm=_float(get("particle_diameter_nm"), "particle_diameter_nm"),
        specific_area_m2_per_g=_float(get("specific_area_m2_per_g"), "specific_area_m2_per_g"),
        titratable_group_density_nm2=_float(get("titratable_group_density_nm2"), "titratable_group_density_nm2"),
        surface_charge_density_c_m2=_float(get("surface_charge_density_c_m2"), "surface_charge_density_c_m2"),
        zeta_potential_mv=_float(get("zeta_potential_mv"), "zeta_potential_mv"),
        water_contact_angle_deg=_float(get("water_contact_angle_deg"), "water_contact_angle_deg"),
        aged=_bool(get("aged")),
        supplier=get("supplier"),
        provenance={"origin": "input table"},
    )


def environment_from_row(row: dict[str, str], override: Environment | None = None) -> Environment | None:
    if override is not None:
        return override
    if not any(column in row and str(row[column]).strip() for column in ENVIRONMENT_COLUMNS):
        return None
    get = lambda column: (row.get(column) or "").strip()  # noqa: E731
    return Environment(
        ph=_float(get("ph"), "ph"),
        ionic_strength_m=_float(get("ionic_strength_m"), "ionic_strength_m"),
        temperature_c=_float(get("temperature_c"), "temperature_c"),
        protein_concentration_mg_ml=_float(get("protein_concentration_mg_ml"), "protein_concentration_mg_ml"),
        plastic_concentration_mg_ml=_float(get("plastic_concentration_mg_ml"), "plastic_concentration_mg_ml"),
        incubation_time_h=_float(get("incubation_time_h"), "incubation_time_h"),
        buffer=get("buffer"),
        solvent=get("solvent") or "water",
        solution_volume_ml=_float(get("solution_volume_ml"), "solution_volume_ml"),
        available_surface_area_m2=_float(get("available_surface_area_m2"), "available_surface_area_m2"),
    )


def read_table_rows(path: str | Path) -> list[dict[str, str]]:
    """Return raw rows so per-row surface/environment columns can be reused."""
    source = Path(path)
    if source.suffix.lower() not in {".csv", ".tsv"}:
        return [{}]
    delimiter = "\t" if source.suffix.lower() == ".tsv" else ","
    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle, delimiter=delimiter)]


def surface_from_dict(payload: dict) -> PlasticSurface:
    known = {key: payload[key] for key in PlasticSurface.__dataclass_fields__ if key in payload and key != "provenance"}
    surface = PlasticSurface(**known)
    if "provenance" in payload:
        surface.provenance = dict(payload["provenance"])
    return surface


def environment_from_dict(payload: dict) -> Environment:
    known = {key: payload[key] for key in Environment.__dataclass_fields__ if key in payload and key != "labels"}
    environment = Environment(**known)
    if "labels" in payload:
        environment.labels = dict(payload["labels"])
    return environment


def load_config(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))

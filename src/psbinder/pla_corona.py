"""PLA microplastic protein-corona dataset.

Wu X, Huang L, Zhou L, Fang Y, Tan F. *Predicting Protein Corona Formation on
Polylactic Acid Microplastics Pre- and Post-Photoaging: The Importance of Optimal
Imputation Methods.* Environmental Science & Technology Letters 2025;12(4):413-418.
DOI 10.1021/acs.estlett.5c00183.

Why this dataset matters to the project: it is the first source here that combines
**whole proteins** with a **real microplastic system** and **experimental labels**.
It is what lets the model move from short peptides to folded chains.

What it is not: the endpoint is *corona enrichment relative to pure plasma*, not an
adsorbed amount, not a binding affinity and not removal. It is therefore tiered
``EXPERIMENTAL_INDIRECT`` and may never calibrate a probability.

The workbook carries UniProt accessions and NetSurfP-predicted structural features,
but **no sequences**, so sequences are fetched from UniProt and cached.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .netio import HttpCache, quote
from .registry import DatasetSample

PLA_PROVENANCE = {
    "citation": "Wu X, Huang L, Zhou L, Fang Y, Tan F. Predicting Protein Corona Formation on "
                "Polylactic Acid Microplastics Pre- and Post-Photoaging: The Importance of Optimal "
                "Imputation Methods. Environmental Science & Technology Letters 2025;12(4):413-418.",
    "doi": "10.1021/acs.estlett.5c00183",
    "url": "https://ndownloader.figshare.com/files/52802066",
    "files": {
        "pristine": "data/raw/pla_protein_corona_2025/ez5c00183_si_002.xlsx",
        "photoaged": "data/raw/pla_protein_corona_2025/ez5c00183_si_003.xlsx",
    },
    "endpoint": "corona enrichment: Target = 1 iff Ave_corona - Ave_HP > 0, verified with zero "
                "violations. NOT an adsorbed amount and NOT removal.",
    "conditions": {
        "pristine": "pristine PLA microplastics, human plasma",
        "photoaged": "PLA photoaged 15 days under 10 W 254 nm UV (3 g PLA in 10 L water), human plasma",
        "control": "HP = pure human plasma, not a plastic surface",
    },
    "label_definition": "binary enrichment of a plasma protein in the corona relative to pure plasma, "
                        "measured by label-free LC-MS/MS (Orbitrap Exploris 480)",
}

SHEET_WITH_COMPLETE_ROWS = "All_na.omit"
UNIPROT_STREAM = "https://rest.uniprot.org/uniprotkb/stream"

# Both files are two separate binary tasks against the same control, so the
# control rows are shared and must not be treated as independent evidence.
SURFACE_LABELS = {
    "pristine": ("PLA", "pristine PLA microplastics", "particle"),
    "photoaged": ("PLA", "photoaged PLA microplastics", "particle"),
}


@dataclass
class PLAReport:
    n_pristine: int = 0
    n_photoaged: int = 0
    n_shared_accessions: int = 0
    n_sequences_fetched: int = 0
    n_sequences_missing: int = 0
    columns: list[str] = field(default_factory=list)
    label_check_violations: int = 0
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "n_pristine": self.n_pristine,
            "n_photoaged": self.n_photoaged,
            "n_shared_accessions": self.n_shared_accessions,
            "n_sequences_fetched": self.n_sequences_fetched,
            "n_sequences_missing": self.n_sequences_missing,
            "n_columns": len(self.columns),
            "label_check_violations": self.label_check_violations,
            "notes": self.notes,
        }


def read_pla_sheet(path: Path, sheet_name: str = SHEET_WITH_COMPLETE_ROWS) -> list[dict]:
    """Read one sheet of a PLA corona workbook into row dictionaries."""
    import openpyxl

    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        if sheet_name not in workbook.sheetnames:
            sheet_name = workbook.sheetnames[0]
        sheet = workbook[sheet_name]
        rows = sheet.iter_rows(values_only=True)
        header = next(rows, None)
        if header is None:
            return []
        names = [str(cell).strip() if cell is not None else f"col{index}"
                 for index, cell in enumerate(header)]
        records = []
        for row in rows:
            if row is None or all(cell is None for cell in row):
                continue
            records.append(dict(zip(names, row, strict=False)))
        return records
    finally:
        workbook.close()


def fetch_sequences(accessions: list[str], cache: HttpCache,
                    chunk: int = 100) -> tuple[dict[str, str], list[str]]:
    """Fetch sequences for UniProt accessions, using the disk cache.

    UniProt's stream endpoint accepts an OR-query over accessions, so this is a
    handful of requests rather than one per protein.
    """
    sequences: dict[str, str] = {}
    missing: list[str] = []
    unique = sorted({a for a in accessions if a})
    for start in range(0, len(unique), chunk):
        batch = unique[start:start + chunk]
        query = " OR ".join(f"accession:{quote(accession)}" for accession in batch)
        url = (f"{UNIPROT_STREAM}?query={quote(query)}"
               f"&fields={quote('accession,sequence')}&format=tsv")
        response = cache.get(url, accept="text/plain")
        if not response.available:
            missing.extend(batch)
            continue
        lines = [line for line in response.text.splitlines() if line.strip()]
        if not lines:
            missing.extend(batch)
            continue
        header = lines[0].split("\t")
        try:
            idx_accession = header.index("Entry")
            idx_sequence = header.index("Sequence")
        except ValueError:
            missing.extend(batch)
            continue
        found = set()
        for line in lines[1:]:
            values = line.split("\t")
            if len(values) <= max(idx_accession, idx_sequence):
                continue
            accession = values[idx_accession].strip()
            sequence = values[idx_sequence].strip().upper()
            if accession and sequence:
                sequences[accession] = sequence
                found.add(accession)
        missing.extend(a for a in batch if a not in found)
    return sequences, missing


def load_pla_corona(
    root: Path | None = None,
    cache_directory: Path | None = None,
    fetch_missing_sequences: bool = True,
    offline: bool = False,
) -> tuple[list[DatasetSample], PLAReport]:
    """Load both PLA corona tasks as registry samples.

    Rows for the same accession under two surface states are separate samples,
    because the point of this dataset is that the surface state changed. They
    share a ``study`` group key so they can never be split from each other, and a
    ``family`` key derived from the accession so the same protein cannot straddle
    a boundary.
    """
    base = (root or Path("data/raw")) / "pla_protein_corona_2025"
    report = PLAReport()
    samples: list[DatasetSample] = []
    all_accessions: set[str] = set()
    per_state_accessions: dict[str, set[str]] = {}

    for state, filename in (("pristine", "ez5c00183_si_002.xlsx"),
                            ("photoaged", "ez5c00183_si_003.xlsx")):
        path = base / filename
        if not path.is_file():
            report.notes.append(f"missing file: {path}")
            continue
        records = read_pla_sheet(path)
        if not records:
            report.notes.append(f"no rows read from {path.name}")
            continue
        if not report.columns:
            report.columns = list(records[0].keys())
        polymer, label_text, surface_form = SURFACE_LABELS[state]
        accessions: set[str] = set()
        kept = 0
        for row in records:
            accession = str(row.get("Entry") or "").strip()
            if not accession:
                continue
            target = row.get("Target")
            difference = row.get("Difference")
            if target is None:
                continue
            try:
                label = float(target)
            except (TypeError, ValueError):
                continue
            # The published label is Target = 1 iff Difference > 0. Verify it
            # rather than trusting it.
            try:
                difference_value = float(difference) if difference is not None else None
            except (TypeError, ValueError):
                difference_value = None
            if difference_value is not None:
                expected = 1.0 if difference_value > 0 else 0.0
                if expected != label:
                    report.label_check_violations += 1
            accessions.add(accession)
            all_accessions.add(accession)
            samples.append(DatasetSample(
                sample_id=f"pla_{state}_{accession}",
                tier="EXPERIMENTAL_INDIRECT",
                endpoint="corona_abundance",
                entity_type="protein",
                sequence="",                     # filled after the sequence fetch
                label=label,
                label_text=(
                    "enriched in the corona relative to pure plasma"
                    if label >= 0.5 else "not enriched relative to pure plasma"
                ),
                target_type="binary",
                polymer=polymer,
                functional_group="none",
                surface_form=surface_form,
                conditions={
                    # The paper does not state protein concentration, ionic strength
                    # or temperature for these incubations in the SI, so they are
                    # left null rather than guessed.
                    "ph": None,
                    "ionic_strength_m": None,
                    "temperature_c": None,
                    "protein_concentration_mg_ml": None,
                    "incubation_time_h": None,
                    "plasma": "human plasma",
                    "surface_state": state,
                    "uv_aging": "15 d, 10 W, 254 nm" if state == "photoaged" else "none",
                },
                measurement={
                    "assay": "label-free LC-MS/MS (Orbitrap Exploris 480), Proteome Discoverer 3.0",
                    "quantity": "relative MS abundance of the protein in the corona",
                    "unit": "not stated in the SI; values are relative, not percentages",
                },
                source=PLA_PROVENANCE["citation"],
                source_url=PLA_PROVENANCE["url"],
                dataset="pla_corona_2025",
                evidence_quality={
                    "direct_measurement": True,
                    "quantitative": True,
                    "controls_reported": True,        # pure-plasma control is the comparison arm
                    "replicates_reported": True,      # three replicates per condition
                    "assay_described": True,
                    "conditions_complete": False,     # pH, ionic strength, temperature not stated
                    "raw_data_available": False,
                    "independently_replicated": None,
                    "notes": [
                        "the endpoint is corona enrichment, not an adsorbed amount; it cannot be "
                        "compared numerically with BAD 2.0 surface concentrations"
                    ],
                },
                group_keys={
                    "study": "pla_corona_2025",
                    "family": accession,
                    "surface_state": state,
                },
                notes=[
                    "surface is a real microplastic (PLA particles), unlike BAD 2.0's flat films",
                    "tier is EXPERIMENTAL_INDIRECT: corona enrichment is a different endpoint from adsorption",
                ],
            ))
            kept += 1
        per_state_accessions[state] = accessions
        if state == "pristine":
            report.n_pristine = kept
        else:
            report.n_photoaged = kept

    if report.label_check_violations:
        report.notes.append(
            f"WARNING: {report.label_check_violations} row(s) where Target does not equal "
            "(Difference > 0); the published label rule is not reproduced exactly"
        )
    else:
        report.notes.append("Target = 1 iff Difference > 0 reproduced with zero violations")

    if len(per_state_accessions) == 2:
        shared = per_state_accessions["pristine"] & per_state_accessions["photoaged"]
        report.n_shared_accessions = len(shared)
        report.notes.append(
            f"{len(shared)} accession(s) appear in both tasks against the same plasma control, so they are "
            "NOT independent observations of each other"
        )

    if all_accessions and fetch_missing_sequences and not offline:
        cache = HttpCache(Path(cache_directory or "cache/http"))
        sequences, missing = fetch_sequences(sorted(all_accessions), cache)
        report.n_sequences_fetched = len(sequences)
        report.n_sequences_missing = len(missing)
        for sample in samples:
            accession = sample.group_keys["family"]
            if accession in sequences:
                sample.sequence = sequences[accession]
            else:
                sample.notes.append("sequence could not be retrieved from UniProt")
        report.notes.append(
            f"retrieved {len(sequences)} of {len(all_accessions)} sequences from UniProt"
        )
        if missing:
            report.notes.append(f"missing accessions (first 5): {missing[:5]}")
    elif all_accessions:
        report.notes.append(
            "sequence fetch was skipped, so these samples have accessions but no sequences"
        )

    report.notes.append(
        "endpoint is EXPERIMENTAL_INDIRECT and can never calibrate a probability: corona enrichment is not "
        "an adsorbed amount"
    )
    return samples, report


def write_pla_processed(path: str | Path, samples: list[DatasetSample]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(sample.as_dict(), ensure_ascii=False) + "\n")
    return target

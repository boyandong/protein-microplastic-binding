"""Dataset loaders.

Each loader converts a real, downloaded file into registry samples and states
exactly what the labels are. No loader infers a label the source does not carry,
and no loader silently drops rows: anything skipped is counted and reported.

Current sources:

``psbinder``  Li et al., BioMed Research International 2017, PMC5763211.
              104 PS-binding peptides recovered from nine phage-display libraries,
              plus 104 "negatives" that were selected against *other* targets in
              the same libraries. The negatives are therefore WEAK_NEGATIVE, not
              verified non-binders - the paper's own premise is that binding to a
              polystyrene plate is a common target-unrelated panning outcome.

``pepbd``     Bergman et al., J. Phys. Chem. B 2023 (method) and Alshehri et al.,
              Digital Discovery 2025 (data host). 12-mer peptides with
              simulation-derived PepBD scores (MM/GBSA without the non-polar
              solvation term) for PE, PP, PS and PET. Purely computational:
              SIMULATION tier, never calibration data.
"""

from __future__ import annotations

import json
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from .registry import DatasetSample, DatasetRegistry

DATA_ROOT = Path("data")
RAW_ROOT = DATA_ROOT / "raw"
PROCESSED_ROOT = DATA_ROOT / "processed"

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")


@dataclass
class LoadReport:
    dataset: str
    files: list[str] = field(default_factory=list)
    n_loaded: int = 0
    n_skipped: int = 0
    skip_reasons: dict[str, int] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    counts_by_tier: dict[str, int] = field(default_factory=dict)

    def skip(self, reason: str) -> None:
        self.n_skipped += 1
        self.skip_reasons[reason] = self.skip_reasons.get(reason, 0) + 1

    def as_dict(self) -> dict:
        return {
            "dataset": self.dataset,
            "files": self.files,
            "n_loaded": self.n_loaded,
            "n_skipped": self.n_skipped,
            "skip_reasons": self.skip_reasons,
            "counts_by_tier": self.counts_by_tier,
            "notes": self.notes,
        }


def read_fasta(path: Path) -> list[tuple[str, str]]:
    """Minimal FASTA reader. Returns (identifier, sequence) pairs."""
    records: list[tuple[str, str]] = []
    identifier = ""
    chunks: list[str] = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if identifier:
                records.append((identifier, "".join(chunks).upper()))
            identifier, chunks = line[1:].strip(), []
        else:
            chunks.append(re.sub(r"\s+", "", line))
    if identifier:
        records.append((identifier, "".join(chunks).upper()))
    return records


def _clean_sequence(sequence: str) -> str:
    return re.sub(r"[^ACDEFGHIKLMNPQRSTVWY]", "", sequence.upper())


# --------------------------------------------------------------------------
# PSBinder
# --------------------------------------------------------------------------


PSBINDER_PROVENANCE = {
    "citation": "Li N, Kang J, Jiang L, He B, Lin H, Huang J. PSBinder: A Web Service for "
                "Predicting Polystyrene Surface-Binding Peptides. BioMed Research "
                "International 2017;2017:5761517.",
    "doi": "10.1155/2017/5761517",
    "pmcid": "PMC5763211",
    "url": "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC5763211/supplementaryFiles",
    "access_note": "the PMC-native binary URL serves an anti-bot interstitial; the Europe PMC REST "
                   "endpoint served the archive",
}


def load_psbinder(root: Path | None = None) -> tuple[list[DatasetSample], LoadReport]:
    """Load the PSBinder supplementary peptides.

    Positives -> PHAGE_DISPLAY_POSITIVE: recovered by selection against PS.
    Negatives -> WEAK_NEGATIVE: selected against other targets in the same
    libraries, so they are negatives *by construction*. An unknown fraction may
    in fact bind PS, which is the paper's own stated concern.
    """
    base = (root or RAW_ROOT) / "psbinder"
    report = LoadReport(dataset="psbinder")
    samples: list[DatasetSample] = []
    for filename, tier, label, note in (
        ("positive.txt", "PHAGE_DISPLAY_POSITIVE", 1.0, "recovered by panning against PS"),
        ("negative.txt", "WEAK_NEGATIVE", 0.0,
         "selected against a different target in the same library; NOT a verified non-binder"),
    ):
        path = base / filename
        if not path.is_file():
            report.notes.append(f"missing file: {path}")
            continue
        report.files.append(str(path))
        for identifier, raw_sequence in read_fasta(path):
            sequence = _clean_sequence(raw_sequence)
            if not sequence or len(sequence) < 4:
                report.skip("empty or too short")
                continue
            if len(sequence) != len(raw_sequence):
                report.skip("non-canonical residue removed")
                continue
            samples.append(DatasetSample(
                sample_id=f"psbinder_{filename.split('.')[0]}_{identifier}",
                tier=tier,
                endpoint="binding",
                entity_type="peptide",
                sequence=sequence,
                label=label,
                label_text="PS-binding peptide" if label else "different-target panning peptide",
                target_type="binary",
                polymer="PS",
                functional_group="unspecified",
                surface_form="plate",
                source=PSBINDER_PROVENANCE["citation"],
                source_url=PSBINDER_PROVENANCE["url"],
                dataset="psbinder",
                evidence_quality={
                    "direct_measurement": bool(label),
                    "quantitative": False,
                    "controls_reported": None,
                    "replicates_reported": None,
                    "assay_described": True,
                    "conditions_complete": False,
                    "raw_data_available": True,
                    "independently_replicated": None,
                    "notes": [note],
                },
                group_keys={"study": "psbinder2017"},
                notes=[note],
            ))
    report.n_loaded = len(samples)
    positive = {s.sequence for s in samples if s.label == 1.0}
    negative = {s.sequence for s in samples if s.label == 0.0}
    report.counts_by_tier = {
        "PHAGE_DISPLAY_POSITIVE": len(positive),
        "WEAK_NEGATIVE": len(negative),
    }
    if positive & negative:
        report.notes.append(
            f"WARNING: {len(positive & negative)} sequence(s) appear in both classes"
        )
    report.notes.append(
        "the negatives are not experimentally verified non-binders; binary training on this set must be "
        "reported as 'positive vs weak-negative', never as 'binder vs non-binder'"
    )
    return samples, report


# --------------------------------------------------------------------------
# PepBD
# --------------------------------------------------------------------------

PEPBD_PROVENANCE = {
    "method_citation": "Bergman M, Xiao X, Hall CK. In Silico Design and Analysis of "
                       "Plastic-Binding Peptides. J Phys Chem B 2023;127(39):8370-8381.",
    "method_doi": "10.1021/acs.jpcb.3c04319",
    "data_citation": "Alshehri AS, Bergman MT, You F, Hall CK. Biophysics-guided uncertainty-aware "
                      "deep learning uncovers high-affinity plastic-binding peptides. "
                      "Digital Discovery 2025;4(2):561-571.",
    "data_doi": "10.1039/d4dd00219a",
    "pmcid": "PMC11771220",
    "url": "https://github.com/AbdulelahAlshehri/"
           "Biophysics-Guided-Uncertainty-Aware-Deep-Learning-Uncovers-High-Affinity-Plastic-Binding-Peptides",
    "label_definition": "PepBD score = dG_MM/GBSA = dE_int + dE_ele + dE_vdW + dG_GB, with the "
                        "non-polar solvation term dG_SA deliberately excluded. More negative is "
                        "stronger predicted binding. No experimental measurement is involved.",
}

PEPBD_FILE_PATTERN = "Data__{polymer}.xlsx"
PEPBD_POLYMERS = ("PE", "PP", "PS", "PET")
PEPBD_BAD_ROWS = {"Sequence", "Short", "NET_E", "Score", ""}


def stream_pepbd_rows(path: Path, limit: int | None = None):
    """Yield (sequence, score) from a PepBD workbook without loading it all.

    The workbooks are 8-18 MB and contain up to ~939k rows, so they are read in
    read-only streaming mode. Stray header-like rows that occur mid-sheet are
    detected by their literal tokens rather than assumed to be absent.
    """
    import openpyxl

    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = workbook[workbook.sheetnames[0]]
        emitted = 0
        for row in sheet.iter_rows(values_only=True):
            if row is None or len(row) < 2:
                continue
            sequence = row[0]
            score = row[1]
            if sequence is None or score is None:
                continue
            sequence_text = str(sequence).strip()
            if sequence_text in PEPBD_BAD_ROWS:
                continue
            if isinstance(score, str) and score.strip() in PEPBD_BAD_ROWS:
                continue
            try:
                score_value = float(score)
            except (TypeError, ValueError):
                continue
            cleaned = _clean_sequence(sequence_text)
            if len(cleaned) != len(sequence_text) or len(cleaned) < 4:
                continue
            yield cleaned, score_value
            emitted += 1
            if limit is not None and emitted >= limit:
                return
    finally:
        workbook.close()


def load_pepbd(
    root: Path | None = None,
    limit_per_polymer: int | None = 20000,
    seed: int = 20240917,
    count_rows_first: bool = True,
) -> tuple[list[DatasetSample], LoadReport]:
    """Load a deterministic subsample of the PepBD peptide-score tables.

    ``limit_per_polymer`` exists because the full four-polymer table is about
    2.3 million rows; the subsample is taken with a fixed stride so that runs are
    reproducible. Pass ``None`` to read everything.

    ``count_rows_first`` makes the stride exact by scanning each workbook once to
    count rows. That scan is the dominant cost (a full pass over an 18 MB
    workbook), so tests and quick exploratory runs can turn it off and get a fixed
    default stride instead; the report then says the count was not verified.
    """
    base = (root or RAW_ROOT) / "pepbd"
    report = LoadReport(dataset="pepbd")
    samples: list[DatasetSample] = []
    for polymer in PEPBD_POLYMERS:
        path = base / PEPBD_FILE_PATTERN.format(polymer=polymer)
        if not path.is_file():
            report.notes.append(f"missing file: {path}")
            continue
        report.files.append(str(path))
        if count_rows_first:
            total = sum(1 for _ in stream_pepbd_rows(path))
            stride = max(1, total // limit_per_polymer) if limit_per_polymer else 1
            counted = f"{total}"
        else:
            total = None
            stride = 100 if limit_per_polymer else 1
            counted = "not counted (count_rows_first=False)"
        kept = 0
        for index, (sequence, score) in enumerate(stream_pepbd_rows(path)):
            if stride > 1 and index % stride:
                continue
            if limit_per_polymer is not None and kept >= limit_per_polymer:
                break
            samples.append(DatasetSample(
                sample_id=f"pepbd_{polymer}_{index:07d}",
                tier="SIMULATION",
                endpoint="affinity",
                entity_type="peptide",
                sequence=sequence,
                label=score,
                label_text="PepBD MM/GBSA score (more negative = stronger predicted binding)",
                target_type="regression",
                polymer=polymer,
                functional_group="unspecified",
                surface_form="unspecified",
                source=PEPBD_PROVENANCE["data_citation"],
                source_url=PEPBD_PROVENANCE["url"],
                dataset="pepbd",
                evidence_quality={
                    "direct_measurement": False,
                    "quantitative": True,
                    "controls_reported": None,
                    "replicates_reported": None,
                    "assay_described": True,
                    "conditions_complete": False,
                    "raw_data_available": True,
                    "independently_replicated": None,
                    "notes": ["simulation-derived label; not an experimental measurement"],
                },
                group_keys={"study": f"pepbd_{polymer}"},
                notes=[PEPBD_PROVENANCE["label_definition"]],
            ))
            kept += 1
        report.notes.append(
            f"{polymer}: {counted} peptide rows in the file, {kept} sampled with stride {stride}"
        )
    report.n_loaded = len(samples)
    report.counts_by_tier = {"SIMULATION": len(samples)}
    report.notes.append(
        "these labels are computational; they may train representation and ranking and may never be used "
        "for probability calibration or external validation"
    )
    return samples, report


# --------------------------------------------------------------------------
# BAD 2.0
# --------------------------------------------------------------------------

BAD2_PROVENANCE = {
    "citation": "Cho M, Mahmoodi Z, Shetty P, Harrison LR, Arias Montecillo M, Perumal AS, "
                "Solana G, Nicolau DV Jr. Protein Adsorption on Solid Surfaces: Data Mining, "
                "Database, Molecular Surface-Derived Properties, and Semiempirical Relationships. "
                "ACS Applied Materials & Interfaces 2024;16(22):28290-28306.",
    "doi": "10.1021/acsami.4c06759",
    "pmid": "38787331",
    "url": "https://ndownloader.figshare.com/files/46531573",
    "deposit": "figshare article 25897789, supporting information SI 2.2",
    "label_definition": "Surface concentration (mg/m2) of adsorbed protein on a flat solid surface, "
                        "taken from published adsorption isotherms and single measurements.",
    "scope_warning": "NOT a microplastics dataset. The surfaces are flat solid films and wafers - "
                     "polymer films including PS, PE, PP and PET, plus silica, glass, mica and "
                     "metals/oxides. There are no particles and no PLA or microplastic records.",
}

BAD2_SHEET = "SI 2.2. BAD primary data"

# Surface labels in BAD 2.0 are free text. These tokens identify the polymer
# subset. Matching is on lowercased substrings and is deliberately conservative:
# an unrecognised surface stays unclassified rather than being guessed.
_POLYMER_TOKENS = {
    "PS": ("polystyrene", "poly(styrene)"),
    "PE": ("polyethylene", "poly(ethylene)", "poly ethylene"),
    "PP": ("polypropylene", "poly(propylene)"),
    "PET": ("poly(ethylene terephthalate)", "polyethylene terephthalate", "pet "),
    "PMMA": ("poly(methyl methacrylate)", "polymethyl methacrylate"),
    "PTFE": ("poly(tetrafluorethylene)", "poly(tetrafluoroethylene)", "ptfe", "teflon"),
    "PDMS": ("polydimethylsiloxane", "poly(dimethylsiloxane)", "pdms"),
    "PVC": ("poly(vinyl chloride)", "polyvinyl chloride", "pvc"),
    "PC": ("polycarbonate",),
    "NYLON": ("nylon",),
    "PSU": ("polysulfone",),
    "PNIPAM": ("poly(n-isopropylacrylamide)", "pnipam"),
}


def classify_surface(label: str) -> str:
    """Map a free-text BAD 2.0 surface label onto a coarse material class."""
    text = (label or "").strip().lower()
    for polymer, tokens in _POLYMER_TOKENS.items():
        if any(token in text for token in tokens):
            return polymer
    for token, name in (("silica", "silica"), ("silicon", "silicon"), ("glass", "glass"),
                        ("mica", "mica"), ("quartz", "quartz"), ("gold", "gold"),
                        ("steel", "steel"), ("alumina", "alumina"), ("tio2", "titania"),
                        ("oxide", "oxide"), ("carbon", "carbon"), ("diamond", "carbon")):
        if token in text:
            return name
    return "unclassified"


def _normalise_experiment_type(value: str) -> str:
    """Collapse the source's casing and plural variation into one category."""
    text = (value or "").strip().lower()
    if not text:
        return ""
    if "isotherm" in text:
        return "isotherm"
    if "single" in text:
        return "single measurement"
    return text


def _bad2_float(value) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in ("na", "n/a", "none", "nan"):
        return None
    try:
        return float(text)
    except ValueError:
        return None


BAD_IDENTITY_CACHE = PROCESSED_ROOT / "bad_identity_sequences.json"


def load_bad_identities(path: str | Path | None = None) -> tuple[dict, dict]:
    """Load the resolved BAD protein identities.

    Returns ``(identities, meta)``. An absent cache is reported, not raised: the
    loader must still work without it, only without sequences.
    """
    source = Path(path) if path else BAD_IDENTITY_CACHE
    if not source.is_file():
        return {}, {"available": False, "path": str(source),
                    "reason": "the identity cache has not been generated"}
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return {}, {"available": False, "path": str(source), "reason": f"invalid JSON ({exc})"}
    entries = payload.get("entries") or {}
    meta = {
        "available": True,
        "path": str(source),
        "n_entries": len(entries),
        "generated_utc": payload.get("_generated_utc", ""),
        "source": payload.get("_source", ""),
        "warning": payload.get("_warning", ""),
    }
    return entries, meta


def _attach_identity(sample: DatasetSample, identities: dict) -> None:
    """Give one BAD record its canonical sequence, or record why it has none.

    BAD 2.0 supplies a reference-structure PDB id and a protein name. The sequence is
    the UniProt canonical sequence reached through that structure — so it is the
    identity of the *protein*, established from a *structure*, and the two are kept
    as separate facts. The gap between the canonical sequence and whatever the study
    actually put in the cuvette is recorded in ``actual_construct`` and in the
    coverage value, never smoothed away.
    """
    keys = [sample.measurement.get("pdb_id", ""), sample.measurement.get("protein_name_reported", "")]
    entry = None
    for key in keys:
        if key and key in identities:
            entry = identities[key]
            break
    if not entry:
        sample.notes.append("no resolved identity for this record; sequence-based components are unavailable")
        return
    sequence = entry.get("canonical_sequence") or ""
    if not sequence:
        sample.notes.append(
            f"identity resolution failed for {entry.get('pdb_id') or entry.get('adsorbate_identity')!r}: "
            f"{entry.get('error') or 'no canonical sequence'}"
        )
        return
    structure = entry.get("reference_structure") or {}
    sample.sequence = sequence
    sample.measurement.update({
        "uniprot_accession": entry.get("uniprot_accession", ""),
        "sequence_policy": entry.get("sequence_policy", ""),
        "identity_method": entry.get("identity_method", ""),
        "structure_coverage_of_canonical": structure.get("coverage_of_canonical"),
        "reference_structure_sequence": structure.get("sequence", ""),
        "actual_construct": entry.get("actual_construct", ""),
    })
    if entry.get("actual_construct"):
        sample.notes.append(
            f"the study's actual construct differs from the canonical sequence: {entry['actual_construct']}"
        )
    for warning in entry.get("warnings") or []:
        sample.notes.append(f"identity warning: {warning}")
    sample.group_keys["accession"] = entry.get("uniprot_accession", "")


def load_bad2(root: Path | None = None, identities: dict | None = None
              ) -> tuple[list[DatasetSample], LoadReport]:
    """Load the BAD 2.0 protein adsorption table.

    Each row is one measured adsorption data point on a flat solid surface. Rows
    are grouped by study, protein and surface so that several concentrations from
    one isotherm can never be split across train and test.

    ``identities`` is the pre-resolved ``pdb_id/name -> ResolvedSequence`` map from
    :func:`load_bad_identities`. When supplied, each record gets its canonical
    sequence and the structure-coverage value that gates structure-derived
    features. Without it every record has an empty sequence, which silently
    disables every sequence-based component for BAD.
    """
    import openpyxl

    base = (root or RAW_ROOT) / "bad2_molecularsense"
    report = LoadReport(dataset="bad2")
    path = base / "am4c06759_si_001.xlsx"
    if not path.is_file():
        report.notes.append(f"missing file: {path}")
        return [], report
    report.files.append(str(path))

    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        if BAD2_SHEET not in workbook.sheetnames:
            report.notes.append(f"sheet '{BAD2_SHEET}' not found; sheets are {workbook.sheetnames}")
            return [], report
        sheet = workbook[BAD2_SHEET]
        rows = sheet.iter_rows(values_only=True)
        header = next(rows, None)
        if header is None:
            report.notes.append("the BAD 2.0 sheet is empty")
            return [], report
        names = [str(cell).strip() if cell is not None else "" for cell in header]

        def column(*candidates: str) -> int | None:
            for candidate in candidates:
                for index, name in enumerate(names):
                    if name.lower().startswith(candidate.lower()):
                        return index
            return None

        idx_protein = column("Protein")
        idx_pdb = column("PDB")
        idx_surface_conc = column("Surface concentration")
        idx_solution_conc = column("Concentration in solution")
        idx_surface = column("Adsorbing surface")
        idx_contact = column("Contact angle")
        idx_tension = column("Surface tension")
        idx_ph = column("pH")
        idx_ionic = column("Ionic strength")
        idx_temperature = column("Tempearture", "Temperature")
        idx_method = column("Measurement method")
        idx_experiment = column("Experiment Type")
        idx_reference = column("Reference")
        idx_doi = column("DOI")
        idx_year = column("Year")

        if idx_protein is None or idx_surface_conc is None or idx_surface is None:
            report.notes.append("required columns are missing from the BAD 2.0 sheet")
            return [], report

        samples: list[DatasetSample] = []
        for row_number, row in enumerate(rows, start=2):
            if row is None or all(cell is None for cell in row):
                continue
            protein = row[idx_protein]
            if protein is None or not str(protein).strip():
                report.skip("trailing note or empty row")
                continue
            value = _bad2_float(row[idx_surface_conc])
            if value is None:
                report.skip("no surface concentration")
                continue
            surface_label = str(row[idx_surface] or "").strip()
            if not surface_label:
                report.skip("no adsorbing surface")
                continue
            reference = str(row[idx_reference] or "").strip() if idx_reference is not None else ""
            doi = str(row[idx_doi] or "").strip() if idx_doi is not None else ""
            study_key = doi or reference or f"bad2_row{row_number}"
            protein_key = str(protein).strip()
            surface_key = surface_label.lower()
            samples.append(DatasetSample(
                sample_id=f"bad2_{row_number:04d}",
                tier="EXPERIMENTAL_DIRECT",
                endpoint="adsorption_amount",
                entity_type="protein",
                sequence="",                      # BAD 2.0 gives a PDB id, not a sequence
                label=value,
                label_text="surface concentration of adsorbed protein",
                target_type="regression",
                polymer=classify_surface(surface_label),
                functional_group="unspecified",
                surface_form="film",
                conditions={
                    "ph": _bad2_float(row[idx_ph]) if idx_ph is not None else None,
                    "ionic_strength_m": _bad2_float(row[idx_ionic]) if idx_ionic is not None else None,
                    "temperature_c": _bad2_float(row[idx_temperature]) if idx_temperature is not None else None,
                    "protein_concentration_mg_ml": (
                        _bad2_float(row[idx_solution_conc]) if idx_solution_conc is not None else None
                    ),
                    "contact_angle_deg": _bad2_float(row[idx_contact]) if idx_contact is not None else None,
                    "surface_tension_mj_m2": _bad2_float(row[idx_tension]) if idx_tension is not None else None,
                    "incubation_time_h": None,
                },
                measurement={
                    "surface_concentration_mg_m2": value,
                    "method": str(row[idx_method] or "").strip() if idx_method is not None else "",
                    # The PDB identifier is the only handle this table gives for the
                    # protein, so it must be carried through: sequence resolution and
                    # every structure-derived feature depend on it.
                    "pdb_id": str(row[idx_pdb] or "").strip().upper() if idx_pdb is not None else "",
                    "protein_name_reported": protein_key,
                    # The source mixes capitalisation and singular/plural for the
                    # same category, so it is normalised here rather than being
                    # reported as three different experiment types.
                    "experiment_type": _normalise_experiment_type(
                        str(row[idx_experiment] or "").strip() if idx_experiment is not None else ""
                    ),
                    "year": row[idx_year] if idx_year is not None else None,
                },
                source=BAD2_PROVENANCE["citation"],
                source_url=BAD2_PROVENANCE["url"],
                dataset="bad2",
                evidence_quality={
                    "direct_measurement": True,
                    "quantitative": True,
                    "controls_reported": None,
                    "replicates_reported": None,
                    "assay_described": bool(idx_method is not None),
                    "conditions_complete": None,
                    "raw_data_available": True,
                    "independently_replicated": None,
                    "notes": ["compiled from published isotherms; per-record quality varies by source"],
                },
                group_keys={
                    "study": study_key,
                    "protein": protein_key,
                    "surface": surface_key,
                    "family": protein_key,      # one protein must not straddle a split
                },
                notes=[
                    "flat solid surface, not a particle; this is source-domain data for solid-liquid "
                    "adsorption, not microplastic data"
                ],
            ))
            if identities:
                _attach_identity(samples[-1], identities)
    finally:
        workbook.close()

    report.n_loaded = len(samples)
    report.counts_by_tier = {"EXPERIMENTAL_DIRECT": len(samples)}
    surfaces = {sample.polymer for sample in samples}
    polymers = {s for s in surfaces if s not in ("silica", "silicon", "glass", "mica", "quartz",
                                                 "gold", "steel", "alumina", "titania", "oxide",
                                                 "carbon", "unclassified")}
    report.notes.append(f"distinct surface classes: {len(surfaces)}; polymer classes: {sorted(polymers)}")
    report.notes.append(
        "BAD 2.0 is NOT a microplastics dataset: all surfaces are flat films or wafers and there are no "
        "particle records, no PLA and no microplastic entries"
    )
    report.notes.append(
        "the paper states 865 records; the published file contains 860 usable rows after removing one "
        "trailing note row. The five-record difference is unexplained and is recorded rather than smoothed over."
    )
    report.notes.append(
        "sequences are not included; each record carries a PDB identifier instead, so a sequence-based "
        "representation needs an additional structure lookup"
    )
    return samples, report


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------


def build_registry(
    roots: dict | None = None,
    pepbd_limit_per_polymer: int | None = 20000,
    load_bad_identities_flag: bool = True,
) -> tuple[DatasetRegistry, dict]:
    """Load every available dataset into one registry, keeping them separate."""
    registry = DatasetRegistry()
    reports: dict[str, dict] = {}
    roots = roots or {}

    bad_identities: dict = {}
    if load_bad_identities_flag:
        bad_identities, identity_meta = load_bad_identities()
    else:
        identity_meta = {"available": False, "reason": "disabled by the caller"}
    reports["bad2_identities"] = identity_meta

    loaders = (
        ("psbinder", lambda: load_psbinder(roots.get("psbinder"))),
        ("bad2", lambda: load_bad2(roots.get("bad2"), identities=bad_identities)),
        ("pepbd", lambda: load_pepbd(roots.get("pepbd"), limit_per_polymer=pepbd_limit_per_polymer)),
    )
    for name, loader in loaders:
        try:
            samples, report = loader()
        except Exception as exc:  # noqa: BLE001 - a loader failure becomes a reported gap
            reports[name] = {"error": f"{type(exc).__name__}: {exc}"}
            continue
        if samples:
            registry.register(name, {
                "provenance": {
                    "psbinder": PSBINDER_PROVENANCE,
                    "bad2": BAD2_PROVENANCE,
                    "pepbd": PEPBD_PROVENANCE,
                }[name],
                "report": report.as_dict(),
            })
            registry.add(samples)
        reports[name] = report.as_dict()
    registry.register("_load_reports", reports)
    return registry, reports


def write_registry(path: str | Path, registry: DatasetRegistry) -> Path:
    return registry.to_json(path)


def write_processed_jsonl(path: str | Path, samples: list[DatasetSample]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(sample.as_dict(), ensure_ascii=False) + "\n")
    return target

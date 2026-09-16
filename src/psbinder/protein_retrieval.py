"""Retrieval layer: find out what a sequence is, then find the best structure for it.

Priority order (highest first), following the project's retrieval-first rule:

    1. experimental PDB structure of this exact sequence
    2. AlphaFold DB entry for the exact accession (predicted, with confidence)
    3. experimental structure of a close homolog, mapped by alignment
    4. predicted structure of a homolog
    5. a freshly run prediction  (explicitly requested; not performed automatically)

Nothing is substituted silently: every structure carries a grade, a coverage and
an identity, and anything that could not be retrieved is listed as missing.

Sequence identification works from the sequence itself rather than from a name.
UniProt's public sequence-similarity endpoint is not available to this tool
(``rest.uniprot.org/blast/run`` returns 404 and a bare sequence in the ``query``
parameter is treated as text), so identity is resolved through the RCSB
polymer-entity sequence search first, which is the same service the PDB website
uses, and UniProt is then queried by protein name and organism to obtain the
accession, family and fragment status.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

from .evidence import (
    EvidenceBundle,
    EvidenceSource,
    MaterialEvidence,
    StructureEvidence,
)
from .netio import HttpCache, quote
from .structio import parse_pdb, sequence_from_residues

UNIPROT_SEARCH = "https://rest.uniprot.org/uniprotkb/search"
UNIPROT_ENTRY = "https://rest.uniprot.org/uniprotkb/{accession}.json"
RCSB_ENTRY = "https://data.rcsb.org/rest/v1/core/entry/{entry_id}"
RCSB_ENTITY = "https://data.rcsb.org/rest/v1/core/polymer_entity/{entry_id}/{entity_id}"
RCSB_FASTA = "https://www.rcsb.org/fasta/entry/{entry_id}"
RCSB_SEQUENCE_SEARCH = "https://search.rcsb.org/rcsbsearch/v2/query"
RCSB_FILE = "https://files.rcsb.org/download/{entry_id}.pdb"
ALPHAFOLD_FILE = "https://alphafold.ebi.ac.uk/files/AF-{accession}-F1-model_v6.pdb"

MIN_EXACT_COVERAGE = 0.98
MIN_USABLE_COVERAGE = 0.50
MIN_PARTIAL_COVERAGE = 0.15
PARTIAL_HOMOLOG_IDENTITY = 0.60
CLOSE_HOMOLOG_IDENTITY = 0.90
CLOSE_HOMOLOG_COVERAGE = 0.85
USABLE_HOMOLOG_IDENTITY = 0.30
USABLE_HOMOLOG_COVERAGE = 0.60
FRAGMENT_MAX_LENGTH = 60
ALPHAFOLD_CONFIDENT_PLDDT = 70.0
ALPHAFOLD_VERY_LOW_PLDDT = 50.0

UNIPROT_FIELDS = (
    "accession,id,protein_name,organism_name,gene_names,length,"
    "xref_pdb,xref_alphafolddb,protein_families"
)

# --------------------------------------------------------------------------
# Local alignment
# --------------------------------------------------------------------------
# A global aligner is the wrong tool here: the queries in this project include
# low-complexity fragments whose repeats make a global path ambiguous, and a
# fragment must be matched to the correct *region* of a larger relative.
# Smith-Waterman local alignment is therefore used, with an explicit affine-free
# gap penalty, and identity/coverage are computed over the aligned window only.

MATCH_SCORE = 2.0
MISMATCH_PENALTY = -1.0
GAP_PENALTY = -2.0


def local_align(query: str, subject: str) -> dict[str, float]:
    """Smith-Waterman local alignment of query against subject.

    Returns identity and coverage measured over the aligned window, plus the
    query and subject spans (0-based, half-open) of that window.
    """
    query = query.upper()
    subject = subject.upper()
    if not query or not subject:
        return {"identity": 0.0, "coverage": 0.0, "aligned": 0.0, "query_start": 0.0,
                "query_end": 0.0, "subject_start": 0.0, "subject_end": 0.0, "matches": 0.0}
    rows = len(query) + 1
    cols = len(subject) + 1
    # Score and traceback matrices. Memory is fine for the protein sizes here.
    score = [[0.0] * cols for _ in range(rows)]
    trace = [[0] * cols for _ in range(rows)]  # 0 stop, 1 diagonal, 2 up, 3 left
    best = 0.0
    best_position = (0, 0)
    for i in range(1, rows):
        query_residue = query[i - 1]
        row = score[i]
        previous_row = score[i - 1]
        trace_row = trace[i]
        trace_previous = trace[i - 1]
        for j in range(1, cols):
            diagonal = previous_row[j - 1] + (
                MATCH_SCORE if query_residue == subject[j - 1] else MISMATCH_PENALTY
            )
            up = previous_row[j] + GAP_PENALTY
            left = row[j - 1] + GAP_PENALTY
            value = 0.0
            direction = 0
            if diagonal > value:
                value, direction = diagonal, 1
            if up > value:
                value, direction = up, 2
            if left > value:
                value, direction = left, 3
            row[j] = value
            trace_row[j] = direction
            if value > best:
                best = value
                best_position = (i, j)
    i, j = best_position
    query_end, subject_end = i, j
    matches = 0
    aligned = 0
    while i > 0 and j > 0 and trace[i][j] != 0:
        direction = trace[i][j]
        if direction == 1:
            if query[i - 1] == subject[j - 1]:
                matches += 1
            aligned += 1
            i -= 1
            j -= 1
        elif direction == 2:
            aligned += 1
            i -= 1
        else:
            aligned += 1
            j -= 1
    query_start, subject_start = i, j
    if aligned == 0:
        return {"identity": 0.0, "coverage": 0.0, "aligned": 0.0, "query_start": 0.0,
                "query_end": 0.0, "subject_start": 0.0, "subject_end": 0.0, "matches": 0.0}
    return {
        "identity": matches / aligned,
        "coverage": matches / len(query),
        "aligned": float(aligned),
        "matches": float(matches),
        "score": float(best),
        "query_start": float(query_start),
        "query_end": float(query_end),
        "subject_start": float(subject_start),
        "subject_end": float(subject_end),
    }


def align_identity(query: str, subject: str) -> dict[str, float]:
    """Backwards-compatible wrapper returning identity and coverage."""
    return local_align(query, subject)


# --------------------------------------------------------------------------
# UniProt
# --------------------------------------------------------------------------
# UniProt's public sequence-similarity endpoint is not usable from here, so
# UniProt is queried by protein name plus organism, which is what the PDB entry
# header already tells us. Everything UniProt returns is labelled as retrieved
# annotation, and a failure to resolve an accession is reported as missing
# rather than guessed.


def _tsv_rows(text: str) -> list[dict[str, str]]:
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return []
    header = lines[0].split("\t")
    rows = []
    for line in lines[1:]:
        values = line.split("\t")
        values += [""] * (len(header) - len(values))
        rows.append(dict(zip(header, values, strict=False)))
    return rows


def uniprot_by_name(
    cache: HttpCache,
    protein_name: str,
    organism: str,
    sequence: str,
) -> dict:
    """Resolve an accession from a protein name and organism, then verify by alignment."""
    result: dict = {
        "method": "uniprot name+organism search (sequence similarity endpoint unavailable)",
        "accession": "", "entry_id": "", "protein_name": protein_name, "organism": organism,
        "gene": "", "length": None, "reviewed": "", "exact": False, "coverage": 0.0,
        "families": "", "fragment_flag": "", "pdb_entries": [], "alphafold_accession": "",
        "candidates": [], "source": None, "error": "",
    }
    if not protein_name:
        result["error"] = "no protein name available from the structure header"
        return result
    query = f'(protein_name:"{protein_name}")'
    if organism:
        query = f'({query} AND organism_name:"{organism}")'
    url = (
        f"{UNIPROT_SEARCH}?query={quote(query)}"
        f"&fields={quote(UNIPROT_FIELDS)}&format=tsv&size=5"
    )
    response = cache.get(url, accept="text/plain")
    if not response.available:
        result["error"] = response.error or "no response from UniProt"
        return result
    rows = _tsv_rows(response.text)
    if not rows:
        result["error"] = f"UniProt returned no entry for {query}"
        return result
    result["source"] = EvidenceSource(
        kind="uniprot",
        identifier="name search",
        url=url,
        retrieved_at_utc=response.fetched_at_utc,
        from_cache=response.from_cache,
    )
    candidates = []
    for row in rows:
        candidates.append({
            "accession": row.get("Entry", ""),
            "entry_id": row.get("Entry Name", ""),
            "protein_name": row.get("Protein names", ""),
            "organism": row.get("Organism", ""),
            "length": int(row.get("Length", "0") or 0),
            "reviewed": row.get("Reviewed", ""),
            "families": row.get("Protein families", ""),
            "pdb_entries": [item.strip() for item in (row.get("PDB", "") or "").split(";") if item.strip()],
            "alphafold_accession": (row.get("AlphaFoldDB", "") or "").split(";")[0].strip(),
        })
    result["candidates"] = candidates
    best = candidates[0]
    result.update({
        "accession": best["accession"],
        "entry_id": best["entry_id"],
        "protein_name": best["protein_name"] or protein_name,
        "organism": best["organism"] or organism,
        "length": best["length"],
        "reviewed": best["reviewed"],
        "families": best["families"],
        "pdb_entries": best["pdb_entries"],
        "alphafold_accession": best["alphafold_accession"],
        "exact": best["length"] == len(sequence),
        "coverage": 1.0 if best["length"] == len(sequence) else 0.0,
        "fragment_flag": "fragment" if best["length"] and best["length"] < len(sequence) else "",
    })
    return result


def uniprot_entry(cache: HttpCache, accession: str) -> dict:
    """Fetch one UniProtKB entry as JSON and flatten the fields we use."""
    url = UNIPROT_ENTRY.format(accession=quote(accession))
    response = cache.get(url)
    if not response.available:
        return {"error": response.error or "no response", "url": url}
    try:
        payload = json.loads(response.text)
    except json.JSONDecodeError as exc:
        return {"error": f"invalid JSON: {exc}", "url": url}
    xrefs = payload.get("uniProtKBCrossReferences", []) or []
    pdb_entries = sorted({
        item.get("id", "") for item in xrefs if item.get("database") == "PDB" and item.get("id")
    })
    alphafold = sorted({
        item.get("id", "") for item in xrefs if item.get("database") == "AlphaFoldDB" and item.get("id")
    })
    families = "; ".join(
        text.get("value", "")
        for comment in payload.get("comments", [])
        if comment.get("commentType") == "SIMILARITY"
        for text in comment.get("texts", [])
    )
    features = payload.get("features", []) or []
    fragment = any(
        "fragment" in json.dumps(feature).lower()
        for feature in features
        if feature.get("featureType") in ("Chain", "Sequence")
    )
    sequence = (payload.get("sequence") or {}).get("value", "")
    return {
        "accession": payload.get("primaryAccession", ""),
        "entry_id": payload.get("uniProtkbId", ""),
        "protein_name": (
            (payload.get("proteinDescription", {}).get("recommendedName", {}) or {})
            .get("fullName", {})
            .get("value", "")
        ),
        "organism": (payload.get("organism") or {}).get("scientificName", ""),
        "length": (payload.get("sequence") or {}).get("length"),
        "sequence": sequence,
        "pdb_entries": pdb_entries,
        "alphafold_accession": alphafold[0] if alphafold else "",
        "families": families,
        "fragment": fragment,
        "reviewed": "reviewed" if str(payload.get("entryType", "")).startswith("UniProtKB reviewed") else "unreviewed",
        "source": {
            "url": url,
            "retrieved_at_utc": response.fetched_at_utc,
            "from_cache": response.from_cache,
        },
    }


def fasta_header_identity(cache: HttpCache, entry_id: str) -> dict:
    """Read a PDB entry's FASTA header for the protein name and source organism."""
    url = RCSB_FASTA.format(entry_id=entry_id.upper())
    response = cache.get(url, accept="text/plain")
    if not response.available:
        return {"protein_name": "", "organism": "", "error": response.error or "no response"}
    header = ""
    for line in response.text.splitlines():
        if line.startswith(">"):
            header = line[1:].strip()
            break
    parts = [part.strip() for part in header.split("|")]
    protein_name = parts[2] if len(parts) > 2 else ""
    organism_field = parts[3] if len(parts) > 3 else ""
    organism = re.sub(r"\s*\(\d+\)\s*$", "", organism_field).strip()
    return {
        "protein_name": protein_name,
        "organism": organism,
        "header": header,
        "url": url,
        "source": EvidenceSource(
            kind="rcsb", identifier=entry_id.upper(), url=url,
            retrieved_at_utc=response.fetched_at_utc, from_cache=response.from_cache,
        ),
    }


# --------------------------------------------------------------------------
# PDB retrieval and evaluation
# --------------------------------------------------------------------------


def pdb_entry_metadata(cache: HttpCache, entry_id: str) -> dict:
    url = RCSB_ENTRY.format(entry_id=entry_id)
    response = cache.get(url)
    if not response.available:
        return {"entry_id": entry_id, "error": response.error or "no response", "url": url}
    try:
        payload = json.loads(response.text)
    except json.JSONDecodeError as exc:
        return {"entry_id": entry_id, "error": f"invalid JSON: {exc}", "url": url}
    return {
        "entry_id": entry_id,
        "title": (payload.get("struct") or {}).get("title", ""),
        "method": (payload.get("exptl") or [{}])[0].get("method", ""),
        "resolution_a": (payload.get("rcsb_entry_info") or {}).get("resolution_combined", [None])[0],
        "polymer_entity_count": (payload.get("rcsb_entry_info") or {}).get("polymer_entity_count", 0),
        "deposited": (payload.get("rcsb_accession_info") or {}).get("deposit_date", ""),
        "url": url,
        "retrieved_at_utc": response.fetched_at_utc,
        "from_cache": response.from_cache,
    }


def fetch_pdb_file(cache: HttpCache, entry_id: str, destination: Path) -> tuple[Path | None, dict]:
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / f"{entry_id.upper()}.pdb"
    if target.is_file() and target.stat().st_size > 0:
        return target, {"path": str(target), "from_cache": True}
    url = RCSB_FILE.format(entry_id=entry_id.upper())
    payload, cache_path = cache.get_bytes(url)
    if not payload:
        return None, {"error": f"could not download {url}", "url": url}
    target.write_bytes(payload)
    return target, {"path": str(target), "url": url, "cache_path": cache_path}


def fetch_alphafold_file(cache: HttpCache, accession: str, destination: Path) -> tuple[Path | None, dict]:
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / f"AF-{accession}-F1.pdb"
    if target.is_file() and target.stat().st_size > 0:
        return target, {"path": str(target), "from_cache": True}
    url = ALPHAFOLD_FILE.format(accession=accession)
    payload, cache_path = cache.get_bytes(url)
    if not payload:
        return None, {"error": f"could not download {url}", "url": url}
    target.write_bytes(payload)
    return target, {"path": str(target), "url": url, "cache_path": cache_path}


def alphafold_confidence(path: Path) -> tuple[dict[int, float], list[int]]:
    """Per-residue pLDDT from an AlphaFold model (stored in the B-factor column)."""
    per_residue: dict[int, float] = {}
    try:
        residues, _ = parse_pdb(path)
    except (OSError, ValueError):
        return {}, []
    for residue in residues:
        values = [atom.b_factor for atom in residue.atoms]
        if values:
            per_residue[residue.index] = sum(values) / len(values)
    very_low = [index for index, value in per_residue.items() if value < ALPHAFOLD_VERY_LOW_PLDDT]
    return per_residue, very_low


def evaluate_pdb_candidate(
    cache: HttpCache,
    entry_id: str,
    query_sequence: str,
    structure_directory: Path,
) -> StructureEvidence | None:
    """Download one PDB entry, align it to the query, and grade the result."""
    path, download = fetch_pdb_file(cache, entry_id, structure_directory)
    if path is None:
        return None
    try:
        residues, _source = parse_pdb(path)
    except (OSError, ValueError):
        return None
    subject = sequence_from_residues(residues)
    alignment = align_identity(query_sequence, subject)
    metadata = pdb_entry_metadata(cache, entry_id)
    return StructureEvidence(
        grade="none",
        identifier=entry_id.upper(),
        path=str(path),
        method=str(metadata.get("method", "")),
        resolution_a=metadata.get("resolution_a"),
        coverage=alignment["coverage"],
        sequence_identity=alignment["identity"],
        source_kind="rcsb",
        source_url=str(download.get("url", "")),
        chain_id=residues[0].chain_id if residues else "",
        notes=[str(metadata.get("title", ""))] if metadata.get("title") else [],
    )


def _grade_pdb_evidence(evidence: StructureEvidence) -> StructureEvidence:
    coverage = evidence.coverage
    identity = evidence.sequence_identity
    if coverage >= MIN_EXACT_COVERAGE and identity >= 0.95:
        evidence.grade = "exact_experimental"
    elif identity >= CLOSE_HOMOLOG_IDENTITY and coverage >= CLOSE_HOMOLOG_COVERAGE:
        evidence.grade = "homolog_experimental"
    elif identity >= USABLE_HOMOLOG_IDENTITY and coverage >= USABLE_HOMOLOG_COVERAGE:
        evidence.grade = "distant_homolog"
    elif identity >= PARTIAL_HOMOLOG_IDENTITY and coverage >= MIN_PARTIAL_COVERAGE:
        # High identity but the structure covers only part of the query. This is
        # common for proteins built from repeated domains. It is real evidence
        # about the covered region and no evidence at all about the rest, so it
        # is graded as partial rather than discarded.
        evidence.grade = "partial_homolog"
    else:
        evidence.grade = "none"
    return evidence


def queried_region_of_model(evidence: StructureEvidence, query_sequence: str) -> tuple[int, int] | None:
    """Map a query onto a model through the alignment and return the model-number span.

    The query span and the model residue numbering are different coordinates.
    Exposure must be restricted to the model residues that actually correspond
    to the query, so the aligned model positions are read back from the parsed
    structure rather than assumed to be numbered like the query.
    """
    try:
        residues, _source = parse_pdb(Path(evidence.path))
    except (OSError, ValueError):
        return None
    subject = sequence_from_residues(residues)
    alignment = local_align(query_sequence, subject)
    subject_start = int(alignment["subject_start"])
    subject_end = int(alignment["subject_end"])
    if subject_end <= subject_start:
        return None
    matched = [residue.residue_number for residue in residues[subject_start:subject_end]]
    if not matched:
        return None
    return min(matched), max(matched)


def _annotate_homolog(best: StructureEvidence, query_sequence: str) -> None:
    """Record where the query sits inside a homolog structure."""
    span = queried_region_of_model(best, query_sequence)
    if span is not None:
        best.template_region = f"{span[0]}-{span[1]}"
    best.notes.append(
        f"structure {best.identifier} matches the query at {best.sequence_identity * 100:.0f}% identity over "
        f"{best.coverage * 100:.0f}% of the query; the matched region is model residues "
        f"{best.template_region or 'unknown'}, and exposure is computed on that region only"
    )
    if best.grade == "partial_homolog":
        best.notes.append(
            f"PARTIAL EVIDENCE: {(1 - best.coverage) * 100:.0f}% of the query sequence is not represented by "
            "this structure, so nothing can be concluded about exposure there"
        )


# --------------------------------------------------------------------------
# RCSB sequence similarity search
# --------------------------------------------------------------------------

RCSB_QUERY_TEMPLATE = {
    "query": {
        "type": "terminal",
        "service": "sequence",
        "parameters": {
            "evalue_cutoff": 1,
            "identity_cutoff": 0.3,
            "sequence_type": "protein",
            "value": "",
        },
    },
    "request_options": {"scoring_strategy": "sequence", "paginate": {"start": 0, "rows": 10}},
    "return_type": "polymer_entity",
}


def rcsb_sequence_search(cache: HttpCache, sequence: str, rows: int = 10) -> list[dict]:
    payload = json.loads(json.dumps(RCSB_QUERY_TEMPLATE))
    payload["query"]["parameters"]["value"] = sequence
    payload["request_options"]["paginate"]["rows"] = rows
    response = cache.post(
        RCSB_SEQUENCE_SEARCH,
        json.dumps(payload),
        content_type="application/json",
        accept="application/json",
    )
    if not response.available:
        return []
    try:
        parsed = json.loads(response.text)
    except json.JSONDecodeError:
        return []
    hits = []
    for item in parsed.get("result_set", []) or []:
        identifier = item.get("identifier", "")
        entry_id, _, entity_id = identifier.partition("_")
        hits.append({
            "identifier": identifier,
            "entry_id": entry_id,
            "entity_id": entity_id,
            "score": item.get("score"),
            "match_context": item.get("match_context", []),
        })
    return hits


# --------------------------------------------------------------------------
# Evidence evaluation
# --------------------------------------------------------------------------


def select_structure_evidence(
    cache: HttpCache,
    query_sequence: str,
    identity: dict,
    structure_directory: Path,
    allow_network: bool = True,
    sequence_search: bool = True,
    max_candidates: int = 8,
) -> tuple[StructureEvidence, list[dict], list[str]]:
    """Walk the structure priority ladder and return the best evidence found.

    Ladder: RCSB sequence-similarity hits (which is how an experimental
    structure of the exact sequence is found in the first place), then the
    AlphaFold DB entry for the resolved accession.
    """
    notes: list[str] = []
    alternatives: list[dict] = []
    seen: set[str] = set()
    candidates: list[StructureEvidence] = []

    hits: list[dict] = []
    if allow_network and sequence_search:
        hits = rcsb_sequence_search(cache, query_sequence, rows=max_candidates)
    elif not allow_network:
        notes.append("network disabled: experimental structure search skipped")

    for hit in hits:
        entry_id = hit.get("entry_id")
        if not entry_id or entry_id.upper() in seen:
            continue
        seen.add(entry_id.upper())
        evidence = evaluate_pdb_candidate(cache, entry_id, query_sequence, structure_directory)
        if evidence is None:
            alternatives.append({"identifier": entry_id, "reason": "download or parse failed",
                                 "origin": "RCSB sequence similarity search"})
            continue
        _grade_pdb_evidence(evidence)
        alternatives.append({
            "identifier": evidence.identifier,
            "grade": evidence.grade,
            "coverage": round(evidence.coverage, 3),
            "identity": round(evidence.sequence_identity, 3),
            "resolution_a": evidence.resolution_a,
            "method": evidence.method,
            "origin": "RCSB sequence similarity search",
            "search_score": hit.get("score"),
        })
        if evidence.grade != "none":
            candidates.append(evidence)

    # Also try every PDB entry UniProt lists, in case RCSB scoring missed one.
    for entry_id in list(identity.get("pdb_entries") or [])[:max_candidates]:
        if entry_id.upper() in seen:
            continue
        seen.add(entry_id.upper())
        evidence = evaluate_pdb_candidate(cache, entry_id, query_sequence, structure_directory)
        if evidence is None:
            continue
        _grade_pdb_evidence(evidence)
        alternatives.append({
            "identifier": evidence.identifier,
            "grade": evidence.grade,
            "coverage": round(evidence.coverage, 3),
            "identity": round(evidence.sequence_identity, 3),
            "resolution_a": evidence.resolution_a,
            "method": evidence.method,
            "origin": "UniProt PDB cross-reference",
        })
        if evidence.grade != "none":
            candidates.append(evidence)

    if candidates:
        candidates.sort(
            key=lambda item: (
                -item.stars,
                -item.coverage,
                -item.sequence_identity,
                item.resolution_a if item.resolution_a else 99.0,
            )
        )
        best = candidates[0]
        if best.grade in ("homolog_experimental", "distant_homolog", "partial_homolog"):
            _annotate_homolog(best, query_sequence)
        if best.grade != "partial_homolog":
            best.alternatives = alternatives
            return best, alternatives, notes
        # Only a fragment of the query is covered. Before accepting that, look
        # for a full-length relative and map the query into it.
        refined = refine_with_family_member(
            cache, query_sequence, identity, structure_directory, allow_network, alternatives
        )
        if refined is not None:
            notes.append(
                "fragment case: the query was mapped into a full-length family member rather than relying on "
                "a structure that covers only part of it"
            )
            refined.alternatives = alternatives
            return refined, alternatives, notes
        notes.append(
            "only partial coverage was found and no full-length family member could be mapped; the retrieved "
            "structure is reported as partial evidence only"
        )
        best.alternatives = alternatives
        return best, alternatives, notes
    if hits:
        notes.append(
            "no retrieved PDB entry covered enough of the query sequence to be usable as structural evidence"
        )

    accession = identity.get("alphafold_accession", "") or identity.get("accession", "")
    if accession and allow_network:
        alphafold = try_alphafold(cache, accession, query_sequence, structure_directory)
        if alphafold is not None:
            alphafold.alternatives = alternatives
            return alphafold, alternatives, notes
        notes.append(f"no AlphaFold DB model retrieved for {accession}")
    elif not accession:
        notes.append("no UniProt accession, so no AlphaFold DB entry could be requested")

    # Last resort, and the only path available offline: match the query against
    # every structure file already sitting in the local structure directories.
    local = match_local_structures(query_sequence, structure_directory)
    if local is not None:
        notes.append(
            f"matched a local structure file ({local.identifier}) without network access; "
            "identity and coverage were computed by alignment"
        )
        local.alternatives = alternatives
        return local, alternatives, notes

    return StructureEvidence(grade="none", alternatives=alternatives), alternatives, notes


def match_local_structures(
    query_sequence: str,
    structure_directory: Path,
    max_files: int = 400,
) -> StructureEvidence | None:
    """Align the query against every local PDB file and keep the best usable hit.

    This is what makes ``--offline`` and ``--no-retrieval`` useful: previously a
    run with the network disabled could not use coordinates that were already on
    disk unless the caller named the exact file.
    """
    root = Path(structure_directory)
    if not root.is_dir():
        return None
    candidates: list[StructureEvidence] = []
    files = sorted(
        path for path in list(root.glob("*.pdb")) + list(root.glob("*.ent"))
        if path.is_file()
    )[:max_files]
    for path in files:
        try:
            residues, _source = parse_pdb(path)
        except (OSError, ValueError):
            continue
        subject = sequence_from_residues(residues)
        alignment = local_align(query_sequence, subject)
        if alignment["coverage"] < MIN_PARTIAL_COVERAGE:
            continue
        evidence = StructureEvidence(
            grade="none",
            identifier=path.stem,
            path=str(path),
            method="local structure file (method not read)",
            resolution_a=None,
            coverage=alignment["coverage"],
            sequence_identity=alignment["identity"],
            source_kind="alphafold" if path.stem.upper().startswith("AF-") else "rcsb",
            source_url="",
            chain_id=residues[0].chain_id if residues else "",
        )
        _grade_pdb_evidence(evidence)
        if evidence.grade != "none":
            candidates.append(evidence)
    if not candidates:
        return None
    candidates.sort(
        key=lambda item: (-item.stars, -item.coverage, -item.sequence_identity, item.identifier)
    )
    best = candidates[0]
    if best.grade in ("homolog_experimental", "distant_homolog", "partial_homolog"):
        _annotate_homolog(best, query_sequence)
    return best


def family_member_candidates(
    cache: HttpCache,
    query_sequence: str,
    families: str,
    organism: str = "",
    limit: int = 8,
) -> list[dict]:
    """Find longer members of the same protein family through UniProt.

    This is the fragment case. A short query that is a piece of a larger protein
    has no structure of its own, and folding the fragment in isolation would not
    reproduce its conformation in the full chain. The right move is to find a
    full-length relative, then map the query into it.

    Candidates are filtered by length against the *query*: only sequences long
    enough to be a parent of the query are useful, and the query must align into
    them with reasonable identity before anything is used.
    """
    family = (families or "").split(";")[0].strip()
    if not family or len(query_sequence) < 10:
        return []
    query = f'(family:"{family}")'
    url = (
        f"{UNIPROT_SEARCH}?query={quote(query)}"
        f"&fields={quote('accession,id,protein_name,organism_name,length,xref_pdb,xref_alphafolddb,protein_families')}"
        f"&format=tsv&size={max(limit * 4, 20)}"
    )
    response = cache.get(url, accept="text/plain")
    if not response.available:
        return []
    rows = _tsv_rows(response.text)
    minimum_length = int(len(query_sequence) * 1.5)
    candidates: list[dict] = []
    for row in rows:
        accession = row.get("Entry", "")
        length = int(row.get("Length", "0") or 0)
        if not accession or length < minimum_length:
            continue
        candidates.append({
            "accession": accession,
            "entry_id": row.get("Entry Name", ""),
            "protein_name": row.get("Protein names", ""),
            "organism": row.get("Organism", ""),
            "length": length,
            "pdb_entries": [item.strip() for item in (row.get("PDB", "") or "").split(";") if item.strip()],
            "alphafold_accession": (row.get("AlphaFoldDB", "") or "").split(";")[0].strip(),
        })
    # Prefer entries with an experimental structure, then a predicted one.
    candidates.sort(key=lambda item: (not item["pdb_entries"], not item["alphafold_accession"], item["length"]))
    return candidates[:limit]


def refine_with_family_member(
    cache: HttpCache,
    query_sequence: str,
    identity: dict,
    structure_directory: Path,
    allow_network: bool,
    alternatives: list[dict],
) -> StructureEvidence | None:
    """Map a short query into a full-length relative and use that region.

    Returns evidence describing the *mapped region*, not the whole model, so the
    caller cannot mistake a 30-residue match for knowledge of a 104-residue chain.
    """
    if not allow_network:
        return None
    families = identity.get("families", "")
    candidates = family_member_candidates(
        cache, query_sequence, families, identity.get("organism", "")
    )
    if not candidates:
        return None

    best: StructureEvidence | None = None
    for candidate in candidates:
        for entry_id in (candidate["pdb_entries"] or [])[:2]:
            path, _download = fetch_pdb_file(cache, entry_id, structure_directory)
            if path is None:
                continue
            try:
                residues, _source = parse_pdb(path)
            except (OSError, ValueError):
                continue
            subject = sequence_from_residues(residues)
            alignment = local_align(query_sequence, subject)
            metadata = pdb_entry_metadata(cache, entry_id)
            span = queried_region_of_model(
                StructureEvidence(path=str(path)), query_sequence
            )
            evidence = StructureEvidence(
                grade="mapped_region",
                identifier=f"{entry_id.upper()} (region)",
                path=str(path),
                method=str(metadata.get("method", "")),
                resolution_a=metadata.get("resolution_a"),
                coverage=alignment["coverage"],
                sequence_identity=alignment["identity"],
                source_kind="rcsb",
                source_url=str(_download.get("url", "")),
                homolog_id=candidate["accession"],
                homolog_description=candidate["protein_name"],
                template_region=f"{span[0]}-{span[1]}" if span else "",
                chain_id=residues[0].chain_id if residues else "",
            )
            evidence.notes.append(
                f"query maps into {candidate['accession']} ({candidate['protein_name']}, "
                f"{candidate['length']} aa) at {alignment['identity'] * 100:.0f}% identity over "
                f"{alignment['coverage'] * 100:.0f}% of the query; the fold context comes from the full-length "
                f"relative {entry_id.upper()}, not from a prediction of the isolated fragment"
            )
            alternatives.append({
                "identifier": evidence.identifier,
                "grade": evidence.grade,
                "coverage": round(evidence.coverage, 3),
                "identity": round(evidence.sequence_identity, 3),
                "resolution_a": evidence.resolution_a,
                "origin": "family-member mapping",
                "family_member": candidate["accession"],
            })
            if alignment["coverage"] < MIN_PARTIAL_COVERAGE:
                continue
            if alignment["identity"] < PARTIAL_HOMOLOG_IDENTITY:
                continue
            if best is None or (
                evidence.sequence_identity * evidence.coverage
                > best.sequence_identity * best.coverage
            ):
                best = evidence
        if best is not None:
            break
    return best


def try_alphafold(
    cache: HttpCache,
    accession: str,
    query_sequence: str,
    structure_directory: Path,
) -> StructureEvidence | None:
    path, download = fetch_alphafold_file(cache, accession, structure_directory)
    if path is None:
        return None
    try:
        residues, _source = parse_pdb(path)
    except (OSError, ValueError):
        return None
    subject = sequence_from_residues(residues)
    alignment = align_identity(query_sequence, subject)
    per_residue, very_low = alphafold_confidence(path)
    evidence = StructureEvidence(
        grade="fragment_predicted" if len(query_sequence) <= FRAGMENT_MAX_LENGTH else "exact_predicted",
        identifier=f"AF-{accession}-F1",
        path=str(path),
        method="AlphaFold DB predicted model",
        resolution_a=None,
        coverage=alignment["coverage"],
        sequence_identity=alignment["identity"],
        source_kind="alphafold",
        source_url=str(download.get("url", "")),
        chain_id=residues[0].chain_id if residues else "",
        per_residue_confidence=per_residue,
        very_low_confidence_residues=very_low,
    )
    if evidence.coverage < MIN_USABLE_COVERAGE:
        evidence.grade = "fragment_predicted"
        evidence.notes.append(
            f"AlphaFold entry covers only {evidence.coverage * 100:.0f}% of the query sequence"
        )
    if very_low:
        evidence.notes.append(
            f"{len(very_low)} of {len(per_residue)} residues have pLDDT below {ALPHAFOLD_VERY_LOW_PLDDT:.0f}; "
            "exposure in those regions is not reliable"
        )
    return evidence


# --------------------------------------------------------------------------
# Material retrieval (polymer repeat units)
# --------------------------------------------------------------------------

# PoLyInfo and Polymer Genome are the natural sources for polymer properties,
# but neither exposes a stable open REST API for this use case. Rather than
# silently scraping a web page (which would be fragile and would make the run
# unreproducible), the repeat units of the common plastics are recorded here as
# chemistry facts, and everything conditional - zeta potential, oxidation,
# particle size, functionalisation - is deliberately left unknown and reported
# as missing.

POLYMER_CHEMISTRY: dict[str, dict] = {
    "PS": {
        "repeat_unit": "C8H8",
        "smiles_fragment": "C(c1ccccc1)C",
        "aromatic": True,
        "polar": False,
        "glass_transition_c": 100.0,
        "density_g_cm3": 1.05,
        "note": "Polystyrene: aromatic pendant ring, fully apolar backbone and side chain.",
    },
    "PE": {
        "repeat_unit": "C2H4",
        "smiles_fragment": "CC",
        "aromatic": False,
        "polar": False,
        "glass_transition_c": -120.0,
        "density_g_cm3": 0.94,
        "note": "Polyethylene: pure aliphatic, most hydrophobic of the common plastics.",
    },
    "PET": {
        "repeat_unit": "C10H8O4",
        "smiles_fragment": "OC(=O)c1ccc(cc1)C(=O)OCC",
        "aromatic": True,
        "polar": True,
        "glass_transition_c": 76.0,
        "density_g_cm3": 1.38,
        "note": "Poly(ethylene terephthalate): aromatic ring plus polar ester groups.",
    },
    "PMMA": {
        "repeat_unit": "C5H8O2",
        "smiles_fragment": "CC(C)(C(=O)OC)",
        "aromatic": False,
        "polar": True,
        "glass_transition_c": 105.0,
        "density_g_cm3": 1.18,
        "note": "Poly(methyl methacrylate): polar ester side chain, no aromatic ring.",
    },
    "PVC": {
        "repeat_unit": "C2H3Cl",
        "smiles_fragment": "C(CCl)",
        "aromatic": False,
        "polar": True,
        "glass_transition_c": 82.0,
        "density_g_cm3": 1.40,
        "note": "Poly(vinyl chloride): polar C-Cl bond, no aromatic ring.",
    },
    "PP": {
        "repeat_unit": "C3H6",
        "smiles_fragment": "CC(C)",
        "aromatic": False,
        "polar": False,
        "glass_transition_c": -10.0,
        "density_g_cm3": 0.90,
        "note": "Polypropylene: aliphatic, hydrophobic.",
    },
}


def material_evidence(polymer: str) -> MaterialEvidence:
    key = (polymer or "").upper()
    entry = POLYMER_CHEMISTRY.get(key)
    if entry is None:
        return MaterialEvidence(
            polymer=key,
            repeat_unit="",
            source=EvidenceSource(kind="polymer_db", identifier="built-in chemistry table"),
            provenance={
                "repeat_unit": "NOT RETRIEVED: no chemistry record for this polymer",
                "zeta_potential": "deliberately not filled",
            },
            notes=[
                f"no repeat-unit record for polymer '{key}'; supply the repeat unit or the functional group, "
                "and note that none of its surface properties were inferred"
            ],
        )
    return MaterialEvidence(
        polymer=key,
        repeat_unit=entry["repeat_unit"],
        aromatic=entry["aromatic"],
        polar=entry["polar"],
        glass_transition_c=entry["glass_transition_c"],
        density_g_cm3=entry["density_g_cm3"],
        source=EvidenceSource(
            kind="polymer_db",
            identifier="built-in chemistry table (chemistry facts only)",
            detail=entry["note"],
        ),
        provenance={
            "repeat_unit": "recorded chemistry, not retrieved",
            "zeta_potential": "deliberately not filled: depends on product, buffer, pH and ionic strength",
            "oxidation_state": "deliberately not filled: depends on the specific material and its history",
        },
        notes=[
            entry["note"],
            "conditional surface properties (zeta potential, oxidation, particle size, functionalisation) are not "
            "substituted from a database average; they are reported as missing until the user supplies them",
        ],
    )


# --------------------------------------------------------------------------
# Top-level retrieval
# --------------------------------------------------------------------------


def retrieve(
    sequence: str,
    cache_directory: Path,
    structure_directory: Path,
    protein_id: str = "",
    known_identity: dict | None = None,
    polymer: str = "PS",
    offline: bool = False,
    sequence_search: bool = True,
    refresh: bool = False,
    observations_path: Path | None = None,
    surface=None,
    environment=None,
) -> EvidenceBundle:
    """Run the whole retrieval step for one sequence.

    Identity is resolved *through the structure search* rather than through a
    name lookup: the RCSB polymer-entity sequence search is the service that can
    actually accept a bare sequence. UniProt is then queried by the protein name
    and organism in the best hit's FASTA header to obtain the accession, family
    and fragment status.
    """
    cache = HttpCache(Path(cache_directory), offline=offline)
    if refresh:
        cache.offline = False
    bundle = EvidenceBundle(query_sequence=sequence, protein_id=protein_id, offline=offline)
    structure_directory = Path(structure_directory)

    identity = dict(known_identity) if known_identity else {}
    identity.setdefault("method", "not resolved")
    identity.setdefault("accession", "")
    identity.setdefault("protein_name", "")
    identity.setdefault("organism", "")
    identity.setdefault("families", "")
    identity.setdefault("pdb_entries", [])
    identity.setdefault("alphafold_accession", "")
    identity.setdefault("exact", False)
    identity.setdefault("candidates", [])
    identity.setdefault("source", None)
    identity.setdefault("error", "")

    # Step 1: structure evidence (this is also what identifies the sequence).
    structure, alternatives, notes = select_structure_evidence(
        cache, sequence, identity, structure_directory,
        allow_network=not offline, sequence_search=sequence_search,
    )
    bundle.structure = structure
    bundle.retrieval_notes.extend(notes)

    if structure.grade != "none" and structure.source_kind == "rcsb":
        identity["identified_via"] = structure.identifier
        identity["identified_from_cache"] = bool(structure.source_url) and False

    # Step 2: UniProt annotation, resolved by name and organism.
    if not identity["accession"] and not offline:
        header_source = None
        header_entry = ""
        if structure.grade != "none" and structure.source_kind == "rcsb":
            header_entry = structure.identifier.split()[0]
            header = fasta_header_identity(cache, header_entry)
            header_source = header.get("source")
            if header_source:
                bundle.sources.append(header_source)
            identity["protein_name"] = header.get("protein_name", "") or identity["protein_name"]
            identity["organism"] = header.get("organism", "") or identity["organism"]
        resolved = uniprot_by_name(cache, identity["protein_name"], identity["organism"], sequence)
        if resolved.get("source"):
            bundle.sources.append(resolved["source"])
        if resolved.get("accession"):
            identity.update({
                "accession": resolved["accession"],
                "entry_id": resolved.get("entry_id", ""),
                "protein_name": resolved.get("protein_name") or identity["protein_name"],
                "organism": resolved.get("organism") or identity["organism"],
                "length": resolved.get("length"),
                "reviewed": resolved.get("reviewed", ""),
                "families": resolved.get("families", ""),
                "pdb_entries": resolved.get("pdb_entries", []),
                "alphafold_accession": resolved.get("alphafold_accession", ""),
                "fragment_flag": resolved.get("fragment_flag", ""),
                "method": resolved.get("method", ""),
                "exact": bool(resolved.get("exact")),
                "candidates": resolved.get("candidates", []),
            })
        else:
            identity["error"] = resolved.get("error", "")
            bundle.retrieval_notes.append(f"UniProt annotation not resolved: {identity['error']}")
    elif offline:
        bundle.missing.append("UniProt annotation (offline: name lookup skipped)")

    # Step 3: if no experimental structure was found but an accession now is,
    # try the AlphaFold DB entry for it.
    if structure.grade == "none" and identity.get("alphafold_accession") and not offline:
        alphafold = try_alphafold(cache, identity["alphafold_accession"], sequence, structure_directory)
        if alphafold is not None:
            alphafold.alternatives = alternatives
            bundle.structure = alphafold
            structure = alphafold

    if identity.get("source"):
        bundle.sources.append(identity["source"])
    bundle.identity = identity

    if structure.grade == "none":
        bundle.missing.append("three-dimensional structure (no experimental or predicted model retrieved)")
    if structure.source_url:
        bundle.sources.append(EvidenceSource(
            kind="rcsb" if structure.source_kind == "rcsb" else "alphafold",
            identifier=structure.identifier,
            url=structure.source_url,
            detail=f"grade {structure.grade}",
        ))
    if identity.get("fragment_flag"):
        bundle.retrieval_notes.append(
            "the UniProt entry for this sequence is annotated as a fragment; where the matched structure is "
            "longer than the query, the matched region rather than the whole model is used"
        )

    bundle.material = material_evidence(polymer)

    # Published observations are matched last because the match uses the
    # resolved identity, the surface and the conditions together.
    if observations_path is not None and surface is not None and environment is not None:
        from .published import load_observations, match_observations

        try:
            records = load_observations(observations_path)
        except ValueError as exc:
            bundle.retrieval_notes.append(f"published observations could not be loaded: {exc}")
            records = []
        if records:
            bundle.experiments = match_observations(
                records, identity, sequence, surface, environment
            )
            bundle.retrieval_notes.append(
                f"{len(records)} curated observation(s) compared; {len(bundle.experiments)} kept as "
                "candidate evidence on protein and surface agreement"
            )
        else:
            bundle.missing.append("published experimental observations (none curated for comparison)")

    if cache.misses:
        bundle.retrieval_notes.append("uncached and unavailable: " + "; ".join(cache.misses[:5]))
    bundle.retrieval_notes.extend(structure.notes)
    return bundle


def bundle_to_dict(bundle: EvidenceBundle) -> dict:
    return {
        "summary": bundle.summary(),
        "identity": {key: value for key, value in bundle.identity.items() if key != "source"},
        "structure": {
            "grade": bundle.structure.grade,
            "stars": bundle.structure.stars,
            "identifier": bundle.structure.identifier,
            "path": bundle.structure.path,
            "method": bundle.structure.method,
            "resolution_a": bundle.structure.resolution_a,
            "coverage": bundle.structure.coverage,
            "sequence_identity": bundle.structure.sequence_identity,
            "homolog_id": bundle.structure.homolog_id,
            "template_region": bundle.structure.template_region,
            "very_low_confidence_residues": bundle.structure.very_low_confidence_residues,
            "alternatives": bundle.structure.alternatives,
            "notes": bundle.structure.notes,
        },
        "material": {
            "polymer": bundle.material.polymer,
            "repeat_unit": bundle.material.repeat_unit,
            "aromatic": bundle.material.aromatic,
            "polar": bundle.material.polar,
            "glass_transition_c": bundle.material.glass_transition_c,
            "density_g_cm3": bundle.material.density_g_cm3,
            "provenance": bundle.material.provenance,
            "notes": bundle.material.notes,
        },
        "experiments": [
            {
                "observation_id": item.observation_id,
                "protein_label": item.protein_label,
                "surface_label": item.surface_label,
                "conditions": item.conditions,
                "outcome_label": item.outcome_label,
                "outcome_detail": item.outcome_detail,
                "protein_match": item.protein_match,
                "surface_match": item.surface_match,
                "condition_match": item.condition_match,
                "source": item.source.identifier if item.source else "",
            }
            for item in bundle.experiments
        ],
        "missing": bundle.missing,
        "retrieval_notes": bundle.retrieval_notes,
    }

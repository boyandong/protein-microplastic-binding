"""Resolve BAD 2.0 records to protein identity, sequence and structure evidence.

**Correction of an earlier, wrong model.** A previous version of this module
treated the PDB chain as "the experimental construct that the adsorption
measurement used" and fed it to the model. That inference was not supported. BAD 2.0
associates a PDB entry with each protein so that structural descriptors can be
computed; it does not claim that a 1985 adsorption experiment used the
crystallographic construct deposited decades later. The two are different things.

The corrected model separates five concepts that were previously conflated:

============================  ====================================================
concept                       what it actually means here
============================  ====================================================
``adsorbate_identity``        the protein the paper says it measured
``canonical_sequence``        the reference sequence for that protein (UniProt)
``reference_structure``       the PDB entry BAD supplies, used for structure evidence
``structure_coverage``        how much of the canonical sequence that structure covers
``actual_construct``          the construct the experiment used, **only** when the
                              source states one
============================  ====================================================

Consequences, which are the point of the correction:

* the **sequence branch is fed the canonical sequence** and is not gated by
  structure coverage. A protein whose reference structure covers 28% of it still
  has a perfectly good full sequence, and a sequence representation can use it;
* the **structure branch** is the only thing that structure coverage limits;
* a PDB chain is recorded as evidence about a *structure*, never as the identity of
  the adsorbate;
* refusing a record because its PDB entity is a fragment was a category error -
  that is a statement about structure evidence, not about which protein was
  measured. Records are no longer refused for that reason.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .netio import HttpCache, quote
from .protein_retrieval import local_align

SIFTS_SEGMENTS = "https://www.ebi.ac.uk/pdbe/api/mappings/uniprot_segments/{entry}"
RCSB_ENTITY = "https://data.rcsb.org/rest/v1/core/polymer_entity/{entry}/{entity}"
RCSB_ENTRY = "https://data.rcsb.org/rest/v1/core/entry/{entry}"
UNIPROT_ENTRY = "https://rest.uniprot.org/uniprotkb/{accession}.json"
UNIPROT_SEARCH = "https://rest.uniprot.org/uniprotkb/search"

# The sequence branch consumes the canonical sequence. A reference structure that
# covers only part of the protein does not reduce confidence in the *identity*.
SEQUENCE_POLICY = "canonical_sequence"

# Below this coverage the structure branch is unavailable for that record. This
# gates structure evidence only, and is reported rather than used to drop rows.
MIN_COVERAGE_FOR_STRUCTURE_BRANCH = 0.50
# The shortest chain that can be called a protein rather than a peptide. Used only
# to flag records, never to silently discard them.
MIN_PROTEIN_LENGTH = 40


@dataclass
class ResolvedSequence:
    """Identity, sequence and structure evidence for one BAD record's protein."""

    pdb_id: str
    adsorbate_identity: str = ""            # the protein name the paper reports
    identity_method: str = ""               # how the canonical sequence was obtained
    canonical_sequence: str = ""
    uniprot_accession: str = ""
    actual_construct: str = ""              # only if the source states one
    actual_construct_source: str = ""

    # Reference-structure evidence, which is NOT the adsorbate identity.
    entity_id: str = ""
    chain_id: str = ""
    reference_structure_sequence: str = ""
    unp_start: int | None = None
    unp_end: int | None = None
    structure_coverage: float | None = None
    identity_to_canonical: float | None = None
    reference_mutation_count: int | None = None
    n_chains_in_entry: int | None = None
    has_ligands: bool | None = None
    resolution_a: float | None = None
    method: str = ""
    source: str = ""
    notes: list[str] = field(default_factory=list)

    warnings: list[str] = field(default_factory=list)

    @property
    def model_sequence(self) -> str:
        """The sequence the sequence branch consumes: canonical, per policy."""
        if SEQUENCE_POLICY == "canonical_sequence":
            return self.canonical_sequence or self.actual_construct
        return self.actual_construct or self.canonical_sequence

    @property
    def structure_branch_available(self) -> bool:
        """Whether the reference structure covers enough to compute exposure."""
        if not self.reference_structure_sequence:
            return False
        if self.structure_coverage is None:
            return True
        return self.structure_coverage >= MIN_COVERAGE_FOR_STRUCTURE_BRANCH

    @property
    def is_fragmentary_reference(self) -> bool:
        return self.structure_coverage is not None and self.structure_coverage < 1.0

    def as_dict(self) -> dict:
        return {
            "pdb_id": self.pdb_id,
            "adsorbate_identity": self.adsorbate_identity,
            "identity_method": self.identity_method,
            "sequence_policy": SEQUENCE_POLICY,
            "canonical_sequence": self.canonical_sequence,
            "uniprot_accession": self.uniprot_accession,
            "actual_construct": self.actual_construct,
            "actual_construct_source": self.actual_construct_source,
            "reference_structure": {
                "pdb_id": self.pdb_id,
                "entity_id": self.entity_id,
                "chain_id": self.chain_id,
                "sequence": self.reference_structure_sequence,
                "unp_start": self.unp_start,
                "unp_end": self.unp_end,
                "coverage_of_canonical": self.structure_coverage,
                "identity_to_canonical": self.identity_to_canonical,
                "mutation_count": self.reference_mutation_count,
                "n_chains_in_entry": self.n_chains_in_entry,
                "has_ligands": self.has_ligands,
                "resolution_a": self.resolution_a,
                "method": self.method,
                "source": self.source,
            },
            "structure_branch_available": self.structure_branch_available,
            "notes": self.notes,
            "warnings": self.warnings,
        }


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _entity_sequence(cache: HttpCache, entry: str, entity: str) -> str:
    payload = cache.get(RCSB_ENTITY.format(entry=entry.upper(), entity=entity))
    if not payload.available:
        return ""
    try:
        data = json.loads(payload.text)
    except json.JSONDecodeError:
        return ""
    block = data.get("entity_poly") or {}
    sequence = block.get("pdbx_seq_one_letter_code_can") or block.get("pdbx_seq_one_letter_code", "")
    return "".join(character for character in str(sequence).upper() if character.isalpha())


def _entry_metadata(cache: HttpCache, entry: str) -> dict:
    payload = cache.get(RCSB_ENTRY.format(entry=entry.upper()))
    if not payload.available:
        return {}
    try:
        data = json.loads(payload.text)
    except json.JSONDecodeError:
        return {}
    info = data.get("rcsb_entry_info") or {}
    return {
        "method": (data.get("exptl") or [{}])[0].get("method", ""),
        "resolution_a": (info.get("resolution_combined") or [None])[0],
        "n_chains": info.get("deposited_polymer_entity_instance_count"),
        "nonpolymer_count": info.get("nonpolymer_entity_count", 0),
    }


def _sifts(cache: HttpCache, entry: str) -> list[dict]:
    payload = cache.get(SIFTS_SEGMENTS.format(entry=entry.lower()))
    if not payload.available:
        return []
    try:
        data = json.loads(payload.text)
    except json.JSONDecodeError:
        return []
    uniprot = ((data.get(entry.lower()) or {}).get("UniProt")) or {}
    mappings = []
    for accession, block in uniprot.items():
        for mapping in block.get("mappings", []) or []:
            mappings.append({
                "accession": accession,
                "entity_id": str(mapping.get("entity_id", "")),
                "chain_id": mapping.get("chain_id", ""),
                "unp_start": mapping.get("unp_start"),
                "unp_end": mapping.get("unp_end"),
            })
    return mappings


def _canonical(cache: HttpCache, accession: str) -> str:
    payload = cache.get(UNIPROT_ENTRY.format(accession=quote(accession)))
    if not payload.available:
        return ""
    try:
        data = json.loads(payload.text)
    except json.JSONDecodeError:
        return ""
    return ((data.get("sequence") or {}).get("value") or "").upper()


def _canonical_by_name(cache: HttpCache, name: str, organism: str = "") -> tuple[str, str, str]:
    """Fall back to a UniProt name search when no structure mapping exists.

    Returns (accession, canonical_sequence, method). This is what lets proteins
    without a usable PDB mapping still receive a real sequence, instead of being
    dropped or represented by a fragment.
    """
    cleaned = (name or "").strip()
    if not cleaned:
        return "", "", ""
    query = f'(protein_name:"{cleaned}")'
    if organism:
        query = f'({query} AND organism_name:"{organism}")'
    url = (f"{UNIPROT_SEARCH}?query={quote(query)}"
           f"&fields={quote('accession,id,protein_name,organism_name,length,sequence')}&format=tsv&size=5")
    response = cache.get(url, accept="text/plain")
    if not response.available:
        return "", "", ""
    lines = [line for line in response.text.splitlines() if line.strip()]
    if len(lines) < 2:
        return "", "", ""
    header = lines[0].split("\t")
    try:
        index_accession = header.index("Entry")
        index_sequence = header.index("Sequence")
    except ValueError:
        return "", "", ""
    for line in lines[1:]:
        values = line.split("\t")
        if len(values) <= max(index_accession, index_sequence):
            continue
        accession = values[index_accession].strip()
        sequence = values[index_sequence].strip().upper()
        if accession and sequence:
            return accession, sequence, "UniProt name search"
    return "", "", ""


def _count_mismatches(reference: str, canonical: str, start: int | None, end: int | None) -> int | None:
    if not reference or not canonical or start is None or end is None:
        return None
    if not (1 <= start <= end <= len(canonical)):
        return None
    span = canonical[start - 1:end]
    if len(span) == len(reference):
        return sum(1 for a, b in zip(reference, span, strict=True) if a != b)
    alignment = local_align(reference, span)
    return max(0, len(reference) - int(alignment["matches"]))


# --------------------------------------------------------------------------
# Resolution
# --------------------------------------------------------------------------


def resolve_entry(cache: HttpCache, pdb_id: str, reported_name: str = "") -> ResolvedSequence | None:
    """Resolve one BAD record's protein to identity, sequence and structure evidence.

    Returns None only when no sequence of any kind could be established, which is a
    genuine identity failure. A fragmentary reference structure does **not** cause a
    refusal; it only disables the structure branch for that record.
    """
    entry = (pdb_id or "").strip().upper()
    resolved = ResolvedSequence(pdb_id=entry, adsorbate_identity=(reported_name or "").strip())
    if not entry and not resolved.adsorbate_identity:
        return None

    if entry:
        metadata = _entry_metadata(cache, entry)
        resolved.method = metadata.get("method", "")
        resolved.resolution_a = metadata.get("resolution_a")
        resolved.n_chains_in_entry = metadata.get("n_chains")
        resolved.has_ligands = bool(metadata.get("nonpolymer_count"))

        mappings = _sifts(cache, entry)
        if mappings:
            accessions = sorted({m["accession"] for m in mappings})
            chosen = mappings[0]
            resolved.uniprot_accession = chosen["accession"]
            resolved.entity_id = chosen["entity_id"]
            resolved.chain_id = chosen["chain_id"]
            resolved.unp_start = chosen["unp_start"]
            resolved.unp_end = chosen["unp_end"]
            if len(accessions) > 1:
                resolved.notes.append(
                    f"the reference structure maps to {len(accessions)} UniProt accessions "
                    f"({', '.join(accessions)}); one was used for the canonical sequence and the rest are "
                    "recorded here. This is a property of the STRUCTURE, not of the adsorbate."
                )
            resolved.reference_structure_sequence = _entity_sequence(cache, entry, resolved.entity_id or "1")
            resolved.canonical_sequence = _canonical(cache, resolved.uniprot_accession)
            resolved.identity_method = "SIFTS mapping from the reference structure"
            resolved.reference_mutation_count = _count_mismatches(
                resolved.reference_structure_sequence, resolved.canonical_sequence,
                resolved.unp_start, resolved.unp_end,
            )
            if resolved.canonical_sequence and resolved.unp_start and resolved.unp_end:
                resolved.structure_coverage = min(
                    1.0,
                    (resolved.unp_end - resolved.unp_start + 1) / len(resolved.canonical_sequence),
                )
            if resolved.reference_structure_sequence and resolved.canonical_sequence:
                span = resolved.canonical_sequence[
                    (resolved.unp_start or 1) - 1: resolved.unp_end or len(resolved.canonical_sequence)
                ]
                alignment = local_align(
                    resolved.reference_structure_sequence, span or resolved.canonical_sequence
                )
                resolved.identity_to_canonical = alignment["identity"]
            resolved.source = "SIFTS mapping + RCSB polymer entity + UniProt canonical"
        else:
            resolved.reference_structure_sequence = _entity_sequence(cache, entry, "1")
            resolved.entity_id = "1"
            resolved.source = "RCSB polymer entity only (no SIFTS mapping)"
            resolved.notes.append(
                "no UniProt mapping exists for this reference structure, so the structure cannot be linked to "
                "a reference protein by mapping"
            )

    # Identity fallback: if no canonical sequence came from the structure, resolve
    # it from the protein name the paper reported. This is what recovers records
    # whose reference structure is fragmentary or unmapped.
    if not resolved.canonical_sequence and resolved.adsorbate_identity:
        accession, sequence, method = _canonical_by_name(cache, resolved.adsorbate_identity)
        if sequence:
            resolved.uniprot_accession = resolved.uniprot_accession or accession
            resolved.canonical_sequence = sequence
            resolved.identity_method = f"{method} using the protein name reported by the source"
            resolved.notes.append(
                "the canonical sequence was established from the reported protein NAME, not from the "
                "reference structure; the structure remains available as separate evidence"
            )

    if not resolved.model_sequence:
        return None

    if len(resolved.model_sequence) < MIN_PROTEIN_LENGTH:
        resolved.warnings.append(
            f"the resolved sequence is {len(resolved.model_sequence)} residues, below the "
            f"{MIN_PROTEIN_LENGTH}-residue threshold for a protein; this record may be a peptide study"
        )
    if resolved.structure_coverage is not None and resolved.structure_coverage < MIN_COVERAGE_FOR_STRUCTURE_BRANCH:
        resolved.warnings.append(
            f"the reference structure covers only {resolved.structure_coverage * 100:.0f}% of the canonical "
            "sequence, so the STRUCTURE branch is unavailable for this record; the sequence branch is not "
            "affected because the canonical sequence is complete"
        )
    if resolved.actual_construct:
        resolved.notes.append(
            "an experimental construct is recorded because the source states one; it is kept separate from "
            "the canonical sequence"
        )
    return resolved


def resolve_many(cache_directory: str | Path,
                 entries: list[tuple[str, str]]) -> dict[str, dict]:
    """Resolve BAD records, keyed by BOTH the reference structure and the reported name.

    Earlier versions keyed some results by name and others by PDB id, so a lookup
    by PDB id could miss an entry that had in fact resolved. Every result is now
    registered under every key the caller might use, and entries that failed are
    carried through with an explicit ``error`` rather than omitted.
    """
    cache = HttpCache(Path(cache_directory))
    resolved: dict[str, dict] = {}
    pdb_attempts: dict[str, dict] = {}
    name_attempts: dict[str, dict] = {}

    unique: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for pdb_id, reported_name in entries:
        key = ((pdb_id or "").strip().upper(), (reported_name or "").strip())
        if key not in seen:
            seen.add(key)
            unique.append(key)

    for pdb_id, reported_name in unique:
        item: dict | None = None
        error = ""
        if pdb_id:
            try:
                entry = resolve_entry(cache, pdb_id, reported_name)
            except Exception as exc:  # noqa: BLE001
                entry, error = None, f"{type(exc).__name__}: {exc}"
            if entry is not None:
                item = entry.as_dict()
            pdb_attempts[pdb_id] = item or {}
        if item is None and reported_name and reported_name not in name_attempts:
            # No usable reference structure, so try to establish the identity from
            # the protein name alone. This is a weaker route and is labelled as such.
            try:
                entry = resolve_entry(cache, "", reported_name)
            except Exception as exc:  # noqa: BLE001
                entry, error = None, f"{type(exc).__name__}: {exc}"
            item = entry.as_dict() if entry is not None else None
            name_attempts[reported_name] = item or {}
        if item is None:
            item = {
                "pdb_id": pdb_id,
                "adsorbate_identity": reported_name,
                "canonical_sequence": "",
                "error": error or "no sequence could be established from the reference structure or the name",
            }
        if pdb_id:
            resolved[pdb_id] = item
        if reported_name:
            resolved.setdefault(reported_name, item)
    return resolved


def summarise(resolved: dict[str, dict]) -> dict:
    ok = {k: v for k, v in resolved.items() if v.get("canonical_sequence")}
    from_structure = [v for v in ok.values()
                      if "SIFTS" in (v.get("identity_method") or "")]
    from_name = [v for v in ok.values() if "name search" in (v.get("identity_method") or "")]
    structures_available = [v for v in ok.values() if v.get("structure_branch_available")]
    fragmentary = [v for v in ok.values()
                   if (v.get("reference_structure") or {}).get("coverage_of_canonical") is not None
                   and v["reference_structure"]["coverage_of_canonical"] < 1.0]
    return {
        "records_requested": len(resolved),
        "identities_resolved": len(ok),
        "canonical_from_reference_structure": len(from_structure),
        "canonical_from_reported_name": len(from_name),
        "structure_branch_available": len(structures_available),
        "fragmentary_reference_structures": len(fragmentary),
        "sequence_policy": SEQUENCE_POLICY,
        "note": (
            "identity and structure evidence are now separate. The sequence branch consumes the canonical "
            "sequence and is not gated by structure coverage; only the structure branch is. A PDB chain is "
            "never treated as the adsorbate itself."
        ),
    }

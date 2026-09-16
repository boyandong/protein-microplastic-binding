"""Resolve BAD 2.0 records to sequences without losing which sequence is which.

The BAD 2.0 table identifies proteins by PDB entry, not by sequence. A PDB entry
is not one protein: it may contain several chains, a truncated construct, point
mutations, missing residues, ligands and complexes. Simply reading the chain out of
the coordinate file would silently substitute a construct for a protein, or a
complex partner for the protein that was actually measured.

So for every entry this module records, separately:

* the **experimental construct sequence** - what was in the crystal, from RCSB's
  polymer entity, which is what a wet-lab adsorption measurement would have used;
* the **UniProt canonical sequence** - the reference protein;
* the **SIFTS mapping** - which residues of the canonical sequence the construct
  covers, and the identity over that span;
* which one the model is fed, stated explicitly.

This mirrors how the project already treats fragments: use what the experiment
actually used, and never quietly promote a construct to a canonical protein.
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

# Which sequence a record's feature vector is built from. Stated once, used
# everywhere, so it can never be ambiguous in an output.
SEQUENCE_POLICY = "construct_sequence"

# A deposited entity can be a short fragment of the protein that was actually
# studied: 1CHO in BAD 2.0 maps to a 13-residue peptide at 5% coverage of its
# UniProt entry. Embedding that and calling it "the protein" would be wrong, so a
# record whose sequence covers less than this fraction of the reference protein is
# refused rather than silently represented by a fragment.
MIN_CANONICAL_COVERAGE = 0.50
# A construct shorter than this many residues is treated as a peptide, not a
# protein, and is refused for the whole-protein task.
MIN_PROTEIN_LENGTH = 40


@dataclass
class ResolvedSequence:
    pdb_id: str
    entity_id: str = ""
    chain_id: str = ""
    construct_sequence: str = ""
    uniprot_accession: str = ""
    canonical_sequence: str = ""
    unp_start: int | None = None
    unp_end: int | None = None
    identity_to_canonical: float | None = None
    coverage_of_canonical: float | None = None
    mutation_count: int | None = None
    n_chains_in_entry: int | None = None
    has_ligands: bool | None = None
    resolution_a: float | None = None
    method: str = ""
    source: str = ""
    notes: list[str] = field(default_factory=list)

    @property
    def model_sequence(self) -> str:
        """The sequence actually fed to the model, per SEQUENCE_POLICY."""
        if SEQUENCE_POLICY == "construct_sequence":
            return self.construct_sequence or self.canonical_sequence
        return self.canonical_sequence or self.construct_sequence

    @property
    def is_construct(self) -> bool:
        """True when the model sequence is a construct, not the canonical protein."""
        return bool(self.construct_sequence and self.canonical_sequence
                    and self.construct_sequence != self.canonical_sequence)

    def as_dict(self) -> dict:
        return {
            "pdb_id": self.pdb_id,
            "entity_id": self.entity_id,
            "chain_id": self.chain_id,
            "model_sequence_source": SEQUENCE_POLICY,
            "construct_sequence": self.construct_sequence,
            "uniprot_accession": self.uniprot_accession,
            "canonical_sequence": self.canonical_sequence,
            "unp_start": self.unp_start,
            "unp_end": self.unp_end,
            "identity_to_canonical": self.identity_to_canonical,
            "coverage_of_canonical": self.coverage_of_canonical,
            "mutation_count": self.mutation_count,
            "n_chains_in_entry": self.n_chains_in_entry,
            "has_ligands": self.has_ligands,
            "resolution_a": self.resolution_a,
            "method": self.method,
            "notes": self.notes,
        }


def _entity_sequence(cache: HttpCache, entry: str, entity: str) -> str:
    payload = cache.get(RCSB_ENTITY.format(entry=entry.upper(), entity=entity))
    if not payload.available:
        return ""
    try:
        data = json.loads(payload.text)
    except json.JSONDecodeError:
        return ""
    sequence = (data.get("entity_poly") or {}).get("pdbx_seq_one_letter_code_can", "")
    if not sequence:
        sequence = (data.get("entity_poly") or {}).get("pdbx_seq_one_letter_code", "")
    return "".join(character for character in sequence.upper() if character.isalpha())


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
    entry_data = data.get(entry.lower()) or {}
    uniprot = entry_data.get("UniProt") or {}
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


def _count_mutations(construct: str, canonical: str, start: int | None, end: int | None) -> int | None:
    """Mismatches between a construct and the canonical span it maps onto."""
    if not construct or not canonical or start is None or end is None:
        return None
    if not (1 <= start <= end <= len(canonical)):
        return None
    span = canonical[start - 1:end]
    if len(span) != len(construct):
        # Length disagreement means gaps or a numbering offset; alignment is the
        # only honest way to compare, so count mismatches over the alignment.
        alignment = local_align(construct, span)
        matched = int(alignment["matches"])
        return max(0, len(construct) - matched)
    return sum(1 for a, b in zip(construct, span, strict=True) if a != b)


def resolve_entry(cache: HttpCache, pdb_id: str) -> ResolvedSequence | None:
    """Resolve one PDB entry to construct and canonical sequences."""
    entry = (pdb_id or "").strip().upper()
    if not entry:
        return None
    resolved = ResolvedSequence(pdb_id=entry)
    metadata = _entry_metadata(cache, entry)
    resolved.method = metadata.get("method", "")
    resolved.resolution_a = metadata.get("resolution_a")
    resolved.n_chains_in_entry = metadata.get("n_chains")
    resolved.has_ligands = bool(metadata.get("nonpolymer_count"))

    mappings = _sifts(cache, entry)
    if mappings:
        # Prefer the mapping whose entity has polymer sequence data; when several
        # chains map to different accessions (a complex), take the first and say
        # so rather than silently averaging them.
        chosen = mappings[0]
        resolved.uniprot_accession = chosen["accession"]
        resolved.entity_id = chosen["entity_id"]
        resolved.chain_id = chosen["chain_id"]
        resolved.unp_start = chosen["unp_start"]
        resolved.unp_end = chosen["unp_end"]
        if len({m["accession"] for m in mappings}) > 1:
            resolved.notes.append(
                f"entry maps to {len({m['accession'] for m in mappings})} UniProt accessions "
                "(a complex); the first mapping was used and the others are recorded here: "
                + ", ".join(sorted({m["accession"] for m in mappings}))
            )
        resolved.construct_sequence = _entity_sequence(cache, entry, resolved.entity_id or "1")
        resolved.canonical_sequence = _canonical(cache, resolved.uniprot_accession)
        resolved.mutation_count = _count_mutations(
            resolved.construct_sequence, resolved.canonical_sequence,
            resolved.unp_start, resolved.unp_end,
        )
        if resolved.canonical_sequence and resolved.unp_start and resolved.unp_end:
            resolved.coverage_of_canonical = (
                (resolved.unp_end - resolved.unp_start + 1) / len(resolved.canonical_sequence)
            )
        if resolved.construct_sequence and resolved.canonical_sequence and resolved.unp_start:
            span = resolved.canonical_sequence[resolved.unp_start - 1:(resolved.unp_end or resolved.unp_start)]
            alignment = local_align(resolved.construct_sequence, span or resolved.canonical_sequence)
            resolved.identity_to_canonical = alignment["identity"]
        resolved.source = "SIFTS mapping + RCSB polymer entity + UniProt canonical"
    else:
        # No SIFTS mapping: fall back to the deposited construct alone, and label
        # it as unverified rather than pretending it is a reference protein.
        resolved.construct_sequence = _entity_sequence(cache, entry, "1")
        resolved.entity_id = "1"
        resolved.source = "RCSB polymer entity only (no SIFTS mapping)"
        resolved.notes.append(
            "no UniProt mapping exists for this entry, so only the deposited construct sequence is "
            "available and it is not linked to a reference protein"
        )

    if not resolved.model_sequence:
        return None
    if resolved.is_construct:
        resolved.notes.append(
            "the model is fed the experimental construct, which differs from the UniProt canonical "
            "sequence; this is recorded rather than silently substituted"
        )

    # Refuse rather than misrepresent. A fragment or a very short entity is not
    # the protein that was measured.
    sequence = resolved.model_sequence
    if len(sequence) < MIN_PROTEIN_LENGTH:
        resolved.notes.append(
            f"REFUSED: the resolved sequence is {len(sequence)} residues, below the {MIN_PROTEIN_LENGTH}-"
            "residue minimum for the whole-protein task; this deposited entity is a peptide, not the protein"
        )
        return None
    if resolved.coverage_of_canonical is not None and resolved.coverage_of_canonical < MIN_CANONICAL_COVERAGE:
        resolved.notes.append(
            f"REFUSED: the construct covers only {resolved.coverage_of_canonical * 100:.0f}% of the UniProt "
            f"canonical sequence, below the {MIN_CANONICAL_COVERAGE * 100:.0f}% minimum; embedding a fragment "
            "and calling it the protein would misrepresent the record"
        )
        return None
    return resolved


def resolve_many(cache_directory: str | Path, pdb_ids: list[str]) -> dict[str, dict]:
    """Resolve every entry, with the HTTP cache making reruns free."""
    cache = HttpCache(Path(cache_directory))
    resolved: dict[str, dict] = {}
    for pdb_id in sorted({(p or "").strip().upper() for p in pdb_ids if p}):
        try:
            item = resolve_entry(cache, pdb_id)
        except Exception as exc:  # noqa: BLE001 - a resolution failure is a reported gap
            resolved[pdb_id] = {"pdb_id": pdb_id, "error": f"{type(exc).__name__}: {exc}"}
            continue
        resolved[pdb_id] = item.as_dict() if item else {"pdb_id": pdb_id, "error": "unresolved"}
    return resolved


def summarise(resolved: dict[str, dict]) -> dict:
    ok = {k: v for k, v in resolved.items() if v.get("model_sequence_source") or v.get("construct_sequence")}
    with_mapping = [v for v in ok.values() if v.get("uniprot_accession")]
    constructs = [v for v in ok.values() if v.get("construct_sequence") and v.get("canonical_sequence")
                  and v["construct_sequence"] != v["canonical_sequence"]]
    multi_chain = [v for v in ok.values() if v.get("n_chains_in_entry") and v["n_chains_in_entry"] > 1]
    return {
        "entries_requested": len(resolved),
        "entries_resolved": len(ok),
        "entries_with_uniprot_mapping": len(with_mapping),
        "entries_where_construct_differs_from_canonical": len(constructs),
        "entries_with_multiple_chains": len(multi_chain),
        "sequence_policy": SEQUENCE_POLICY,
        "note": (
            "the model sequence is the experimental construct when one is deposited, because that is what an "
            "adsorption measurement would have used; the canonical sequence and the SIFTS span are kept so the "
            "difference is always visible"
        ),
    }

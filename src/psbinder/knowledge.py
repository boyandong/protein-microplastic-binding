"""Knowledge Retrieval Layer: facts about what a protein *is*.

This layer exists to stop the project from estimating things that are already
known. The current code infers things it could look up:

* six cysteines do not imply three disulfides - UniProt records the actual
  disulfide bonds;
* a precursor sequence is not the mature protein - UniProt records the signal
  peptide and the chain boundaries;
* monomer versus tetramer changes size, accessible surface and bridging
  behaviour - UniProt records the oligomeric state when it is known;
* domains, PTMs and known stability are recorded too.

**Scope rule, enforced in code.** This layer returns *descriptive* knowledge: what
the protein is. It never returns an adsorption outcome. Outcome knowledge lives in
:mod:`psbinder.outcomestore`, behind a firewall, and the two are separate modules on
purpose so that a query-time mistake cannot leak a label into a prediction.

Resolution order follows the project's standing rule: retrieve, then infer, then
predict. A fact that came from a database is labelled ``retrieved``; a fact the
project computed itself is labelled ``inferred``; anything absent is ``unknown``
and is never silently replaced by a guess.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .netio import HttpCache, quote

UNIPROT_ENTRY = "https://rest.uniprot.org/uniprotkb/{accession}.json"

# Feature types UniProt uses that matter to this project.
RELEVANT_FEATURES = (
    "Signal", "Transit", "Chain", "Peptide", "Propeptide",
    "Disulfide bond", "Domain", "Repeat", "Region", "Active site",
    "Glycosylation", "Lipidation", "Modified residue", "Cross-link",
)

# Keyword tokens that indicate a known oligomeric state.
OLIGOMER_TOKENS = {
    "monomer": "monomer", "homodimer": "homodimer", "heterodimer": "heterodimer",
    "homotrimer": "homotrimer", "homotetramer": "homotetramer",
    "heterotetramer": "heterotetramer", "homooligomer": "homooligomer",
    "heterooligomer": "heterooligomer", "dimer": "dimer", "trimer": "trimer",
    "tetramer": "tetramer", "hexamer": "hexamer", "polymer": "polymer",
}


@dataclass
class KnowledgeFact:
    """One retrieved or inferred fact, with where it came from."""

    name: str
    value: object
    provenance: str = "retrieved"     # retrieved | inferred | unknown
    source: str = ""
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "name": self.name, "value": self.value, "provenance": self.provenance,
            "source": self.source, "notes": self.notes,
        }


@dataclass
class ProteinKnowledge:
    """Everything the knowledge layer knows about one protein."""

    query: str = ""
    accession: str = ""
    protein_name: str = ""
    organism: str = ""
    reviewed: bool = False
    sequence: str = ""
    sequence_length: int = 0
    is_fragment: bool | None = None
    mature_chain: dict | None = None
    signal_peptide: dict | None = None
    disulfide_bonds: list[dict] = field(default_factory=list)
    domains: list[dict] = field(default_factory=list)
    regions: list[dict] = field(default_factory=list)
    ptms: list[dict] = field(default_factory=list)
    oligomeric_state: str = ""
    oligomeric_state_text: str = ""
    subcellular_location: list[str] = field(default_factory=list)
    families: str = ""
    molecular_weight_da: int | None = None
    pdb_entries: list[str] = field(default_factory=list)
    alphafold_available: bool = False
    facts: list[KnowledgeFact] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    unavailable: list[str] = field(default_factory=list)

    @property
    def has_knowledge(self) -> bool:
        return bool(self.accession)

    def fact(self, name: str) -> KnowledgeFact | None:
        for item in self.facts:
            if item.name == name:
                return item
        return None

    def as_dict(self) -> dict:
        return {
            "query": self.query,
            "accession": self.accession,
            "protein_name": self.protein_name,
            "organism": self.organism,
            "reviewed": self.reviewed,
            "sequence_length": self.sequence_length,
            "is_fragment": self.is_fragment,
            "mature_chain": self.mature_chain,
            "signal_peptide": self.signal_peptide,
            "n_disulfide_bonds": len(self.disulfide_bonds),
            "disulfide_bonds": self.disulfide_bonds,
            "domains": self.domains,
            "regions": self.regions,
            "ptms": self.ptms,
            "oligomeric_state": self.oligomeric_state,
            "oligomeric_state_text": self.oligomeric_state_text,
            "subcellular_location": self.subcellular_location,
            "families": self.families,
            "molecular_weight_da": self.molecular_weight_da,
            "pdb_entries": self.pdb_entries[:20],
            "n_pdb_entries": len(self.pdb_entries),
            "alphafold_available": self.alphafold_available,
            "facts": [item.as_dict() for item in self.facts],
            "sources": self.sources,
            "unavailable": self.unavailable,
        }


def _feature_spans(payload: dict, feature_type: str) -> list[dict]:
    spans = []
    for feature in payload.get("features", []) or []:
        if feature.get("featureType") != feature_type:
            continue
        start = (feature.get("location") or {}).get("start") or {}
        end = (feature.get("location") or {}).get("end") or {}
        spans.append({
            "description": feature.get("description", ""),
            "start": start.get("value"),
            "end": end.get("value"),
        })
    return spans


def _oligomer(payload: dict) -> tuple[str, str]:
    """Extract a normalised oligomeric state and the text it came from."""
    for comment in payload.get("comments", []) or []:
        if comment.get("commentType") != "SUBUNIT":
            continue
        texts = comment.get("texts") or []
        text = texts[0].get("value", "") if texts else ""
        lowered = text.lower()
        for token, normalised in OLIGOMER_TOKENS.items():
            if token in lowered:
                return normalised, text[:300]
        return "unspecified", text[:300]
    return "", ""


def fetch_knowledge(
    cache: HttpCache,
    accession: str = "",
    sequence: str = "",
    protein_name: str = "",
    organism: str = "",
) -> ProteinKnowledge:
    """Retrieve descriptive knowledge for one protein.

    ``sequence`` and ``protein_name`` are used only to *find* the accession when it
    is not supplied. No outcome is ever retrieved here.
    """
    knowledge = ProteinKnowledge(query=accession or protein_name or sequence[:40])

    if not accession:
        from .protein_retrieval import uniprot_by_name

        resolved = uniprot_by_name(cache, protein_name, organism, sequence)
        accession = resolved.get("accession", "")
        if accession:
            knowledge.sources.append("UniProt name search")
        else:
            knowledge.unavailable.append(
                "no UniProt accession could be established, so no descriptive knowledge is available"
            )
            return knowledge

    url = UNIPROT_ENTRY.format(accession=quote(accession))
    response = cache.get(url)
    if not response.available:
        knowledge.unavailable.append(f"UniProt entry {accession} could not be retrieved")
        return knowledge
    try:
        payload = json.loads(response.text)
    except json.JSONDecodeError:
        knowledge.unavailable.append(f"UniProt entry {accession} was not valid JSON")
        return knowledge

    knowledge.sources.append(url)
    knowledge.accession = payload.get("primaryAccession", accession)
    knowledge.protein_name = (
        ((payload.get("proteinDescription") or {}).get("recommendedName") or {})
        .get("fullName", {}).get("value", "")
    ) or protein_name
    knowledge.organism = (payload.get("organism") or {}).get("scientificName", "") or organism
    knowledge.reviewed = str(payload.get("entryType", "")).startswith("UniProtKB reviewed")
    knowledge.sequence = ((payload.get("sequence") or {}).get("value") or "").upper()
    knowledge.sequence_length = int((payload.get("sequence") or {}).get("length") or len(knowledge.sequence))
    knowledge.molecular_weight_da = (payload.get("sequence") or {}).get("molWeight")

    # --- what the protein IS, retrieved not guessed -----------------------
    chains = _feature_spans(payload, "Chain")
    signals = _feature_spans(payload, "Signal")
    signal_peptide = next(
        (item for item in signals if item.get("start") not in (None, 1)), None
    ) or (signals[0] if signals else None)
    knowledge.signal_peptide = signal_peptide
    # The mature chain is the longest Chain feature, which is what a mature protein
    # actually is; a precursor fed to a structure model would be wrong.
    knowledge.mature_chain = max(
        chains, key=lambda item: (item.get("end") or 0) - (item.get("start") or 0)
    ) if chains else None

    knowledge.disulfide_bonds = _feature_spans(payload, "Disulfide bond")
    knowledge.domains = _feature_spans(payload, "Domain")
    knowledge.regions = _feature_spans(payload, "Region")
    knowledge.ptms = (
        _feature_spans(payload, "Glycosylation")
        + _feature_spans(payload, "Lipidation")
        + _feature_spans(payload, "Modified residue")
        + _feature_spans(payload, "Cross-link")
    )

    state, text = _oligomer(payload)
    knowledge.oligomeric_state = state
    knowledge.oligomeric_state_text = text

    for comment in payload.get("comments", []) or []:
        if comment.get("commentType") == "SUBCELLULAR LOCATION":
            for location in comment.get("subcellularLocations", []) or []:
                value = ((location.get("location") or {}).get("value") or "")
                if value:
                    knowledge.subcellular_location.append(value)
        if comment.get("commentType") == "SIMILARITY":
            for entry in comment.get("texts", []) or []:
                knowledge.families = (knowledge.families + "; " + entry.get("value", "")).strip("; ")

    xrefs = payload.get("uniProtKBCrossReferences", []) or []
    knowledge.pdb_entries = sorted({
        item.get("id", "") for item in xrefs if item.get("database") == "PDB" and item.get("id")
    })
    knowledge.alphafold_available = any(
        item.get("database") == "AlphaFoldDB" for item in xrefs
    )
    knowledge.is_fragment = any(
        "fragment" in json.dumps(feature).lower()
        for feature in payload.get("features", []) or []
        if feature.get("featureType") in ("Chain", "Sequence")
    )

    # --- turn each into an explicitly provenance-tagged fact --------------
    def add(name: str, value, provenance: str = "retrieved", note: str = "") -> None:
        knowledge.facts.append(KnowledgeFact(
            name=name, value=value, provenance=provenance, source=url,
            notes=[note] if note else [],
        ))

    add("sequence", f"{knowledge.sequence_length} aa")
    add("is_fragment", knowledge.is_fragment)
    add("mature_chain", knowledge.mature_chain,
        note="the longest annotated chain; a precursor would give a wrong accessible surface")
    add("signal_peptide", knowledge.signal_peptide)
    add("n_disulfide_bonds", len(knowledge.disulfide_bonds),
        note="retrieved from UniProt; the project must not infer disulfides from a cysteine count")
    add("n_domains", len(knowledge.domains))
    add("n_ptms", len(knowledge.ptms))
    add("oligomeric_state", knowledge.oligomeric_state or "unknown",
        "retrieved" if knowledge.oligomeric_state else "unknown",
        note="oligomeric state changes size, accessible surface and bridging behaviour")
    add("families", knowledge.families or "unknown",
        "retrieved" if knowledge.families else "unknown")
    add("n_pdb_entries", len(knowledge.pdb_entries))
    add("alphafold_available", knowledge.alphafold_available)

    for name, value in (
        ("measured_stability", None),
        ("experimental_pka_shifts", None),
    ):
        add(name, value, "unknown",
            note="not retrieved by this layer; if a reliable source is added it should be preferred to prediction")
        knowledge.unavailable.append(name)

    return knowledge


def mature_sequence(knowledge: ProteinKnowledge) -> tuple[str, str]:
    """Return (sequence, provenance) for the mature protein.

    A precursor includes a signal peptide and sometimes propeptides; feeding it to a
    structure model or a surface calculation misrepresents the protein that would be
    present in an experiment. If UniProt records the chain boundaries, they are used.
    """
    if not knowledge.sequence:
        return "", "unknown"
    chain = knowledge.mature_chain
    if chain and chain.get("start") and chain.get("end"):
        start, end = int(chain["start"]), int(chain["end"])
        if 1 <= start <= end <= len(knowledge.sequence):
            extracted = knowledge.sequence[start - 1:end]
            if extracted:
                return extracted, f"retrieved UniProt Chain feature {start}-{end}"
    return knowledge.sequence, "retrieved full sequence (no mature chain annotated)"

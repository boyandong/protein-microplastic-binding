"""Evidence model and evidence grading.

The project rule is: **retrieve when possible, infer when necessary, predict
only when evidence is insufficient.** That only works if the system is explicit
about what it actually retrieved and how much that retrieval is worth.

This module defines the evidence vocabulary and the grade assigned to each kind
of structure evidence. The grade feeds the final confidence, so confidence is a
statement about the evidence in hand rather than a number the model invents.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# --------------------------------------------------------------------------
# Structure evidence grades
# --------------------------------------------------------------------------
# grade        stars  meaning
# -----------  -----  -------------------------------------------------------
# EXACT_EXPERIMENTAL   5  experimental structure of this exact sequence
# EXACT_PREDICTED      4  AlphaFold DB entry for this exact accession
# HOMOLOG_EXPERIMENTAL 4  experimental structure of a close homolog (>=90% id)
# HOMOLOG_PREDICTED    3  predicted structure of a homolog (>=50% id)
# DISTANT_HOMOLOG      3  homology model from a distant relative (30-50% id)
# NEW_PREDICTION       3  freshly run prediction (not available offline)
# LOCAL_FILE           3  a structure file the user supplied directly. The
#                         coordinates may be excellent, but nothing verified that
#                         they correspond to this sequence, so it is NOT graded
#                         as exact evidence.
# MAPPED_REGION        3  a full-length relative's experimental structure, into
#                         which this query maps as a well-defined region; the
#                         fold context is real, but the query is only a part of it
# PARTIAL_HOMOLOG      2  structure covers only part of the query sequence
# FRAGMENT_PREDICTED   2  prediction of a short fragment only
# NONE                 0  sequence only

GRADE_STARS = {
    "exact_experimental": 5,
    "exact_predicted": 4,
    "homolog_experimental": 4,
    "homolog_predicted": 3,
    "distant_homolog": 3,
    "new_prediction": 3,
    "local_file": 3,
    "mapped_region": 3,
    "partial_homolog": 2,
    "fragment_predicted": 2,
    "none": 0,
}

GRADE_ORDER = [
    "exact_experimental",
    "exact_predicted",
    "homolog_experimental",
    "homolog_predicted",
    "distant_homolog",
    "new_prediction",
    "local_file",
    "mapped_region",
    "partial_homolog",
    "fragment_predicted",
    "none",
]


def grade_stars(grade: str) -> int:
    return GRADE_STARS.get(grade, 0)


def grade_at_least(grade: str, minimum: str) -> bool:
    try:
        return GRADE_ORDER.index(grade) <= GRADE_ORDER.index(minimum)
    except ValueError:
        return False


# --------------------------------------------------------------------------
# Experimental evidence
# --------------------------------------------------------------------------

# A direct experiment is only "closely matched" when the protein identity, the
# plastic surface chemistry and the solution conditions all line up. Each axis
# is scored independently so the caller can see which axis failed.

MATCH_SCORE = {"exact": 2, "close": 1, "loose": 0, "mismatch": -1, "unknown": 0}


@dataclass
class EvidenceSource:
    kind: str                      # uniprot | rcsb | alphafold | polymer_db | literature | local | sequence_search
    identifier: str
    url: str = ""
    retrieved_at_utc: str = ""
    from_cache: bool = False
    detail: str = ""


@dataclass
class StructureEvidence:
    grade: str = "none"
    identifier: str = ""
    path: str = ""
    method: str = ""
    resolution_a: float | None = None
    coverage: float = 0.0          # fraction of the query sequence represented
    sequence_identity: float = 1.0
    source_kind: str = ""
    source_url: str = ""
    homolog_id: str = ""
    homolog_description: str = ""
    chain_id: str = ""
    template_region: str = ""      # for fragment-to-full-length mapping, e.g. "45-148"
    per_residue_confidence: dict[int, float] = field(default_factory=dict)
    very_low_confidence_residues: list[int] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    alternatives: list[dict[str, Any]] = field(default_factory=list)

    @property
    def stars(self) -> int:
        return grade_stars(self.grade)

    @property
    def available(self) -> bool:
        return self.grade != "none" and bool(self.path)


@dataclass
class ExperimentObservation:
    """One retrieved published adsorption measurement."""

    observation_id: str
    protein_label: str
    surface_label: str
    conditions: dict[str, Any] = field(default_factory=dict)
    outcome_label: str = "unknown"      # adsorbing | non_adsorbing | unknown
    outcome_detail: str = ""
    source: EvidenceSource | None = None
    protein_match: str = "unknown"
    surface_match: str = "unknown"
    condition_match: str = "unknown"

    @property
    def match_score(self) -> int:
        return sum(
            MATCH_SCORE.get(value, 0)
            for value in (self.protein_match, self.surface_match, self.condition_match)
        )

    @property
    def is_direct_evidence(self) -> bool:
        """True when this observation should take precedence over any model."""
        return (
            self.protein_match in ("exact", "close")
            and self.surface_match in ("exact", "close")
            and self.condition_match in ("exact", "close")
            and self.outcome_label in ("adsorbing", "non_adsorbing")
        )


@dataclass
class MaterialEvidence:
    """Retrieved material properties for the plastic, with provenance per field."""

    polymer: str = ""
    repeat_unit: str = ""
    aromatic: bool | None = None
    polar: bool | None = None
    glass_transition_c: float | None = None
    density_g_cm3: float | None = None
    source: EvidenceSource | None = None
    provenance: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


@dataclass
class EvidenceBundle:
    """Everything retrieval produced, plus what it could not produce."""

    query_sequence: str = ""
    protein_id: str = ""
    identity: dict[str, Any] = field(default_factory=dict)
    structure: StructureEvidence = field(default_factory=StructureEvidence)
    experiments: list[ExperimentObservation] = field(default_factory=list)
    material: MaterialEvidence = field(default_factory=MaterialEvidence)
    sources: list[EvidenceSource] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    retrieval_notes: list[str] = field(default_factory=list)
    offline: bool = False

    @property
    def direct_experiment(self) -> ExperimentObservation | None:
        direct = [item for item in self.experiments if item.is_direct_evidence]
        if not direct:
            return None
        return max(direct, key=lambda item: item.match_score)

    def summary(self) -> dict[str, Any]:
        return {
            "query_sequence_length": len(self.query_sequence),
            "identified_as": self.identity.get("accession", ""),
            "identity_method": self.identity.get("method", ""),
            "identity_coverage": self.identity.get("coverage"),
            "identity_similarity": self.identity.get("similarity"),
            "structure_grade": self.structure.grade,
            "structure_stars": self.structure.stars,
            "structure_identifier": self.structure.identifier,
            "structure_method": self.structure.method,
            "structure_resolution_a": self.structure.resolution_a,
            "structure_coverage": self.structure.coverage,
            "structure_identity": self.structure.sequence_identity,
            "structure_homolog": self.structure.homolog_id,
            "structure_template_region": self.structure.template_region,
            "structure_alternatives": self.structure.alternatives,
            "structure_notes": self.structure.notes,
            "very_low_confidence_residues": len(self.structure.very_low_confidence_residues),
            "experiment_count": len(self.experiments),
            "direct_experiment": (
                self.direct_experiment.observation_id if self.direct_experiment else ""
            ),
            "missing": self.missing,
            "sources": [
                {"kind": item.kind, "identifier": item.identifier, "url": item.url, "from_cache": item.from_cache}
                for item in self.sources
            ],
            "offline": self.offline,
        }

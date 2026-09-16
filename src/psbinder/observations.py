"""Experimental observations as evidence, with quality, targets and split tags.

Three things changed relative to the v0.2 observation format, all of them
required by the corrected design:

1. **Evidence does not override the model.** An observation is assessed and
   reported next to the model-only prediction. It never replaces it. See
   :mod:`psbinder.conflict` for the comparison.
2. **Binding, aggregation and removal are separate endpoints.** A study that
   measured binding says nothing about removal, and the schema cannot represent
   them as one label.
3. **Observations carry quality and split tags.** A study used to train a model
   can never afterwards be called independent validation evidence, so every
   observation is tagged ``train`` / ``validation`` / ``test`` / ``external``.

Raw measurements are preserved. Cross-study numbers with different units are
never linearly mapped onto one 0-100 scale; comparisons are made within a study.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .evidence import MATCH_SCORE, EvidenceSource

TARGET_KINDS = ("binding", "aggregation", "removal")
MEASUREMENT_TYPES = (
    "adsorbed_amount",
    "surface_excess",
    "percentage_bound",
    "depletion",
    "fluorescence_quenching",
    "corona_abundance",
    "zeta_shift",
    "turbidity",
    "qualitative",
    "unknown",
)
QUALITATIVE_LABELS = ("adsorbing", "non_adsorbing", "weak", "strong", "unknown")
SPLITS = ("train", "validation", "test", "external", "unassigned")
REVIEW_STATUS = ("unreviewed", "reviewed", "disputed", "retracted")

# Each quality item is (weight, question). The score is a weighted mean over the
# items that are actually answered, so an incomplete record is not punished for
# a field the schema does not require, but it is reported as having gaps.
QUALITY_ITEMS: tuple[tuple[str, float, str], ...] = (
    ("direct_measurement", 0.25, "was adsorption measured directly rather than inferred?"),
    ("quantitative", 0.15, "is a numeric value reported?"),
    ("controls_reported", 0.15, "are controls described?"),
    ("replicates_reported", 0.15, "are replicates or error estimates reported?"),
    ("assay_described", 0.10, "is the assay method named?"),
    ("conditions_complete", 0.10, "are pH, ionic strength, concentrations and time stated?"),
    ("raw_data_available", 0.05, "is raw data available?"),
    ("independently_replicated", 0.05, "has another study reported the same system?"),
)


@dataclass
class ObservationTarget:
    """One measured endpoint of one study. Never merged across endpoints."""

    kind: str                       # binding | aggregation | removal
    measurement_type: str = "unknown"
    qualitative_label: str = "unknown"
    value: float | None = None
    unit: str = ""
    uncertainty: float | None = None
    detail: str = ""

    def __post_init__(self) -> None:
        if self.kind not in TARGET_KINDS:
            raise ValueError(f"target kind must be one of {TARGET_KINDS}, got '{self.kind}'")
        if self.measurement_type not in MEASUREMENT_TYPES:
            raise ValueError(f"measurement_type must be one of {MEASUREMENT_TYPES}, got '{self.measurement_type}'")
        if self.qualitative_label not in QUALITATIVE_LABELS:
            raise ValueError(f"qualitative_label must be one of {QUALITATIVE_LABELS}, got '{self.qualitative_label}'")

    @property
    def is_quantitative(self) -> bool:
        return self.value is not None and bool(self.unit)

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "measurement_type": self.measurement_type,
            "qualitative_label": self.qualitative_label,
            "value": self.value,
            "unit": self.unit,
            "uncertainty": self.uncertainty,
            "detail": self.detail,
        }


@dataclass
class EvidenceQuality:
    """Reproducibility / completeness assessment. Not a truth judgement."""

    direct_measurement: bool | None = None
    quantitative: bool | None = None
    controls_reported: bool | None = None
    replicates_reported: bool | None = None
    assay_described: bool | None = None
    conditions_complete: bool | None = None
    raw_data_available: bool | None = None
    independently_replicated: bool | None = None
    notes: list[str] = field(default_factory=list)

    def score(self) -> float | None:
        """Weighted mean over the answered items, or None if nothing is known."""
        answered = [(weight, getattr(self, name)) for name, weight, _ in QUALITY_ITEMS
                    if getattr(self, name) is not None]
        if not answered:
            return None
        total_weight = sum(weight for weight, _ in answered)
        return sum(weight for weight, value in answered if value) / total_weight

    def gaps(self) -> list[str]:
        return [question for name, _, question in QUALITY_ITEMS if getattr(self, name) is None]

    def failed(self) -> list[str]:
        return [question for name, _, question in QUALITY_ITEMS if getattr(self, name) is False]

    def as_dict(self) -> dict[str, Any]:
        payload = {name: getattr(self, name) for name, _, _ in QUALITY_ITEMS}
        payload["score"] = self.score()
        payload["gaps"] = self.gaps()
        payload["failed"] = self.failed()
        payload["notes"] = self.notes
        return payload


@dataclass
class Observation:
    """One curated study result, kept whole and never collapsed into a scalar."""

    observation_id: str
    citation: str
    split: str = "external"
    review_status: str = "unreviewed"
    protein_accession: str = ""
    protein_label: str = ""
    protein_sequence: str = ""
    polymer: str = ""
    functional_group: str = "none"
    surface_form: str = ""
    particle_diameter_nm: float | None = None
    conditions: dict[str, Any] = field(default_factory=dict)
    targets: list[ObservationTarget] = field(default_factory=list)
    quality: EvidenceQuality = field(default_factory=EvidenceQuality)
    source_url: str = ""
    batch_id: str = ""
    notes: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got '{self.split}'")
        if self.review_status not in REVIEW_STATUS:
            raise ValueError(f"review_status must be one of {REVIEW_STATUS}, got '{self.review_status}'")

    def target(self, kind: str) -> ObservationTarget | None:
        for item in self.targets:
            if item.kind == kind:
                return item
        return None

    def has_target(self, kind: str) -> bool:
        return self.target(kind) is not None

    @property
    def protein_detail(self) -> str:
        return str(self.conditions.get("_protein_detail", ""))

    @property
    def surface_detail(self) -> str:
        return str(self.conditions.get("_surface_detail", ""))

    @property
    def condition_detail(self) -> str:
        return str(self.conditions.get("_condition_detail", ""))

    @property
    def protein_match(self) -> str:
        return str(self.conditions.get("_protein_match", "unknown"))

    def protein_match_is_exact(self) -> bool:
        """True only when the observed protein is the same entity, not a homolog.

        "Same entity" means the same accession or the same sequence was reported. A
        close homolog measured on the same surface is a useful analog but it is not
        an exact match, and the kernel weight must differ.
        """
        if self.protein_match == "exact":
            return True
        identity = self.conditions.get("_protein_identity")
        if isinstance(identity, (int, float)) and identity >= 0.999:
            return True
        return False

    def sequence_identity_to(self, other_sequence: str) -> float | None:
        """Local-alignment identity between this observation and another sequence."""
        if not self.protein_sequence or not other_sequence:
            return None
        from .protein_retrieval import local_align

        return local_align(self.protein_sequence, other_sequence)["identity"]

    def match_score(self) -> int:
        return sum(
            MATCH_SCORE.get(str(self.conditions.get(key, "unknown")), 0)
            for key in ("_protein_match", "_surface_match", "_condition_match")
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "observation_id": self.observation_id,
            "citation": self.citation,
            "source_url": self.source_url,
            "split": self.split,
            "review_status": self.review_status,
            "protein": {
                "accession": self.protein_accession,
                "label": self.protein_label,
            },
            "surface": {
                "polymer": self.polymer,
                "functional_group": self.functional_group,
                "form": self.surface_form,
                "particle_diameter_nm": self.particle_diameter_nm,
            },
            "conditions": {
                key: value for key, value in self.conditions.items() if not key.startswith("_")
            },
            "matches": {
                "protein": self.conditions.get("_protein_match", "unknown"),
                "surface": self.conditions.get("_surface_match", "unknown"),
                "condition": self.conditions.get("_condition_match", "unknown"),
                "detail": {
                    "protein": self.protein_detail,
                    "surface": self.surface_detail,
                    "condition": self.condition_detail,
                },
            },
            "targets": [item.as_dict() for item in self.targets],
            "quality": self.quality.as_dict(),
            "notes": self.notes,
        }


def _parse_targets(record: dict) -> list[ObservationTarget]:
    """Accept both the legacy single ``observed`` block and the ``targets`` list."""
    targets: list[ObservationTarget] = []
    for entry in record.get("targets", []) or []:
        targets.append(
            ObservationTarget(
                kind=entry.get("kind", "binding"),
                measurement_type=entry.get("measurement_type", "unknown"),
                qualitative_label=entry.get("qualitative_label", "unknown"),
                value=entry.get("value"),
                unit=entry.get("unit", ""),
                uncertainty=entry.get("uncertainty"),
                detail=entry.get("detail", ""),
            )
        )
    if targets:
        return targets
    observed = record.get("observed") or {}
    if observed:
        label = observed.get("label", "unknown")
        # Legacy labels used "none_detected" and "high"/"strong"/"moderate"/"low".
        mapping = {
            "none_detected": "non_adsorbing",
            "high": "strong",
            "strong": "strong",
            "moderate": "adsorbing",
            "medium": "adsorbing",
            "low": "weak",
            "adsorbing": "adsorbing",
            "non_adsorbing": "non_adsorbing",
        }
        targets.append(
            ObservationTarget(
                kind="binding",
                measurement_type=observed.get("measurement_type", "qualitative"),
                qualitative_label=mapping.get(label, "unknown"),
                value=observed.get("value"),
                unit=observed.get("unit", ""),
                detail=observed.get("detail", ""),
            )
        )
    return targets


def _parse_quality(record: dict) -> EvidenceQuality:
    payload = dict(record.get("quality") or {})
    known = {name for name, _, _ in QUALITY_ITEMS}
    notes = payload.pop("notes", []) or []
    return EvidenceQuality(**{key: value for key, value in payload.items() if key in known}, notes=list(notes))


def load_observation_records(path: str | Path) -> list[Observation]:
    """Load curated observations. A record without provenance is rejected."""
    source = Path(path)
    if not source.is_file():
        return []
    observations: list[Observation] = []
    for line_number, raw in enumerate(source.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{source}:{line_number}: invalid JSON ({exc})") from exc
        if "observation_id" not in record:
            raise ValueError(f"{source}:{line_number}: observation_id is required")
        provenance = record.get("provenance") or {}
        citation = provenance.get("citation") or record.get("citation")
        if not citation:
            raise ValueError(
                f"{source}:{line_number}: provenance.citation is required; an observation without a citation "
                "must not enter the evidence base"
            )
        protein = record.get("protein") or {}
        surface = record.get("surface") or {}
        observations.append(
            Observation(
                observation_id=record["observation_id"],
                citation=citation,
                source_url=provenance.get("url", "") or record.get("source_url", ""),
                split=record.get("split", "external"),
                review_status=record.get("review_status", provenance.get("curation_status", "unreviewed")),
                protein_accession=(protein.get("accession") or "").upper(),
                protein_label=protein.get("label", ""),
                protein_sequence=(protein.get("sequence") or "").upper(),
                polymer=(surface.get("polymer") or "").upper(),
                functional_group=(surface.get("functional_group") or "none").lower(),
                surface_form=(surface.get("form") or "").lower(),
                particle_diameter_nm=surface.get("particle_diameter_nm"),
                conditions=dict(record.get("conditions") or {}),
                targets=_parse_targets(record),
                quality=_parse_quality(record),
                notes=list(record.get("notes") or []),
                batch_id=record.get("batch_id", ""),
            )
        )
    return observations


def assert_no_split_leakage(observations: list[Observation]) -> list[str]:
    """Report observations that appear in more than one split.

    Compares on (accession or sequence, polymer, functional group, surface form)
    so the same system cannot be silently both training data and independent
    validation evidence.
    """
    seen: dict[tuple, set[str]] = {}
    for observation in observations:
        key = (
            observation.protein_accession or observation.protein_sequence[:40],
            observation.polymer,
            observation.functional_group,
            observation.surface_form,
        )
        seen.setdefault(key, set()).add(observation.split)
    problems = []
    for key, splits in seen.items():
        effective = {item for item in splits if item != "unassigned"}
        if len(effective) > 1:
            problems.append(
                f"{key[0] or 'unknown protein'} / {key[1]}-{key[2]}-{key[3] or 'unspecified form'} "
                f"appears in splits {sorted(effective)}"
            )
    return problems


def split_summary(observations: list[Observation]) -> dict[str, int]:
    summary = {name: 0 for name in SPLITS}
    for observation in observations:
        summary[observation.split] = summary.get(observation.split, 0) + 1
    return {key: value for key, value in summary.items() if value}


def source_of(observation: Observation) -> EvidenceSource:
    return EvidenceSource(
        kind="literature",
        identifier=observation.citation,
        url=observation.source_url,
        detail=f"split={observation.split}, review={observation.review_status}",
    )

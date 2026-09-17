"""Dataset registry: every sample carries where its label came from.

The governing rule for this stage:

    **Do not confuse more data with better evidence. Preserve where every label
    came from.**

Nothing here merges datasets. Records keep their own endpoint, units, conditions
and provenance, and the evidence tier decides what a record may legitimately be
used for. In particular:

* ``SIMULATION`` and ``COMPUTATIONAL_PREDICTION`` may train representation and
  ranking, and may **never** be used to calibrate a probability or to validate.
* ``WEAK_NEGATIVE`` is a negative *by construction* (a peptide selected against a
  different target), not a measured non-binder. It must never be described as
  experimentally verified non-binding.
* ``EXPERIMENTAL_DIRECT`` is the only tier that can support calibration or
  external validation.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

EVIDENCE_TIERS = (
    "EXPERIMENTAL_DIRECT",
    "EXPERIMENTAL_INDIRECT",
    "PHAGE_DISPLAY_POSITIVE",
    "WEAK_NEGATIVE",
    "SIMULATION",
    "COMPUTATIONAL_PREDICTION",
    "OWN_EXPERIMENT",
)

# What each tier may be used for. Encoded once, checked everywhere.
TIER_RULES: dict[str, dict[str, bool]] = {
    "EXPERIMENTAL_DIRECT": {
        "train_allowed": True, "calibration_allowed": True, "external_validation_allowed": True,
        "description": "a direct adsorption/binding measurement on the stated system",
    },
    "EXPERIMENTAL_INDIRECT": {
        "train_allowed": True, "calibration_allowed": False, "external_validation_allowed": True,
        "description": "an experimental readout that reports an endpoint other than the target quantity, "
                       "or a derived quantity such as corona abundance",
    },
    "PHAGE_DISPLAY_POSITIVE": {
        "train_allowed": True, "calibration_allowed": False, "external_validation_allowed": False,
        "description": "a peptide recovered by selection against the plastic; a true positive for the "
                       "selection, not a quantitative binding measurement",
    },
    "WEAK_NEGATIVE": {
        "train_allowed": True, "calibration_allowed": False, "external_validation_allowed": False,
        "description": "a negative by construction (selected against another target, or a library member "
                       "never recovered). NOT an experimentally verified non-binder",
    },
    "SIMULATION": {
        "train_allowed": True, "calibration_allowed": False, "external_validation_allowed": False,
        "description": "a label produced by a biophysical or docking calculation",
    },
    "COMPUTATIONAL_PREDICTION": {
        "train_allowed": True, "calibration_allowed": False, "external_validation_allowed": False,
        "description": "a label produced by another predictive model",
    },
    "OWN_EXPERIMENT": {
        "train_allowed": True, "calibration_allowed": True, "external_validation_allowed": True,
        "description": "a measurement produced by this project, with its own record",
    },
}

#: Registry vocabulary for the physical endpoint a record measures.
#:
#: ``corona_enrichment`` is the canonical name and ``corona_abundance`` is retained as
#: the legacy spelling of the same phenomenon, so both are accepted for construction.
#: They are *not* interchangeable with the estimand axis: a surface-response contrast is
#: still a ``corona_enrichment`` record, and only ``estimand`` separates it from an
#: absolute level. ``analog.canonical_endpoint`` maps both spellings onto
#: ``corona_enrichment``.
ENDPOINTS = ("binding", "adsorption_amount", "corona_enrichment", "corona_abundance",
             "aggregation", "removal", "affinity")

#: The *estimand* is the second axis of a label's meaning: which quantity of the
#: endpoint a record measures. Physical phenomenon and statistical question are not
#: the same thing, and conflating them licenses two opposite errors.
#:
#: ``absolute_level``
#:     the endpoint's level for one entity under one condition — the default, and
#:     what every existing record means.
#: ``surface_response_contrast``
#:     a within-entity difference between two surface states of the *same* endpoint,
#:     ``Y(entity, state_a) - Y(entity, state_b)``. The Brouwer PS-corona task is
#:     this: its endpoint is corona abundance and its estimand is how that abundance
#:     *changes* when the PS surface state changes.
#:
#: Two records with the same endpoint but different estimands are not interchangeable
#: evidence. An absolute abundance of a protein under one surface does not predict the
#: *sign and size of its own change* under another surface, and vice versa. Treating
#: ``surface_response_contrast`` as an alias of the endpoint would silently pool them;
#: declaring it a separate endpoint would claim a different physical phenomenon. Both
#: are wrong, so it is a separate axis.
ESTIMANDS = ("absolute_level", "surface_response_contrast")

TARGET_TYPES = ("binary", "ordinal", "regression", "ranking")
SPLIT_NAMES = ("train", "validation", "test", "external", "unassigned")


@dataclass
class DatasetSample:
    """One training/evidence record with its label provenance."""

    sample_id: str
    tier: str
    endpoint: str
    entity_type: str            # peptide | protein
    sequence: str
    label: float | None = None
    label_text: str = ""
    #: Which quantity of the endpoint this record measures. Distinct from
    #: ``target_type``, which says what *form* the label takes (binary, ordinal,
    #: regression, ranking). A contrast is a regression-shaped measurement of a
    #: response estimand; both axes are needed and neither implies the other.
    estimand: str = "absolute_level"
    target_type: str = "binary"
    polymer: str = ""
    functional_group: str = ""
    surface_form: str = ""
    particle_diameter_nm: float | None = None
    conditions: dict[str, Any] = field(default_factory=dict)
    measurement: dict[str, Any] = field(default_factory=dict)
    source: str = ""
    source_url: str = ""
    dataset: str = ""
    evidence_quality: dict[str, Any] = field(default_factory=dict)
    group_keys: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.tier not in EVIDENCE_TIERS:
            raise ValueError(f"unknown evidence tier '{self.tier}'")
        if self.endpoint not in ENDPOINTS:
            raise ValueError(f"unknown endpoint '{self.endpoint}'")
        if self.estimand not in ESTIMANDS:
            raise ValueError(
                f"unknown estimand '{self.estimand}'; expected one of {ESTIMANDS}. "
                "The estimand is a required axis, not an optional annotation: a contrast "
                "must not be silently registered as an absolute level"
            )
        if self.target_type not in TARGET_TYPES:
            raise ValueError(f"unknown target type '{self.target_type}'")
        if not self.source:
            raise ValueError(f"{self.sample_id}: a source is required; an unsourced label must not enter a dataset")

    @property
    def rules(self) -> dict[str, bool]:
        return TIER_RULES[self.tier]

    @property
    def train_allowed(self) -> bool:
        return self.rules["train_allowed"]

    @property
    def calibration_allowed(self) -> bool:
        return self.rules["calibration_allowed"]

    @property
    def external_validation_allowed(self) -> bool:
        return self.rules["external_validation_allowed"]

    @property
    def is_experimental(self) -> bool:
        return self.tier in ("EXPERIMENTAL_DIRECT", "EXPERIMENTAL_INDIRECT", "OWN_EXPERIMENT")

    def sequence_hash(self) -> str:
        return hashlib.sha256(self.sequence.upper().encode("utf-8")).hexdigest()[:16]

    def as_dict(self) -> dict:
        return {
            "sample_id": self.sample_id,
            "tier": self.tier,
            "tier_description": self.rules["description"],
            "endpoint": self.endpoint,
            "estimand": self.estimand,
            "entity_type": self.entity_type,
            "sequence": self.sequence,
            "label": self.label,
            "label_text": self.label_text,
            "target_type": self.target_type,
            "polymer": self.polymer,
            "functional_group": self.functional_group,
            "surface_form": self.surface_form,
            "particle_diameter_nm": self.particle_diameter_nm,
            "conditions": self.conditions,
            "measurement": self.measurement,
            "source": self.source,
            "source_url": self.source_url,
            "dataset": self.dataset,
            "evidence_quality": self.evidence_quality,
            "group_keys": self.group_keys,
            "train_allowed": self.train_allowed,
            "calibration_allowed": self.calibration_allowed,
            "external_validation_allowed": self.external_validation_allowed,
            "notes": self.notes,
        }


@dataclass
class DatasetRegistry:
    """A set of datasets, kept separate, each with its own provenance."""

    datasets: dict[str, dict] = field(default_factory=dict)
    samples: list[DatasetSample] = field(default_factory=list)

    def register(self, name: str, payload: dict) -> None:
        if name in self.datasets:
            raise ValueError(f"dataset '{name}' is already registered")
        self.datasets[name] = payload

    def add(self, samples: Iterable[DatasetSample]) -> None:
        self.samples.extend(samples)

    def by_tier(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for sample in self.samples:
            counts[sample.tier] = counts.get(sample.tier, 0) + 1
        return counts

    def by_dataset(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for sample in self.samples:
            counts[sample.dataset] = counts.get(sample.dataset, 0) + 1
        return counts

    def by_endpoint(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for sample in self.samples:
            counts[sample.endpoint] = counts.get(sample.endpoint, 0) + 1
        return counts

    def filter(self, **criteria) -> list[DatasetSample]:
        result = []
        for sample in self.samples:
            if all(getattr(sample, key) == value for key, value in criteria.items()):
                result.append(sample)
        return result

    def trainable(self) -> list[DatasetSample]:
        return [sample for sample in self.samples if sample.train_allowed]

    def calibration_eligible(self) -> list[DatasetSample]:
        return [
            sample for sample in self.samples
            if sample.calibration_allowed and sample.label is not None
        ]

    def validation_eligible(self) -> list[DatasetSample]:
        return [sample for sample in self.samples if sample.external_validation_allowed]

    def to_json(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(
                {
                    "datasets": self.datasets,
                    "tier_rules": TIER_RULES,
                    "counts": {
                        "by_tier": self.by_tier(),
                        "by_dataset": self.by_dataset(),
                        "by_endpoint": self.by_endpoint(),
                        "total": len(self.samples),
                    },
                    "samples": [sample.as_dict() for sample in self.samples],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return target

    @classmethod
    def from_json(cls, path: str | Path) -> "DatasetRegistry":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        registry = cls(datasets=dict(payload.get("datasets", {})))
        for item in payload.get("samples", []):
            registry.samples.append(DatasetSample(
                sample_id=item["sample_id"],
                tier=item["tier"],
                endpoint=item["endpoint"],
                entity_type=item.get("entity_type", "protein"),
                sequence=item.get("sequence", ""),
                label=item.get("label"),
                label_text=item.get("label_text", ""),
                target_type=item.get("target_type", "binary"),
                polymer=item.get("polymer", ""),
                functional_group=item.get("functional_group", ""),
                surface_form=item.get("surface_form", ""),
                particle_diameter_nm=item.get("particle_diameter_nm"),
                conditions=dict(item.get("conditions", {})),
                measurement=dict(item.get("measurement", {})),
                source=item["source"],
                source_url=item.get("source_url", ""),
                dataset=item.get("dataset", ""),
                evidence_quality=dict(item.get("evidence_quality", {})),
                group_keys=dict(item.get("group_keys", {})),
                notes=list(item.get("notes", [])),
            ))
        return registry


def assert_label_use_is_legal(samples: list[DatasetSample], purpose: str) -> None:
    """Raise if any sample may not be used for the stated purpose.

    ``purpose`` is one of ``train``, ``calibration``, ``external_validation``.
    This is the guard that stops simulation labels from silently becoming
    calibration data.
    """
    key = {
        "train": "train_allowed",
        "calibration": "calibration_allowed",
        "external_validation": "external_validation_allowed",
    }.get(purpose)
    if key is None:
        raise ValueError(f"unknown purpose '{purpose}'")
    violations = [sample.sample_id for sample in samples if not sample.rules[key]]
    if violations:
        raise ValueError(
            f"{len(violations)} sample(s) may not be used for {purpose}: {violations[:5]}"
        )

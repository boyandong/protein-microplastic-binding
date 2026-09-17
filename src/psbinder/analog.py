"""Analog Expert: reuse similar experience instead of rediscovering it.

If a reference bank already contains a protein at 92% identity measured on a similar
surface under similar conditions, the system must not pretend not to know. This is a
legitimate, highly interpretable prediction source — and it is the one working
scientists actually use.

**It is not "sequence similarity implies adsorption similarity."** Sequence identity
is one of four axes. Two proteins at 95% identity behave differently if one was
measured on sulfate polystyrene at pH 7 and the query is aged PET at pH 4. The
kernel therefore multiplies independent similarity factors:

    K_i = Q_i * S_protein * S_surface * S_environment * S_endpoint

and the endpoint indicator is a hard gate: a direct-adsorption measurement is not
evidence about corona enrichment.

Leakage firewall
----------------
``AnalogExpert`` may only read a :class:`ReferenceBank` that has been constructed
with the test outcomes withheld. That is enforced by the bank, not by convention:
a hidden observation cannot be retrieved because it is not in the bank.

Effective sample size
---------------------
``N_eff = (sum K)^2 / sum K^2`` is reported with every estimate. ``N_eff`` near 1
means the answer rests on a single experiment, and confidence must say so.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .observations import Observation
from .registry import DatasetSample

# Similarity half-widths: the distance at which a factor falls to exp(-0.5).
SEQUENCE_HALF_WIDTH = 0.35          # in (1 - identity)
PH_HALF_WIDTH = 1.0
LOG_IONIC_HALF_WIDTH = 1.0          # in log10(I)
ORDER_OF_MAGNITUDE = 1.0

# Two vocabularies exist in this repository and they are NOT the same strings:
# ``registry.ENDPOINTS`` labels datasets, ``priors.ENDPOINTS`` labels predictions.
# Comparing them directly would silently drop every case, so the mapping is explicit
# and the canonical set is stated here rather than inferred.
#
# ``peptide_binding`` maps onto ``direct_adsorption`` deliberately: a peptide adsorbing
# to a surface and a protein adsorbing to a surface are the same physical endpoint
# measured on entities of different size. ``affinity`` is a thermodynamic quantity for
# the same interface, so it belongs to the same endpoint too.
CANONICAL_ENDPOINT = {
    # prediction vocabulary
    "direct_adsorption": "direct_adsorption",
    "peptide_binding": "direct_adsorption",
    "adsorption_amount": "direct_adsorption",
    "binding": "direct_adsorption",
    "affinity": "direct_adsorption",
    # corona
    "corona_enrichment": "corona_enrichment",
    "corona_abundance": "corona_enrichment",
    # unchanged
    "aggregation": "aggregation",
    "removal": "removal",
}


def canonical_endpoint(name: str) -> str:
    """Map either vocabulary onto one canonical endpoint label."""
    return CANONICAL_ENDPOINT.get((name or "").strip().lower(), (name or "").strip().lower())


def same_endpoint(left: str, right: str) -> bool:
    """True only when both names denote the same physical endpoint."""
    return canonical_endpoint(left) == canonical_endpoint(right)


# The endpoint is one axis of a label's meaning; the estimand is the other. Two records
# that agree on the physical endpoint but not on which quantity of it was measured are
# not interchangeable evidence: an absolute corona abundance under one surface does not
# predict the sign and size of that protein's own change under another surface.
#
# So the strict analog gate requires BOTH. Left as an endpoint-only comparison, the gate
# would have accepted absolute-level corona records as analogs of a surface-response
# contrast the moment both were labelled ``corona_enrichment`` — the exact silent pooling
# the two-axis ontology exists to prevent.
CANONICAL_ESTIMAND = {
    # An absent axis means the historical default. Every record written before the
    # estimand existed measured a level, so mapping "" to absolute_level is a
    # statement about the old data, not a permissive fallback.
    "": "absolute_level",
    "absolute_level": "absolute_level",
    "level": "absolute_level",
    "abundance": "absolute_level",
    "surface_response_contrast": "surface_response_contrast",
    "response_contrast": "surface_response_contrast",
    "contrast": "surface_response_contrast",
}


def canonical_estimand(name: str | None) -> str:
    """Map either spelling of the estimand axis onto one canonical label."""
    return CANONICAL_ESTIMAND.get((name or "").strip().lower(), (name or "").strip().lower())


def same_estimand(left: str | None, right: str | None) -> bool:
    """True only when both names denote the same quantity of the endpoint."""
    return canonical_estimand(left) == canonical_estimand(right)


def same_target(left_endpoint: str, left_estimand: str | None,
                right_endpoint: str, right_estimand: str | None) -> bool:
    """The strict analog criterion: same physical endpoint **and** same estimand.

    This is the function the strict layer must call. ``same_endpoint`` alone is a
    necessary but not sufficient condition and must not be used to admit a case.
    """
    return same_endpoint(left_endpoint, right_endpoint) and same_estimand(
        left_estimand, right_estimand
    )


def endpoint_aliases(name: str) -> tuple[str, ...]:
    """Every vocabulary name denoting the canonical endpoint of ``name``."""
    target = canonical_endpoint(name)
    return tuple(sorted({key for key, value in CANONICAL_ENDPOINT.items() if value == target}))


# Weight of a reference case whose protein could not be aligned to the query at all
# (a bank entry without a sequence). Such a case may still share surface and
# environment, but it must not vote as loudly as one whose protein was compared.
UNALIGNED_PROTEIN_WEIGHT = 0.25


@dataclass
class AnalogConfig:
    """Knobs for the two analog layers.

    ``allow_material_transfer`` opens the **supporting-evidence** layer: cases whose
    material is on a declared continuum with the query's, such as an oxidised form of the
    same polymer. It never lets a transfer case into the prediction — that is enforced in
    :meth:`AnalogExpert.assess`, not by this flag — because a related surface is not the
    same surface and the whole point of the strict layer is that it says so.
    """

    weight_protein: float = 1.0
    weight_surface: float = 1.0
    weight_environment: float = 0.7
    require_same_endpoint: bool = True
    allow_unspecified_group: bool = False
    allow_material_transfer: bool = True
    transfer_weight: float = 0.3
    min_kernel: float = 1e-6

    def as_dict(self) -> dict:
        return {
            "weight_protein": self.weight_protein,
            "weight_surface": self.weight_surface,
            "weight_environment": self.weight_environment,
            "require_same_endpoint": self.require_same_endpoint,
            "allow_unspecified_group": self.allow_unspecified_group,
            "allow_material_transfer": self.allow_material_transfer,
            "transfer_weight": self.transfer_weight,
            "sequence_half_width": SEQUENCE_HALF_WIDTH,
            "ph_half_width": PH_HALF_WIDTH,
            "log_ionic_half_width": LOG_IONIC_HALF_WIDTH,
            "unspecified_group_weight": UNSPECIFIED_GROUP_WEIGHT,
            "min_transfer_similarity": MIN_TRANSFER_SIMILARITY,
            "zeta_scale_mv": ZETA_SCALE_MV,
        }


@dataclass
class AnalogCase:
    """One reference case retrieved as an analog, with its similarity breakdown."""

    sample_id: str
    label: float | None
    weight: float
    s_protein: float
    s_surface: float
    s_environment: float
    endpoint_match: bool
    #: True only when the endpoint AND the estimand both match. This — not
    #: ``endpoint_match`` — is what admits a case to the strict layer. A record can
    #: share the physical endpoint and still measure a different quantity; pooling
    #: those would compare a level with a change.
    target_match: bool
    quality: float
    layer: str = "strict"           # strict predicts; transfer is supporting evidence only
    material_similarity: float = 1.0
    citation: str = ""
    surface_description: str = ""
    conditions: dict = field(default_factory=dict)
    target: ComparableTarget | None = None
    detail: dict = field(default_factory=dict)

    @property
    def supporting_only(self) -> bool:
        """True when this case must not enter a prediction, only be reported."""
        return self.layer != "strict"

    @property
    def target_scale(self) -> str:
        return self.target.scale if self.target else "undefined"

    @property
    def cluster(self) -> str:
        """The independent unit this case belongs to.

        Records from one series, and results from one study, are not independent
        repetitions. The cluster key is what ``N_eff`` is computed over.
        """
        if self.target is not None and self.target.series:
            return self.target.series
        return f"study:{self.citation}"

    def as_dict(self) -> dict:
        return {
            "sample_id": self.sample_id,
            "label": self.label,
            "target": self.target.as_dict() if self.target else None,
            "weight": round(self.weight, 6),
            "layer": self.layer,
            "supporting_only": self.supporting_only,
            "material_similarity": round(self.material_similarity, 4),
            "S_protein": round(self.s_protein, 4),
            "S_surface": round(self.s_surface, 4),
            "S_environment": round(self.s_environment, 4),
            "endpoint_match": self.endpoint_match,
            "target_match": self.target_match,
            "evidence_quality": round(self.quality, 3),
            "citation": self.citation,
            "surface": self.surface_description,
            "conditions": self.conditions,
        }


@dataclass
class AnalogAssessment:
    prediction: float | None
    n_eff: float
    n_cases: int
    cases: list[AnalogCase] = field(default_factory=list)
    supporting_cases: list[AnalogCase] = field(default_factory=list)
    available: bool = True
    reason: str = ""
    withheld_cases: int = 0
    incomparable_cases: int = 0
    n_eff_records: float = 0.0
    n_independent_series: int = 0
    config: dict = field(default_factory=dict)

    @property
    def supporting_only(self) -> list[AnalogCase]:
        """Related-material cases. Reported, never used in the prediction."""
        return list(self.supporting_cases)

    @property
    def confidence(self) -> str:
        """Confidence is a statement about support, not about the model.

        ``n_eff`` is already clustered, so a single isotherm with twenty concentrations
        yields ``n_eff = 1`` and cannot reach Medium. Supporting cases cannot raise it:
        they are not the same material, so they cannot support a prediction about it.
        """
        if not self.available or self.n_cases == 0:
            return "Low"
        if self.n_eff >= 4.0:
            return "Medium"
        return "Low"

    @property
    def target_scale(self) -> str:
        """The scale the estimate is on, or ``mixed`` when the cases disagree.

        A single number is only meaningful on one scale. Cases on different scales are
        reported side by side rather than silently averaged.
        """
        scales = {case.target_scale for case in self.cases if case.target}
        if not scales:
            return "none"
        if len(scales) == 1:
            return scales.pop()
        return "mixed"

    def as_dict(self) -> dict:
        return {
            "available": self.available,
            "prediction": self.prediction,
            "target_scale": self.target_scale,
            "n_cases": self.n_cases,
            "n_eff": round(self.n_eff, 3),
            "n_eff_records": round(self.n_eff_records, 3),
            "n_independent_series": self.n_independent_series,
            "confidence": self.confidence,
            "withheld_cases": self.withheld_cases,
            "incomparable_cases": self.incomparable_cases,
            "n_supporting_cases": len(self.supporting_cases),
            "reason": self.reason,
            "config": self.config,
            "cases": [item.as_dict() for item in self.cases],
            "supporting_cases": [item.as_dict() for item in self.supporting_cases],
        }


# --------------------------------------------------------------------------
# Reference bank with the leakage firewall
# --------------------------------------------------------------------------


class ReferenceBank:
    """The only source an Analog Expert may read.

    ``hidden`` samples are not deleted; they are simply never returned. The bank is
    built once per evaluation with the held-out observations marked hidden, so a test
    outcome cannot be retrieved even by accident. This is the code-level form of the
    rule "a test sample's own experimental label must not be discoverable".
    """

    def __init__(self, samples: list[DatasetSample] | None = None,
                 observations: list[Observation] | None = None,
                 hidden_ids: set[str] | None = None) -> None:
        self.hidden_ids = set(hidden_ids or set())
        self._samples: list[DatasetSample] = []
        self._observations: list[Observation] = []
        self._blocked_attempts: list[str] = []
        for sample in samples or []:
            if sample.label is None:
                continue        # a bank entry without an outcome cannot inform an analog
            if sample.sample_id in self.hidden_ids:
                self._blocked_attempts.append(sample.sample_id)
                continue
            self._samples.append(sample)
        for observation in observations or []:
            if observation.observation_id in self.hidden_ids:
                self._blocked_attempts.append(observation.observation_id)
                continue
            self._observations.append(observation)

    @property
    def size(self) -> int:
        return len(self._samples) + len(self._observations)

    @property
    def blocked(self) -> list[str]:
        return list(self._blocked_attempts)

    def add_hidden(self, identifiers: set[str]) -> None:
        """Withhold more identifiers, removing any already loaded."""
        self.hidden_ids |= set(identifiers)
        self._samples = [s for s in self._samples if s.sample_id not in identifiers]
        self._observations = [o for o in self._observations if o.observation_id not in identifiers]

    def withheld(self, identifier: str) -> bool:
        return identifier in self.hidden_ids

    def all_samples(self) -> list[DatasetSample]:
        """Bank samples that an expert is allowed to see."""
        return list(self._samples)

    def all_observations(self) -> list[Observation]:
        """Bank observations that an expert is allowed to see."""
        return list(self._observations)

    def describe(self) -> dict:
        return {
            "size": self.size,
            "n_samples": len(self._samples),
            "n_observations": len(self._observations),
            "n_hidden": len(self.hidden_ids),
            "hidden_ids": sorted(self.hidden_ids)[:20],
        }


# --------------------------------------------------------------------------
# Comparable targets
# --------------------------------------------------------------------------
#
# An analog estimate averages the outcomes of its reference cases, so those
# outcomes MUST be on one scale. They are not, and this is easy to miss:
#
#   * a BAD record's label is an absolute surface concentration in mg/m2, and the
#     values across the bank span more than four orders of magnitude;
#   * a published observation's label is a qualitative word.
#
# Averaging 0.0 with 1.25 mg/m2 produces a number whose unit is nothing at all.
# Two named scales avoid that, and every converted case records both the scale it
# is on and the raw value it came from.


@dataclass
class ComparableTarget:
    """A reference outcome expressed on a named, comparable scale."""

    value: float                    # on the scale named by ``scale``
    scale: str                      # ordinal_within_series | qualitative
    raw: float | None = None
    raw_unit: str = ""
    series: str = ""                # the group the ordinal is defined within
    series_level: str = ""          # which grouping level produced the rank
    series_n: int = 0
    percentile: float | None = None

    def as_dict(self) -> dict:
        return {
            "value": round(self.value, 4),
            "scale": self.scale,
            "raw": self.raw,
            "raw_unit": self.raw_unit,
            "series": self.series,
            "series_level": self.series_level,
            "series_n": self.series_n,
            "percentile": None if self.percentile is None else round(self.percentile, 4),
        }


def qualitative_target(label: str) -> ComparableTarget | None:
    """Map a qualitative outcome word onto the unit interval."""
    value = QUALITATIVE_TARGET.get(label)
    if value is None:
        return None
    return ComparableTarget(value=value, scale="qualitative")


# Word -> position on the unit interval. A word is a coarse statement, not a
# measurement, so the four words are spread over the interval rather than given
# arbitrary precise values.
QUALITATIVE_TARGET = {
    "non_adsorbing": 0.0,
    "weak": 0.33,
    "adsorbing": 0.67,
    "strong": 1.0,
}


def build_series_percentiles(samples: list[DatasetSample]) -> dict[str, float]:
    """Convert absolute per-record amounts into a percentile within their series.

    BAD's headline number is "the adsorbed amount of protein A on surface B at
    concentration C", weighted by the protein's molecular mass. It cannot be compared
    across proteins. Within one experimental series — one study, one protein, one
    surface — the concentration sweep makes the records comparable, and the position
    of a record in its own series is a real, dimensionless quantity.

    The transformation is therefore: ``percentile of this record's amount within its
    series``. It is defined **within** a series, so it moves no information across
    series, and it is a ranking rather than a magnitude, so a study measured in
    different units is still usable.

    The series is progressively widened when a narrow one cannot support a rank:
    ``study x accession x surface`` first, then ``study x accession``, then ``study``.
    Widening merges different surfaces or proteins into one ranking scale, which is a
    weaker statement, so the level actually used is recorded on every converted case.

    This is an analysis choice, not a property of the data, and it is reversible: the
    raw value and unit are carried on every converted case.
    """
    levels = (
        ("study|accession|surface", lambda s: (str(_key(s, "study")), _protein_key(s), str(_key(s, "surface")))),
        ("study|accession", lambda s: (str(_key(s, "study")), _protein_key(s))),
        ("study", lambda s: (str(_key(s, "study")),)),
    )
    percentiles: dict[str, float] = {}
    assigned: set[str] = set()
    levels_used: dict[str, str] = {}

    for level_name, key_function in levels:
        groups: dict[tuple, list[tuple[str, float]]] = {}
        for sample in samples:
            if sample.label is None or sample.sample_id in assigned:
                continue
            groups.setdefault(key_function(sample), []).append(
                (sample.sample_id, float(sample.label))
            )
        for members in groups.values():
            if len(members) < 2:
                continue
            ordered = sorted(members, key=lambda item: item[1])
            denominator = len(ordered) - 1
            for position, (sample_id, _) in enumerate(ordered):
                percentiles[sample_id] = position / denominator
                levels_used[sample_id] = level_name
                assigned.add(sample_id)

    build_series_percentiles.levels_used = levels_used  # type: ignore[attr-defined]
    return percentiles


def _key(sample: DatasetSample, name: str) -> str:
    return str((sample.group_keys or {}).get(name, ""))


def _protein_key(sample: DatasetSample) -> str:
    keys = sample.group_keys or {}
    return str(keys.get("accession") or keys.get("protein", ""))


def series_key(sample: DatasetSample) -> str:
    keys = sample.group_keys or {}
    return "|".join([
        str(keys.get("study", "")),
        _protein_key(sample),
        str(keys.get("surface", "")),
    ])


def comparable_sample_target(sample: DatasetSample,
                             percentiles: dict[str, float]) -> ComparableTarget | None:
    """Express one bank sample's outcome on a comparable scale, or decline."""
    percentile = percentiles.get(sample.sample_id)
    if percentile is not None:
        levels = getattr(build_series_percentiles, "levels_used", {})
        return ComparableTarget(
            value=percentile,
            scale="ordinal_within_series",
            raw=sample.label,
            raw_unit="mg/m2" if sample.endpoint in ("adsorption_amount", "binding") else "",
            series=series_key(sample),
            series_level=levels.get(sample.sample_id, ""),
            percentile=percentile,
        )
    if sample.label is None:
        return None
    if sample.target_type == "binary":
        return ComparableTarget(value=float(sample.label), scale="binary",
                                raw=sample.label, series=series_key(sample))
    # A single point in a series has no position within that series at any level, and
    # an absolute amount cannot be pooled with ordinal positions. Declining is the
    # honest outcome.
    return None


@dataclass
class SequenceIdentity:
    """Local-alignment identity **with the coverage it was measured over**.

    Reporting identity alone is a known trap: a 30-residue fragment matching the
    first 30 residues of a 500-residue query perfectly is 100% identical over the
    aligned window and a poor analog. Coverage is part of the similarity, not a
    footnote.
    """

    identity: float
    coverage: float
    aligned: float

    @property
    def effective(self) -> float:
        """Identity discounted by the fraction of the query that was aligned."""
        return self.identity * self.coverage

    def as_dict(self) -> dict:
        return {"identity": round(self.identity, 4), "coverage": round(self.coverage, 4),
                "aligned": int(self.aligned), "effective": round(self.effective, 4)}


def sequence_identity(query_sequence: str, case_sequence: str) -> SequenceIdentity | None:
    """Smith-Waterman identity and coverage between a query and a bank entry."""
    if not query_sequence or not case_sequence:
        return None
    from .protein_retrieval import local_align

    alignment = local_align(query_sequence, case_sequence)
    return SequenceIdentity(
        identity=float(alignment["identity"]),
        coverage=float(alignment["coverage"]),
        aligned=float(alignment["aligned"]),
    )


def make_identity_lookup():
    """Return a memoised ``(query, case) -> SequenceIdentity`` callable.

    One query is compared against every bank entry, so caching the result of the
    alignment by sequence pair turns an O(bank) alignment cost per call into a
    single pass.
    """
    cache: dict[tuple[str, str], SequenceIdentity | None] = {}

    def lookup(query_sequence: str, case_sequence: str) -> SequenceIdentity | None:
        key = (query_sequence, case_sequence)
        if key not in cache:
            cache[key] = sequence_identity(query_sequence, case_sequence)
        return cache[key]

    lookup.cache = cache  # type: ignore[attr-defined]
    return lookup


def sequence_similarity(value: SequenceIdentity | float | None) -> float:
    """Gaussian on the coverage-discounted identity, half-width ``SEQUENCE_HALF_WIDTH``."""
    if value is None:
        return 0.0
    effective = value.effective if isinstance(value, SequenceIdentity) else float(value)
    delta = max(0.0, 1.0 - effective)
    return math.exp(-((delta / SEQUENCE_HALF_WIDTH) ** 2) / 2.0)



# Tokens that mean "the source did not say". ``none`` is deliberately NOT here: it is a
# stated absence of functionalisation, which is a different material from one whose
# chemistry was never recorded. Treating them alike would erase the very distinction
# the lysozyme reference cases turn on — bare polystyrene versus sulfated polystyrene.
UNSPECIFIED_GROUP_TOKENS = frozenset({"", "unspecified", "unknown", "unclassified", "n/a", "not stated"})

GROUP_SYNONYMS = {
    "unmodified": "none", "plain": "none", "bare": "none", "pristine": "none",
    "sulphate": "sulfate", "sulfonated": "sulfate", "sulfonate": "sulfate", "so4": "sulfate",
    "carboxylic": "carboxyl", "carboxylated": "carboxyl", "cooh": "carboxyl",
    "amino": "amine", "aminated": "amine", "nh2": "amine",
    "oxidized": "hydroxyl", "oxidised": "hydroxyl", "oh": "hydroxyl", "hydroxylated": "hydroxyl",
}

# Applied only when ``allow_unspecified_group`` is set. An unstated functional group is
# weaker evidence than a stated match but is not nothing.
UNSPECIFIED_GROUP_WEIGHT = 0.5


def surface_similarity(query_polymer: str, query_group: str, query_form: str,
                       case_polymer: str, case_group: str, case_form: str,
                       allow_unspecified_group: bool = False) -> float:
    """A hard gate on incompatible chemistry, then a soft penalty on form and size.

    Two different ways a functional group can fail to match, and they must not be
    treated alike:

    * **Stated and different** — sulfate polystyrene is not bare polystyrene. This is
      the distinction the lysozyme reference cases turn on, so it returns 0.
    * **Not stated** — a source that never says whether its polystyrene was
      functionalised. The query may or may not match it.

    The second case is genuinely undecidable from the record. Returning 0 discards
    real experience; returning 1.0 claims a match that was never established. The
    default is 0 (strict), and ``allow_unspecified_group`` admits such cases at
    ``UNSPECIFIED_GROUP_WEIGHT`` so the loss of recall is a visible, chosen trade.
    """
    if (query_polymer or "").upper() != (case_polymer or "").upper():
        return 0.0
    query_group = _normalise_group(query_group)
    case_group = _normalise_group(case_group)
    unspecified = False
    if query_group != case_group:
        if allow_unspecified_group and (query_group in UNSPECIFIED_GROUP_TOKENS
                                       or case_group in UNSPECIFIED_GROUP_TOKENS):
            unspecified = True
        else:
            return 0.0
    score = UNSPECIFIED_GROUP_WEIGHT if unspecified else 1.0
    if (query_form or "") and (case_form or "") and query_form != case_form:
        score *= 0.5
    return score


def _normalise_group(group: str | None) -> str:
    value = (group or "").strip().lower()
    return GROUP_SYNONYMS.get(value, value)


#: Declared relationships between surface functional groups, for the **transfer** layer
#: only. Each pair is a physical statement someone made, not a string heuristic.
#:
#: Two groups are transferable when one is a known modification of the other — an oxidised
#: form of a pristine surface, or a charged form of a neutral one. The similarity is the
#: strength of that statement. Anything absent from this table is **not** transferable, so
#: an undeclared pair is refused rather than assigned an invented closeness.
GROUP_TRANSFERABILITY: dict[frozenset, float] = {
    frozenset({"none", "hydroxyl"}): 0.55,      # oxidation introduces -OH
    frozenset({"none", "carboxyl"}): 0.45,      # oxidation to carboxylic acid
    frozenset({"none", "sulfate"}): 0.35,       # sulfonation changes charge as well as chemistry
    frozenset({"none", "amine"}): 0.30,         # amination reverses the surface charge
    frozenset({"hydroxyl", "carboxyl"}): 0.60,  # both oxidation products
    frozenset({"hydroxyl", "sulfate"}): 0.40,
    frozenset({"carboxyl", "sulfate"}): 0.55,   # both anionic
    frozenset({"amine", "hydroxyl"}): 0.35,
    frozenset({"amine", "carboxyl"}): 0.30,     # opposite charges
}

#: Weights for the continuous surface axes in the transfer comparison.
TRANSFER_AXIS_WEIGHTS = {"group": 3.0, "form": 1.0, "zeta": 1.5, "size": 1.0}

#: Scale over which a zeta difference is considered large, in mV.
ZETA_SCALE_MV = 40.0

#: Below this transfer similarity the case is not worth reporting at all.
MIN_TRANSFER_SIMILARITY = 0.20


def material_similarity(query_surface, case) -> tuple[float, bool, dict]:
    """Material closeness on a **continuous** scale, for the transfer layer only.

    Returns ``(similarity, transferable, detail)``. A different polymer backbone is never
    transferable: polyethylene is not a modified polystyrene, and no amount of similarity
    on the other axes makes it one. Within a shared backbone the comparison uses declared
    group relationships and the measured axes a source actually reports — zeta potential
    and particle diameter — which is what distinguishes, for example, the differently
    charged and differently sized polystyrene particles of one corona study.

    ``transferable`` is False when the two materials are not on a declared continuum, and
    the similarity is then zero. Only the strict layer may produce a prediction; this
    function exists so that genuinely related experience is reported as supporting
    evidence instead of being discarded.
    """
    query_polymer = (getattr(query_surface, "polymer", "") or "").upper()
    case_polymer = (getattr(case, "polymer", "") or "").upper()
    if query_polymer != case_polymer:
        return 0.0, False, {"reason": "different polymer backbone is never transferable"}

    query_group = _normalise_group(getattr(query_surface, "functional_group", ""))
    case_group = _normalise_group(getattr(case, "functional_group", ""))
    if query_group == case_group:
        group_score = 1.0
    elif query_group in UNSPECIFIED_GROUP_TOKENS or case_group in UNSPECIFIED_GROUP_TOKENS:
        # Unstated is not a declared relationship. It is only usable when the caller has
        # explicitly chosen to admit unstated groups, and then at a reduced value.
        group_score = UNSPECIFIED_GROUP_WEIGHT
    else:
        declared = GROUP_TRANSFERABILITY.get(frozenset({query_group, case_group}))
        if declared is None:
            return 0.0, False, {
                "reason": f"no declared relationship between '{query_group}' and '{case_group}'",
                "declared_pairs": sorted(
                    " / ".join(sorted(pair)) for pair in GROUP_TRANSFERABILITY
                ),
            }
        group_score = declared

    axis_scores = {"group": group_score}
    detail: dict = {"group": f"{query_group} -> {case_group}"}

    query_form = (getattr(query_surface, "form", "") or "").lower()
    case_form = (getattr(case, "surface_form", "") or "").lower()
    if query_form and case_form:
        axis_scores["form"] = 1.0 if query_form == case_form else 0.5

    query_zeta = getattr(query_surface, "zeta_potential_mv", None)
    case_zeta = getattr(case, "zeta_potential_mv", None)
    if query_zeta is not None and case_zeta is not None:
        delta = abs(float(query_zeta) - float(case_zeta))
        axis_scores["zeta"] = math.exp(-((delta / ZETA_SCALE_MV) ** 2) / 2.0)
        detail["zeta"] = f"{query_zeta:g} vs {case_zeta:g} mV"

    query_size = getattr(query_surface, "particle_diameter_nm", None)
    case_size = getattr(case, "particle_diameter_nm", None)
    if query_size and case_size and query_size > 0 and case_size > 0:
        ratio = max(float(query_size), float(case_size)) / min(float(query_size), float(case_size))
        axis_scores["size"] = 1.0 / ratio
        detail["size"] = f"{query_size:g} vs {case_size:g} nm"

    total_weight = sum(TRANSFER_AXIS_WEIGHTS[key] for key in axis_scores)
    if total_weight <= 0:
        return 0.0, False, {"reason": "no comparable axis was reported on both sides"}
    similarity = sum(TRANSFER_AXIS_WEIGHTS[key] * value
                     for key, value in axis_scores.items()) / total_weight
    detail["axes"] = {key: round(value, 4) for key, value in axis_scores.items()}
    return similarity, True, detail


def environment_similarity(query: dict, case: dict) -> float:
    """Gaussian factors on pH, log10(ionic strength) and concentration, averaged."""
    factors: list[float] = []

    def gaussian(delta: float, half_width: float) -> float:
        return math.exp(-((delta / half_width) ** 2) / 2.0)

    query_ph, case_ph = query.get("ph"), case.get("ph")
    if query_ph is not None and case_ph is not None:
        factors.append(gaussian(abs(float(query_ph) - float(case_ph)), PH_HALF_WIDTH))

    query_ionic, case_ionic = query.get("ionic_strength_m"), case.get("ionic_strength_m")
    if query_ionic and case_ionic and query_ionic > 0 and case_ionic > 0:
        delta = abs(math.log10(float(query_ionic)) - math.log10(float(case_ionic)))
        factors.append(gaussian(delta, LOG_IONIC_HALF_WIDTH))

    query_conc = query.get("protein_concentration_mg_ml")
    case_conc = case.get("protein_concentration_mg_ml")
    if query_conc and case_conc and query_conc > 0 and case_conc > 0:
        delta = abs(math.log10(float(query_conc)) - math.log10(float(case_conc)))
        factors.append(gaussian(delta, ORDER_OF_MAGNITUDE))

    temperature_q, temperature_c = query.get("temperature_c"), case.get("temperature_c")
    if temperature_q is not None and temperature_c is not None:
        factors.append(gaussian(abs(float(temperature_q) - float(temperature_c)), 10.0))

    if not factors:
        # Nothing comparable was stated on both sides. Returning 1.0 would claim a
        # match that was never established; returning 0 would discard the case.
        return 0.5
    return sum(factors) / len(factors)


# --------------------------------------------------------------------------
# The expert
# --------------------------------------------------------------------------


class AnalogExpert:
    """Retrieve and weight experimental analogs from an allowed reference bank."""

    def __init__(self, bank: ReferenceBank, config: AnalogConfig | None = None) -> None:
        self.bank = bank
        self.config = config or AnalogConfig()
        self._percentiles = build_series_percentiles(bank.all_samples())

    def target_scales(self) -> dict[str, int]:
        """Which scales the bank's outcomes are on, and how many are unusable."""
        counts = {"ordinal_within_series": 0, "binary": 0, "qualitative": 0, "not_comparable": 0}
        for sample in self.bank.all_samples():
            target = comparable_sample_target(sample, self._percentiles)
            counts["not_comparable" if target is None else target.scale] += 1
        for observation in self.bank.all_observations():
            for item in observation.targets:
                if item.qualitative_label in QUALITATIVE_TARGET:
                    counts["qualitative"] += 1
                    break
        return counts

    def assess(self, query_sequence: str, query_surface, query_environment,
               query_endpoint: str, identity_lookup=None,
               top_k: int = 5, query_id: str = "",
               query_estimand: str = "absolute_level") -> AnalogAssessment:
        """Return an analog-based assessment, or an explicit unavailability.

        ``query_id`` is the identifier of the observation being predicted. Its own
        reference case is withheld for this call. Without that, a protein that appears
        in the bank would retrieve itself, the kernel would be ~1.0, and the "analog"
        prediction would simply be its own label — the most direct form of leakage
        this whole component is meant to avoid.

        ``query_estimand`` is the second axis of the target's meaning, and the strict
        gate requires it to match as well as the endpoint. A bank of absolute corona
        levels must not answer a question about how those levels *change*, even though
        both are corona measurements of the same endpoint.
        """
        if self.bank.size == 0:
            return AnalogAssessment(
                prediction=None, n_eff=0.0, n_cases=0, available=False,
                reason="the reference bank is empty, so no analog evidence exists",
                config=self.config.as_dict(),
            )

        withheld = bool(query_id) and self.bank.withheld(query_id)
        skipped_self = 0
        skipped_incomparable = 0

        query_conditions = {
            "ph": getattr(query_environment, "ph", None),
            "ionic_strength_m": getattr(query_environment, "ionic_strength_m", None),
            "temperature_c": getattr(query_environment, "temperature_c", None),
            "protein_concentration_mg_ml": getattr(query_environment, "protein_concentration_mg_ml", None),
        }
        candidates: list[AnalogCase] = []

        for sample in self.bank._samples:  # noqa: SLF001 - the bank is the firewall
            if query_id and sample.sample_id == query_id:
                skipped_self += 1
                continue
            if identity_lookup is not None:
                identity = identity_lookup(query_sequence, sample.sequence)
            elif query_sequence and sample.sequence:
                identity = sequence_identity(query_sequence, sample.sequence)
            else:
                identity = None
            if identity is None and sample.sequence:
                # The bank holds a sequence but no comparison was possible. Skipping is
                # the honest outcome: an unmeasured similarity is not a similarity.
                continue
            s_protein = sequence_similarity(identity) if identity is not None else UNALIGNED_PROTEIN_WEIGHT
            s_surface = surface_similarity(
                getattr(query_surface, "polymer", ""), getattr(query_surface, "functional_group", ""),
                getattr(query_surface, "form", "") or "",
                sample.polymer, sample.functional_group, sample.surface_form,
                allow_unspecified_group=self.config.allow_unspecified_group,
            )
            # Both axes are computed and reported, so a case refused for measuring the
            # wrong quantity is distinguishable in the record from one refused for the
            # wrong phenomenon. Only `target_match` admits a case.
            endpoint_match = same_endpoint(sample.endpoint, query_endpoint)
            target_match = same_target(
                sample.endpoint, sample.estimand, query_endpoint, query_estimand
            )
            s_environment = environment_similarity(query_conditions, sample.conditions)
            quality = _sample_quality(sample)

            # Two layers. The strict layer requires the surface to match outright and is
            # the only one allowed to predict. When it does not match but the materials are
            # on a declared continuum, the case is kept as supporting evidence: an oxidised
            # form of the same polymer is real experience about that polymer, and throwing
            # it away because it is not literally the same surface wastes most of the bank.
            layer = "strict"
            material_score = 1.0
            transfer_detail: dict = {}
            if s_surface <= 0.0:
                if not self.config.allow_material_transfer:
                    continue
                material_score, transferable, transfer_detail = material_similarity(
                    query_surface, sample
                )
                if not transferable or material_score < MIN_TRANSFER_SIMILARITY:
                    continue
                layer = "transfer"
                s_surface = material_score

            weight = (
                self.config.weight_protein * s_protein
                * self.config.weight_surface * s_surface
                * self.config.weight_environment * s_environment
                * quality
            )
            if self.config.require_same_endpoint and not target_match:
                weight = 0.0
            if layer == "transfer":
                weight *= self.config.transfer_weight
            if weight <= self.config.min_kernel:
                continue
            target = comparable_sample_target(sample, self._percentiles)
            if target is None:
                # An outcome that cannot be placed on the shared scale cannot enter a
                # weighted mean, so it is dropped and counted rather than coerced.
                skipped_incomparable += 1
                continue
            candidates.append(AnalogCase(
                sample_id=sample.sample_id, label=sample.label, weight=weight,
                s_protein=s_protein, s_surface=s_surface, s_environment=s_environment,
                endpoint_match=endpoint_match, target_match=target_match, quality=quality,
                layer=layer, material_similarity=material_score,
                citation=sample.source,
                surface_description=f"{sample.polymer}/{sample.functional_group}/{sample.surface_form}",
                conditions=dict(sample.conditions),
                target=target,
                detail={
                    "estimand": sample.estimand,
                    "identity": identity.as_dict() if identity is not None else None,
                    "protein_comparable": identity is not None,
                    "bank": "sample",
                    "material_transfer": transfer_detail,
                },
            ))

        for observation in self.bank._observations:  # noqa: SLF001
            if query_id and observation.observation_id == query_id:
                skipped_self += 1
                continue
            target = _target_for_endpoint(observation, query_endpoint)
            if target is None:
                continue
            comparable = qualitative_target(target.qualitative_label)
            if comparable is None:
                skipped_incomparable += 1
                continue
            if identity_lookup is not None and query_sequence and observation.protein_sequence:
                identity = identity_lookup(query_sequence, observation.protein_sequence)
            elif query_sequence and observation.protein_sequence:
                identity = sequence_identity(query_sequence, observation.protein_sequence)
            else:
                identity = None
            if identity is not None:
                s_protein = sequence_similarity(identity)
            elif observation.protein_match_is_exact():
                # The study measured this protein; no comparison was needed or possible.
                s_protein = 1.0
            else:
                s_protein = 0.8
            s_surface = surface_similarity(
                getattr(query_surface, "polymer", ""), getattr(query_surface, "functional_group", ""),
                getattr(query_surface, "form", "") or "",
                observation.polymer, observation.functional_group, observation.surface_form,
                allow_unspecified_group=self.config.allow_unspecified_group,
            )
            s_environment = environment_similarity(query_conditions, observation.conditions)
            quality = observation.quality.score() or 0.5
            layer = "strict"
            material_score = 1.0
            transfer_detail = {}
            if s_surface <= 0.0:
                if not self.config.allow_material_transfer:
                    continue
                material_score, transferable, transfer_detail = material_similarity(
                    query_surface, observation
                )
                if not transferable or material_score < MIN_TRANSFER_SIMILARITY:
                    continue
                layer = "transfer"
                s_surface = material_score
            weight = (s_protein * s_surface * s_environment * quality)
            if layer == "transfer":
                weight *= self.config.transfer_weight
            if weight <= self.config.min_kernel:
                continue
            # Published observations record an absolute level under stated conditions.
            # The observation schema has no estimand axis, so the absolute-level
            # default is applied explicitly rather than left implicit: a contrast query
            # must not be answered from these, and a future contrast observation would
            # need the axis added here.
            observation_estimand = "absolute_level"
            candidates.append(AnalogCase(
                sample_id=observation.observation_id, label=target.value, weight=weight,
                s_protein=s_protein, s_surface=s_surface, s_environment=s_environment,
                endpoint_match=same_endpoint(target.kind, query_endpoint),
                target_match=same_target(target.kind, observation_estimand,
                                         query_endpoint, query_estimand),
                quality=quality,
                layer=layer, material_similarity=material_score,
                citation=observation.citation,
                surface_description=f"{observation.polymer}/{observation.functional_group}/"
                                    f"{observation.surface_form}",
                conditions=dict(observation.conditions),
                target=comparable,
                detail={
                    "identity": identity.as_dict() if identity is not None else None,
                    "protein_comparable": identity is not None,
                    "protein_match": observation.protein_match,
                    "review_status": observation.review_status,
                    "split": observation.split,
                    "qualitative_label": target.qualitative_label,
                    "bank": "observation",
                    "material_transfer": transfer_detail,
                },
            ))

        # Only the strict layer may predict. Transfer cases are real experience about a
        # related surface, and they are reported, but they are not the same material and
        # must not move the number.
        supporting = [case for case in candidates if case.supporting_only]
        candidates = [case for case in candidates if not case.supporting_only]

        if not candidates:
            supporting_cases = diversify(supporting, top_k)
            incomparable_note = (
                f"; {skipped_incomparable} case(s) were dropped because their outcome could not be "
                "placed on a comparable scale" if skipped_incomparable else ""
            )
            transfer_note = (
                f"; {len(supporting_cases)} related-material series were found and are reported as "
                "supporting evidence, but none shares this surface chemistry closely enough to "
                "predict from" if supporting_cases else ""
            )
            if skipped_self:
                reason = (
                    f"the only case close enough was the query's own reference record "
                    f"({skipped_self} withheld), so there is no independent analog"
                )
            else:
                reason = ("no reference case shares this endpoint, surface chemistry and "
                          "environment closely enough")
            return AnalogAssessment(
                prediction=None, n_eff=0.0, n_cases=0, available=True,
                withheld_cases=skipped_self, incomparable_cases=skipped_incomparable,
                reason=reason + incomparable_note + transfer_note,
                supporting_cases=supporting_cases,
                config=self.config.as_dict(),
            )

        # One estimate, one scale. A weighted mean over cases whose outcomes are on
        # different scales is a number with no unit: "0.12" would be averaging a word
        # against a percentile. The scale with the most weight wins, and the scales
        # that were left out are reported rather than dropped silently.
        by_scale: dict[str, list[AnalogCase]] = {}
        for case in candidates:
            if case.target is not None:
                by_scale.setdefault(case.target.scale, []).append(case)
        if len(by_scale) > 1:
            weights = {scale: sum(item.weight for item in members)
                       for scale, members in by_scale.items()}
            winner = sorted(weights.items(), key=lambda item: (-item[1], item[0]))[0][0]
            excluded = {scale: len(members) for scale, members in by_scale.items() if scale != winner}
            candidates = by_scale[winner]
            scale_note = (f"; estimates are on the '{winner}' scale and {excluded} case(s) on other "
                          "scales were not pooled into it")
        else:
            scale_note = ""

        candidates.sort(key=lambda item: -item.weight)
        chosen = candidates[:top_k]
        total = sum(item.weight for item in chosen)
        n_eff = effective_sample_size([item.weight for item in chosen])
        n_eff_clustered = effective_sample_size(
            [item.weight for item in chosen], [item.cluster for item in chosen]
        )
        n_series = len({item.cluster for item in chosen})
        prediction = sum(item.weight * (item.target.value if item.target else 0.0)
                         for item in chosen) / total if total else None
        supporting.sort(key=lambda item: -item.weight)
        supporting = diversify(supporting, top_k)
        return AnalogAssessment(
            prediction=prediction, n_eff=n_eff_clustered, n_cases=len(chosen),
            n_eff_records=n_eff, n_independent_series=n_series,
            cases=chosen, supporting_cases=supporting, available=True,
            withheld_cases=skipped_self,
            incomparable_cases=skipped_incomparable,
            config=self.config.as_dict(),
            reason=(
                "estimate from the closest reference cases; N_eff counts independent series rather "
                "than records, because several concentrations from one isotherm are one experiment"
                + scale_note
                + (f"; {len(supporting)} related-material series are reported separately and were "
                   "not pooled into the estimate" if supporting else "")
            ),
        )


def diversify(cases: list[AnalogCase], limit: int) -> list[AnalogCase]:
    """Keep the strongest case from each independent unit, up to ``limit``.

    Forty rows from one isotherm are one piece of evidence. Listing them all reads as
    "many supporting studies" when it is one, which is the same unit-inflation that
    ``N_eff`` exists to prevent for the strict layer. The supporting layer reports one case
    per series for that reason, and says how many rows that case stands for.
    """
    best: dict[str, AnalogCase] = {}
    counts: dict[str, int] = {}
    for case in cases:
        key = case.cluster
        counts[key] = counts.get(key, 0) + 1
        if key not in best or case.weight > best[key].weight:
            best[key] = case
    chosen = sorted(best.values(), key=lambda item: -item.weight)[:limit]
    for case in chosen:
        case.detail["rows_in_series"] = counts[case.cluster]
    return chosen


def _sample_quality(sample: DatasetSample) -> float:
    block = sample.evidence_quality or {}
    answered = [value for key, value in block.items() if isinstance(value, bool)]
    if not answered:
        return 0.5
    return sum(1 for value in answered if value) / len(answered)


def effective_sample_size(weights: list[float], clusters: list[str] | None = None) -> float:
    """Kish effective sample size, optionally clustering dependent cases.

    ``(sum w)^2 / sum w^2`` answers "how many equally weighted independent cases does
    this resemble". It is only valid if the cases are independent, and in this bank
    they usually are not: five concentrations from one isotherm, or five proteins from
    one study, are not five independent observations. Counting them as five overstates
    the support — and it does so in the direction that makes an unsupported prediction
    look well supported.

    Passing ``clusters`` treats every cluster as one unit at full weight, so a series of
    twenty records contributes exactly as much as a single record from that series.
    That is the conservative choice when the within-cluster correlation is unknown,
    which it is here.
    """
    if clusters:
        totals: dict[str, float] = {}
        for weight, cluster in zip(weights, clusters):
            totals[cluster] = totals.get(cluster, 0.0) + weight
        pooled = list(totals.values())
    else:
        pooled = list(weights)
    total = sum(pooled)
    squared = sum(value ** 2 for value in pooled)
    if squared <= 0:
        return 0.0
    return (total ** 2) / squared


def _target_for_endpoint(observation: Observation, query_endpoint: str):
    """Find the observation target matching the query endpoint, across vocabularies.

    ``Observation.target`` compares strings, and the observation schema uses the
    registry vocabulary while a prediction query uses the priors vocabulary, so a
    direct call would find nothing. Aliases are resolved here.
    """
    for alias in endpoint_aliases(query_endpoint):
        found = observation.target(alias)
        if found is not None:
            return found
    return None


def _observation_label(target) -> float | None:
    mapping = {"non_adsorbing": 0.0, "weak": 0.3, "adsorbing": 0.7, "strong": 1.0}
    return mapping.get(target.qualitative_label)

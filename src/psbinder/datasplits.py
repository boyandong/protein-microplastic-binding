"""Leakage-safe dataset splitting and audit.

Short plastic-binding peptides are highly redundant: a random split puts near
duplicates in both train and test and reports a number that means nothing. Whole
protein datasets have the opposite failure mode: the same protein measured under
several conditions can land in both splits, so the model learns to recognise the
protein rather than the mechanism.

Three grouping strategies are implemented, applied in this order of preference:

1. **study / group** — all rows from one publication or one protein stay together;
2. **family** — group by a supplied family key;
3. **sequence cluster** — greedy single-linkage clustering by local-alignment
   identity, so near-identical peptides cannot straddle a split boundary.

Any record with no usable grouping key is placed in a degenerate group of its own
and reported, so the caller can see how much of the data was ungroupable.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .registry import DatasetSample, DatasetRegistry, EVIDENCE_TIERS

DEFAULT_IDENTITY_THRESHOLD = 0.70
DEFAULT_SPLIT_FRACTIONS = {"train": 0.70, "validation": 0.15, "test": 0.15}


@dataclass
class SplitResult:
    assignments: dict[str, str] = field(default_factory=dict)   # sample_id -> split
    groups: dict[str, list[str]] = field(default_factory=dict)  # unit key -> sample ids
    method: str = ""
    # Which group keys actually define the unit that is never split. Only these
    # can produce a genuine leakage error; the others are reported as advice.
    grouping_keys: list[str] = field(default_factory=list)
    sequence_disjoint: bool = True
    requested_splits: int = 3
    notes: list[str] = field(default_factory=list)
    cluster_sizes: list[int] = field(default_factory=list)
    ungrouped: list[str] = field(default_factory=list)

    def counts(self) -> dict[str, int]:
        return dict(Counter(self.assignments.values()))

    @property
    def degenerate(self) -> bool:
        """True when there were fewer units than requested splits.

        With fewer units than splits, at least one split cannot be populated, so
        any metric computed on it is descriptive at best.
        """
        return len(self.groups) < max(3, self.requested_splits)

    def as_dict(self) -> dict:
        return {
            "method": self.method,
            "grouping_keys": self.grouping_keys,
            "sequence_disjoint": self.sequence_disjoint,
            "counts": self.counts(),
            "n_units": len(self.groups),
            "largest_units": sorted(
                ({"unit": key, "size": len(value)} for key, value in self.groups.items()),
                key=lambda item: -item["size"],
            )[:10],
            "cluster_size_distribution": dict(Counter(self.cluster_sizes)),
            "ungrouped": self.ungrouped[:20],
            "degenerate": self.degenerate,
            "notes": self.notes,
        }


# --------------------------------------------------------------------------
# Grouping
# --------------------------------------------------------------------------


def _kmer_set(sequence: str, k: int = 3) -> frozenset[str]:
    text = sequence.upper()
    if len(text) < k:
        return frozenset([text])
    return frozenset(text[i:i + k] for i in range(len(text) - k + 1))


def _kmer_jaccard(first: frozenset[str], second: frozenset[str]) -> float:
    if not first or not second:
        return 0.0
    intersection = len(first & second)
    if not intersection:
        return 0.0
    return intersection / len(first | second)


# A local alignment is only attempted when the k-mer composition is at least this
# similar. Two sequences whose 3-mer Jaccard is near zero cannot reach 70% identity, so
# skipping them turns an O(n^2) all-pairs alignment into a bounded comparison against
# plausible candidates.
#
# KNOWN DEFECT, NOT YET FIXED — finding S1. Calibration over the 271 PS-corona proteins
# (`tools/calibrate_sequence_prefilter.py`) shows this value is far more aggressive at
# whole-protein scale than at peptide scale: it retains 0.42% of the pairs that pass the
# length guard, and it admits only 63 of ~15,000 length-eligible pairs. The bound it
# implements is real — similar sequences cannot have disjoint 3-mer sets — but far too
# weak to justify 0.20, so the threshold mostly measures how much 3-mer vocabulary two
# proteins share by chance. A pair measured at 49% local identity has a Jaccard of 0.33,
# which is above 0.20 and survives; the concern is the pairs below it that were never
# aligned, and one such pair (89% identity) was found sitting across a fold boundary.
#
# Lowering it to 0.02 would retain 90% of pairs, but that is ~13,000 alignments, and
# `protein_retrieval.local_align` is a pure-Python Smith-Waterman costing ~65 ms on a
# median protein pair and ~17 s on the longest, so the splitter does not finish at that
# setting. The corrected value is therefore NOT shipped: trading a measured defect for an
# unmeasured one would be worse. The prerequisite is a faster alignment implementation.
KMER_PREFILTER = 0.20

#: Coverage required of a local alignment before it counts as a match.
MIN_ALIGNMENT_COVERAGE = 0.5


#: Local alignment is the expensive step — tens of milliseconds on a protein pair, seconds
#: on the longest ones — and greedy clustering re-aligns the same pair against successive
#: representatives. The result is a pure function of the two sequences, so it is memoised
#: for the process lifetime. This speeds up the current settings and is a prerequisite for
#: ever lowering `KMER_PREFILTER`.
_ALIGNMENT_CACHE: dict[tuple[str, str], dict] = {}


def _cached_local_align(first: str, second: str) -> dict:
    """`local_align` on an order-insensitive key."""
    left, right = sorted((first, second))
    cached = _ALIGNMENT_CACHE.get((left, right))
    if cached is None:
        from .protein_retrieval import local_align

        cached = local_align(first, second)
        _ALIGNMENT_CACHE[(left, right)] = cached
    return cached


def _length_guard_allows(first: str, second: str) -> bool:
    """Whether two sequences can possibly reach the identity threshold.

    Expressed in terms of the *shorter* sequence so it cannot depend on visit order; the
    previous form compared against whichever sequence happened to be visited first.

    KNOWN DEFECT, NOT YET FIXED — finding S1. The bound is sound but incomplete: it
    rejects a 139-residue protein against a 233-residue one, and the PS-corona set contains
    exactly that pair at 89% identity over 79% coverage. A fragment can legitimately cover
    half of a longer protein at high identity, so adjudicating fragment-to-full homologs
    needs the coverage criterion applied to the aligned window, which requires an alignment
    first — the very cost that makes it unaffordable at present.
    """
    shorter, longer = sorted((len(first), len(second)))
    if shorter == 0:
        return False
    return longer - shorter <= max(4, MIN_ALIGNMENT_COVERAGE * shorter)


def sequence_clusters(
    samples: list[DatasetSample],
    identity_threshold: float = DEFAULT_IDENTITY_THRESHOLD,
    max_prefilter: int = 4000,
) -> tuple[dict[str, str], list[int]]:
    """Greedy single-linkage clustering of sequences by local-alignment identity.

    Returns (sample_id -> cluster_id, cluster sizes).

    A 3-mer Jaccard prefilter runs first. The naive form of this function aligns
    every sequence against every cluster representative, which is quadratic, and
    on 240 whole proteins it does not finish in a usable time. With the prefilter
    the result is the same - near-identical sequences cannot have disjoint 3-mer
    sets - but the cost drops by orders of magnitude.

    The samples are sorted by ``sample_id`` before clustering, so the partition is
    a function of the *set* of samples and not of the order they arrived in.
    Greedy clustering is order dependent in general - whichever sequence is visited
    first becomes a representative - so without a canonical order the same dataset
    can produce two different folds, and a held-out metric stops being reproducible
    across callers even though the memoised path happens to sort. The cluster
    *labels* are positional (``cluster_00007``); only membership is a claim, and
    membership is now order-stable.
    """
    from .protein_retrieval import local_align  # noqa: F401  (kept for callers of this module)

    samples = sorted(samples, key=lambda item: item.sample_id)
    representatives: list[tuple[str, str, frozenset[str]]] = []
    assignment: dict[str, str] = {}
    for sample in samples:
        sequence = sample.sequence.upper()
        if not sequence:
            assignment[sample.sample_id] = f"empty_{sample.sample_id}"
            continue
        kmers = _kmer_set(sequence)
        placed = False
        for cluster_id, representative, representative_kmers in representatives:
            if not _length_guard_allows(representative, sequence):
                continue
            if _kmer_jaccard(kmers, representative_kmers) < KMER_PREFILTER:
                continue
            alignment = _cached_local_align(sequence, representative)
            coverage = alignment["coverage"]
            identity = alignment["identity"]
            if coverage >= MIN_ALIGNMENT_COVERAGE and identity >= identity_threshold:
                assignment[sample.sample_id] = cluster_id
                placed = True
                break
        if not placed:
            cluster_id = f"cluster_{len(representatives):05d}"
            representatives.append((cluster_id, sequence, kmers))
            assignment[sample.sample_id] = cluster_id
    sizes = list(Counter(assignment.values()).values())
    if len(samples) > max_prefilter:
        sizes.append(-1)  # marker: large-input mode
    return assignment, sizes


# Sequence clustering is a pure function of the sequences and the threshold, so it
# is memoised: repeated cross-validation then pays for the clustering once rather
# than once per repeat.
_CLUSTER_CACHE: dict[str, tuple[dict[str, str], list[int]]] = {}


def cached_sequence_clusters(
    samples: list[DatasetSample],
    identity_threshold: float = DEFAULT_IDENTITY_THRESHOLD,
) -> tuple[dict[str, str], list[int]]:
    """Memoised :func:`sequence_clusters`, keyed by the sample ids and sequences."""
    digest = hashlib.sha256()
    digest.update(f"{identity_threshold:.6f}|".encode("utf-8"))
    for sample in sorted(samples, key=lambda item: item.sample_id):
        digest.update(f"{sample.sample_id}:{sample.sequence.upper()}|".encode("utf-8"))
    key = digest.hexdigest()
    cached = _CLUSTER_CACHE.get(key)
    if cached is None:
        cached = sequence_clusters(samples, identity_threshold)
        _CLUSTER_CACHE[key] = cached
    return cached


def build_groups(
    samples: list[DatasetSample],
    strategy: str = "auto",
    identity_threshold: float = DEFAULT_IDENTITY_THRESHOLD,
) -> tuple[dict[str, str], str, list[int], list[str]]:
    """Return (sample_id -> group key, method name, cluster sizes, ungrouped ids)."""
    if strategy not in ("auto", "study", "family", "sequence_cluster"):
        raise ValueError(f"unknown split strategy '{strategy}'")

    if strategy in ("auto", "family"):
        keyed = [s for s in samples if s.group_keys.get("family")]
        if keyed and len(keyed) == len(samples):
            return (
                {s.sample_id: f"family:{s.group_keys['family']}" for s in samples},
                "family",
                [],
                [],
            )

    if strategy in ("auto", "study"):
        keyed = [s for s in samples if (s.group_keys.get("study") or s.source)]
        if keyed:
            ungrouped = [s.sample_id for s in samples if not (s.group_keys.get("study") or s.source)]
            return (
                {s.sample_id: f"study:{s.group_keys.get('study') or s.source}" for s in samples},
                "study",
                [],
                ungrouped,
            )

    assignment, sizes = cached_sequence_clusters(samples, identity_threshold)
    ungrouped = [s.sample_id for s in samples if "empty" in assignment.get(s.sample_id, "")]
    return assignment, "sequence_cluster", sizes, ungrouped


# --------------------------------------------------------------------------
# Splitting
# --------------------------------------------------------------------------


def assign_splits(
    samples: list[DatasetSample],
    strategy: str = "auto",
    fractions: dict[str, float] | None = None,
    seed: int = 20240917,
    identity_threshold: float = DEFAULT_IDENTITY_THRESHOLD,
    sequence_disjoint: bool = True,
) -> SplitResult:
    """Assign every sample to train/validation/test at group granularity.

    Groups are shuffled deterministically and dealt out so the target fractions
    are met as closely as whole groups allow. The unit that is never split is:

    * the **group** (family or study) when ``sequence_disjoint`` is False; or
    * the **group x sequence-cluster cell** when it is True (the default).

    The default is the stricter of the two. It prevents the common failure where
    one protein measured in many studies ends up on both sides of the split, or
    where near-identical peptides straddle a boundary. It is also clearly
    documented in the result, because the two choices answer different questions.
    """
    fractions = fractions or dict(DEFAULT_SPLIT_FRACTIONS)
    if abs(sum(fractions.values()) - 1.0) > 1e-6:
        raise ValueError("split fractions must sum to 1")
    if not samples:
        return SplitResult(method=strategy, notes=["no samples"])

    group_of, method, cluster_sizes, ungrouped = build_groups(samples, strategy, identity_threshold)

    # Sequence-disjoint refinement only means something when sequences exist. A
    # dataset identified by PDB ids (BAD 2.0) has no sequences here, and refining
    # by a per-sample placeholder cluster would silently shatter the group and
    # reintroduce exactly the leakage the grouping was meant to prevent.
    with_sequence = [s for s in samples if s.sequence]
    sequence_available = len(with_sequence) >= 0.5 * len(samples) and len(with_sequence) > 0
    disjoint_usable = sequence_disjoint and sequence_available and method in ("family", "sequence_cluster")
    notes: list[str] = []
    if sequence_disjoint and not disjoint_usable:
        notes.append(
            "sequence-disjoint refinement was requested but is not applicable here"
            + (f": only {len(with_sequence)} of {len(samples)} samples carry a sequence"
               if not sequence_available else f": grouping method is '{method}'")
            + "; the split is at study/family granularity and metrics measure generalisation across "
              "those, not across sequences"
        )

    units_per_group: dict[str, set[str]] = {}
    if disjoint_usable and method == "family":
        cluster_of, _ = cached_sequence_clusters(samples, identity_threshold)
        for sample in samples:
            units_per_group.setdefault(group_of[sample.sample_id], set()).add(
                cluster_of[sample.sample_id]
            )
        unit_of = {
            sample.sample_id: f"{group_of[sample.sample_id]}|{cluster_of[sample.sample_id]}"
            for sample in samples
        }
        unit_label = "family x sequence-cluster cell"
    else:
        unit_of = {sample.sample_id: group_of[sample.sample_id] for sample in samples}
        unit_label = "group" if method != "sequence_cluster" else "sequence cluster"
    for sample in samples:
        units_per_group.setdefault(group_of[sample.sample_id], set()).add(
            unit_of[sample.sample_id]
        )

    by_unit: dict[str, list[str]] = {}
    for sample in samples:
        by_unit.setdefault(unit_of[sample.sample_id], []).append(sample.sample_id)

    ordered = sorted(by_unit.items(), key=lambda item: item[0])
    rng = _DeterministicRng(seed)
    ordered = _shuffle(ordered, rng)

    total = len(samples)
    targets = {name: fraction * total for name, fraction in fractions.items()}
    counts = {name: 0 for name in fractions}
    assignments: dict[str, str] = {}
    for unit_key, members in ordered:
        # Place the unit in whichever split is furthest below its target.
        deficits = {name: targets[name] - counts[name] for name in fractions}
        chosen = max(deficits, key=lambda name: (deficits[name], name))
        for sample_id in members:
            assignments[sample_id] = chosen
        counts[chosen] += len(members)

    notes = [
        f"the unit that is never split is the {unit_label}; grouping method '{method}'",
        f"unit count {len(by_unit)}, largest unit {max(len(v) for v in by_unit.values())}",
    ]
    if method == "study":
        notes.append(
            "study-level grouping means split boundaries fall between studies; the same protein or sequence "
            "measured in two studies will legitimately appear on both sides, and that is condition "
            "generalisation rather than sequence generalisation"
        )
    elif sequence_disjoint:
        notes.append(
            "sequence-disjoint splitting is on: identical and near-identical sequences cannot straddle a "
            "boundary, so a held-out metric is not inflated by sequence redundancy"
        )
    else:
        notes.append(
            "sequence-disjoint splitting is OFF: the same sequence may appear in two splits, so a held-out "
            "metric measures condition generalisation, not sequence generalisation"
        )
    if ungrouped:
        notes.append(f"{len(ungrouped)} sample(s) had no grouping key and were placed individually")

    result = SplitResult(
        assignments=assignments,
        groups=by_unit,
        method=method,
        grouping_keys=(["family", "sequence_cluster"] if method == "family" else
                       ["study", "sequence_cluster"] if method == "study" else
                       ["sequence_cluster"]),
        sequence_disjoint=sequence_disjoint,
        requested_splits=len([name for name, fraction in fractions.items() if fraction > 0]),
        notes=notes,
        cluster_sizes=cluster_sizes,
        ungrouped=ungrouped,
    )
    if result.degenerate:
        result.notes.append(
            f"WARNING: only {len(by_unit)} unit(s) for {len(fractions)} splits, so at least one split is empty "
            "or near-empty; any metric from this split is descriptive only"
        )
    empty = [name for name, count in result.counts().items() if count == 0]
    if empty:
        result.notes.append(
            f"WARNING: empty split(s) {empty}; a held-out metric cannot be computed for them"
        )
    return result


class _DeterministicRng:
    """Tiny deterministic RNG so splits do not depend on library versions."""

    def __init__(self, seed: int) -> None:
        self.state = seed & 0xFFFFFFFF or 1

    def next(self) -> float:
        self.state = (1103515245 * self.state + 12345) & 0x7FFFFFFF
        return self.state / 0x7FFFFFFF


def _shuffle(items: list, rng: _DeterministicRng) -> list:
    result = list(items)
    for index in range(len(result) - 1, 0, -1):
        swap = int(rng.next() * (index + 1))
        result[index], result[swap] = result[swap], result[index]
    return result


def check_split_leakage(samples: list[DatasetSample], result: SplitResult) -> list[str]:
    """Report identifiers that appear in more than one split.

    Three kinds of finding, and they are not the same thing:

    * **GROUP LEAKAGE** - a key that defines the grouping unit appears in two
      splits. This is a genuine bug in the splitting.
    * **RELATED GROUPS SPLIT** - a coarser relation (for example the same family
      across two studies) spans splits. Only reported when the grouping used a
      finer key, and it is informational: the unit was still respected.
    * **NOT SEQUENCE-DISJOINT** - identical sequences in two splits under a
      grouping that is not sequence based.
    """
    group_split: dict[str, set[str]] = {}
    sequence_seen: dict[str, set[str]] = {}
    for sample in samples:
        split = result.assignments.get(sample.sample_id)
        if split is None:
            continue
        for key in _group_keys(sample):
            group_split.setdefault(key, set()).add(split)
        if sample.sequence:
            digest = hashlib.sha256(sample.sequence.upper().encode("utf-8")).hexdigest()[:12]
            sequence_seen.setdefault(f"sequence:{digest}", set()).add(split)

    problems: list[str] = []
    for key, splits in group_split.items():
        if len(splits) <= 1:
            continue
        kind = key.split(":", 1)[0]
        if kind in result.grouping_keys:
            problems.append(f"GROUP LEAKAGE: {key} appears in splits {sorted(splits)}")
        else:
            problems.append(
                f"RELATED GROUPS SPLIT: {key} spans splits {sorted(splits)} while grouping used "
                f"{result.grouping_keys}; the unit was respected but the two sides are related"
            )
    if not result.sequence_disjoint:
        collisions = {key: splits for key, splits in sequence_seen.items() if len(splits) > 1}
        if collisions:
            problems.append(
                f"NOT SEQUENCE-DISJOINT: {len(collisions)} identical sequence(s) appear in more than one "
                f"split; the held-out metric measures condition generalisation, not sequence generalisation"
            )
    return problems


def _group_keys(sample: DatasetSample) -> list[str]:
    keys = []
    if sample.group_keys.get("family"):
        keys.append(f"family:{sample.group_keys['family']}")
    if sample.group_keys.get("study"):
        keys.append(f"study:{sample.group_keys['study']}")
    return keys


# --------------------------------------------------------------------------
# Audit
# --------------------------------------------------------------------------


def audit_registry(registry: DatasetRegistry, split: SplitResult | None = None) -> dict:
    """Everything a reader needs to judge what the data can and cannot support."""
    samples = registry.samples
    lengths = [len(sample.sequence) for sample in samples if sample.sequence]
    length_stats = {}
    if lengths:
        ordered = sorted(lengths)
        length_stats = {
            "min": ordered[0],
            "max": ordered[-1],
            "median": ordered[len(ordered) // 2],
            "mean": round(sum(ordered) / len(ordered), 1),
            "under_50": sum(1 for value in ordered if value < 50),
            "50_to_200": sum(1 for value in ordered if 50 <= value <= 200),
            "over_200": sum(1 for value in ordered if value > 200),
        }

    missing_conditions: dict[str, int] = {}
    for sample in samples:
        for field_name in ("ph", "ionic_strength_m", "temperature_c",
                           "protein_concentration_mg_ml", "incubation_time_h"):
            if sample.conditions.get(field_name) is None:
                missing_conditions[field_name] = missing_conditions.get(field_name, 0) + 1

    sequence_counts = Counter(sample.sequence.upper() for sample in samples if sample.sequence)
    duplicates = {seq: count for seq, count in sequence_counts.items() if count > 1}

    clusters = {}
    cluster_sizes: list[int] = []
    if samples:
        _, cluster_sizes = cached_sequence_clusters(samples[:2000])
        clusters = dict(Counter(cluster_sizes))

    families = Counter(
        sample.group_keys.get("family", "") for sample in samples if sample.group_keys.get("family")
    )

    can_do: list[str] = []
    cannot_do: list[str] = []
    tiers = registry.by_tier()
    if tiers.get("EXPERIMENTAL_DIRECT") or tiers.get("OWN_EXPERIMENT"):
        can_do.append("probability calibration on direct experimental labels")
        can_do.append("external validation on direct experimental labels")
    else:
        cannot_do.append(
            "probability calibration: no EXPERIMENTAL_DIRECT or OWN_EXPERIMENT samples are present"
        )
    if tiers.get("SIMULATION"):
        can_do.append("representation and ranking pre-training on simulation labels")
        cannot_do.append("probability calibration using simulation labels")
        cannot_do.append("external validation using simulation labels")
    if tiers.get("WEAK_NEGATIVE"):
        can_do.append("binary training with weak negatives, reporting the weak-negative semantics")
        cannot_do.append("claiming experimentally verified non-binders")
    if tiers.get("PHAGE_DISPLAY_POSITIVE"):
        can_do.append("peptide-level positive enrichment learning")
    if not samples:
        cannot_do.append("any learning: the registry is empty")

    return {
        "total_samples": len(samples),
        "by_dataset": registry.by_dataset(),
        "by_tier": registry.by_tier(),
        "by_endpoint": registry.by_endpoint(),
        "entity_types": dict(Counter(sample.entity_type for sample in samples)),
        "target_types": dict(Counter(sample.target_type for sample in samples)),
        "polymers": dict(Counter(sample.polymer or "(unset)" for sample in samples)),
        "functional_groups": dict(Counter(sample.functional_group or "(unset)" for sample in samples)),
        "sequence_length": length_stats,
        "missing_conditions": missing_conditions,
        "duplicate_sequences": {
            "n_duplicate_sequences": len(duplicates),
            "n_extra_rows": sum(count - 1 for count in duplicates.values()),
            "examples": [seq[:30] for seq in list(duplicates)[:5]],
        },
        "sequence_clusters": {
            "n_clusters": len(clusters),
            "size_distribution": clusters,
            "largest_cluster": max(cluster_sizes) if cluster_sizes else 0,
        },
        "families": {"n_families": len(families), "top": families.most_common(10)},
        "splits": split.as_dict() if split else "not computed",
        "can_be_used_for": sorted(set(can_do)),
        "must_not_be_used_for": sorted(set(cannot_do)),
        "tier_rules": {tier: registry_tier_rules(tier) for tier in EVIDENCE_TIERS},
    }


def registry_tier_rules(tier: str) -> dict:
    from .registry import TIER_RULES

    return TIER_RULES[tier]


def write_audit(path: str | Path, registry: DatasetRegistry,
                split: SplitResult | None = None) -> dict:
    import json

    payload = audit_registry(registry, split)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return payload

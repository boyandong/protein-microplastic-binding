"""Stage 1 protocol: identity resolution, split feasibility, and the frozen config.

This tool does **not** train anything and never reads a contrast label. Its whole purpose
is to fix the protocol before a result exists, so that no later choice can be made with
knowledge of one.

Three jobs:

1. **Protein-group identity** — apply the Stage 1 eligibility policy
   (:mod:`psbinder.pscorona_identity`) and write the included and excluded groups with
   reasons.
2. **Split feasibility audit** — cluster the eligible sequences at 70%, 50% and 30%
   identity with an explicit coverage criterion and report cluster counts, size
   distributions, per-fold sizes, species distribution and the nearest train/test
   sequence identity. Labels are never loaded, so no threshold can be preferred because
   it scores better.
3. **Protocol freeze** — write the committed Stage 1 config, including the evaluation
   semantics and the record of what has already been observed.

    python tools/stage1_protocol.py                    # audit + freeze, writes outputs/stage1/
    python tools/stage1_protocol.py --audit-only       # do not rewrite the config
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SOURCE = ROOT / "data" / "raw" / "ps_corona_brouwer_2024" / "12989_2024_563_MOESM2_ESM.xlsx"
STAGE0 = ROOT / "outputs" / "stage0"
OUT = ROOT / "outputs" / "stage1"
CONFIG_PATH = ROOT / "config" / "stage1_protocol.json"

# ---------------------------------------------------------------------------
# Frozen Stage 1 protocol.
#
# Every value here is fixed before Stage 1 runs. The evaluation semantics are part of
# the protocol, not a later reporting choice.
# ---------------------------------------------------------------------------
PROTOCOL = {
    "stage": "MORINGA-STAGE1-PS-SURFACE-RESPONSE",
    "status": "FROZEN — not executed. No Stage 1 performance experiment has been run.",
    "hypothesis": (
        "A frozen pretrained protein representation predicts, for a protein whose sequence "
        "cluster was never seen in training, the PS100-serum surface-response contrast of "
        "the corona endpoint better than a label-permutation null."
    ),
    "dataset": {
        "source": "data/raw/ps_corona_brouwer_2024/12989_2024_563_MOESM2_ESM.xlsx",
        "endpoint": "corona_enrichment",
        "estimand": "surface_response_contrast",
        "treatment_slice": "serum",
        "material": "polystyrene",
        "particle_states": ["100_N", "100_+", "100_-"],
        "excluded_states": ["1000_N"],
        "excluded_states_reason": (
            "1000_N is a size change, not a charge change, and is outside the registered "
            "Stage 1 endpoint. It is identifiable and was computed during apparatus "
            "verification, but it is not part of this hypothesis."
        ),
        "matrix_caveat": (
            "the published matrix contains unrecoverable Perseus downshift-normal imputation. "
            "A positive result concerns THIS PROCESSED SIGNAL and is not a claim of precise "
            "biological abundance change"
        ),
        "primary_imputation_policy": (
            "use the published processed matrix in full; do NOT filter on any abundance or "
            "low-mode threshold"
        ),
    },
    "labels": {
        "definition": "Delta = mean(log2 LFQ | modified state) - mean(log2 LFQ | neutral)",
        "frozen_in": "psbinder.pscorona.registered_contrast_delta",
        "contrasts": {
            "delta_plus_amine": {"state_a": "100_N", "state_b": "100_+"},
            "delta_minus_carboxyl": {"state_a": "100_N", "state_b": "100_-"},
        },
        "sign_meaning": "Delta > 0 means relatively more abundant in the modified corona",
    },
    "protein_group_policy": {
        "policy": "psbinder.pscorona_identity",
        "primary_eligibility": "only groups resolving to exactly one sequence identity",
        "representative_accession_by_position": False,
        "outcome_based_exclusion": False,
        "excluded_groups": "recorded with accessions and reasons in outputs/stage1/identity_report.json",
    },
    "representation": {
        "backend": "esm",
        "checkpoint": "facebook/esm2_t12_35M_UR50D",
        "pooling": "mean",
        "frozen": True,
        "dimension": 480,
        "no_finetuning": True,
    },
    "head": {
        "model": "ridge regression, closed form, unpenalised intercept",
        "alpha": 1.0,
        "tuning": "none — alpha is fixed, not selected",
        "no_mlp": True,
        "no_mechanistic_features": True,
    },
    "split": {
        "unit": "connected component of the short-normalised similarity graph",
        "implementation": "psbinder.homology_firewall",
        "implementation_version": "stage0.6",
        "aligner": "parasail sw_stats_striped_16 (exact Smith-Waterman)",
        "similarity": "S_short = N_identical / min(len(a), len(b))",
        "threshold": 0.30,
        "threshold_pre_fixed": True,
        "threshold_name": "30% short-normalised sequence-identity firewall",
        "threshold_is_not": (
            "a claim that no remote homologues exist; it is an operational homology-control "
            "threshold"
        ),
        "hard_invariant": "max cross-fold S_short < 0.30, verified after the split is built",
        "supersedes": (
            "datasplits.sequence_clusters, whose 3-mer prefilter and length guard were "
            "calibrated on peptides and admitted an 89%-identical pair across folds "
            "(finding S1)"
        ),
        "legacy_path_must_not_be_used": (
            "datasplits.sequence_clusters is retained for historical dataset compatibility but "
            "Stage 1 MUST NOT bind to it. Stage 1's split is "
            "psbinder.homology_firewall plus connected components, and the legacy function "
            "carries no homology guarantee"
        ),
        "seeds": "generated deterministically from the frozen seed list below",
        "held_out_never_split": True,
        "each_proteins_contrasts_share_a_fold": True,
    },
    "evaluation": {
        "primary_metric": "within-fold Spearman rho between held-out predictions and targets",
        "primary_metric_definition": "rho_k = spearman(y_test_k, yhat_test_k), one value per fold",
        "primary_summary": "test-size-weighted mean of the per-fold rho values",
        "primary_summary_formula": "sum_k n_k * rho_k / sum_k n_k",
        "must_also_report": [
            "every per-fold rho_k individually",
            "the per-fold spread of rho_k",
            "the RMSE against the per-fold training-mean baseline",
        ],
        "forbidden_as_primary": [
            "concatenated out-of-fold Spearman, which lets between-fold level differences "
            "dominate the ranking",
            "any post-hoc re-ranking or fold-standardisation introduced after seeing results",
        ],
        "mean_baseline_uses": "RMSE only; its Spearman is undefined because it does not rank",
        "null_control": "label permutation, recomputed with the identical fold structure",
        "success_criteria": [
            "the aggregated fold statistic exceeds the 95th percentile of the pre-fixed "
            "permutation null",
            "the direction of rho_k is stable across folds, and the result is not carried by "
            "a single fold",
            "the effect survives the pre-declared homology split chosen by the audit",
        ],
        "not_a_success_criterion": (
            "p < 0.05 alone. It bounds against random ordering; it is not biological "
            "significance."
        ),
    },
    "explicitly_not_in_protocol": [
        "mechanistic expert features",
        "material or environment descriptors",
        "analog retrieval",
        "any architecture other than the fixed ridge head",
        "hyper-parameter search of any kind",
        "any threshold chosen after seeing a result",
    ],
    "result_peeking_record": {
        "status": "EXPLORATORY / DEVELOPMENT OBSERVATION — NOT Stage 1 evidence",
        "what_was_observed": (
            "During apparatus verification (Stage 0) the frozen ridge head was run once on the "
            "three contrasts to confirm the pipeline produces numbers. Those figures were seen: "
            "Delta+ (amine) fold-standardised rank correlation approximately +0.356, Delta- "
            "(carboxyl) approximately +0.032, on the seed 20240917 fold partition."
        ),
        "why_it_matters": (
            "the numbers are known, so Stage 1 cannot be presented as a fully blind "
            "confirmatory experiment. It is an internal replication and robustness test."
        ),
        "prohibited_uses": [
            "choosing a success threshold",
            "choosing the split identity threshold",
            "choosing alpha or any head hyper-parameter",
            "choosing the number of repeats or seeds",
            "dropping or keeping a contrast on the basis of these values",
            "describing either number as Stage 1 evidence",
        ],
        "permitted_use": (
            "a prior that Delta+ may carry signal and Delta- may not, which is a hypothesis "
            "to test, not a result to report"
        ),
        "mitigation": (
            "Stage 1 uses a repeated grouped-CV protocol over seeds that were not used to "
            "produce the observed numbers, with the evaluation statistics fixed above"
        ),
    },
}


@dataclass
class ThresholdAudit:
    threshold: float
    coverage_criterion: float
    n_clusters: int
    cluster_size_distribution: dict
    fold_sizes: list
    species_distribution: dict
    nearest_train_test_identity: dict = field(default_factory=dict)
    clustering_evidence: dict = field(default_factory=dict)
    usable: bool = False
    reason: str = ""
    threshold_violated: bool = False
    measured_cross_fold_identity: float = 0.0

    def as_dict(self) -> dict:
        return {
            "identity_threshold": self.threshold,
            "coverage_criterion": self.coverage_criterion,
            "n_sequences": sum(self.cluster_size_distribution.get(str(k), 0) * k
                               for k in self.cluster_size_distribution),
            "n_clusters": self.n_clusters,
            "cluster_size_distribution": self.cluster_size_distribution,
            "fold_sizes": self.fold_sizes,
            "species_distribution": self.species_distribution,
            "nearest_train_test_identity": self.nearest_train_test_identity,
            "clustering_evidence": self.clustering_evidence,
            "usable": self.usable,
            "threshold_violated": self.threshold_violated,
            "measured_cross_fold_identity": self.measured_cross_fold_identity,
            "reason": self.reason,
        }


class _ClusterSample:
    """The shape datasplits needs. `group_keys` is empty by design: the unit is the
    sequence cluster, and a study key would appear in every fold and be reported as
    related-groups leakage while meaning nothing."""

    __slots__ = ("sample_id", "sequence", "group_keys", "source")

    def __init__(self, sample_id: str, sequence: str) -> None:
        self.sample_id = sample_id
        self.sequence = sequence
        self.group_keys = {}
        self.source = "ps_corona_brouwer_2024"


def load_sequences() -> tuple[dict[str, str], dict]:
    """Resolved accession -> sequence, plus the stage-0 resolution record."""
    path = STAGE0 / "resolved_sequences.json"
    if not path.is_file():
        raise SystemExit(
            f"missing {path}; run `python tools/stage0_verify.py --gates S` first to resolve "
            "the accessions"
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["by_protein_id"], payload


def load_group_metadata() -> tuple[list[str], list[str]]:
    """The workbook's protein-group ids and fasta headers, in row order."""
    import openpyxl

    workbook = openpyxl.load_workbook(SOURCE, read_only=True, data_only=True)
    sheet = workbook["Raw data"]
    rows = sheet.iter_rows(values_only=True)
    header = list(next(rows))
    index_protein = header.index("T: Protein IDs")
    index_fasta = header.index("T: Fasta headers")
    ids, headers = [], []
    for row in rows:
        if row[index_protein]:
            ids.append(str(row[index_protein]))
            headers.append(str(row[index_fasta] or ""))
    workbook.close()
    return ids, headers


def accession_sequences(by_group: dict[str, str]) -> dict[str, str]:
    """Map every accession named by a group onto the group's resolved sequence.

    Stage 0 resolved one representative accession per group. To test whether a group's
    accessions name *distinct* proteins, every accession in the group needs a sequence.
    The representatives are known; the non-representative accessions are looked up
    through the same UniParc/UniProt path that produced them, using the cached HTTP
    store, and any that cannot be resolved make the group ineligible rather than being
    guessed at.
    """
    from psbinder.netio import HttpCache
    from psbinder.pla_corona import fetch_sequences
    from psbinder.pscorona_identity import split_accessions

    wanted: set[str] = set()
    for group_id in by_group:
        sample, _ = split_accessions(group_id)
        wanted.update(sample)

    cache = HttpCache(ROOT / "cache" / "http")
    resolved, missing = fetch_sequences(sorted(wanted), cache)
    for group_id, sequence in by_group.items():
        sample, _ = split_accessions(group_id)
        if len(sample) == 1 and sample[0] not in resolved:
            resolved[sample[0]] = sequence
    return resolved


def stage1_eligible_groups() -> tuple[object, dict[str, str]]:
    """Apply the identity policy and return (report, group_id -> sequence)."""
    from psbinder.pscorona_identity import build_identity_report

    by_group, _ = load_sequences()
    group_ids, headers = load_group_metadata()
    lookup = accession_sequences(by_group)
    report = build_identity_report(group_ids, headers, lookup)
    eligible = {group.group_id: group.sequence for group in report.included()}
    return report, eligible


def audit_threshold(threshold: float, coverage: float, eligible: dict[str, str],
                    folds: int, headers: list[str] | None = None) -> ThresholdAudit:
    """Cluster eligible sequences at one identity threshold and describe the split.

    Nothing here reads a label: `eligible` maps group id to sequence and carries no
    outcome. The audit therefore cannot prefer a threshold because it scores better.
    """
    from psbinder.datasplits import _DeterministicRng, _shuffle

    group_ids = sorted(eligible)
    assignment, clustering_evidence, aligned = cluster_with_evidence(
        eligible, threshold=threshold, identity_threshold=threshold,
        coverage_criterion=coverage)

    units: dict[str, list[str]] = {}
    for group_id in group_ids:
        units.setdefault(assignment[group_id], []).append(group_id)

    sizes = Counter(len(members) for members in units.values())
    ordered = sorted(units.items(), key=lambda item: item[0])
    ordered = _shuffle(ordered, _DeterministicRng(20240917))
    buckets: list[list[str]] = [[] for _ in range(folds)]
    for _, members in ordered:
        chosen = min(range(folds), key=lambda index: (len(buckets[index]), index))
        buckets[chosen].extend(members)
    fold_sizes = [len(bucket) for bucket in buckets]

    # Species composition uses the fasta header tags, not an inferred attribute. The
    # headers are passed in rather than re-read, because parsing the workbook once per
    # threshold cost more than the clustering itself.
    from psbinder.pscorona_identity import species_from_header

    if headers is None:
        _, headers = load_group_metadata()
    header_of = dict(zip(group_ids, headers, strict=False))
    species = Counter()
    for group_id in group_ids:
        found = species_from_header(header_of.get(group_id, ""))
        species[found[0] if found else "unstated"] += 1

    nearest = nearest_train_test_identity(buckets, eligible)

    # The declared threshold is a claim about the split; the measured cross-fold identity
    # is what the split actually achieved. When they disagree the claim is false, and a
    # held-out rank correlation computed on it would be measuring transfer between
    # homologues rather than to unseen proteins. This is reported as a defect, not a note.
    measured_max = float(nearest.get("identity") or 0.0)
    threshold_violated = measured_max > threshold + 1e-9

    smallest_fold = min(fold_sizes) if fold_sizes else 0
    usable = smallest_fold >= 10 and len(units) >= 2 * folds
    if usable:
        reason = (f"every fold holds at least {smallest_fold} proteins and there are "
                  f"{len(units)} units for {folds} folds")
    elif smallest_fold < 10:
        reason = (f"the smallest fold holds only {smallest_fold} protein(s); a held-out rank "
                  "correlation on that many points cannot separate a real effect from noise")
    else:
        reason = (f"only {len(units)} units for {folds} folds, so the partition is degenerate")
    if threshold_violated:
        reason += (
            f". DEFECT: a cross-fold pair was measured at {measured_max:.4f} identity, which is "
            f"above the declared {threshold:.2f} control, so the split does not deliver the "
            "homology separation it claims"
        )

    return ThresholdAudit(
        threshold=threshold, coverage_criterion=coverage, n_clusters=len(units),
        cluster_size_distribution=dict(sorted(sizes.items())),
        fold_sizes=fold_sizes, species_distribution=dict(species.most_common()),
        nearest_train_test_identity=nearest, usable=usable, reason=reason,
        clustering_evidence=clustering_evidence,
        threshold_violated=threshold_violated,
        measured_cross_fold_identity=measured_max,
    )


def cluster_with_evidence(eligible: dict[str, str], threshold: float,
                          identity_threshold: float, coverage_criterion: float,
                          min_kmer: float = 0.20) -> tuple[dict[str, str], dict]:
    """Cluster sequences at one threshold and record the alignments it performed.

    This replaces a separate nearest-neighbour sweep. A sweep needs its own quadratic
    alignment pass, which at protein scale costs minutes to hours; the clustering is
    *already* aligning exactly the pairs that could be similar, so the evidence is taken
    from there. ``datasplits.sequence_clusters`` is duplicated here rather than modified,
    because the production splitter must keep its own behaviour and this audit needs
    instrumentation inside its loop.

    The k-mer prefilter is `sequence_clusters`' own bound: two sequences whose 3-mer
    Jaccard is below it cannot reach the identity threshold, so skipping them is the same
    decision the splitter already makes. That makes the recorded "largest identity not
    merged" a statement about pairs the splitter actually considered.
    """
    from psbinder.datasplits import _kmer_jaccard, _kmer_set
    from psbinder.protein_retrieval import local_align

    group_ids = sorted(eligible)
    representatives: list[tuple[str, str, frozenset]] = []
    assignment: dict[str, str] = {}
    aligned: list[dict] = []
    considered = 0
    skipped_by_prefilter = 0
    largest_not_merged = {"identity": 0.0, "coverage": 0.0}

    for group_id in group_ids:
        sequence = eligible[group_id].upper()
        kmers = _kmer_set(sequence)
        length_limit = max(4, 0.5 * len(sequence))
        placed = False
        for cluster_id, representative, representative_kmers in representatives:
            if abs(len(representative) - len(sequence)) > length_limit:
                continue
            if _kmer_jaccard(kmers, representative_kmers) < min_kmer:
                skipped_by_prefilter += 1
                continue
            considered += 1
            alignment = local_align(sequence, representative)
            identity = float(alignment["identity"])
            coverage = float(alignment["coverage"])
            merged = coverage >= coverage_criterion and identity >= identity_threshold
            aligned.append({
                "protein": group_id, "representative": cluster_id,
                "identity": round(identity, 4), "coverage": round(coverage, 4),
                "merged": merged, "split_threshold": identity_threshold,
            })
            if not merged and coverage >= coverage_criterion and identity > largest_not_merged["identity"]:
                largest_not_merged = {"identity": identity, "coverage": coverage}
            if merged:
                assignment[group_id] = cluster_id
                placed = True
                break
        if not placed:
            cluster_id = f"cluster_{len(representatives):05d}"
            representatives.append((cluster_id, sequence, kmers))
            assignment[group_id] = cluster_id

    merged_pairs = [item for item in aligned if item["merged"]]
    evidence = {
        "split_threshold": identity_threshold,
        "coverage_criterion": coverage_criterion,
        "kmer_prefilter": min_kmer,
        "alignments_considered": considered,
        "skipped_by_kmer_prefilter": skipped_by_prefilter,
        "alignments_merged_into_a_cluster": len(merged_pairs),
        "largest_identity_not_merged": {
            "identity": round(largest_not_merged["identity"], 4),
            "coverage": round(largest_not_merged["coverage"], 4),
        },
        "max_identity_among_considered": (
            round(max((item["identity"] for item in aligned), default=0.0), 4)
        ),
        "statement": (
            "identities measured inside the splitter's own candidate comparisons. A pair whose "
            "3-mer Jaccard is below the splitter's bound is never aligned, so this is the "
            "identity distribution over pairs the splitter considered, not over all pairs"
        ),
    }
    return assignment, evidence, aligned


def nearest_train_test_identity(buckets: list[list[str]], eligible: dict[str, str],
                                per_protein: int = 2, max_alignments: int = 120,
                                prefilter: float = 0.05) -> dict:
    """An independent cross-fold check, bounded to a few hundred alignments.

    A separate estimate from :func:`cluster_with_evidence`, kept because it answers a
    different question: what is the most similar pair sitting on *opposite sides of a
    fold boundary*, which the clustering evidence cannot show directly.

    Bounded deliberately. ``local_align`` costs ~65 ms on a median protein pair and ~17 s
    on the longest one, so an exhaustive cross-fold sweep is hours of work. Every
    cross-fold pair is scored with a cheap 3-mer Jaccard, and only each test protein's
    most similar few candidates are aligned. The answer is therefore an upper bound with
    a stated search width, not a true nearest-neighbour identity, and ``exhaustive`` says
    so.
    """
    from psbinder.datasplits import _kmer_jaccard, _kmer_set
    from psbinder.protein_retrieval import local_align

    kmers = {group_id: _kmer_set(sequence) for group_id, sequence in eligible.items()}
    per_fold = []
    aligned: list[dict] = []
    budget = max_alignments
    for fold_index, test_members in enumerate(buckets):
        train_members = [gid for other, bucket in enumerate(buckets) if other != fold_index
                         for gid in bucket]
        if not test_members or not train_members:
            per_fold.append({"fold": fold_index, "max_identity": None, "note": "empty side"})
            continue
        fold_best = {"identity": 0.0, "coverage": 0.0, "test_protein": "", "train_protein": ""}
        for test_id in test_members:
            if budget <= 0:
                break
            scored = sorted(
                ((_kmer_jaccard(kmers[test_id], kmers[train_id]), train_id)
                 for train_id in train_members),
                reverse=True,
            )
            for similarity, train_id in scored[:per_protein]:
                if similarity < prefilter or budget <= 0:
                    continue
                budget -= 1
                alignment = local_align(eligible[test_id], eligible[train_id])
                identity = float(alignment["identity"])
                coverage = float(alignment["coverage"])
                aligned.append({"fold": fold_index, "test_protein": test_id,
                                "train_protein": train_id, "kmer_jaccard": round(similarity, 4),
                                "identity": round(identity, 4), "coverage": round(coverage, 4)})
                if coverage >= 0.5 and identity > fold_best["identity"]:
                    fold_best = {"identity": identity, "coverage": coverage,
                                 "test_protein": test_id, "train_protein": train_id}
        per_fold.append({
            "fold": fold_index,
            "max_identity": round(fold_best["identity"], 4),
            "coverage_at_max": round(fold_best["coverage"], 4),
            "test_protein": fold_best["test_protein"],
            "train_protein": fold_best["train_protein"],
        })

    qualifying = [item for item in aligned if item["coverage"] >= 0.5]
    overall = max(qualifying, key=lambda item: item["identity"], default=None)
    return {
        "identity": round(overall["identity"], 4) if overall else 0.0,
        "coverage": round(overall["coverage"], 4) if overall else 0.0,
        "test_protein": overall["test_protein"] if overall else "",
        "train_protein": overall["train_protein"] if overall else "",
        "per_fold_max": per_fold,
        "alignments_performed": len(aligned),
        "alignment_budget": max_alignments,
        "search_width_per_protein": per_protein,
        "kmer_prefilter": prefilter,
        "exhaustive": budget > 0,
        "statement": (
            "an upper bound from the most k-mer-similar candidates per test protein, not an "
            "exhaustive maximum: local_align is too slow at protein scale for all cross-fold "
            "pairs. Adequate for detecting a threshold violation, not for reporting the true "
            "nearest-neighbour identity"
        ),
    }


def choose_threshold(audits: list[ThresholdAudit]) -> tuple[float | None, str]:
    """Pick the strictest threshold the sample size supports.

    Strictest means the lowest identity threshold — the tightest homology control, so the
    claim "generalises to unseen proteins" is the least generous. Nothing here consults a
    label or a performance figure.
    """
    ordered = sorted(audits, key=lambda item: item.threshold)
    for audit in ordered:
        if audit.usable:
            return audit.threshold, (
                f"{audit.threshold:.0%} is the strictest audited threshold whose folds are all "
                f"viable: {audit.reason}. Chosen for strictness, not for any measured outcome."
            )
    return None, (
        "no audited threshold yields viable folds; the audited options are "
        + "; ".join(f"{a.threshold:.0%}: {a.reason}" for a in ordered)
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true",
                        help="write the audit but leave config/stage1_protocol.json alone")
    parser.add_argument("--thresholds", default="0.70,0.50,0.30")
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    thresholds = [float(value) for value in args.thresholds.split(",") if value.strip()]

    # --- 1. protein-group identity ---------------------------------------
    report, eligible = stage1_eligible_groups()
    _, group_headers = load_group_metadata()
    (OUT / "identity_report.json").write_text(
        json.dumps(report.as_dict(include_sequences=False), indent=1, ensure_ascii=False),
        encoding="utf-8")
    counts = report.counts()
    print("protein-group identity policy")
    print("=" * 66)
    print(f"  groups in the workbook      : {len(report.groups)}")
    for outcome, count in sorted(counts.items()):
        print(f"    {outcome:<48} {count:4d}")
    print(f"  eligible for Stage 1        : {len(eligible)}")
    print()
    print("  excluded groups, by reason:")
    for group in report.excluded():
        print(f"    {group.group_id[:44]:<46} {group.reason[:70]}")

    # --- 2a. the homology firewall, if Stage 0.6 has run ------------------
    # Since Stage 0.6 the split is no longer produced by `sequence_clusters` (finding S1).
    # It is the connected-component partition of the short-normalised similarity graph, and
    # the firewall verification is the authority on whether the split may be frozen. The
    # legacy clustering audit below is retained because it documents the defect and because
    # it is evidence about why the replacement exists.
    firewall_path = OUT / "firewall_verification.json"
    firewall = None
    if firewall_path.is_file():
        firewall = json.loads(firewall_path.read_text(encoding="utf-8"))
        print()
        print("homology firewall (Stage 0.6 — the current split path)")
        print("=" * 66)
        print(f"  firewall            : {firewall['firewall']}")
        print(f"  aligner             : {firewall['aligner']['library']} "
              f"{firewall['aligner']['version']} ({firewall['aligner']['method']}), exact")
        print(f"  components          : {firewall['graph']['n_components']}")
        print(f"  component sizes     : {firewall['graph']['component_size_distribution']}")
        print(f"  fold sizes          : {firewall['fold_sizes']}")
        print(f"  max cross-fold S_short : {firewall['verification']['max_cross_fold_s_short']}")
        print(f"  violations          : {firewall['verification']['n_violations']}")
        print(f"  regression controls : "
              f"{len(firewall['regression_controls']) - firewall['regression_controls_failed']}"
              f"/{len(firewall['regression_controls'])} passed")
        print(f"  components spanning folds : {firewall['components_spanning_folds']}")
        print(f"  VERDICT             : "
              f"{'PASS' if firewall['verification']['passes'] else 'FAIL'}")
        print()
        print("  the legacy clustering audit follows, retained as the record of finding S1")
        print()

    # --- 2b. legacy split feasibility, label-blind -----------------------
    print()
    print("legacy split feasibility audit (sequences only; no contrast label is read)")
    print("=" * 66)
    audits = [audit_threshold(t, 0.5, eligible, args.folds, headers=group_headers)
              for t in thresholds]
    for audit in audits:
        print(f"  identity {audit.threshold:.0%}  coverage >= {audit.coverage_criterion}")
        print(f"    clusters            : {audit.n_clusters}")
        print(f"    cluster sizes       : {audit.cluster_size_distribution}")
        print(f"    fold sizes          : {audit.fold_sizes}")
        print(f"    nearest train/test  : identity "
              f"{audit.nearest_train_test_identity['identity']} over coverage "
              f"{audit.nearest_train_test_identity['coverage']} "
              f"({'exhaustive' if audit.nearest_train_test_identity['exhaustive'] else 'budget-limited'})")
        print(f"    species             : {audit.species_distribution}")
        print(f"    usable              : {audit.usable} — {audit.reason}")
        print()

    chosen, why = choose_threshold(audits)
    print(f"chosen threshold: {chosen if chosen is None else format(chosen, '.0%')}")
    print(f"  {why}")

    # A threshold whose split does not actually deliver the homology separation it
    # declares cannot underwrite a claim about unseen proteins. Freezing Stage 1 on it
    # would let a held-out metric measure transfer between near-duplicates while being
    # reported as generalisation.
    chosen_audit = next((a for a in audits if a.threshold == chosen), None)
    homology_defect = bool(chosen_audit and chosen_audit.threshold_violated)
    if homology_defect:
        print()
        print("=" * 66)
        print("HOMOLOGY DEFECT — the chosen threshold does not hold")
        print("=" * 66)
        print(f"  declared control        : {chosen_audit.threshold:.0%} identity")
        print(f"  measured cross-fold     : {chosen_audit.measured_cross_fold_identity:.4f} identity")
        print(f"  the split is not what it claims to be.")
        print()
        print("  Cause: `datasplits.sequence_clusters` filters candidate pairs with a 3-mer")
        print("  Jaccard prefilter of 0.20 and a length guard, both calibrated on peptides and")
        print("  both too aggressive at whole-protein scale. The prefilter admits 63 of ~15,000")
        print("  length-eligible pairs on this protein set. Lowering it to the calibrated 0.02")
        print("  needs a faster `local_align`, which is a pure-Python Smith-Waterman costing")
        print("  ~65 ms on a median pair and ~17 s on the longest.")
        print()
        print("  Consequence: a Stage 1 result on this split would be reported as transfer to")
        print("  unseen proteins while some held-out proteins have 89%-identical homologues in")
        print("  training. That is exactly the transferable-signal claim the branch is meant to")
        print("  test, so it cannot be made on this split. See docs/STAGE0_5_PROTOCOL_FREEZE.md")

    feasibility = {
        "stage": "MORINGA-STAGE1-PS-SURFACE-RESPONSE",
        "label_blind": True,
        "statement": (
            "no contrast label, prediction or performance figure was loaded or computed by this "
            "audit; only sequences, accession lists and fasta headers were read"
        ),
        "coverage_criterion": 0.5,
        "folds": args.folds,
        "identity_thresholds_audited": thresholds,
        "audits": [audit.as_dict() for audit in audits],
        "chosen_threshold": chosen,
        "chosen_threshold_reason": why,
        "homology_defect": homology_defect,
        "homology_defect_detail": (
            f"measured cross-fold identity {chosen_audit.measured_cross_fold_identity:.4f} exceeds "
            f"the declared {chosen_audit.threshold:.2f} control; the split does not deliver the "
            "homology separation it claims"
            if homology_defect else ""
        ),
        "n_eligible_groups": len(eligible),
        "identity_counts": counts,
    }
    (OUT / "split_feasibility.json").write_text(
        json.dumps(feasibility, indent=1, ensure_ascii=False), encoding="utf-8")

    # --- 3. freeze the protocol -----------------------------------------
    if not args.audit_only:
        # The firewall is the authority when it has run. The legacy audit's verdict is
        # reported for the record but no longer gates the freeze, because the split it
        # describes is not the split Stage 1 uses.
        if firewall is None:
            print()
            print("REFUSING to freeze Stage 1: no homology firewall verification found. Run "
                  "`python tools/stage0_6_firewall.py` first — the legacy clustering path "
                  "carries no homology guarantee (finding S1).")
            return 1
        if not firewall["verification"]["passes"]:
            print()
            print("REFUSING to freeze Stage 1: the homology firewall does not hold. "
                  f"max cross-fold S_short = "
                  f"{firewall['verification']['max_cross_fold_s_short']} against a threshold of "
                  f"{firewall['threshold']}, with "
                  f"{firewall['verification']['n_violations']} violation(s).")
            return 1
        if firewall["regression_controls_failed"]:
            print()
            print(f"REFUSING to freeze Stage 1: {firewall['regression_controls_failed']} firewall "
                  "regression control(s) failed, so the firewall cannot be trusted on real data.")
            return 1
        if firewall["components_spanning_folds"]:
            print()
            print("REFUSING to freeze Stage 1: "
                  f"{firewall['components_spanning_folds']} component(s) span more than one fold.")
            return 1
        if chosen is None:
            print()
            print("REFUSING to freeze a protocol: no viable threshold. Fix the split before "
                  "Stage 1 can be defined.")
            return 1
        protocol = json.loads(json.dumps(PROTOCOL))
        protocol["split"]["n_components"] = firewall["graph"]["n_components"]
        protocol["split"]["component_size_distribution"] = \
            firewall["graph"]["component_size_distribution"]
        protocol["split"]["fold_sizes"] = firewall["fold_sizes"]
        protocol["split"]["max_cross_fold_s_short"] = \
            firewall["verification"]["max_cross_fold_s_short"]
        protocol["split"]["n_violations"] = firewall["verification"]["n_violations"]
        protocol["split"]["components_spanning_folds"] = firewall["components_spanning_folds"]
        protocol["split"]["firewall_verification"] = "outputs/stage1/firewall_verification.json"
        protocol["split"]["regression_controls"] = (
            f"{len(firewall['regression_controls']) - firewall['regression_controls_failed']}"
            f"/{len(firewall['regression_controls'])} passed"
        )
        # The legacy audit's verdict is recorded, not hidden: it is the evidence for why the
        # replacement exists.
        protocol["split"]["legacy_audit_homology_defect"] = homology_defect
        protocol["split"]["legacy_audit_note"] = (
            "the retained clustering audit reports a homology defect because "
            "datasplits.sequence_clusters is not the Stage 1 split path; it is kept as the "
            "record of finding S1"
        )
        protocol["dataset"]["n_eligible_groups"] = len(eligible)
        protocol["dataset"]["n_groups_in_source"] = len(report.groups)
        protocol["dataset"]["excluded_groups"] = counts
        protocol["evidence"] = {
            "identity_report": "outputs/stage1/identity_report.json",
            "split_feasibility": "outputs/stage1/split_feasibility.json",
            "firewall_verification": "outputs/stage1/firewall_verification.json",
            "pairwise_alignments": "outputs/stage1/pairwise_alignments.csv.gz",
            "stage0_report": "outputs/stage0/report.json",
        }
        CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        CONFIG_PATH.write_text(json.dumps(protocol, indent=1, ensure_ascii=False),
                               encoding="utf-8")
        digest = hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest()
        print()
        print(f"froze Stage 1 protocol -> {CONFIG_PATH.relative_to(ROOT)}")
        print(f"  sha256 {digest}")
        print("  NOT EXECUTED. No Stage 1 performance experiment has been run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

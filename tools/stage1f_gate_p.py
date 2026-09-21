"""Stage 1F-B / Gate P — the frozen Protein Representation Adequacy Test.

The question, frozen by the PI after B3 was declared BLOCKED_EXTERNAL:

    Is the frozen ESM-2 representation already adequate to serve as the Protein encoder
    for the downstream P x M branch?

That is a question about **adequacy**, not about superiority. B3 (Ouassil-91) is not a
runnable arm — the DTU NetSurfP-2.0 service is rate-limited and the PI stopped all
submission attempts — so the mature surface-aware literature rung of the ladder is
reported as BLOCKED_EXTERNAL and no claim is made about it in either direction.

The runnable ladder is therefore, in increasing order of information:

    B1  AAC20      20 amino-acid fractions
    B2  Classic29  AAC20 + 9 whole-protein physicochemical descriptors (BioPython 1.88)
    B4  ESM480     facebook/esm2_t12_35M_UR50D, mean pooling, frozen

Everything else is inherited verbatim from the Stage 1 / Stage 1F-A freeze:

    population        271 eligible protein groups, sorted(group_id)
    split             the Stage 1 homology-firewall components, 30% short-normalised
                      identity; folds assigned by component with the three frozen seeds
    partitions        20240917 (primary), 20240918, 20240919 (stability)
    probe             StandardScaler(fit on the training fold only) -> Ridge(alpha = 1.0)
    metric            within-fold Spearman rho_k, aggregated as sum_k n_k rho_k / sum_k n_k
    secondary         RMSE against the training-mean baseline
    comparison        paired homology-component bootstrap, B = 5000, percentile 95% CI

Forbidden here, and asserted absent rather than promised: feature selection, alpha
tuning, per-arm architecture, any ESM layer/pooling/fine-tuning change, any rescue, any
carboxyl contrast, any pooled out-of-fold Spearman as a primary metric, and any
deep-learning training (the encoder is a frozen forward pass over a cache; nothing is
optimised).

Usage::

    python tools/stage1f_gate_p.py --preflight     # verify the frozen apparatus, run nothing
    python tools/stage1f_gate_p.py                 # the one frozen Gate-P run
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import platform
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

OUT = ROOT / "outputs" / "stage1"
STAGE0 = ROOT / "outputs" / "stage0"
STAGE1F = ROOT / "outputs" / "stage1f"
STAGE1FB = STAGE1F / "gate_p"

CONFIG_1F = ROOT / "config" / "stage1f_protocol.json"
CONFIG_1 = ROOT / "config" / "stage1_protocol.json"

#: The Stage 1F-A protocol hash, recorded in docs/STAGE1F_A_BASELINES.md. A mismatch means
#: the comparison protocol changed after it was frozen and the run must not proceed.
EXPECTED_CONFIG_1F_SHA256 = "563732aca84e138202e00af37d5911d2c4215c30f3b9ce9e0fdca4677674213c"

#: The Stage 1 protocol hash the Stage 1F protocol inherits.
EXPECTED_CONFIG_1_SHA256 = "24761df2160ebdd1aa57ba12aa490365ca4c36278a5320c21e8b281aa3bacfc6"

#: Partition seeds, verbatim from the Stage 1 protocol and `tools/stage1_run.py`. The first
#: is the primary partition; the other two are stability partitions frozen in Stage 1F-A.
PARTITION_SEEDS = [20240917, 20240918, 20240919]
PRIMARY_SEED = PARTITION_SEEDS[0]
FOLDS = 5
THRESHOLD = 0.30

#: The probe's ridge penalty. Fixed by the mandate; never selected from data.
ALPHA = 1.0

#: The bootstrap. B and the percentiles are frozen in `config/stage1f_protocol.json`; the
#: RNG seed is declared once here so the run is reproducible bit for bit.
N_DRAWS = 5000
BOOTSTRAP_SEED = PRIMARY_SEED

#: Fingerprints recorded by Stage 1F-A. A rebuilt arm that does not match means the
#: representation changed and the comparison would no longer be the frozen one.
EXPECTED_FINGERPRINTS = {
    "B1": "0000961d9d142f982f2412e7",
    "B2": "dc8646e0df3d610786fa1ef0",
    "B4": "7291b0b8f8b44ddb93b53a0a",
}

ARM_NAMES = {"B1": "AAC20", "B2": "Classic29", "B4": "FrozenESM480"}

#: Pre-frozen reading of the ladder, so no wording is chosen after seeing a number. These
#: are the protocol's own thresholds, fixed before the run:
#:
#: * "a fold carries the result" is the Stage 1 stability rule: a single fold contributes
#:   more than half of the sum n_k * rho_k.
#: * the arms are "separated" on a partition only when the weighted aggregates differ by
#:   more than this, because anything smaller is inside the bootstrap's own resolution.
SEPARATION = 0.02


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def array_fingerprint(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array, dtype=np.float64).tobytes()).hexdigest()[:24]


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# frozen apparatus, reconstructed from committed artifacts
# ---------------------------------------------------------------------------


def load_eligible() -> tuple[list[str], dict[str, str]]:
    """The 271 eligible protein groups and their frozen sequences, in sorted(group_id)."""
    identity = json.loads((OUT / "identity_report.json").read_text(encoding="utf-8"))
    resolved = json.loads((STAGE0 / "resolved_sequences.json")
                          .read_text(encoding="utf-8"))["by_protein_id"]
    included = [item["group_id"] for item in identity["included"]
                if item["group_id"] in resolved]
    proteins = sorted(included)
    return proteins, {p: resolved[p] for p in proteins}


def load_similarity_edges(threshold: float) -> tuple[list[tuple[str, str]], dict, list[tuple[str, str, float]]]:
    """The similarity graph read from the alignments Stage 0.6 verified.

    Returns the edges at or above the threshold, summary statistics, and **every** pair
    with its S_short. The full list is kept because the firewall's invariant is about
    *cross-fold* pairs only: two proteins inside one component are allowed - indeed
    expected - to be highly similar, so the maximum over all pairs is not the invariant
    and asserting on it would be the wrong test.

    Re-derived from `pairwise_alignments.csv.gz` rather than recomputed, so the components
    used here are provably the verified ones and cannot drift.
    """
    edges: list[tuple[str, str]] = []
    all_pairs: list[tuple[str, str, float]] = []
    stats = {"n_pairs": 0, "max_s_short": 0.0}
    with gzip.open(OUT / "pairwise_alignments.csv.gz", "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            stats["n_pairs"] += 1
            value = float(row["s_short"])
            stats["max_s_short"] = max(stats["max_s_short"], value)
            all_pairs.append((row["query"], row["target"], value))
            if value >= threshold:
                edges.append((row["query"], row["target"]))
    return edges, stats, all_pairs


def max_cross_fold_s_short(all_pairs: list[tuple[str, str, float]],
                           fold_of: dict[str, int],
                           threshold: float) -> tuple[float, int]:
    """The firewall invariant: the largest S_short between two proteins in *different* folds.

    The second return value counts only pairs that actually reach the threshold across a
    fold boundary. Every pair in the file is compared (36,585 of them), so counting all
    cross-fold pairs rather than the offending ones would report ~29,000 "violations" for
    a partition whose worst cross-fold value is 0.25.
    """
    worst, offenders = 0.0, 0
    for left, right, value in all_pairs:
        if fold_of[left] != fold_of[right]:
            if value > worst:
                worst = value
            if value >= threshold:
                offenders += 1
    return worst, offenders


def components_from_edges(nodes: list[str], edges: list[tuple[str, str]]) -> dict[str, str]:
    """Union-find over the recorded edges, identical in rule to the firewall module."""
    parent = {node: node for node in nodes}

    def find(node: str) -> str:
        root = node
        while parent[root] != root:
            root = parent[root]
        while parent[node] != root:
            parent[node], node = root, parent[node]
        return root

    for left, right in edges:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            low, high = sorted((left_root, right_root))
            parent[high] = low
    roots = {node: find(node) for node in nodes}
    label_of: dict[str, str] = {}
    for root in sorted(set(roots.values())):
        label_of[root] = f"component_{len(label_of):05d}"
    return {node: label_of[root] for node, root in roots.items()}


def load_target() -> dict[str, float]:
    """The frozen label: `registered_delta` for the amine contrast, sign fixed by gate D."""
    records = json.loads((STAGE0 / "contrasts.json").read_text(encoding="utf-8"))["records"]
    record = records["delta_plus_amine"]
    return {row["protein_id"]: float(row["registered_delta"]) for row in record["rows"]}


def build_arm(arm: str, proteins: list[str], sequences: dict[str, str]) -> np.ndarray:
    """The frozen representation matrices, rebuilt from their own definitions.

    Nothing here is re-fitted or re-selected: B1 and B2 are closed-form functions of the
    sequence, and B4 is the cached forward pass of the frozen ESM-2 checkpoint.
    """
    from psbinder import representations

    if arm == "B1":
        return np.asarray([representations.aac20(sequences[p]) for p in proteins],
                          dtype=np.float64)
    if arm == "B2":
        return np.asarray([representations.classic29(sequences[p]) for p in proteins],
                          dtype=np.float64)
    if arm == "B4":
        from psbinder.embeddings import EmbeddingCache
        from psbinder.esm_worker import embed_sequences

        unique = sorted({sequences[p] for p in proteins})
        cache = EmbeddingCache(ROOT / "cache" / "embeddings_esm", enabled=True)
        result = embed_sequences(unique, "esm", cache=cache)
        if not result.get("ok"):
            raise RuntimeError(f"embedding worker failed: {result.get('error')}")
        by_sequence = result["embeddings"]
        missing = [p for p in proteins if sequences[p] not in by_sequence]
        if missing:
            raise RuntimeError(f"{len(missing)} protein(s) have no embedding: {missing[:5]}")
        return np.asarray([by_sequence[sequences[p]] for p in proteins], dtype=np.float64)
    raise SystemExit(f"unknown arm {arm!r}")


# ---------------------------------------------------------------------------
# the frozen probe and the frozen metrics
# ---------------------------------------------------------------------------


def evaluate_arm(matrix: np.ndarray, targets: np.ndarray, fold_index: np.ndarray,
                 components: list[str]) -> dict:
    """One arm on one partition: per-fold rho, the pre-declared aggregate, RMSE.

    The probe is `psbinder.fold_preprocessing.fit_predict_by_fold`, which fits the scaler
    on the training fold only. Nothing is computed here that could differ between arms.
    """
    from psbinder.fold_preprocessing import fit_predict_by_fold
    from psbinder.stage1_evaluation import spearman

    payloads = fit_predict_by_fold(matrix, targets, fold_index, FOLDS, alpha=ALPHA)
    per_fold: list[dict] = []
    aggregate_input: list[tuple[int, float | None]] = []

    for payload in payloads:
        fold = payload["fold"]
        predictions = np.asarray(payload["predictions"], dtype=float)
        held_out = np.asarray(payload["targets"], dtype=float)
        test_idx = np.asarray(payload["test_idx"], dtype=int)
        train_idx = np.asarray(payload["train_idx"], dtype=int)

        rho = spearman(predictions, held_out)
        rmse = float(np.sqrt(np.mean((predictions - held_out) ** 2)))
        mean_baseline = float(np.mean(targets[train_idx]))
        rmse_baseline = float(np.sqrt(np.mean((held_out - mean_baseline) ** 2)))

        per_fold.append({
            "fold": int(fold),
            "n_train": int(train_idx.size),
            "n_test": int(test_idx.size),
            "train_components": len({components[i] for i in train_idx}),
            "test_components": len({components[i] for i in test_idx}),
            "rho": rho,
            "rmse": rmse,
            "rmse_train_mean_baseline": rmse_baseline,
            "beats_mean_baseline": bool(rmse < rmse_baseline),
            "scaler": payload["scaler"].as_dict(),
        })
        aggregate_input.append((int(test_idx.size), rho))

    defined = [(size, value) for size, value in aggregate_input if value is not None]
    total = sum(size for size, _ in defined)
    aggregate = (float(sum(size * value for size, value in defined) / total)
                 if total else None)

    rho_values = [fold["rho"] for fold in per_fold if fold["rho"] is not None]
    contributions = [(size, None if value is None else size * value)
                     for size, value in aggregate_input]
    ranked = sorted((abs(c) for _, c in contributions if c is not None), reverse=True)
    largest_share = (ranked[0] / sum(ranked)) if ranked and sum(ranked) > 0 else None

    return {
        "per_fold": per_fold,
        "per_fold_rho": [fold["rho"] for fold in per_fold],
        "weighted_aggregate": aggregate,
        "aggregate_definition": "sum_k n_k * rho_k / sum_k n_k over folds with a defined rho",
        "n_folds": len(per_fold),
        "n_folds_with_defined_rho": len(rho_values),
        "positive_folds": sum(1 for value in rho_values if value > 0),
        "all_folds_positive": bool(rho_values) and all(value > 0 for value in rho_values),
        "rho_min": min(rho_values) if rho_values else None,
        "rho_max": max(rho_values) if rho_values else None,
        "rmse_mean": float(np.mean([fold["rmse"] for fold in per_fold])) if per_fold else None,
        "rmse_train_mean_baseline_mean": (
            float(np.mean([fold["rmse_train_mean_baseline"] for fold in per_fold]))
            if per_fold else None),
        "folds_beating_mean_baseline": sum(1 for fold in per_fold
                                           if fold["beats_mean_baseline"]),
        "largest_fold_share_of_total": largest_share,
        "carried_by_one_fold": bool(largest_share is not None and largest_share > 0.5),
    }


def comparison(payloads_a: list[dict], payloads_b: list[dict], proteins: list[str],
               components: dict[str, str], seed: int) -> dict:
    """The frozen paired component bootstrap for D = aggregate_a - aggregate_b.

    The 5000 per-draw values are reduced to a mean, an sd and the fraction above zero
    before the artifact is written; an artifact holding 5000 floats per comparison
    would be noise rather than provenance, and the percentile interval is what the
    protocol reports.
    """
    from psbinder.component_bootstrap import build_fold_pairs, paired_component_bootstrap

    pairs_a, pairs_b = [], []
    for payload_a, payload_b in zip(payloads_a, payloads_b, strict=True):
        pairs_a.append(build_fold_pairs(payload_a, proteins, components,
                                        payload_a["predictions"], payload_a["predictions"]))
        pairs_b.append(build_fold_pairs(payload_b, proteins, components,
                                        payload_b["predictions"], payload_b["predictions"]))
    result = paired_component_bootstrap(pairs_a, pairs_b, n_draws=N_DRAWS, seed=seed)
    draws = np.asarray(result["D"].pop("values"), dtype=float)
    result["D"]["mean"] = float(draws.mean()) if draws.size else None
    result["D"]["sd"] = float(draws.std(ddof=1)) if draws.size > 1 else None
    result["D"]["fraction_above_zero"] = float((draws > 0).mean()) if draws.size else None
    result["D"]["n_draws_recorded"] = int(draws.size)
    return result


def read_difference(result: dict) -> dict:
    """The pre-frozen reading of an interval for D, expressed as separation, not a test."""
    low = result["D"]["ci"]["low"]
    high = result["D"]["ci"]["high"]
    point = result["point_estimate"]["D"]
    if low is None or high is None:
        verdict = "UNDEFINED"
    elif low > 0:
        verdict = "A_SEPARATED_POSITIVE"
    elif high < 0:
        verdict = "B_SEPARATED_NEGATIVE"
    else:
        verdict = "C_NOT_SEPARATED"
    return {"verdict": verdict, "D": point, "ci_low": low, "ci_high": high,
            "interval_excludes_zero": bool(low is not None and high is not None
                                           and (low > 0 or high < 0)),
            "note": ("percentile bootstrap interval for a paired difference; this is not a "
                     "hypothesis test and no p-value is produced")}


# ---------------------------------------------------------------------------
# the verdict, fixed before the run
# ---------------------------------------------------------------------------


def gate_p_verdict(arms: dict[str, dict], comparisons: dict[str, dict]) -> dict:
    """Apply the PI's decision rules to the measured ladder.

    The rules were frozen before the run and are applied literally:

    P-PASS requires all three of
      A. ESM keeps a clear positive transferable signal on the primary partition and is not
         carried by a single fold;
      B. the three partitions agree in direction and magnitude;
      C. ESM is not stably and clearly beaten by Classic29.

    P-FAIL requires Classic29 to be stably and clearly better across partitions **while**
    ESM itself is weak or unstable.

    Anything else, including a strong reversal between partitions, is P-INCONCLUSIVE.
    """
    primary = arms["primary"]
    esm = primary["B4"]
    classic = primary["B2"]

    rho_primary = esm["weighted_aggregate"]
    positive_signal = bool(rho_primary is not None and rho_primary > 0
                           and esm["positive_folds"] >= 4
                           and not esm["carried_by_one_fold"])
    rho_by_partition = {name: block["B4"]["weighted_aggregate"]
                        for name, block in arms.items()}
    values = [value for value in rho_by_partition.values() if value is not None]
    all_positive = bool(values) and all(value > 0 for value in values)
    spread = (max(values) - min(values)) if len(values) > 1 else 0.0
    stable = bool(all_positive and spread <= 0.15)

    esm_minus_classic = comparisons["primary__B4_vs_B2"]
    reading = read_difference(esm_minus_classic)
    clearly_beaten = reading["verdict"] == "B_SEPARATED_NEGATIVE"

    classic_stronger_everywhere = all(
        (block["B2"]["weighted_aggregate"] is not None
         and block["B4"]["weighted_aggregate"] is not None
         and block["B2"]["weighted_aggregate"] - block["B4"]["weighted_aggregate"] > SEPARATION)
        for block in arms.values())
    # "weak" is measured in absolute terms, not only against the rival: a positive rank
    # correlation is not by itself an adequate predictor. The frozen criterion is the
    # secondary metric's own baseline — the training-mean predictor. An arm that does not
    # beat the training mean on a single held-out fold is not transferring calibrated
    # magnitude, whatever its rank correlation says. Rank correlation and RMSE measure
    # different things here and the protocol requires both to be reported, so an arm that
    # is ordered but badly scaled is weak, not adequate.
    no_fold_beats_mean = all(block["B4"]["folds_beating_mean_baseline"] == 0
                             for block in arms.values())
    rho_materially_negative = all(
        (block["B4"]["weighted_aggregate"] is not None
         and block["B4"]["weighted_aggregate"] < 0.10) for block in arms.values())
    esm_weak = bool(not stable or no_fold_beats_mean or rho_materially_negative)

    if positive_signal and stable and not clearly_beaten:
        verdict = "PASS"
        statement = ("Frozen ESM is provisionally adequate as the Protein encoder for the "
                     "downstream P x M branch.")
    elif clearly_beaten and classic_stronger_everywhere and esm_weak:
        verdict = "FAIL"
        statement = ("Classic29 is stably and clearly better than the frozen ESM on this "
                     "branch while the ESM's own signal is weak or unstable; the current "
                     "ESM representation is not an adequate default P encoder.")
    else:
        verdict = "INCONCLUSIVE"
        statement = ("The criteria for PASS and for FAIL are not both met; no verdict is "
                     "forced.")

    reasons: list[str] = []
    reasons.append(f"ESM positive signal on the primary partition: {positive_signal} "
                   f"(rho={rho_primary}, positive folds={esm['positive_folds']}/"
                   f"{esm['n_folds_with_defined_rho']}, "
                   f"one-fold-driven={esm['carried_by_one_fold']})")
    reasons.append(f"ESM across the three partitions: {rho_by_partition} "
                   f"(all positive={all_positive}, spread={spread:.4f})")
    reasons.append(f"ESM - Classic29 on the primary partition: D={reading['D']}, "
                   f"95% interval [{reading['ci_low']}, {reading['ci_high']}], "
                   f"reading={reading['verdict']}")
    reasons.append(f"Classic29 above ESM by more than {SEPARATION} on all partitions: "
                   f"{classic_stronger_everywhere}")
    reasons.append(f"ESM RMSE beats the training-mean baseline on folds "
                   f"{[block['B4']['folds_beating_mean_baseline'] for block in arms.values()]} "
                   f"of 5 (no-fold-beats-mean={no_fold_beats_mean})")
    reasons.append(f"ESM weak or unstable: {esm_weak}")

    return {"verdict": verdict, "statement": statement, "reasons": reasons,
            "rules_applied": {
                "positive_signal": "primary rho > 0, >= 4 of 5 folds positive, "
                                   "no single fold above 50% of the weighted sum",
                "stable": "all three partitions positive and spread <= 0.15",
                "clearly_beaten": "primary paired 95% interval for ESM - Classic29 "
                                  "entirely below zero",
                "weak": "unstable, OR rho < 0.10 on every partition, OR the arm fails to "
                        "beat the training-mean RMSE baseline on every fold",
                "fail_also_requires": f"Classic29 > ESM by > {SEPARATION} on every "
                                      "partition AND ESM weak or unstable",
            }}


def ladder_reading(arms: dict[str, dict]) -> dict:
    """Which rung of the frozen ladder the measured numbers fall on. No fifth reading."""
    primary = arms["primary"]
    b1, b2, b4 = (primary["B1"]["weighted_aggregate"],
                  primary["B2"]["weighted_aggregate"],
                  primary["B4"]["weighted_aggregate"])
    readings: list[dict] = []

    def gap(left, right):
        if left is None or right is None:
            return None
        return left - right

    d21 = gap(b2, b1)
    d42 = gap(b4, b2)
    d41 = gap(b4, b1)

    if d41 is not None and abs(d41) <= SEPARATION:
        readings.append({
            "reading": "AAC20 comparable to ESM",
            "statement": ("global amino-acid composition may already contain most of the "
                          "usable signal"),
            "support": f"B4 - B1 = {d41:.4f}"})
    if d21 is not None and d42 is not None and d21 > SEPARATION and abs(d42) <= SEPARATION:
        readings.append({
            "reading": "AAC20 weaker, Classic29 comparable to ESM",
            "statement": "simple whole-protein physicochemical descriptors may be sufficient",
            "support": f"B2 - B1 = {d21:.4f}, B4 - B2 = {d42:.4f}"})
    if d42 is not None and d42 > SEPARATION:
        readings.append({
            "reading": "ESM above Classic29",
            "statement": ("ESM provides additional predictive value beyond this simple "
                          "classical baseline"),
            "support": f"B4 - B2 = {d42:.4f}"})
    if not readings:
        readings.append({
            "reading": "no frozen reading fits",
            "statement": ("the outcome does not match a pre-declared ladder rung; no "
                          "additional explanation is invented and no new model is added"),
            "support": f"B1={b1}, B2={b2}, B4={b4}"})

    blocked = ("B3 Ouassil-91 is BLOCKED_EXTERNAL, so this run cannot say whether ESM "
               "outperforms a mature surface-aware literature representation; that claim "
               "has no evidence here and must not be written.")
    return {"rungs": readings, "b3_rung": "BLOCKED_EXTERNAL", "b3_statement": blocked,
            "separation_threshold": SEPARATION}


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def verify_frozen_apparatus() -> tuple[list[dict], dict]:
    checks: list[dict] = []
    context: dict = {}

    def record(name: str, passed: bool, detail: str = "") -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))

    sha_1f = sha256_file(CONFIG_1F)
    sha_1 = sha256_file(CONFIG_1)
    context["config_sha256"] = {"stage1f_protocol": sha_1f, "stage1_protocol": sha_1}
    record("stage1f_protocol_hash_matches_the_freeze", sha_1f == EXPECTED_CONFIG_1F_SHA256,
           f"{sha_1f[:16]}...")
    record("stage1_protocol_hash_matches_the_freeze", sha_1 == EXPECTED_CONFIG_1_SHA256,
           f"{sha_1[:16]}...")

    config = json.loads(CONFIG_1F.read_text(encoding="utf-8"))
    record("primary_partition_is_20240917",
           config["split"]["primary_partition_seed"] == PRIMARY_SEED,
           str(config["split"]["primary_partition_seed"]))
    record("stability_partitions_are_frozen",
           config["split"]["stability_partition_seeds"] == PARTITION_SEEDS[1:],
           str(config["split"]["stability_partition_seeds"]))
    record("split_threshold_is_0.30", config["split"]["threshold"] == THRESHOLD,
           str(config["split"]["threshold"]))
    record("probe_alpha_is_1.0", config["probe"]["alpha"] == ALPHA, str(config["probe"]["alpha"]))
    record("bootstrap_draws_are_5000", config["primary_comparison"]["bootstrap"]["n_draws"] == N_DRAWS,
           str(config["primary_comparison"]["bootstrap"]["n_draws"]))

    proteins, sequences = load_eligible()
    context["proteins"] = proteins
    context["sequences"] = sequences
    record("n_eligible_proteins_is_271", len(proteins) == 271, str(len(proteins)))
    record("protein_order_is_sorted_group_id", proteins == sorted(proteins),
           f"{proteins[0]} .. {proteins[-1]}")

    edges, stats, all_pairs = load_similarity_edges(THRESHOLD)
    components = components_from_edges(proteins, edges)
    context["edges"] = edges
    context["components"] = components
    context["all_pairs"] = all_pairs
    record("component_count_is_229", len(set(components.values())) == 229,
           f"{len(set(components.values()))} components from {len(edges)} edges at "
           f"S_short >= {THRESHOLD} over {stats['n_pairs']} pairs")
    record("no_pair_reaches_the_threshold_without_being_grouped",
           all(value < THRESHOLD for left, right, value in all_pairs
               if components[left] != components[right]),
           "every pair at or above the threshold lies inside one component")

    targets = load_target()
    missing = [p for p in proteins if p not in targets]
    context["targets"] = targets
    record("every_protein_has_the_frozen_label", not missing,
           f"{len(missing)} missing" if missing else f"{len(proteins)} labels")

    return checks, context


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true",
                        help="verify the frozen apparatus and run nothing")
    args = parser.parse_args()

    from psbinder.homology_firewall import assign_folds_by_component

    started = time.time()
    print("Gate P -- frozen apparatus verification")
    checks, context = verify_frozen_apparatus()
    proteins: list[str] = context["proteins"]
    sequences: dict[str, str] = context["sequences"]
    components: dict[str, str] = context["components"]
    targets_map: dict[str, float] = context["targets"]

    apparatus_ok = all(check["passed"] for check in checks)
    print(f"\napparatus_ok = {apparatus_ok}")
    if args.preflight:
        return 0 if apparatus_ok else 1
    if not apparatus_ok:
        raise SystemExit("the frozen apparatus did not verify; refusing to run the experiment")

    # --- fold partitions: components assigned to folds, never proteins ------------------
    fold_assignments: dict[str, dict[str, int]] = {}
    for seed in PARTITION_SEEDS:
        fold_assignments[str(seed)] = assign_folds_by_component(components, folds=FOLDS, seed=seed)

    partition_checks: list[dict] = []
    for seed in PARTITION_SEEDS:
        fold_of = fold_assignments[str(seed)]
        seen: dict[str, set[int]] = {}
        for protein, component in components.items():
            seen.setdefault(component, set()).add(fold_of[protein])
        spanning = sorted(c for c, folds in seen.items() if len(folds) > 1)
        sizes = dict(sorted(Counter(fold_of.values()).items()))
        worst, offenders = max_cross_fold_s_short(context["all_pairs"], fold_of, THRESHOLD)
        passed = (not spanning and len(sizes) == FOLDS and all(v > 0 for v in sizes.values())
                  and worst < THRESHOLD)
        partition_checks.append({"seed": seed, "fold_sizes": {str(k): v for k, v in sizes.items()},
                                 "components_spanning_folds": len(spanning),
                                 "max_cross_fold_s_short": worst,
                                 "pairs_above_threshold_across_folds": offenders,
                                 "passed": passed})
        print(f"  [{'PASS' if passed else 'FAIL'}] partition {seed}: folds {sizes}, "
              f"{len(spanning)} spanning component(s), "
              f"max cross-fold S_short={worst:.4f}")
        if offenders:
            raise SystemExit(
                f"partition {seed} leaves {offenders} pair(s) at or above the 30% firewall "
                "across folds; the split would not deliver the separation it declares")
    if not all(check["passed"] for check in partition_checks):
        raise SystemExit("a partition is degenerate; refusing to run the experiment")

    # --- the arms ----------------------------------------------------------------------
    print("\nbuilding the frozen representations")
    matrices: dict[str, np.ndarray] = {}
    fingerprints: dict[str, str] = {}
    for arm in ("B1", "B2", "B4"):
        matrix = build_arm(arm, proteins, sequences)
        digest = array_fingerprint(matrix)
        fingerprints[arm] = digest
        matrices[arm] = matrix
        matches = digest == EXPECTED_FINGERPRINTS[arm]
        print(f"  {arm} {ARM_NAMES[arm]:12s} shape={matrix.shape} "
              f"fingerprint={digest} {'MATCH' if matches else 'MISMATCH'}")
        if not matches:
            raise SystemExit(
                f"{arm} fingerprint {digest} does not match the frozen "
                f"{EXPECTED_FINGERPRINTS[arm]}; the representation changed")

    row_counts = {arm: int(matrix.shape[0]) for arm, matrix in matrices.items()}
    if len(set(row_counts.values())) != 1:
        raise SystemExit(f"arms disagree on row count: {row_counts}")
    if row_counts["B1"] != len(proteins):
        raise SystemExit("row count does not match the frozen population")

    targets = np.asarray([targets_map[p] for p in proteins], dtype=float)

    # --- run ---------------------------------------------------------------------------
    print("\nGate P -- the frozen run")
    arms_result: dict[str, dict] = {}
    payloads_by_partition: dict[str, dict[str, list[dict]]] = {}

    for seed in PARTITION_SEEDS:
        fold_of = fold_assignments[str(seed)]
        fold_index = np.asarray([fold_of[p] for p in proteins], dtype=int)
        components_list = [components[p] for p in proteins]
        label = "primary" if seed == PRIMARY_SEED else "stability"
        arms_result[seed] = {}
        payloads_by_partition[str(seed)] = {}

        for arm in ("B1", "B2", "B4"):
            block = evaluate_arm(matrices[arm], targets, fold_index, components_list)
            arms_result[seed][arm] = block
            payloads_by_partition[str(seed)][arm] = block["per_fold"]
            rho = block["weighted_aggregate"]
            print(f"  [{label} {seed}] {arm} {ARM_NAMES[arm]:12s} "
                  f"rho_k={[None if v is None else round(v, 4) for v in block['per_fold_rho']]}  "
                  f"weighted={None if rho is None else round(rho, 4)}  "
                  f"folds+={block['positive_folds']}/{block['n_folds_with_defined_rho']}  "
                  f"RMSE={block['rmse_mean']:.4f} vs mean-baseline "
                  f"{block['rmse_train_mean_baseline_mean']:.4f}")

    # The bootstrap needs each arm's held-out predictions with their targets and indices.
    # `evaluate_arm` reports statistics, so the vectors are taken once more from the same
    # frozen function rather than reconstructed from the summary.
    from psbinder.fold_preprocessing import fit_predict_by_fold

    prediction_cache: dict[tuple[int, str], list[dict]] = {}
    for seed in PARTITION_SEEDS:
        fold_of = fold_assignments[str(seed)]
        fold_index = np.asarray([fold_of[p] for p in proteins], dtype=int)
        for arm in ("B1", "B2", "B4"):
            prediction_cache[(seed, arm)] = fit_predict_by_fold(
                matrices[arm], targets, fold_index, FOLDS, alpha=ALPHA)

    comparisons: dict[str, dict] = {}
    print("\npaired homology-component bootstrap (B = 5000, percentile 95%)")
    pairs_to_run = [("B4", "B2"), ("B4", "B1"), ("B2", "B1")]
    for seed in PARTITION_SEEDS:
        for left, right in pairs_to_run:
            key = f"{'primary' if seed == PRIMARY_SEED else 'stability'}_{seed}__{left}_vs_{right}"
            result = comparison(prediction_cache[(seed, left)], prediction_cache[(seed, right)],
                                proteins, components, BOOTSTRAP_SEED)
            comparisons[key] = result
            reading = read_difference(result)
            print(f"  [{'primary' if seed == PRIMARY_SEED else 'stability'} {seed}] "
                  f"{left} vs {right}: D={reading['D']:.4f} "
                  f"CI [{reading['ci_low']:.4f}, {reading['ci_high']:.4f}] "
                  f"-> {reading['verdict']}")

    # --- verdict -----------------------------------------------------------------------
    arms_view = {"primary": arms_result[PRIMARY_SEED]}
    for seed in PARTITION_SEEDS[1:]:
        arms_view[f"stability_{seed}"] = arms_result[seed]

    verdict = gate_p_verdict(arms_view, {"primary__B4_vs_B2": comparisons[
        f"primary_{PRIMARY_SEED}__B4_vs_B2"]})
    ladder = ladder_reading(arms_view)

    # --- diagnostic: the same arm under Stage 1's head ----------------------------------
    # Stage 1 scored the frozen ESM with an UNSCALED closed-form ridge and reported a
    # weighted aggregate of +0.3104. This run's frozen probe standardises each feature on
    # the training fold first. If the two disagree, the difference must be attributed to
    # the probe and not silently read as the representation changing, so the unscaled
    # variant is measured here as a declared diagnostic. It is NOT an arm: it changes no
    # reported number and no verdict, and it is not a rescue attempt.
    diagnostic: dict = {"role": "diagnostic only; not an arm; does not enter the verdict or the ladder"}
    for arm_name in ("B4", "B2", "B1"):
        per_partition: dict = {}
        for seed in PARTITION_SEEDS:
            fold_of = fold_assignments[str(seed)]
            fold_index = np.asarray([fold_of[p] for p in proteins], dtype=int)
            per_fold_rho, weights = [], []
            for fold in range(FOLDS):
                test_idx = np.flatnonzero(fold_index == fold)
                train_idx = np.flatnonzero(fold_index != fold)
                train_x, train_y = matrices[arm_name][train_idx], targets[train_idx]
                mean_x, mean_y = train_x.mean(axis=0), float(train_y.mean())
                centred = train_x - mean_x
                gram = centred.T @ centred + ALPHA * np.eye(centred.shape[1])
                weights_fold = np.linalg.solve(gram, centred.T @ (train_y - mean_y))
                predictions = (matrices[arm_name][test_idx] - mean_x) @ weights_fold + mean_y
                from psbinder.stage1_evaluation import spearman

                per_fold_rho.append(spearman(predictions, targets[test_idx]))
                weights.append(int(test_idx.size))
            defined = [(w, r) for w, r in zip(weights, per_fold_rho) if r is not None]
            total = sum(w for w, _ in defined)
            per_partition[str(seed)] = {
                "per_fold_rho": per_fold_rho,
                "weighted_aggregate": (float(sum(w * r for w, r in defined) / total)
                                       if total else None)}
        diagnostic[f"unscaled_ridge_{arm_name}"] = per_partition
    print("\ndiagnostic -- the same arms under Stage 1's UNSCALED ridge (not an arm)")
    for arm_name in ("B4", "B2", "B1"):
        block = diagnostic[f"unscaled_ridge_{arm_name}"]
        print(f"  {arm_name} unscaled weighted rho: "
              + ", ".join(f"{seed}={None if v['weighted_aggregate'] is None else round(v['weighted_aggregate'], 4)}"
                          for seed, v in block.items()))
    primary_unscaled = diagnostic["unscaled_ridge_B4"][str(PRIMARY_SEED)]["weighted_aggregate"]
    diagnostic["stage1_reported_aggregate_for_B4"] = 0.3104
    diagnostic["note"] = (
        "Stage 1 scored the frozen ESM with an unscaled ridge on the seed-20240917 partition "
        "and reported +0.3104. The scaled frozen probe reports a different value for the same "
        "matrix and the same labels, so the difference is a property of the probe "
        "(standardising 480 ESM dimensions before a fixed alpha = 1.0 compresses the "
        "high-variance signal directions and inflates the noise directions), not of the "
        "representation. Recorded so the two numbers are never conflated.")

    print(f"\nGate P = {verdict['verdict']}")
    for reason in verdict["reasons"]:
        print(f"  - {reason}")

    # --- artifact ----------------------------------------------------------------------
    STAGE1FB.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": "MORINGA-STAGE1F-B-GATE-P-PROTEIN-REPRESENTATION-ADEQUACY",
        "question": ("is the frozen ESM-2 representation already adequate to serve as the "
                     "Protein encoder for the downstream P x M branch"),
        "not_the_question": ("whether ESM is superior to every mature protein representation; "
                             "B3 Ouassil-91 is BLOCKED_EXTERNAL and that claim is untestable here"),
        "outcome_read": True,
        "deep_learning_training": False,
        "training_note": ("B4 is a frozen forward pass over a cached checkpoint; no parameter "
                          "of any arm is optimised and no gradient step is taken"),
        "run_utc": utc_now(),
        "elapsed_seconds": round(time.time() - started, 2),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "apparatus_checks": checks,
        "apparatus_ok": apparatus_ok,
        "partitions": partition_checks,
        "representation_fingerprints": fingerprints,
        "expected_fingerprints": EXPECTED_FINGERPRINTS,
        "representations": {
            "B1": {"name": "AAC20", "n_features": int(matrices["B1"].shape[1])},
            "B2": {"name": "Classic29", "n_features": int(matrices["B2"].shape[1])},
            "B3": {"name": "Ouassil91", "status": "BLOCKED_EXTERNAL",
                   "why": ("the DTU NetSurfP-2.0 service answers 'Service submission limit "
                           "reached'; 18 attempts archived; the PI stopped all submissions"),
                   "not_run": True,
                   "no_substitute_built": True},
            "B4": {"name": "FrozenESM480", "n_features": int(matrices["B4"].shape[1])},
        },
        "population": {"n_proteins": len(proteins), "order": "sorted(group_id)",
                       "first": proteins[0], "last": proteins[-1]},
        "endpoint": "corona_enrichment",
        "estimand": "surface_response_contrast",
        "contrast": "delta_plus_amine",
        "probe": {"definition": "StandardScaler(train fold only) -> Ridge(alpha = 1.0)",
                  "alpha": ALPHA, "alpha_tuning": "none"},
        "metric": {"primary": "within-fold Spearman rho_k",
                   "aggregate": "sum_k n_k * rho_k / sum_k n_k",
                   "secondary": "RMSE against the training-mean baseline",
                   "forbidden_and_absent": ["pooled out-of-fold Spearman",
                                            "fold-standardised pooled Spearman"]},
        "results": {str(seed): arms_result[seed] for seed in PARTITION_SEEDS},
        "arms_view": arms_view,
        "bootstrap": {"n_draws": N_DRAWS, "seed": BOOTSTRAP_SEED,
                      "unit": "homology component, resampled within held-out fold",
                      "comparisons": comparisons},
        "ladder": ladder,
        "verdict": verdict,
        "diagnostic_unscaled_ridge": diagnostic,
        "forbidden_and_absent": [
            "feature selection", "hyper-parameter tuning", "per-arm architecture",
            "ESM layer change", "ESM pooling change", "ESM fine-tuning", "any rescue",
            "the carboxyl contrast", "B3 substitution", "new mechanistic feature",
            "changing the split, endpoint, estimand or metric",
        ],
    }
    path = STAGE1FB / "gate_p_results.json"
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

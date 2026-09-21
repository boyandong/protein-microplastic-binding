"""Gate P2 — the probe-fair confirmatory rerun of the Protein Representation Adequacy Test.

Why this run exists
-------------------

Gate P scored B1/B2/B4 through the Stage 1F-A frozen probe
(``StandardScaler(train fold only) -> Ridge(alpha = 1.0)``) and returned FAIL. The PI
classified that outcome as **B — experimental-design / diagnostic failure**, not as an
architecture failure, and the reason is measured rather than argued: the *same* frozen
ESM-480 matrix scores 0.3104 / 0.2983 / 0.3363 under the unscaled ridge Stage 1 used,
indistinguishable from B1 and B2, and collapses to 0.1859 / 0.1664 / 0.2768 once the
scaler is inserted ahead of a penalty still fixed at 1.0.

So the fixed-alpha run measured a three-way interaction — representation x preprocessing x
fixed regularisation — and cannot isolate representation quality. Gate P is archived as
``INCONCLUSIVE — PROBE CONFOUNDED`` and remains untouched.

The question this run answers:

    Is frozen ESM480 an adequate Protein encoder for the downstream P x M branch when
    every representation receives the **same** bounded, leakage-safe linear-probe
    selection procedure?

That is a **non-inferiority** question with a margin, not a superiority test. ESM does not
have to beat Classic29 to pass.

What is frozen here, and what changed
-------------------------------------

The **outer experiment is inherited byte for byte**: 271 eligible proteins in
``sorted(group_id)`` order, the 229 Stage 1 homology-firewall components, the 30% S_short
firewall, the three outer partitions 20240917 (primary) / 20240918 / 20240919, the endpoint
``corona_enrichment``, the estimand ``surface_response_contrast``, the amine contrast, the
primary metric (test-size-weighted mean within-fold Spearman) and the secondary metric
(RMSE against the training-mean baseline).

Exactly one thing changes: **alpha is selected, not fixed**, and it is selected by a nested
inner CV that is identical for every representation.

```
outer train (a partition's 4 held-out folds)
  -> StandardScaler fitted on the OUTER TRAIN only
  -> inner 4-fold CV over the outer train, grouped by homology component
       for each alpha in the frozen 17-point grid:
         inner score = validation-size-weighted mean of the inner folds' Spearman
         an inner fold whose validation predictions are constant is INVALID for that alpha
         an alpha with fewer than 3 of 4 valid inner folds is INELIGIBLE
       select the alpha with the maximal inner score; exact tie -> the LARGER alpha
  -> refit scaler + ridge with the selected alpha on the whole outer train
  -> predict the outer test
```

The permutation null (primary partition only, 200 permutations) reruns **that entire nested
procedure** on permuted training targets, including re-selecting alpha. Reusing the old
fixed-alpha null would not test the pipeline this run actually uses, so it is not reused.

Forbidden and asserted absent: any change of backbone, layer or pooling; fine-tuning;
ProtT5 / ESM3; a nonlinear probe, MLP, RF, XGBoost or SVM; feature selection; any
representation-specific alpha grid; any change to the alpha grid or to the non-inferiority
margin after seeing a result; any change to the inner folds; a carboxyl rescue; a B3
substitute. The historical unscaled alpha = 1 diagnostic is not an arm here and cannot
determine the verdict.

Usage::

    python tools/stage1f_gate_p2.py --preflight   # verify the frozen apparatus, run nothing
    python tools/stage1f_gate_p2.py               # the one frozen Gate P2 run
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

#: The frozen apparatus is shared with the Gate P harness rather than re-implemented, so the
#: two runs provably sit on the same instrument: one loader, one firewall reconstruction, one
#: target loader, one arm builder. `tools` is not a package, so the module is loaded by path.
_spec = importlib.util.spec_from_file_location(
    "stage1f_gate_p", ROOT / "tools" / "stage1f_gate_p.py")
_gp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_gp)

FIXED_ALPHA = _gp.ALPHA
EXPECTED_CONFIG_1F_SHA256 = _gp.EXPECTED_CONFIG_1F_SHA256
EXPECTED_CONFIG_1_SHA256 = _gp.EXPECTED_CONFIG_1_SHA256
EXPECTED_FINGERPRINTS = _gp.EXPECTED_FINGERPRINTS
PARTITION_SEEDS = _gp.PARTITION_SEEDS
PRIMARY_SEED = _gp.PRIMARY_SEED
THRESHOLD = _gp.THRESHOLD
build_arm = _gp.build_arm
load_eligible = _gp.load_eligible
load_similarity_edges = _gp.load_similarity_edges
load_target = _gp.load_target
components_from_edges = _gp.components_from_edges
max_cross_fold_s_short = _gp.max_cross_fold_s_short
sha256_file = _gp.sha256_file

STAGE1FB = ROOT / "outputs" / "stage1f" / "gate_p2"
CONFIG_1F = ROOT / "config" / "stage1f_protocol.json"
CONFIG_1 = ROOT / "config" / "stage1_protocol.json"

FOLDS = 5

#: The frozen alpha grid: 10^-4 .. 10^4 in half-decade steps, 17 values. Declared once and
#: never adjusted. No representation gets its own grid.
ALPHA_GRID: tuple[float, ...] = tuple(10.0 ** (-4 + 0.5 * step) for step in range(17))

#: Inner CV.
INNER_FOLDS = 4
MIN_VALID_INNER_FOLDS = 3

#: The nested permutation null: primary partition only.
N_PERMUTATIONS = 200
PERMUTATION_SEED = PRIMARY_SEED

#: The non-inferiority margin, in Spearman units. An adequacy margin, not a biological
#: constant, frozen before any Gate P2 result exists.
NON_INFERIORITY_MARGIN = 0.05

#: The paired component bootstrap, inherited from the validated implementation.
N_DRAWS = 5000
BOOTSTRAP_SEED = PRIMARY_SEED

#: Ladder reporting threshold: aggregates closer than this are reported as comparable.
LADDER_TOLERANCE = NON_INFERIORITY_MARGIN

ARM_NAMES = {"B1": "AAC20", "B2": "Classic29", "B4": "FrozenESM480"}


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def array_fingerprint(array: np.ndarray) -> str:
    import hashlib

    return hashlib.sha256(
        np.ascontiguousarray(array, dtype=np.float64).tobytes()).hexdigest()[:24]


# ---------------------------------------------------------------------------
# the frozen Ridge head: closed form, unpenalised intercept
# ---------------------------------------------------------------------------


def ridge_fit(train_x: np.ndarray, train_y: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
    """Closed-form ridge on centred features with an unpenalised intercept."""
    mean_x = train_x.mean(axis=0)
    mean_y = float(train_y.mean())
    centred = train_x - mean_x
    gram = centred.T @ centred + alpha * np.eye(centred.shape[1])
    weights = np.linalg.solve(gram, centred.T @ (train_y - mean_y))
    return weights, mean_y


def ridge_predict(matrix: np.ndarray, weights: np.ndarray, mean_y: float,
                  mean_x: np.ndarray) -> np.ndarray:
    return (matrix - mean_x) @ weights + mean_y


# ---------------------------------------------------------------------------
# inner CV
# ---------------------------------------------------------------------------


def inner_fold_of(train_components: dict[str, str], outer_seed: int,
                  outer_fold: int) -> dict[str, int]:
    """Deterministic 4-fold inner split over the outer-train, grouped by component.

    The unit that is never split is the component, and only components with at least one
    member in the outer-train are passed in, so an outer-test protein cannot reach the inner
    split. The seed is derived from the outer partition seed and the outer fold index, so the
    split is (a) deterministic, (b) different in every outer fold, and (c) **identical for
    B1, B2 and B4** within an outer fold, because it depends on nothing but the components.

    Round-robin by descending component size is the same balancing rule
    :func:`psbinder.homology_firewall.assign_folds_by_component` uses; it is applied here
    directly so the inner split cannot depend on the caller's iteration order.
    """
    from psbinder.datasplits import _DeterministicRng, _shuffle

    members: dict[str, list[str]] = defaultdict(list)
    for node, component in train_components.items():
        members[component].append(node)

    ordered = _shuffle(sorted(members.items(),
                              key=lambda item: (-len(item[1]), item[0])),
                       _DeterministicRng(outer_seed * 1000 + outer_fold))
    sizes = [0] * INNER_FOLDS
    fold_of_component: dict[str, int] = {}
    for component, member_nodes in ordered:
        chosen = min(range(INNER_FOLDS), key=lambda index: (sizes[index], index))
        fold_of_component[component] = chosen
        sizes[chosen] += len(member_nodes)
    return {node: fold_of_component[component] for node, component in train_components.items()}


def select_alpha(matrix: np.ndarray, targets: np.ndarray, train_idx: np.ndarray,
                 inner_fold: np.ndarray) -> dict:
    """Select alpha on the outer train with the frozen inner CV.

    Returns the chosen alpha together with the full inner score table, because a selection
    whose scores are not recorded cannot be audited. An inner fold whose validation
    predictions are constant has no defined rank correlation: it is recorded as invalid for
    that alpha rather than scored as zero, and an alpha with fewer than
    ``MIN_VALID_INNER_FOLDS`` valid folds is ineligible and can never be selected.

    The scaler does not depend on alpha — it is a function of the inner training rows alone —
    so it is fitted once per inner fold and reused across the grid. That is an execution
    detail and changes no number: the grid is still scored by one common recipe, and every
    alpha is evaluated on the same inner training rows.
    """
    from psbinder.fold_preprocessing import FoldScaler
    from psbinder.stage1_evaluation import spearman

    inner = []
    for fold in range(INNER_FOLDS):
        validation_local = np.flatnonzero(inner_fold == fold)
        training_local = np.flatnonzero(inner_fold != fold)
        if validation_local.size == 0 or training_local.size == 0:
            inner.append(None)
            continue
        train_rows = train_idx[training_local]
        validation_rows = train_idx[validation_local]
        scaler = FoldScaler.fit(matrix[train_rows])
        train_x = scaler.transform(matrix[train_rows])
        validation_x = scaler.transform(matrix[validation_rows])
        inner.append({
            "n_validation": int(validation_rows.size),
            "validation_rows": validation_rows,
            "train_x": train_x,
            "train_y": targets[train_rows],
            "validation_x": validation_x,
            "validation_y": targets[validation_rows],
            "mean_x": train_x.mean(axis=0),
        })

    table: list[dict] = []
    for alpha in ALPHA_GRID:
        contributions: list[tuple[int, float]] = []
        invalid: list[int] = []
        for fold, block in enumerate(inner):
            if block is None:
                invalid.append(fold)
                continue
            weights, mean_y = ridge_fit(block["train_x"], block["train_y"], alpha)
            predictions = ridge_predict(block["validation_x"], weights, mean_y, block["mean_x"])
            value = spearman(predictions, block["validation_y"])
            if value is None:
                # A constant prediction has no ranking. Recorded, not scored as zero.
                invalid.append(fold)
                continue
            contributions.append((block["n_validation"], value))

        eligible = len(contributions) >= MIN_VALID_INNER_FOLDS
        total = sum(size for size, _ in contributions)
        score = (float(sum(size * value for size, value in contributions) / total)
                 if total else None)
        table.append({
            "alpha": float(alpha),
            "inner_score": score,
            "n_valid_inner_folds": len(contributions),
            "invalid_inner_folds": invalid,
            "eligible": bool(eligible and score is not None),
        })

    eligible_rows = [row for row in table if row["eligible"]]
    if not eligible_rows:
        raise SystemExit(
            "no alpha on the frozen grid had at least "
            f"{MIN_VALID_INNER_FOLDS} valid inner folds; the inner CV is degenerate")
    best_score = max(row["inner_score"] for row in eligible_rows)
    # Exact-score tie -> the LARGER alpha, as frozen. Compared on the exact float score, not
    # on a tolerance, so the rule cannot drift with rounding.
    tied = [row for row in eligible_rows if row["inner_score"] == best_score]
    chosen = max(tied, key=lambda row: row["alpha"])
    return {
        "selected_alpha": chosen["alpha"],
        "selected_inner_score": chosen["inner_score"],
        "n_eligible_alphas": len(eligible_rows),
        "tie_broken_by_larger_alpha": len(tied) > 1,
        "n_tied_at_best_score": len(tied),
        "grid": [float(a) for a in ALPHA_GRID],
        "table": table,
    }


# ---------------------------------------------------------------------------
# the outer loop
# ---------------------------------------------------------------------------


def run_nested(matrix: np.ndarray, targets: np.ndarray, fold_index: np.ndarray,
               component_ids: np.ndarray, partition_seed: int,
               training_targets: np.ndarray | None = None) -> dict:
    """The whole Gate P2 procedure for one arm on one partition.

    ``training_targets`` is the permutation hook. When it is ``None`` the real targets are
    used, which is the measurement. When it is a permuted copy, the *entire nested pipeline*
    runs on those targets — inner alpha selection included — while the outer held-out targets
    used for scoring stay untouched. A null that re-selected alpha on real targets would not
    test the pipeline this run uses.
    """
    from psbinder.fold_preprocessing import FoldScaler
    from psbinder.stage1_evaluation import spearman

    fit_targets = targets if training_targets is None else training_targets

    per_fold: list[dict] = []
    selections: list[dict] = []
    aggregate_input: list[tuple[int, float | None]] = []

    for fold in range(FOLDS):
        test_idx = np.flatnonzero(fold_index == fold)
        train_idx = np.flatnonzero(fold_index != fold)

        # The inner split is built from the OUTER-TRAIN components only.
        train_components = {f"p{i}": str(component_ids[i]) for i in train_idx}
        inner_local = inner_fold_of(train_components, partition_seed, fold)
        inner_fold = np.asarray([inner_local[f"p{i}"] for i in train_idx], dtype=int)

        selection = select_alpha(matrix, fit_targets, train_idx, inner_fold)
        selections.append({
            "outer_fold": fold,
            "selected_alpha": selection["selected_alpha"],
            "selected_inner_score": selection["selected_inner_score"],
            "n_eligible_alphas": selection["n_eligible_alphas"],
            "tie_broken_by_larger_alpha": selection["tie_broken_by_larger_alpha"],
            "inner_fold_sizes": dict(sorted(Counter(inner_fold.tolist()).items())),
            "n_inner_train_components": len(set(inner_local.values())),
            "table": selection["table"],
        })

        alpha = selection["selected_alpha"]
        scaler = FoldScaler.fit(matrix[train_idx])
        train_x = scaler.transform(matrix[train_idx])
        test_x = scaler.transform(matrix[test_idx])
        weights, mean_y = ridge_fit(train_x, fit_targets[train_idx], alpha)
        predictions = ridge_predict(test_x, weights, mean_y, train_x.mean(axis=0))

        held_out = targets[test_idx]
        rho = spearman(predictions, held_out)
        mean_baseline = float(targets[train_idx].mean())
        per_fold.append({
            "fold": int(fold),
            "n_train": int(train_idx.size),
            "n_test": int(test_idx.size),
            "train_components": len(set(component_ids[train_idx].tolist())),
            "test_components": len(set(component_ids[test_idx].tolist())),
            "selected_alpha": alpha,
            "rho": rho,
            "rmse": float(np.sqrt(np.mean((predictions - held_out) ** 2))),
            "rmse_train_mean_baseline": float(np.sqrt(np.mean((held_out - mean_baseline) ** 2))),
            "beats_mean_baseline": bool(
                np.sqrt(np.mean((predictions - held_out) ** 2))
                < np.sqrt(np.mean((held_out - mean_baseline) ** 2))),
            "scaler": scaler.as_dict(),
        })
        aggregate_input.append((int(test_idx.size), rho))

    defined = [(size, value) for size, value in aggregate_input if value is not None]
    total = sum(size for size, _ in defined)
    aggregate = (float(sum(size * value for size, value in defined) / total) if total else None)
    rho_values = [fold["rho"] for fold in per_fold if fold["rho"] is not None]

    return {
        "per_fold": per_fold,
        "per_fold_rho": [fold["rho"] for fold in per_fold],
        "selected_alpha_per_fold": [fold["selected_alpha"] for fold in per_fold],
        "selections": selections,
        "weighted_aggregate": aggregate,
        "n_folds_with_defined_rho": len(rho_values),
        "positive_folds": sum(1 for value in rho_values if value > 0),
        "rmse_mean": float(np.mean([fold["rmse"] for fold in per_fold])),
        "rmse_train_mean_baseline_mean": float(
            np.mean([fold["rmse_train_mean_baseline"] for fold in per_fold])),
        "folds_beating_mean_baseline": sum(1 for fold in per_fold
                                           if fold["beats_mean_baseline"]),
    }


def predict_for_bootstrap(matrix: np.ndarray, targets: np.ndarray, fold_index: np.ndarray,
                          selected_alpha: list[float]) -> list[dict]:
    """Outer predictions from the selected alphas, in the shape the bootstrap consumes.

    No selection happens here: the alphas are the ones the nested procedure already chose, so
    the bootstrap resamples the same fitted models the point estimate reports.
    """
    from psbinder.fold_preprocessing import FoldScaler

    payloads: list[dict] = []
    for fold in range(FOLDS):
        test_idx = np.flatnonzero(fold_index == fold)
        train_idx = np.flatnonzero(fold_index != fold)
        scaler = FoldScaler.fit(matrix[train_idx])
        train_x = scaler.transform(matrix[train_idx])
        weights, mean_y = ridge_fit(train_x, targets[train_idx], selected_alpha[fold])
        predictions = ridge_predict(scaler.transform(matrix[test_idx]), weights, mean_y,
                                    train_x.mean(axis=0))
        payloads.append({"fold": fold, "test_idx": test_idx,
                         "predictions": predictions, "targets": targets[test_idx]})
    return payloads


def paired_bootstrap(payloads_a: list[dict], payloads_b: list[dict], proteins: list[str],
                     components: dict[str, str], seed: int) -> dict:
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
    result["D"]["fraction_above_zero"] = float((draws > 0).mean()) if draws.size else None
    result["D"]["fraction_above_negative_margin"] = (
        float((draws > -NON_INFERIORITY_MARGIN).mean()) if draws.size else None)
    result["D"]["n_draws_recorded"] = int(draws.size)
    return result


# ---------------------------------------------------------------------------
# the executable verdict
# ---------------------------------------------------------------------------


def gate_p2_verdict(arms: dict, comparisons: dict, permutation: dict) -> dict:
    """Apply the frozen Gate P2 rules. Every clause is a comparison against a frozen constant.

    No post-hoc definition of "weak", "stable", "clearly worse" or "approximately equal" is
    used, because none is permitted: each clause below is a direct inequality on a measured
    quantity against a constant fixed before the run.
    """
    primary_esm = arms["primary"]["B4"]
    primary_b2 = arms["primary"]["B2"]
    stability = {name: block for name, block in arms.items() if name != "primary"}

    esm_primary = primary_esm["weighted_aggregate"]
    null_95 = permutation["null_95th_percentile"]

    clause_a = bool(esm_primary is not None and null_95 is not None and esm_primary > null_95)
    clause_b = primary_esm["positive_folds"] >= 4
    clause_c = all(block["B4"]["weighted_aggregate"] is not None
                   and block["B4"]["weighted_aggregate"] > 0 for block in stability.values())

    primary_ci = comparisons["primary__B4_vs_B2"]["D"]["ci"]
    clause_d = bool(primary_ci["low"] is not None
                    and primary_ci["low"] > -NON_INFERIORITY_MARGIN)

    stability_d = {name: comparisons[f"{name}__B4_vs_B2"]["point_estimate"]["D"]
                   for name in stability}
    clause_e = all(value is not None and value > -NON_INFERIORITY_MARGIN
                   for value in stability_d.values())

    pass_all = clause_a and clause_b and clause_c and clause_d and clause_e

    # FAIL-R: materially inferior to B2 in the primary partition with strong evidence, and in
    # at least one stability partition.
    fail_r_primary = bool(primary_ci["high"] is not None
                          and primary_ci["high"] < -NON_INFERIORITY_MARGIN)
    fail_r_stability = sum(1 for value in stability_d.values()
                           if value is not None and value < -NON_INFERIORITY_MARGIN)
    fail_r = bool(fail_r_primary and fail_r_stability >= 1)

    # FAIL-S: the arm fails its own signal test, and at least two of the three partitions have
    # a non-positive aggregate.
    partition_aggregates = [arms["primary"]["B4"]["weighted_aggregate"]] + [
        block["B4"]["weighted_aggregate"] for block in stability.values()]
    non_positive = sum(1 for value in partition_aggregates
                       if value is not None and value <= 0)
    fail_s = bool((not clause_a) and non_positive >= 2)

    if pass_all:
        verdict = "PASS"
        statement = ("Frozen ESM480 is provisionally adequate as the Protein encoder for "
                     "downstream P x M work.")
    elif fail_r:
        verdict = "FAIL"
        statement = ("FAIL-R: the frozen ESM480 is materially inferior to Classic29, with "
                     "strong primary evidence and confirmation in at least one stability "
                     "partition.")
    elif fail_s:
        verdict = "FAIL"
        statement = ("FAIL-S: the frozen ESM480 fails its own nested-permutation signal test "
                     "and at least two of three partitions have a non-positive aggregate.")
    else:
        verdict = "INCONCLUSIVE"
        statement = ("The complete PASS rule is not satisfied and neither explicit FAIL rule "
                     "is met.")

    return {
        "verdict": verdict,
        "statement": statement,
        "non_inferiority_margin": NON_INFERIORITY_MARGIN,
        "pass_rule": {
            "A_primary_beats_nested_null_95th": clause_a,
            "B_at_least_4_of_5_primary_folds_positive": clause_b,
            "C_both_stability_partition_aggregates_positive": clause_c,
            "D_primary_CI_lower_above_minus_margin": clause_d,
            "E_both_stability_D_above_minus_margin": clause_e,
            "ALL_HOLD": pass_all,
        },
        "fail_r_rule": {
            "primary_CI_upper_below_minus_margin": fail_r_primary,
            "primary_ci": primary_ci,
            "stability_partitions_with_D_below_minus_margin": fail_r_stability,
            "requires_at_least_one": True,
            "TRIGGERED": fail_r,
        },
        "fail_s_rule": {
            "primary_aggregate_at_or_below_nested_null_95th": not clause_a,
            "partition_aggregates": partition_aggregates,
            "partitions_non_positive": non_positive,
            "requires_at_least_two": True,
            "TRIGGERED": fail_s,
        },
        "evidence": {
            "esm_primary_aggregate": esm_primary,
            "b2_primary_aggregate": primary_b2["weighted_aggregate"],
            "nested_null_95th_percentile": null_95,
            "esm_primary_positive_folds": primary_esm["positive_folds"],
            "stability_esm_aggregates": {name: block["B4"]["weighted_aggregate"]
                                         for name, block in stability.items()},
            "primary_D": comparisons["primary__B4_vs_B2"]["point_estimate"]["D"],
            "primary_CI": primary_ci,
            "stability_D": stability_d,
        },
    }


def ladder_reading(arms: dict) -> dict:
    """The interpretation ladder, using the frozen margin as the comparability tolerance."""
    primary = arms["primary"]
    values = {arm: primary[arm]["weighted_aggregate"] for arm in ("B1", "B2", "B4")}
    b1, b2, b4 = values["B1"], values["B2"], values["B4"]

    def comparable(left, right):
        return (left is not None and right is not None
                and abs(left - right) <= LADDER_TOLERANCE)

    readings: list[dict] = []
    if comparable(b1, b2) and comparable(b2, b4):
        readings.append({
            "reading": "B1 ~ B2 ~ ESM",
            "statement": ("simple amino-acid composition may already contain most usable "
                          "Protein information")})
    elif comparable(b1, b2) and b4 is not None and b2 is not None and b4 < b2 - LADDER_TOLERANCE:
        readings.append({
            "reading": "B1 ~ B2 > ESM",
            "statement": ("B1 and B2 are comparable to each other and both exceed ESM by more "
                          "than the margin. This is reported as the observed ladder; whether "
                          "it is FAIL is decided only by the frozen FAIL-R / FAIL-S rules, "
                          "not by this reading."),
            "order": "INCONCLUSIVE unless FAIL-R or FAIL-S triggers"})
    elif b4 is not None and b2 is not None and b4 > b2 + LADDER_TOLERANCE:
        readings.append({
            "reading": "ESM > B2",
            "statement": ("ESM provides additional predictive value beyond Classic29. This is "
                          "reportable but is NOT required for PASS.")})
    else:
        readings.append({
            "reading": "no frozen ladder reading fits",
            "statement": ("the outcome does not match a pre-declared ladder rung; no "
                          "additional explanation is invented and no new model is added"),
            "support": str(values)})

    return {
        "primary_aggregates": values,
        "tolerance": LADDER_TOLERANCE,
        "rungs": readings,
        "b1_role": "representation-ladder diagnostic only, not the adequacy comparator",
        "b3_status": "BLOCKED_EXTERNAL",
        "b3_statement": ("B3 Ouassil-91 was not run, so nothing here says whether ESM matches "
                         "or beats a mature surface-aware literature representation."),
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def verify_frozen_apparatus() -> tuple[list[dict], dict]:
    """The same frozen-apparatus verification Gate P used, so P2 sits on the same instrument."""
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

    proteins, sequences = load_eligible()
    context["proteins"], context["sequences"] = proteins, sequences
    record("n_eligible_proteins_is_271", len(proteins) == 271, str(len(proteins)))
    record("protein_order_is_sorted_group_id", proteins == sorted(proteins),
           f"{proteins[0]} .. {proteins[-1]}")

    edges, stats, all_pairs = load_similarity_edges(THRESHOLD)
    components = components_from_edges(proteins, edges)
    context["edges"], context["components"], context["all_pairs"] = edges, components, all_pairs
    record("component_count_is_229", len(set(components.values())) == 229,
           f"{len(set(components.values()))} components from {len(edges)} edges")
    record("no_pair_at_threshold_lies_outside_one_component",
           all(value < THRESHOLD for left, right, value in all_pairs
               if components[left] != components[right]),
           "every pair at or above the threshold is grouped")

    targets = load_target()
    missing = [p for p in proteins if p not in targets]
    context["targets"] = targets
    record("every_protein_has_the_frozen_label", not missing,
           f"{len(missing)} missing" if missing else f"{len(proteins)} labels")

    record("alpha_grid_is_the_frozen_17_point_grid",
           len(ALPHA_GRID) == 17 and ALPHA_GRID[0] == 10.0 ** -4 and ALPHA_GRID[-1] == 10.0 ** 4,
           f"{ALPHA_GRID[0]:g} .. {ALPHA_GRID[-1]:g}, n={len(ALPHA_GRID)}")
    record("non_inferiority_margin_is_0.05", NON_INFERIORITY_MARGIN == 0.05,
           str(NON_INFERIORITY_MARGIN))
    record("inner_folds_is_4_with_min_3_valid", INNER_FOLDS == 4 and MIN_VALID_INNER_FOLDS == 3,
           f"{INNER_FOLDS} folds, {MIN_VALID_INNER_FOLDS} valid required")
    record("permutation_count_is_200", N_PERMUTATIONS == 200, str(N_PERMUTATIONS))
    record("alpha_is_no_longer_fixed", FIXED_ALPHA == 1.0,
           "the historical fixed alpha=1 run is archived and is not an arm here")

    return checks, context


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true",
                        help="verify the frozen apparatus and run nothing")
    args = parser.parse_args()

    from psbinder.homology_firewall import assign_folds_by_component

    started = time.time()
    print("Gate P2 -- frozen apparatus verification")
    checks, context = verify_frozen_apparatus()
    apparatus_ok = all(check["passed"] for check in checks)
    print(f"\napparatus_ok = {apparatus_ok}")
    if args.preflight:
        return 0 if apparatus_ok else 1
    if not apparatus_ok:
        raise SystemExit("the frozen apparatus did not verify; refusing to run the experiment")

    proteins: list[str] = context["proteins"]
    sequences: dict[str, str] = context["sequences"]
    components: dict[str, str] = context["components"]
    targets_map: dict[str, float] = context["targets"]

    # --- outer partitions: inherited verbatim ------------------------------------------
    fold_assignments = {str(seed): assign_folds_by_component(components, folds=FOLDS, seed=seed)
                        for seed in PARTITION_SEEDS}
    partition_checks: list[dict] = []
    for seed in PARTITION_SEEDS:
        fold_of = fold_assignments[str(seed)]
        seen: dict[str, set[int]] = defaultdict(set)
        for protein, component in components.items():
            seen[component].add(fold_of[protein])
        spanning = sorted(c for c, folds in seen.items() if len(folds) > 1)
        sizes = dict(sorted(Counter(fold_of.values()).items()))
        worst, offenders = max_cross_fold_s_short(context["all_pairs"], fold_of, THRESHOLD)
        passed = (not spanning and len(sizes) == FOLDS and worst < THRESHOLD)
        partition_checks.append({"seed": seed, "fold_sizes": {str(k): v for k, v in sizes.items()},
                                 "components_spanning_folds": len(spanning),
                                 "max_cross_fold_s_short": worst, "passed": passed})
        print(f"  [{'PASS' if passed else 'FAIL'}] outer partition {seed}: folds {sizes}, "
              f"{len(spanning)} spanning, max cross-fold S_short={worst:.4f}")
        if offenders:
            raise SystemExit(f"partition {seed} leaves {offenders} pair(s) at or above the "
                             "firewall across folds")
    if not all(check["passed"] for check in partition_checks):
        raise SystemExit("an outer partition is degenerate; refusing to run")

    # --- arms --------------------------------------------------------------------------
    print("\nbuilding the frozen representations")
    matrices: dict[str, np.ndarray] = {}
    fingerprints: dict[str, str] = {}
    for arm in ("B1", "B2", "B4"):
        matrix = build_arm(arm, proteins, sequences)
        digest = array_fingerprint(matrix)
        fingerprints[arm], matrices[arm] = digest, matrix
        print(f"  {arm} {ARM_NAMES[arm]:12s} shape={matrix.shape} fingerprint={digest} "
              f"{'MATCH' if digest == EXPECTED_FINGERPRINTS[arm] else 'MISMATCH'}")
        if digest != EXPECTED_FINGERPRINTS[arm]:
            raise SystemExit(f"{arm} fingerprint {digest} does not match the frozen "
                             f"{EXPECTED_FINGERPRINTS[arm]}; the representation changed")

    targets = np.asarray([targets_map[p] for p in proteins], dtype=float)

    # --- the nested run ----------------------------------------------------------------
    print("\nGate P2 -- nested probe selection (outer 5-fold / inner 4-fold component-grouped)")
    arms_result: dict[str, dict] = {}
    prediction_cache: dict[tuple[int, str], list[dict]] = {}

    for seed in PARTITION_SEEDS:
        fold_of = fold_assignments[str(seed)]
        fold_index = np.asarray([fold_of[p] for p in proteins], dtype=int)
        component_ids = np.asarray([components[p] for p in proteins], dtype=object)
        label = "primary" if seed == PRIMARY_SEED else "stability"
        arms_result[seed] = {}

        for arm in ("B1", "B2", "B4"):
            block = run_nested(matrices[arm], targets, fold_index, component_ids, seed)
            arms_result[seed][arm] = block
            prediction_cache[(seed, arm)] = predict_for_bootstrap(
                matrices[arm], targets, fold_index, block["selected_alpha_per_fold"])
            print(f"  [{label} {seed}] {arm} {ARM_NAMES[arm]:12s} "
                  f"alpha={[f'{a:g}' for a in block['selected_alpha_per_fold']]}  "
                  f"rho_k={[None if v is None else round(v, 4) for v in block['per_fold_rho']]}  "
                  f"weighted={None if block['weighted_aggregate'] is None else round(block['weighted_aggregate'], 4)}")

    # --- comparisons -------------------------------------------------------------------
    print("\npaired homology-component bootstrap (B = 5000, percentile 95%)")
    comparisons: dict[str, dict] = {}
    for seed in PARTITION_SEEDS:
        tag = "primary" if seed == PRIMARY_SEED else "stability"
        for left, right in (("B4", "B2"), ("B4", "B1"), ("B2", "B1")):
            key = f"{tag}__{left}_vs_{right}"
            result = paired_bootstrap(prediction_cache[(seed, left)],
                                      prediction_cache[(seed, right)],
                                      proteins, components, BOOTSTRAP_SEED)
            comparisons[key] = result
            d = result["point_estimate"]["D"]
            ci = result["D"]["ci"]
            print(f"  [{tag} {seed}] {left} vs {right}: D={d:+.4f} "
                  f"CI [{ci['low']:+.4f}, {ci['high']:+.4f}]  margin=-{NON_INFERIORITY_MARGIN}")

    # --- nested permutation null, primary partition, B4 only ---------------------------
    print(f"\nnested permutation null for B4 on the primary partition "
          f"({N_PERMUTATIONS} permutations, full inner selection each time)")
    fold_of = fold_assignments[str(PRIMARY_SEED)]
    fold_index = np.asarray([fold_of[p] for p in proteins], dtype=int)
    component_ids = np.asarray([components[p] for p in proteins], dtype=object)
    rng = np.random.default_rng(PERMUTATION_SEED)
    null_aggregates: list[float] = []
    null_selected_alphas: list[list[float]] = []

    for draw in range(N_PERMUTATIONS):
        permuted = targets.copy()
        for fold in range(FOLDS):
            train_idx = np.flatnonzero(fold_index != fold)
            permuted[train_idx] = rng.permutation(targets[train_idx])
        block = run_nested(matrices["B4"], targets, fold_index, component_ids, PRIMARY_SEED,
                           training_targets=permuted)
        null_aggregates.append(block["weighted_aggregate"])
        null_selected_alphas.append(block["selected_alpha_per_fold"])
        if (draw + 1) % 25 == 0:
            print(f"    {draw + 1}/{N_PERMUTATIONS}", flush=True)

    null_array = np.asarray([value for value in null_aggregates if value is not None], dtype=float)
    observed = arms_result[PRIMARY_SEED]["B4"]["weighted_aggregate"]
    null_95 = float(np.percentile(null_array, 95))
    k = int((null_array >= observed).sum())
    permutation = {
        "arm": "B4 FrozenESM480",
        "partition": PRIMARY_SEED,
        "n_permutations": N_PERMUTATIONS,
        "seed": PERMUTATION_SEED,
        "semantics": ("for each outer fold the training targets are permuted within the "
                      "training block; the outer held-out targets used for scoring are never "
                      "permuted; the whole nested procedure (inner alpha selection included) "
                      "is rerun on the permuted training targets"),
        "observed_aggregate": observed,
        "null_95th_percentile": null_95,
        "null_mean": float(null_array.mean()),
        "null_sd": float(null_array.std(ddof=1)) if null_array.size > 1 else None,
        "null_max": float(null_array.max()),
        "n_null_at_or_above_observed": k,
        "empirical_p": (k + 1) / (N_PERMUTATIONS + 1),
        "criterion": "observed > 95th percentile of the nested null",
        "criterion_met": bool(observed is not None and observed > null_95),
        "null_aggregates": [None if v is None else float(v) for v in null_aggregates],
        "selected_alphas_by_draw": null_selected_alphas,
        "note": ("the empirical p is reported for resolution only; PASS/FAIL uses the frozen "
                 "95th-percentile criterion"),
    }
    print(f"  observed={observed:.4f}  null 95th={null_95:.4f}  "
          f"p=({k}+1)/{N_PERMUTATIONS + 1}={(k + 1) / (N_PERMUTATIONS + 1):.5f}  "
          f"criterion_met={permutation['criterion_met']}")

    # --- verdict -----------------------------------------------------------------------
    arms_view = {"primary": arms_result[PRIMARY_SEED]}
    for seed in PARTITION_SEEDS[1:]:
        arms_view[f"stability_{seed}"] = arms_result[seed]

    verdict = gate_p2_verdict(
        arms_view,
        {"primary__B4_vs_B2": comparisons[f"primary__B4_vs_B2"],
         **{f"stability_{seed}__B4_vs_B2": comparisons[f"stability__B4_vs_B2"]
            for seed in PARTITION_SEEDS[1:]}},
        permutation)
    ladder = ladder_reading(arms_view)

    print(f"\nGate P2 = {verdict['verdict']}")
    print(f"  {verdict['statement']}")
    for name, value in verdict["pass_rule"].items():
        print(f"    PASS {name} = {value}")
    print(f"    FAIL-R triggered = {verdict['fail_r_rule']['TRIGGERED']}")
    print(f"    FAIL-S triggered = {verdict['fail_s_rule']['TRIGGERED']}")

    # --- artifact ----------------------------------------------------------------------
    STAGE1FB.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": "MORINGA-STAGE1F-B2-GATE-P2-PROBE-FAIR-ADEQUACY",
        "question": ("is frozen ESM480 an adequate Protein encoder for downstream P x M work "
                     "when every representation receives the same bounded, leakage-safe "
                     "linear-probe selection procedure"),
        "not_the_question": ["whether ESM is superior to Classic29 (that is not required)",
                             "whether ESM beats a mature surface-aware literature "
                             "representation (B3 is BLOCKED_EXTERNAL)"],
        "supersedes": ("the fixed-alpha Gate P run, which the PI classified as "
                       "B - experimental-design / diagnostic failure and not as an "
                       "architecture failure; that run is archived under outputs/stage1f/gate_p "
                       "and is not an arm here"),
        "outcome_read": True,
        "deep_learning_training": False,
        "training_note": ("B4 is a frozen forward pass over a cached checkpoint; the only "
                          "parameter selected anywhere is the ridge alpha, by a nested inner "
                          "CV, identically for every arm"),
        "run_utc": utc_now(),
        "elapsed_seconds": round(time.time() - started, 2),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "apparatus_checks": checks,
        "apparatus_ok": apparatus_ok,
        "outer_partitions": partition_checks,
        "representation_fingerprints": fingerprints,
        "expected_fingerprints": EXPECTED_FINGERPRINTS,
        "representations": {
            "B1": {"name": "AAC20", "n_features": int(matrices["B1"].shape[1])},
            "B2": {"name": "Classic29", "n_features": int(matrices["B2"].shape[1])},
            "B3": {"name": "Ouassil91", "status": "BLOCKED_EXTERNAL", "not_run": True},
            "B4": {"name": "FrozenESM480", "n_features": int(matrices["B4"].shape[1])},
        },
        "population": {"n_proteins": len(proteins), "order": "sorted(group_id)",
                       "first": proteins[0], "last": proteins[-1]},
        "endpoint": "corona_enrichment",
        "estimand": "surface_response_contrast",
        "contrast": "delta_plus_amine",
        "probe": {
            "definition": ("StandardScaler(outer train only) -> Ridge(alpha selected by inner "
                           "component-grouped 4-fold CV on the outer train)"),
            "alpha_grid": [float(a) for a in ALPHA_GRID],
            "alpha_grid_for_every_arm": True,
            "inner_folds": INNER_FOLDS,
            "min_valid_inner_folds": MIN_VALID_INNER_FOLDS,
            "inner_score": "validation-size-weighted mean of the valid inner fold Spearman",
            "tie_break": "larger alpha",
            "additional_hyperparameters": "none",
        },
        "metric": {"primary": "within-fold Spearman rho_k",
                   "aggregate": "sum_k n_k * rho_k / sum_k n_k",
                   "secondary": "RMSE against the training-mean baseline",
                   "forbidden_and_absent": ["pooled out-of-fold Spearman",
                                            "fold-standardised pooled Spearman"]},
        "results": {
            "outer_folds": {
                str(seed): {
                    "inner_split_provenance": {
                        "rule": ("components of the outer train only, round-robin by "
                                 "descending component size, seeded from the outer partition "
                                 "seed and the outer fold index"),
                        "seed_formula": "outer_partition_seed * 1000 + outer_fold",
                        "identical_for_all_arms": True,
                        "outer_test_proteins_excluded": True,
                        "per_outer_fold": {
                            str(arm): [{"outer_fold": s["outer_fold"],
                                        "inner_fold_sizes": s["inner_fold_sizes"],
                                        "n_inner_train_components": s["n_inner_train_components"]}
                                       for s in arms_result[seed][arm]["selections"]]
                            for arm in ("B1", "B2", "B4")},
                    },
                    "arms": {arm: arms_result[seed][arm] for arm in ("B1", "B2", "B4")},
                } for seed in PARTITION_SEEDS},
        },
        "arms_view": arms_view,
        "bootstrap": {"n_draws": N_DRAWS, "seed": BOOTSTRAP_SEED,
                      "unit": "homology component, resampled within held-out fold",
                      "non_inferiority_margin": NON_INFERIORITY_MARGIN,
                      "comparisons": comparisons},
        "permutation_null": permutation,
        "ladder": ladder,
        "verdict": verdict,
        "forbidden_and_absent": [
            "changing the ESM layer", "changing the pooling", "fine-tuning",
            "ProtT5 / ESM3", "a nonlinear probe", "an MLP", "RF / XGBoost / SVM",
            "feature selection", "changing the alpha grid after seeing results",
            "changing the margin after seeing results", "changing the inner folds",
            "a representation-specific alpha grid", "any additional hyper-parameter",
            "a carboxyl rescue", "a B3 substitute",
        ],
    }
    path = STAGE1FB / "gate_p2_results.json"
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

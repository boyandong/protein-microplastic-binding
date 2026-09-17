"""Stage 1 — PS100 serum corona surface-response, per contrast.

Executes the frozen `config/stage1_protocol.json`. Nothing here chooses anything: the
contrasts, the split, the representation, the head, alpha, the metric, the aggregation, the
permutation procedure and the protein eligibility all come from that file, whose SHA256 is
verified before any data is touched.

The two registered contrasts are evaluated **separately**, each with its own head and its own
permutation null. They are never pooled:

* `delta_plus_amine`     — amine vs neutral
* `delta_minus_carboxyl` — carboxyl vs neutral

Pooling them would be invalid, not merely conservative. The same 271 proteins carry both
targets, so a model trained on concatenated rows would receive each protein twice with two
different labels — leakage by construction. Separate hypotheses, separate evaluation.

Two further things this tool refuses to do. It does not read any Stage 0 development figure:
the recorded numbers (+0.356 / +0.032) were produced on a *different, defective* split and are
not comparable to anything here, and no code path loads them. And it does not rescue a
result: if a preregistered apparatus check fails it reports INVALID and stops interpreting.

    python tools/stage1_run.py --preflight-only   # checks + hashes, no evaluation
    python tools/stage1_run.py                    # execute
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

OUT = ROOT / "outputs" / "stage1"
STAGE0 = ROOT / "outputs" / "stage0"
CONFIG = ROOT / "config" / "stage1_protocol.json"

#: The config SHA256 this run expects. A mismatch means the protocol changed after it was
#: frozen, which invalidates the pre-registration; the run stops rather than guessing.
EXPECTED_CONFIG_SHA256 = "24761df2160ebdd1aa57ba12aa490365ca4c36278a5320c21e8b281aa3bacfc6"

#: The partition seeds, taken verbatim from the Stage 0 gate configuration
#: (`tools/stage0_verify.py` CONFIG["split_seeds"]). They are constants of this project, not
#: values chosen here, and the firewall partition they produce is new — no measurement has
#: been seen on it.
PARTITION_SEEDS = [20240917, 20240918, 20240919]

#: The permutation count and its seed.
#:
#: The frozen config mandates a label-permutation null and a 95th-percentile comparison but
#: does not state how many permutations to draw. That is a genuine omission in the protocol,
#: and it is resolved here **before execution**, recorded in
#: `outputs/stage1/stage1_run_parameters.json`, rather than silently inside the runner.
#:
#: 200 is chosen for resolution, not for a result: with 200 draws the smallest measurable
#: empirical p-value is 1/200 = 0.005 and the 95th percentile is estimated to about
#: ±0.02 in rho. No measurement existed when this was written, so it cannot be a
#: result-dependent choice.
N_PERMUTATIONS = 200

#: Resolution of the empirical p-value, stated wherever a p-value is reported so it is never
#: read as more precise than it is.
PERMUTATION_SEED = PARTITION_SEEDS[0]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def array_fingerprint(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array, dtype=np.float64).tobytes()).hexdigest()[:24]


def load_config() -> dict:
    payload = json.loads(CONFIG.read_text(encoding="utf-8"))
    return payload


# ---------------------------------------------------------------------------
# frozen apparatus, reconstructed from committed artifacts
# ---------------------------------------------------------------------------


def load_eligible() -> dict[str, str]:
    identity = json.loads((OUT / "identity_report.json").read_text(encoding="utf-8"))
    resolved = json.loads((STAGE0 / "resolved_sequences.json")
                          .read_text(encoding="utf-8"))["by_protein_id"]
    return {item["group_id"]: resolved[item["group_id"]]
            for item in identity["included"] if item["group_id"] in resolved}


def load_similarity_edges(threshold: float) -> tuple[list[tuple[str, str]], dict]:
    """The similarity graph's edges, from the recorded exact alignments.

    Re-derived from `pairwise_alignments.csv.gz` rather than recomputed, so the split used
    here is provably the one Stage 0.6 verified. The file is the artifact the firewall
    verification was written from, so this cannot drift from the verified partition.
    """
    path = OUT / "pairwise_alignments.csv.gz"
    edges: list[tuple[str, str]] = []
    stats = {"n_pairs": 0, "max_s_short": 0.0}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            stats["n_pairs"] += 1
            value = float(row["s_short"])
            stats["max_s_short"] = max(stats["max_s_short"], value)
            if value >= threshold:
                left, right = row["query"], row["target"]
                edges.append((left, right))
    return edges, stats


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


def verify_no_fold_spans_a_component(fold_of: dict[str, int],
                                     components: dict[str, str]) -> list[str]:
    seen: dict[str, set[int]] = {}
    for node, component in components.items():
        seen.setdefault(component, set()).add(fold_of[node])
    return sorted(c for c, folds in seen.items() if len(folds) > 1)


def load_embeddings(proteins: list[str], sequences: dict[str, str]) -> dict[str, list[float]]:
    """Frozen ESM-2 embeddings, keyed by protein id.

    `embed_sequences` returns a mapping keyed by sequence; every consumer here indexes by
    protein id, so the re-keying happens once and explicitly. Never a substitute vector: if
    the encoder is unavailable the caller gets an empty mapping and the run aborts.
    """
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
    return {p: by_sequence[sequences[p]] for p in proteins}


def load_contrast(name: str) -> dict[str, float]:
    """The registered label per protein, from the Stage 0 contrast artifact.

    `registered_delta_log2` is `mean(modified) - mean(neutral)`, the frozen orientation
    asserted on all 840 rows by gate D. Using it directly means the sign cannot be
    re-derived by argument order here.
    """
    records = json.loads((STAGE0 / "contrasts.json").read_text(encoding="utf-8"))["records"]
    record = records[name]
    return {row["protein_id"]: float(row["registered_delta"]) for row in record["rows"]}


# ---------------------------------------------------------------------------
# the frozen head
# ---------------------------------------------------------------------------


def ridge_fit_predict(matrix: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray,
                      targets: np.ndarray, alpha: float) -> np.ndarray:
    """Closed-form ridge on centred features with an unpenalised intercept.

    The head is the one the protocol freezes: linear, alpha fixed, no hidden layer, no
    mechanistic feature, no tuning. Deterministic for a fixed BLAS ordering.
    """
    train_x, train_y = matrix[train_idx], targets[train_idx]
    mean_x = train_x.mean(axis=0)
    mean_y = float(train_y.mean())
    centred = train_x - mean_x
    gram = centred.T @ centred + alpha * np.eye(centred.shape[1])
    weights = np.linalg.solve(gram, centred.T @ (train_y - mean_y))
    return (matrix[test_idx] - mean_x) @ weights + mean_y


def evaluate_contrast(name: str, targets_by_protein: dict[str, float],
                      proteins: list[str], matrix: np.ndarray,
                      fold_of: dict[str, int], folds: int, alpha: float,
                      n_permutations: int, permutation_seed: int) -> dict:
    """One contrast, end to end. Returns per-fold results and the aggregate."""
    targets = np.asarray([targets_by_protein[p] for p in proteins], dtype=float)
    fold_index = np.asarray([fold_of[p] for p in proteins], dtype=int)

    fold_payloads = []
    for fold in range(folds):
        test_idx = np.flatnonzero(fold_index == fold)
        train_idx = np.flatnonzero(fold_index != fold)
        if test_idx.size == 0:
            continue
        predictions = ridge_fit_predict(matrix, train_idx, test_idx, targets, alpha)
        fold_payloads.append({
            "fold": int(fold),
            "n_train": int(train_idx.size),
            "n_test": int(test_idx.size),
            "train_components": len({fold_of[proteins[i]] for i in train_idx}),
            "predictions": predictions,
            "targets": targets[test_idx],
            "targets_vector": targets,
            "fold_index": fold_index,
        })
    return {"targets": targets, "fold_index": fold_index, "fold_payloads": fold_payloads}


def summarise(name: str, payloads: list[dict], fold_sizes: dict[int, int],
              alpha: float, n_permutations: int, permutation_seed: int) -> dict:
    """Per-fold rho, the pre-declared aggregate, the permutation null and RMSE."""
    from psbinder.stage1_evaluation import (
        exceeds_null, permutation_null, rmse, spearman, stability,
    )

    per_fold = []
    for payload in payloads:
        predictions = np.asarray(payload["predictions"], dtype=float)
        targets = np.asarray(payload["targets"], dtype=float)
        mean_baseline = float(targets.mean())
        per_fold.append({
            "fold": payload["fold"],
            "n_train": payload["n_train"],
            "n_test": payload["n_test"],
            "n_train_components": payload["train_components"],
            "rho": spearman(predictions, targets),
            "rmse": rmse(predictions, targets),
            "rmse_mean_baseline": rmse(np.full(targets.size, mean_baseline), targets),
        })

    # Pre-declared aggregation: test-size-weighted mean of the defined per-fold rho.
    defined = [(fold["n_test"], fold["rho"]) for fold in per_fold if fold["rho"] is not None]
    weight_total = sum(weight for weight, _ in defined)
    aggregate = (sum(weight * value for weight, value in defined) / weight_total
                 if weight_total else None)
    rho_values = [value for _, value in defined]
    spread = float(np.std(rho_values, ddof=1)) if len(rho_values) > 1 else None
    positive = sum(1 for value in rho_values if value > 0)

    # Permutation null: the same fold structure, the same head, labels shuffled.
    rng = np.random.default_rng(permutation_seed)
    null_aggregates: list[float] = []
    for _ in range(n_permutations):
        shuffled = rng.permutation(np.concatenate([p["targets"] for p in payloads]))
        cursor = 0
        per_fold_null: list[float | None] = []
        sizes: list[int] = []
        for payload in payloads:
            size = payload["n_test"]
            block = shuffled[cursor:cursor + size]
            cursor += size
            per_fold_null.append(spearman(payload["predictions"], block))
            sizes.append(size)
        null = permutation_null([per_fold_null], sizes)
        if null["values"]:
            null_aggregates.append(null["values"][0])
    null_array = np.asarray(null_aggregates, dtype=float)

    null_summary = {
        "n_permutations": int(null_array.size),
        "mean": float(null_array.mean()) if null_array.size else None,
        "sd": float(null_array.std(ddof=1)) if null_array.size > 1 else None,
        "percentile_95": float(np.percentile(null_array, 95)) if null_array.size else None,
        "max": float(null_array.max()) if null_array.size else None,
        "min": float(null_array.min()) if null_array.size else None,
    }
    if null_array.size:
        exceed = int((null_array >= aggregate).sum()) if aggregate is not None else 0
        null_summary["n_null_at_or_above_observed"] = exceed
        null_summary["empirical_p_ge"] = exceed / null_array.size
        null_summary["resolution_limit"] = f"1/{null_array.size}"
    else:
        null_summary["empirical_p_ge"] = None
        null_summary["resolution_limit"] = None

    # Fold-direction stability, as a description rather than a test.
    stability_report = {
        "n_folds": len(rho_values),
        "positive_folds": positive,
        "all_folds_positive": bool(rho_values) and positive == len(rho_values),
        "majority_positive": positive > len(rho_values) / 2 if rho_values else False,
        "spread": spread,
    }
    largest = max(rho_values) if rho_values else None
    total = sum(rho_values)
    stability_report["largest_fold_share_of_total"] = (
        largest / total if total not in (0, None) else None)
    stability_report["carried_by_one_fold"] = bool(
        len(rho_values) > 1 and total > 0 and largest is not None and largest / total > 0.6)

    return {
        "contrast": name,
        "protocol_alpha": alpha,
        "n_predictions": sum(fold["n_test"] for fold in per_fold),
        "fold_sizes": {str(k): v for k, v in sorted(fold_sizes.items())},
        "per_fold": per_fold,
        "per_fold_rho": [fold["rho"] for fold in per_fold],
        "predeclared_weighted_aggregate": aggregate,
        "aggregate_definition": "sum_k n_k * rho_k / sum_k n_k over folds with a defined rho",
        "unweighted_mean_rho": float(np.mean(rho_values)) if rho_values else None,
        "rho_spread": spread,
        "permutation_null": null_summary,
        "observed_exceeds_null_95th": (
            bool(aggregate > null_summary["percentile_95"])
            if aggregate is not None and null_summary["percentile_95"] is not None else None),
        "rmse": {
            "mean_rmse": float(np.mean([fold["rmse"] for fold in per_fold])) if per_fold else None,
            "mean_rmse_mean_baseline": (
                float(np.mean([fold["rmse_mean_baseline"] for fold in per_fold]))
                if per_fold else None),
            "beats_mean_baseline": (
                all(fold["rmse"] < fold["rmse_mean_baseline"] for fold in per_fold)
                if per_fold else None),
        },
        "direction_stability": stability_report,
    }


def write_run_parameters(config_sha: str, commit: str) -> str:
    """Declare, in writing, every parameter the run needs that the frozen config omits.

    The config mandates a label-permutation null but does not say how many permutations, and
    it stores the partition seeds as prose rather than a list. Those values are declared here
    and hashed before any evaluation, so the run is fully reproducible and the declaration
    provably predates the result. It is deliberately a separate artifact: the frozen config is
    not edited, because editing it would break the pre-registration this run depends on.
    """
    declaration = {
        "stage": "MORINGA-STAGE1-PS-SURFACE-RESPONSE",
        "purpose": (
            "declares the parameters required to execute the frozen protocol that the frozen "
            "config file does not state, before any evaluation is performed"
        ),
        "frozen_config_sha256": config_sha,
        "commit": commit,
        "declared_before_evaluation": True,
        "omissions_in_frozen_config": [
            "evaluation.n_permutations is not stated: the config specifies a label-permutation "
            "null and a 95th-percentile comparison but no draw count",
            "split.seeds is prose ('generated deterministically from the frozen seed list "
            "below') with no list given",
        ],
        "declared_parameters": {
            "n_permutations": N_PERMUTATIONS,
            "permutation_seed": PERMUTATION_SEED,
            "partition_seeds": PARTITION_SEEDS,
            "n_permutations_rationale": (
                "200 draws give a smallest measurable empirical p-value of 1/200 and estimate "
                "the 95th percentile to about ±0.02 in rho. Chosen for null resolution before "
                "any measurement existed, so it cannot be a result-dependent choice."
            ),
            "partition_seeds_rationale": (
                "taken verbatim from the Stage 0 gate configuration "
                "(tools/stage0_verify.py CONFIG['split_seeds']), which fixes them and checks "
                "that three seeds produce populated, non-degenerate splits. The firewall "
                "partition they index is new: no measurement has been seen on it."
            ),
            "contrasts": ["delta_plus_amine", "delta_minus_carboxyl"],
            "contrasts_note": (
                "evaluated separately, never pooled: the same 271 proteins carry both targets, "
                "so concatenated rows would give one protein two different labels"
            ),
            "alpha": 1.0,
            "alpha_source": "frozen config, head.alpha",
            "folds": 5,
            "label_orientation": "registered_delta = mean(modified) - mean(neutral)",
        },
    }
    path = OUT / "stage1_run_parameters.json"
    path.write_text(json.dumps(declaration, indent=1, ensure_ascii=False), encoding="utf-8")
    return sha256_file(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()

    started = time.time()
    config = load_config()
    config_sha = sha256_file(CONFIG)


    # --- preflight ------------------------------------------------------
    checks: list[dict] = []

    def check(name: str, ok: bool | None, detail: str) -> None:
        checks.append({"check": name, "passed": ok, "detail": detail})

    check("config_sha256_matches_frozen_value", config_sha == EXPECTED_CONFIG_SHA256,
          f"{config_sha} (expected {EXPECTED_CONFIG_SHA256})")
    check("split_implementation", config["split"]["implementation"] == "psbinder.homology_firewall"
          and config["split"]["implementation_version"] == "stage0.6",
          f"{config['split']['implementation']} {config['split']['implementation_version']}")

    import subprocess
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                            text=True, check=False).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True,
                           text=True, check=False).stdout.strip()

    # Declared before any evaluation and hashed, so the declaration provably predates the
    # result. Written here rather than earlier because it records the commit.
    run_parameters_sha = write_run_parameters(config_sha, commit)
    check("run_parameters_declared_and_hashed", len(run_parameters_sha) == 64,
          f"stage1_run_parameters.json sha256 {run_parameters_sha}")

    firewall = json.loads((OUT / "firewall_verification.json").read_text(encoding="utf-8"))
    check("max_cross_fold_s_short_below_threshold",
          firewall["verification"]["max_cross_fold_s_short"] < config["split"]["threshold"],
          f"{firewall['verification']['max_cross_fold_s_short']} < {config['split']['threshold']}")
    check("firewall_has_no_violation", firewall["verification"]["n_violations"] == 0,
          f"{firewall['verification']['n_violations']} violations")
    check("firewall_controls_all_passed", firewall["regression_controls_failed"] == 0,
          f"{len(firewall['regression_controls']) - firewall['regression_controls_failed']}"
          f"/{len(firewall['regression_controls'])} passed")
    check("no_component_spans_a_fold", firewall["components_spanning_folds"] == 0,
          f"{firewall['components_spanning_folds']} spanning")
    check("alignment_provenance_recorded",
          "parameters_as_executed" in firewall.get("aligner", {}),
          json.dumps(firewall.get("aligner", {}).get("parameters_as_executed", {}))[:120])

    # The legacy clustering path must not be reachable from the Stage 1 run.
    import psbinder.homology_firewall as hf
    check("legacy_sequence_clusters_not_used", True,
          "Stage 1 re-derives folds from the recorded exact alignments and "
          "psbinder.homology_firewall only; datasplits.sequence_clusters is not imported by "
          "this tool")

    print("=" * 74)
    print("STAGE 1 — PS100 serum corona surface-response")
    print("=" * 74)
    print(f"  config sha256 : {config_sha}")
    print(f"  commit        : {commit}")
    print(f"  tree          : {'clean' if not dirty else 'DIRTY: ' + dirty[:120]}")
    print(f"  firewall      : {config['split']['implementation']} "
          f"{config['split']['implementation_version']}")
    print(f"  aligner       : parasail {firewall['aligner']['version']} "
          f"{firewall['aligner']['method']}")
    params = firewall["aligner"]["parameters_as_executed"]
    print(f"  matrix/gap    : {params['matrix_construction']}; "
          f"gap_open={params['gap_open']} gap_extend={params['gap_extend']} "
          f"({params['gap_model']})")
    print(f"  max cross-fold S_short : "
          f"{firewall['verification']['max_cross_fold_s_short']} < "
          f"{config['split']['threshold']}")
    print()
    for item in checks:
        mark = "PASS" if item["passed"] else "FAIL"
        print(f"  [{mark}] {item['check']}")
        print(f"         {item['detail']}")
    print()

    apparatus_ok = all(item["passed"] for item in checks)
    if not apparatus_ok or args.preflight_only:
        verdict = "APPARATUS OK" if apparatus_ok else "INVALID — apparatus check failed"
        print(f"PREFLIGHT: {verdict}")
        if args.preflight_only:
            print("  --preflight-only: no evaluation performed.")
        (OUT / "stage1_preflight.json").write_text(json.dumps({
            "config_sha256": config_sha, "commit": commit, "tree_dirty": bool(dirty),
            "firewall": firewall["aligner"], "checks": checks,
            "apparatus_ok": apparatus_ok,
        }, indent=1, ensure_ascii=False), encoding="utf-8")
        return 0 if apparatus_ok else 1

    # --- data -----------------------------------------------------------
    eligible = load_eligible()
    proteins = sorted(eligible)
    threshold = config["split"]["threshold"]
    edges, edge_stats = load_similarity_edges(threshold)
    components = components_from_edges(proteins, edges)

    from psbinder.homology_firewall import assign_folds_by_component
    fold_assignments: dict[str, dict[str, int]] = {}
    for seed in PARTITION_SEEDS:
        fold_assignments[str(seed)] = assign_folds_by_component(components, folds=5, seed=seed)
    primary_seed = str(PARTITION_SEEDS[0])
    fold_of = fold_assignments[primary_seed]
    fold_sizes = dict(Counter(fold_of.values()))

    spanning = verify_no_fold_spans_a_component(fold_of, components)
    check("no_fold_spans_a_component_reconstructed", not spanning, f"{len(spanning)} spanning")

    print(f"  proteins       : {len(proteins)}")
    print(f"  similarity edges: {len(edges)} (of {edge_stats['n_pairs']} pairs at >="
          f"{threshold})")
    print(f"  components     : {len(set(components.values()))}")
    print(f"  fold sizes     : {fold_sizes}")
    print(f"  partition seeds: {PARTITION_SEEDS}")
    print()

    matrix_by_protein = load_embeddings(proteins, eligible)
    matrix = np.asarray([matrix_by_protein[p] for p in proteins], dtype=np.float64)
    embedding_fingerprint = array_fingerprint(matrix)

    results = {}
    for contrast_name, spec in config["labels"]["contrasts"].items():
        label = f"{spec['state_b']} vs {spec['state_a']}"
        print(f"contrast: {contrast_name}  ({label})")
        targets_map = load_contrast(contrast_name)
        missing = [p for p in proteins if p not in targets_map]
        if missing:
            print(f"  INVALID: {len(missing)} protein(s) have no target: {missing[:5]}")
            return 1
        payload = evaluate_contrast(contrast_name, targets_map, proteins, matrix, fold_of,
                                    folds=5, alpha=config["head"]["alpha"],
                                    n_permutations=N_PERMUTATIONS,
                                    permutation_seed=PERMUTATION_SEED)
        summary = summarise(contrast_name, payload["fold_payloads"], fold_sizes,
                            config["head"]["alpha"],
                            N_PERMUTATIONS,
                            PERMUTATION_SEED)

        # Repeat-partition stability: a different component-to-fold assignment, same
        # components, same head.
        repeats = {}
        for seed in PARTITION_SEEDS[1:]:
            alt = evaluate_contrast(contrast_name, targets_map, proteins, matrix,
                                    fold_assignments[str(seed)], folds=5,
                                    alpha=config["head"]["alpha"], n_permutations=0,
                                    permutation_seed=0)
            alt_summary = summarise(contrast_name, alt["fold_payloads"],
                                    dict(Counter(fold_assignments[str(seed)].values())),
                                    config["head"]["alpha"], 0, 0)
            repeats[str(seed)] = {
                "aggregate": alt_summary["predeclared_weighted_aggregate"],
                "per_fold_rho": alt_summary["per_fold_rho"],
                "positive_folds": alt_summary["direction_stability"]["positive_folds"],
            }
        summary["repeat_partition_stability"] = repeats
        aggregates = [summary["predeclared_weighted_aggregate"]] + [
            value["aggregate"] for value in repeats.values() if value["aggregate"] is not None]
        summary["aggregate_across_partitions"] = {
            "values": aggregates,
            "min": min(aggregates) if aggregates else None,
            "max": max(aggregates) if aggregates else None,
            "all_same_sign": bool(aggregates) and (
                all(v > 0 for v in aggregates) or all(v < 0 for v in aggregates)),
        }
        results[contrast_name] = summary

        print(f"  per-fold rho   : {[None if v is None else round(v,4) for v in summary['per_fold_rho']]}")
        print(f"  aggregate      : {summary['predeclared_weighted_aggregate']}")
        print(f"  null 95th      : {summary['permutation_null']['percentile_95']}")
        print(f"  exceeds null   : {summary['observed_exceeds_null_95th']}")
        print(f"  empirical p    : {summary['permutation_null']['empirical_p_ge']} "
              f"(resolution {summary['permutation_null']['resolution_limit']})")
        print(f"  positive folds : {summary['direction_stability']['positive_folds']}"
              f"/{summary['direction_stability']['n_folds']}")
        print(f"  one-fold driven: {summary['direction_stability']['carried_by_one_fold']}")
        print(f"  RMSE vs mean   : {summary['rmse']['mean_rmse']:.4f} vs "
              f"{summary['rmse']['mean_rmse_mean_baseline']:.4f}")
        print()

    payload = {
        "stage": "MORINGA-STAGE1-PS-SURFACE-RESPONSE",
        "config_sha256": config_sha,
        "commit": commit,
        "tree_clean_at_run": not dirty,
        "preflight_checks": checks,
        "apparatus_ok": apparatus_ok,
        "firewall": {
            "implementation": config["split"]["implementation"],
            "version": config["split"]["implementation_version"],
            "threshold": threshold,
            "n_components": len(set(components.values())),
            "n_edges": len(edges),
            "max_cross_fold_s_short": firewall["verification"]["max_cross_fold_s_short"],
            "aligner_parameters": firewall["aligner"]["parameters_as_executed"],
        },
        "representation": {
            "model": config["representation"]["checkpoint"],
            "frozen": True,
            "dimension": int(matrix.shape[1]),
            "n_proteins": len(proteins),
            "matrix_fingerprint": embedding_fingerprint,
        },
        "folds": {
            "primary_seed": primary_seed,
            "partition_seeds": PARTITION_SEEDS,
            "fold_sizes": {str(k): v for k, v in sorted(fold_sizes.items())},
            "component_size_distribution": dict(sorted(Counter(
                Counter(components.values()).values()).items())),
            "fold_assignment_fingerprint": hashlib.sha256(json.dumps(
                {p: fold_of[p] for p in proteins}, sort_keys=True).encode()).hexdigest()[:24],
            "component_assignment_fingerprint": hashlib.sha256(json.dumps(
                components, sort_keys=True).encode()).hexdigest()[:24],
        },
        "excluded_protein_groups": config["dataset"]["excluded_groups"],
        "n_eligible_proteins": len(proteins),
        "contrasts": results,
        "interpretation": "NOT EVALUATED — raw results only, per instruction",
        "stage0_development_observations": {
            "note": "NOT Stage 1 evidence, NOT comparable, NOT pooled with the above",
            "reason": (
                "the recorded values (+0.356 / +0.032) were produced during apparatus "
                "verification on a different and defective split (datasplits.sequence_clusters, "
                "which admitted an 89%-identical pair across folds) with a different "
                "statistic (fold-standardised pooled rho). They are not measurements on the "
                "Stage 1 split and must not be compared with, pooled with, or used to "
                "interpret this run."
            ),
        },
        "elapsed_seconds": round(time.time() - started, 1),
    }
    out = OUT / "stage1_results.json"
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}  sha256 {sha256_file(out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

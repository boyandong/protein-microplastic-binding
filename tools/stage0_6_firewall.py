"""Stage 0.6 — homology firewall replacement over the real Stage 1 protein set.

Runs the exact all-vs-all alignment, builds the similarity graph, assigns folds by
connected component, and verifies the hard invariant: no cross-fold pair may reach the
pre-fixed 30% short-normalised sequence-identity threshold.

Reads sequences and accession lists only. No contrast label, prediction or performance
figure is loaded or computed.

    python tools/stage0_6_firewall.py
"""

from __future__ import annotations

import argparse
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
FOLDS = 5
SEED = 20240917


def load_eligible() -> tuple[dict[str, str], dict]:
    """The Stage 1 eligible protein set, from the Stage 0.5 identity policy."""
    identity_report = json.loads((OUT / "identity_report.json").read_text(encoding="utf-8"))
    eligible_ids = [item["group_id"] for item in identity_report["included"]]
    resolved = json.loads((STAGE0 / "resolved_sequences.json")
                          .read_text(encoding="utf-8"))["by_protein_id"]
    eligible = {gid: resolved[gid] for gid in eligible_ids if gid in resolved}
    return eligible, identity_report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=float, default=None,
                        help="override the pre-fixed threshold (for sensitivity only)")
    parser.add_argument("--progress-every", type=int, default=5000)
    args = parser.parse_args()

    import parasail

    from psbinder.homology_firewall import (
        ALIGNMENT_PARAMETERS, FIREWALL_NAME, FIREWALL_THRESHOLD,
        assign_folds_by_component, build_graph, regression_controls, verify_firewall,
    )

    alignment_parameters = dict(ALIGNMENT_PARAMETERS)
    alignment_parameters["version"] = parasail.__version__

    threshold = args.threshold if args.threshold is not None else FIREWALL_THRESHOLD
    OUT.mkdir(parents=True, exist_ok=True)
    eligible, identity_report = load_eligible()

    print("Stage 0.6 — homology firewall replacement")
    print("=" * 70)
    print(f"  firewall                : {FIREWALL_NAME}")
    print(f"  threshold               : {threshold}")
    print(f"  aligner                 : parasail {parasail.__version__} "
          f"(sw_stats_striped_16, exact Smith-Waterman)")
    print(f"  eligible proteins       : {len(eligible)}")
    n_pairs = len(eligible) * (len(eligible) - 1) // 2
    print(f"  all-vs-all pairs        : {n_pairs}")
    print()

    # --- 1. regression controls ------------------------------------------
    controls = regression_controls(threshold)
    n_failed = sum(1 for control in controls if not control["passed"])
    print("regression controls")
    for control in controls:
        print(f"  {'PASS' if control['passed'] else 'FAIL'}  {control['control']}")
        print(f"        edges={control['n_edges']} components={control['n_components']} "
              f"max_S_short={control['max_short'] if 'max_short' in control else control['max_s_short']}")
    print()

    # --- 2. all-vs-all exact alignment -----------------------------------
    print("all-vs-all exact alignment")
    started = time.time()
    graph = build_graph(eligible, threshold, progress_every=args.progress_every)
    elapsed = time.time() - started
    print(f"  completed in {elapsed:.1f}s ({elapsed / max(n_pairs, 1) * 1000:.2f} ms per pair)")
    summary = graph.summary()
    print()
    print("similarity graph")
    print(f"  nodes                   : {summary['n_nodes']}")
    print(f"  pairs examined          : {summary['n_pairs_examined']}")
    print(f"  edges at or above {threshold:.2f} : {summary['n_edges_at_or_above_threshold']}")
    print(f"  connected components    : {summary['n_components']}")
    print(f"  component sizes         : {summary['component_size_distribution']}")

    # The distribution is reported, not just the edges, so the threshold's effect is visible.
    s_values = np.asarray([pair.s_short for pair in graph.pairs], dtype=float)
    distribution = {
        "min": float(s_values.min()) if s_values.size else 0.0,
        "median": float(np.median(s_values)) if s_values.size else 0.0,
        "p99": float(np.percentile(s_values, 99)) if s_values.size else 0.0,
        "max": float(s_values.max()) if s_values.size else 0.0,
        "share_at_or_above_threshold": float((s_values >= threshold).mean())
        if s_values.size else 0.0,
    }
    print(f"  S_short distribution    : min {distribution['min']:.4f} "
          f"median {distribution['median']:.4f} p99 {distribution['p99']:.4f} "
          f"max {distribution['max']:.4f}")

    # --- 3. folds by component -------------------------------------------
    components = graph.components()
    fold_of = assign_folds_by_component(components, FOLDS, SEED)
    fold_sizes = Counter(fold_of.values())
    print()
    print("fold assignment (whole components, never split)")
    for fold in sorted(fold_sizes):
        print(f"  fold {fold}: {fold_sizes[fold]} proteins")
    component_folds: dict[str, set[int]] = {}
    for node, component in components.items():
        component_folds.setdefault(component, set()).add(fold_of[node])
    split_components = [c for c, folds in component_folds.items() if len(folds) > 1]
    print(f"  components spanning more than one fold: {len(split_components)}")

    # --- 4. the hard condition -------------------------------------------
    verification = verify_firewall(graph.pairs, fold_of, threshold)
    print()
    print("firewall verification (the Gate S hard condition)")
    print(f"  cross-fold pairs        : {verification['n_cross_fold_pairs']}")
    print(f"  max cross-fold S_short  : {verification['max_cross_fold_s_short']}")
    print(f"  violations (>= {threshold})     : {verification['n_violations']}")
    if verification["max_cross_fold_pair"]:
        worst = verification["max_cross_fold_pair"]
        print(f"  worst pair              : {worst['query']} vs {worst['target']}  "
              f"identical={worst['identical']} lengths={worst['query_length']}/"
              f"{worst['target_length']} S_short={worst['s_short']}")
    print()
    print(f"  {'PASS' if verification['passes'] else 'FAIL'} — "
          f"max_cross_fold_S_short {'<' if verification['passes'] else '>='} {threshold}")

    payload = {
        "stage": "MORINGA-STAGE0.6-20260917-HOMOLOGY-FIREWALL-REPLACEMENT",
        "firewall": FIREWALL_NAME,
        "threshold": threshold,
        "threshold_pre_fixed": args.threshold is None,
        "label_blind": True,
        "statement": (
            "no contrast label, prediction or performance figure was loaded or computed; only "
            "sequences and accession lists were read"
        ),
        "aligner": {
            "library": "parasail",
            "version": parasail.__version__,
            "method": "sw_stats_striped_16",
            "exact": True,
            "identity_source": "parasail result.matches, not an estimate",
            "scoring": {"match": 1, "mismatch": -1, "gap": 1},
            "parameters_as_executed": alignment_parameters,
        },
        "mmseqs2_blocker": (
            "MMseqs2 was the first choice and is unavailable on this Windows environment: it has "
            "no conda-forge win-64 build, ships only Unix binaries, and the WSL distribution "
            "present cannot reach localhost so it cannot execute. Per instruction, the "
            "self-written prefilter was NOT tuned as a substitute; a different mature aligner "
            "was used instead."
        ),
        "similarity_definition": "S_short = N_identical / min(len(a), len(b))",
        "graph": summary,
        "s_short_distribution": distribution,
        "fold_sizes": {str(k): v for k, v in sorted(fold_sizes.items())},
        "components_spanning_folds": len(split_components),
        "verification": verification,
        "regression_controls": controls,
        "regression_controls_failed": n_failed,
        "elapsed_seconds": round(elapsed, 1),
        "sequences_sha256": hashlib.sha256(
            json.dumps(eligible, sort_keys=True).encode()).hexdigest(),
    }
    out = OUT / "firewall_verification.json"
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")

    # Every pair, so the threshold can be re-derived later without re-aligning anything.
    # Written gzip-compressed and as CSV rather than as a large JSON: the full record is
    # 36,585 rows of eight numbers, and the verbose form was 12.7 MB of mostly field names.
    import csv
    import gzip

    pairs_path = OUT / "pairwise_alignments.csv.gz"
    columns = ["query", "target", "query_length", "target_length", "identical",
               "alignment_length", "aligned_query_span", "aligned_target_span", "score",
               "s_short"]
    with gzip.open(pairs_path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for pair in graph.pairs:
            row = pair.as_dict()
            writer.writerow({name: row[name] for name in columns})
    print()
    print(f"wrote {out.relative_to(ROOT)}")
    print(f"wrote {pairs_path.relative_to(ROOT)} "
          f"({pairs_path.stat().st_size / 1024:.0f} KB, {len(graph.pairs)} pairs)")

    ok = n_failed == 0 and verification["passes"] and not split_components
    print()
    print("GATE S (firewall condition):", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

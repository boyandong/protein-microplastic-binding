"""Decompose the Stage 1D bovine-only result by low-mode balance.

Stage 1E found that the all-cells-above-low-mode subset (C0) is a strict subset of the balanced
group (m_amine == m_neutral) — 124 of 139, the other 15 being balanced because both states are
equally low-mode — and that C0 scores at the 0th percentile of same-size random draws, while
the imbalanced complement scores higher still. That suggests the target's large values sit in
the imbalanced proteins. This asks the direct question:

    what is the frozen amine statistic restricted to the balanced proteins, on the *same*
    folds the full bovine-only set used?

Using the full set's fold assignment matters. The complement and C0 were each rebuilt with
their own folds in Stage 1E, so differences between them mix two things: which proteins are in
the subset, and how the folds fall. Holding the folds fixed isolates the protein selection.

Selection is by d == 0, a measurement-quality rule. No label and no prediction is read.

    python tools/stage1e_balanced_only.py
"""

from __future__ import annotations

import csv
import gzip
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

import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("stage1e", ROOT / "tools" / "stage1e_low_mode.py")
stage1e = importlib.util.module_from_spec(_spec)
sys.modules["stage1e"] = stage1e
_spec.loader.exec_module(stage1e)

stage1_run = stage1e.stage1_run


def main() -> int:
    started = time.time()
    eligible = stage1e.load_eligible()
    proteins_all = sorted(eligible)
    records = json.loads((STAGE0 / "contrasts.json").read_text(encoding="utf-8"))["records"]
    species_of = {row["protein_id"]: row["species"]
                  for row in records["delta_plus_amine"]["rows"]}
    bovine = [p for p in proteins_all if species_of.get(p) == "Bos taurus"]

    cells = stage1e.load_relevant_cells()
    audit = stage1e.audit_measurement_quality(bovine, cells)
    per_protein = audit["per_protein"]

    edges, _ = stage1_run.load_similarity_edges(stage1e.THRESHOLD)
    all_pairs = stage1e.load_all_pair_alignments()
    targets_map = stage1_run.load_contrast("delta_plus_amine")
    matrix_by_protein = stage1_run.load_embeddings(proteins_all, eligible)

    # The full bovine-only set's own components and folds: the reference structure.
    built = stage1e.build_subset(bovine, edges, all_pairs, stage1_run.PARTITION_SEEDS[0])
    fold_of = built["fold_of"]

    partitions = {
        "balanced_d_eq_0": [p for p in bovine if per_protein[p]["d"] == 0.0],
        "imbalanced_d_ne_0": [p for p in bovine if per_protein[p]["d"] != 0.0],
        "all_bovine": list(bovine),
    }

    print("=" * 78)
    print("Stage 1E follow-up — balanced vs imbalanced, on the SAME folds")
    print("=" * 78)
    print("  selection rule : d == 0 / d != 0 (measurement quality only)")
    print(f"  folds held fixed to the full bovine-only partition "
          f"(seed {stage1_run.PARTITION_SEEDS[0]})")
    print()

    results = {}
    for name, members in partitions.items():
        subset = sorted(members)
        matrix = np.asarray([matrix_by_protein[p] for p in subset], dtype=np.float64)
        fold_index = np.asarray([fold_of[p] for p in subset], dtype=int)
        fold_sizes = dict(Counter(fold_index.tolist()))
        payload = stage1_run.evaluate_contrast(
            "delta_plus_amine", targets_map, subset, matrix, fold_of, folds=stage1e.FOLDS,
            alpha=stage1e.ALPHA, n_permutations=stage1_run.N_PERMUTATIONS,
            permutation_seed=stage1_run.PERMUTATION_SEED)
        summary = stage1_run.summarise(
            "delta_plus_amine", payload["fold_payloads"], fold_sizes, stage1e.ALPHA,
            stage1_run.N_PERMUTATIONS, stage1_run.PERMUTATION_SEED)
        deltas = np.asarray([targets_map[p] for p in subset], dtype=float)
        summary["n_proteins"] = len(subset)
        summary["fold_sizes_on_reference_folds"] = {str(k): v for k, v in sorted(fold_sizes.items())}
        summary["target_sd"] = round(float(deltas.std(ddof=1)), 4)
        summary["target_mean_abs"] = round(float(np.abs(deltas).mean()), 4)
        results[name] = summary

        print(f"{name}   n={len(subset)}")
        print(f"   fold sizes : {summary['fold_sizes_on_reference_folds']}")
        print(f"   target     : mean |delta| {summary['target_mean_abs']:.3f}  "
              f"sd {summary['target_sd']:.3f}")
        print("   per-fold rho : "
              f"{[None if v is None else round(v, 4) for v in summary['per_fold_rho']]}")
        print("   aggregate    : "
              f"{summary['predeclared_weighted_aggregate']:.4f}   "
              f"null 95th {summary['permutation_null']['percentile_95']:.4f}")
        print(f"   positive folds {summary['direction_stability']['positive_folds']}"
              f"/{summary['direction_stability']['n_folds']}   "
              f"one-fold driven {summary['direction_stability']['carried_by_one_fold']}")
        print()

    out = OUT / "stage1e_balanced_decomposition.json"
    out.write_text(json.dumps({
        "stage": "MORINGA-STAGE1E-BALANCED-DECOMPOSITION",
        "purpose": ("isolate the protein-selection effect from the fold-assignment effect: "
                    "Stage 1E rebuilt folds per subset, this holds them fixed"),
        "selection_rule": "d == 0 / d != 0, measurement quality only",
        "folds": f"full bovine-only partition, seed {stage1_run.PARTITION_SEEDS[0]}",
        "protocol_unchanged": True,
        "results": results,
        "elapsed_seconds": round(time.time() - started, 1),
    }, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Stage 1D — species / processed-data shortcut diagnostic.

The Stage 1 amine result (aggregate ρ̄ = +0.3104 against a null 95th percentile of 0.0840)
admitted of at least two explanations:

    H_A  a protein-specific surface-response signal
    H_B  a species / processed-data shortcut

H_B is not idle. The corona forms in **fetal bovine serum**, while the identification
database is **bovine + porcine** because porcine pepsin and pancreatin are part of the
gastrointestinal digestion protocol. The source keeps a protein if it has ≥2 valid values in
**any** condition, then imputes the whole processed matrix. So a porcine protein that is
biologically absent from a serum-only sample can still appear there carrying imputed values.
A protein language model encodes taxonomic information, so an embedding could then reach Δ
through species identity rather than through any surface chemistry.

This tool runs the audit and the frozen diagnostic. It trains nothing, adds no module and
changes no protocol parameter: the contrast definition, the embeddings, the head, alpha, the
firewall and the metric are all the ones Stage 1 used.

    python tools/stage1d_species_diagnostic.py --audit-only
    python tools/stage1d_species_diagnostic.py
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

def _import_stage1_run():
    """Load the Stage 1 runner as a module, whatever the working directory.

    `tools` is not an importable package here, so the file is loaded directly. The point is
    that the diagnostic reuses the *same* functions Stage 1 used rather than a re-typed copy
    of them: if the frozen apparatus were edited, this diagnostic would follow it.
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location("stage1_run", ROOT / "tools" / "stage1_run.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["stage1_run"] = module
    spec.loader.exec_module(module)
    return module


stage1_run = _import_stage1_run()

N_PERMUTATIONS = stage1_run.N_PERMUTATIONS
PARTITION_SEEDS = stage1_run.PARTITION_SEEDS
PERMUTATION_SEED = stage1_run.PERMUTATION_SEED
components_from_edges = stage1_run.components_from_edges
load_eligible = stage1_run.load_eligible
load_similarity_edges = stage1_run.load_similarity_edges
verify_no_fold_spans_a_component = stage1_run.verify_no_fold_spans_a_component

THRESHOLD = 0.30
FOLDS = 5
ALPHA = 1.0


def low_mode_thresholds() -> tuple[float, float]:
    from psbinder.pscorona import VALLEY_HIGH, VALLEY_LOW

    return VALLEY_LOW, VALLEY_HIGH


def load_condition_values() -> dict:
    """Per-protein per-condition replicate values, from the workbook.

    Read through the same loader Stage 0 audited, so the audit sees the exact cells the
    contrasts were built from.
    """
    import openpyxl
    import re

    source = (ROOT / "data" / "raw" / "ps_corona_brouwer_2024"
              / "12989_2024_563_MOESM2_ESM.xlsx")
    workbook = openpyxl.load_workbook(source, read_only=True, data_only=True)
    sheet = workbook["Raw data"]
    rows = sheet.iter_rows(values_only=True)
    header = list(next(rows))
    pattern = re.compile(r"^LFQ intensity (?P<condition>.+)_(?P<replicate>\d+)$")
    columns: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        if isinstance(name, str):
            match = pattern.match(name)
            if match:
                columns.setdefault(match.group("condition"), []).append(index)
    index_protein = header.index("T: Protein IDs")
    per_protein: dict[str, dict[str, list[float]]] = {}
    for row in rows:
        if not row[index_protein]:
            continue
        values: dict[str, list[float]] = {}
        for condition, indices in columns.items():
            values[condition] = [float(row[i]) for i in indices
                                 if isinstance(row[i], (int, float))]
        per_protein[str(row[index_protein])] = values
    workbook.close()
    return per_protein


def audit_species(eligible: dict[str, str], species_of: dict[str, str]) -> dict:
    """Species counts and, per condition, the low-mode fraction and LFQ summaries."""
    low, high = low_mode_thresholds()
    per_protein = load_condition_values()

    # The contrast rows carry species; use the loader's own attribution.
    conditions = ["Ser_100", "Ser_100_pos", "Ser_100_neg", "Ser_1000",
                  "DIG_SER_100", "DIG_SER_100_pos", "DIG_SER_100_neg", "DIG_SER_1000"]
    serum = [c for c in conditions if c.startswith("Ser_")]
    digested = [c for c in conditions if c.startswith("DIG_SER_")]

    report: dict = {
        "low_mode_valley_log2": [low, high],
        "low_mode_definition": (
            "a cell is counted in the suspected low mode when its log2 LFQ value is at or "
            "below VALLEY_LOW. This is a position in the pooled distribution, NOT an "
            "imputation state: the source published no pre-imputation mask, so no cell's "
            "imputation state is known"
        ),
        "n_eligible": len(eligible),
        "species_counts": dict(Counter(species_of[p] for p in eligible)),
        "per_species": {},
        "provenance_caution": (
            "the serum-coated condition's biological protein source is FETAL BOVINE SERUM. "
            "Porcine pepsin and pancreatin belong to the gastrointestinal digestion protocol, "
            "and the bovine+porcine database exists to identify peptides from both. A Sus "
            "scrofa accession therefore does NOT by itself mean a porcine protein was present "
            "in serum"
        ),
    }

    for species in sorted(set(species_of[p] for p in eligible)):
        members = [p for p in eligible if species_of[p] == species]
        entry: dict = {"n": len(members), "conditions": {}}
        for condition in conditions:
            values: list[float] = []
            for protein in members:
                values.extend(per_protein.get(protein, {}).get(condition, []))
            if not values:
                continue
            array = np.asarray(values, dtype=float)
            entry["conditions"][condition] = {
                "n_cells": int(array.size),
                "low_mode_fraction": round(float((array <= low).mean()), 4),
                "mean": round(float(array.mean()), 3),
                "median": round(float(np.median(array)), 3),
                "min": round(float(array.min()), 3),
                "max": round(float(array.max()), 3),
            }
        # The serum-only summary is the one that matters: Stage 1 uses serum only.
        serum_cells: list[float] = []
        for condition in serum:
            for protein in members:
                serum_cells.extend(per_protein.get(protein, {}).get(condition, []))
        digested_cells: list[float] = []
        for condition in digested:
            for protein in members:
                digested_cells.extend(per_protein.get(protein, {}).get(condition, []))
        if serum_cells:
            array = np.asarray(serum_cells, dtype=float)
            entry["serum_only"] = {
                "n_cells": int(array.size),
                "low_mode_fraction": round(float((array <= low).mean()), 4),
                "mean": round(float(array.mean()), 3),
                "median": round(float(np.median(array)), 3),
            }
        if digested_cells:
            array = np.asarray(digested_cells, dtype=float)
            entry["digested_only"] = {
                "n_cells": int(array.size),
                "low_mode_fraction": round(float((array <= low).mean()), 4),
                "mean": round(float(array.mean()), 3),
                "median": round(float(np.median(array)), 3),
            }
        report["per_species"][species] = entry

    # The specific question: do the porcine proteins sit in the low mode in serum-only?
    porcine = [p for p in eligible if species_of[p] == "Sus scrofa"]
    bovine = [p for p in eligible if species_of[p] == "Bos taurus"]
    details = {}
    for label, members in (("Sus scrofa", porcine), ("Bos taurus", bovine)):
        fractions = []
        means = []
        for protein in members:
            cells = [v for condition in serum
                     for v in per_protein.get(protein, {}).get(condition, [])]
            if not cells:
                continue
            array = np.asarray(cells, dtype=float)
            fractions.append(float((array <= low).mean()))
            means.append(float(array.mean()))
        if fractions:
            details[label] = {
                "n_proteins": len(fractions),
                "mean_low_mode_fraction_per_protein": round(float(np.mean(fractions)), 4),
                "median_low_mode_fraction_per_protein": round(float(np.median(fractions)), 4),
                "n_proteins_fully_in_low_mode": int(sum(1 for f in fractions if f >= 0.999)),
                "n_proteins_clear_of_low_mode": int(sum(1 for f in fractions if f <= 0.001)),
                "mean_serum_log2": round(float(np.mean(means)), 3),
            }
    report["serum_only_by_species"] = details
    return report


def species_only_baseline(targets: np.ndarray, fold_index: np.ndarray,
                          species_is_porcine: np.ndarray) -> dict:
    """How much target structure does species membership alone explain?

    Not a candidate model. A one-feature predictor whose value is the training-fold mean
    target for the protein's species, evaluated with the identical fold structure and the
    identical metric. If a one-bit taxonomic label already scores near the ESM head, the ESM
    result is not evidence of surface-response information.
    """
    predictions = np.zeros(targets.size, dtype=float)
    for fold in sorted(set(fold_index.tolist())):
        test = fold_index == fold
        train = ~test
        for flag in (0.0, 1.0):
            train_mask = train & (species_is_porcine == flag)
            value = float(targets[train_mask].mean()) if train_mask.any() else float(targets[train].mean())
            predictions[test & (species_is_porcine == flag)] = value
    from psbinder.stage1_evaluation import rmse, spearman

    per_fold = []
    for fold in sorted(set(fold_index.tolist())):
        test = fold_index == fold
        per_fold.append({
            "fold": int(fold),
            "n_test": int(test.sum()),
            "rho": spearman(predictions[test], targets[test]),
            "rmse": rmse(predictions[test], targets[test]),
            "rmse_mean_baseline": rmse(
                np.full(int(test.sum()), float(targets[~test].mean())), targets[test]),
        })
    defined = [(f["n_test"], f["rho"]) for f in per_fold if f["rho"] is not None]
    total = sum(w for w, _ in defined)
    return {
        "predictor": "species indicator only (train-fold mean target per species)",
        "not_a_candidate_model": True,
        "per_fold": per_fold,
        "aggregate": (sum(w * v for w, v in defined) / total) if total else None,
        "n_proteins_porcine": int(species_is_porcine.sum()),
        "n_proteins_bovine": int((1 - species_is_porcine).sum()),
    }


def load_all_pair_alignments() -> list:
    """Every alignment from the Stage 0.6 all-vs-all run.

    The subset firewall checks filter this list rather than re-aligning. Every within-subset
    pair is already present here — the full run is all-vs-all over the 271 eligible proteins,
    and each subset is a subset of those — so refiltering is exact and avoids a needless
    quadratic pass.
    """
    from psbinder.homology_firewall import PairAlignment

    path = OUT / "pairwise_alignments.csv.gz"
    pairs = []
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            pairs.append(PairAlignment(
                query=row["query"], target=row["target"],
                query_length=int(row["query_length"]), target_length=int(row["target_length"]),
                identical=int(row["identical"]), alignment_length=int(row["alignment_length"]),
                aligned_query_span=int(row["aligned_query_span"]),
                aligned_target_span=int(row["aligned_target_span"]),
                score=int(row["score"]),
            ))
    return pairs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()

    started = time.time()
    eligible = load_eligible()
    proteins_all = sorted(eligible)
    contrast_records = json.loads((STAGE0 / "contrasts.json")
                                  .read_text(encoding="utf-8"))["records"]
    species_of = {row["protein_id"]: row["species"]
                  for row in contrast_records["delta_plus_amine"]["rows"]}

    print("=" * 76)
    print("STAGE 1D — species / processed-data shortcut diagnostic")
    print("=" * 76)
    print(f"  eligible protein groups : {len(proteins_all)}")
    counts = Counter(species_of[p] for p in proteins_all)
    for species, n in counts.most_common():
        print(f"    {species:<14} {n}")
    print()

    audit = audit_species(eligible, species_of)
    print("low-mode audit (sususpected low mode = log2 <= "
          f"{audit['low_mode_valley_log2'][0]})")
    for species, entry in audit["per_species"].items():
        serum = entry.get("serum_only", {})
        print(f"  {species}  n={entry['n']}")
        if serum:
            print(f"      serum-only : {serum['n_cells']} cells, "
                  f"low-mode {serum['low_mode_fraction']:.1%}, mean {serum['mean']}")
        digested = entry.get("digested_only", {})
        if digested:
            print(f"      digested   : {digested['n_cells']} cells, "
                  f"low-mode {digested['low_mode_fraction']:.1%}, mean {digested['mean']}")
    print()
    for species, detail in audit["serum_only_by_species"].items():
        print(f"  {species} per-protein serum-only low-mode fraction:")
        print(f"      mean {detail['mean_low_mode_fraction_per_protein']:.1%}, "
              f"median {detail['median_low_mode_fraction_per_protein']:.1%}")
        print(f"      proteins fully in the low mode : {detail['n_proteins_fully_in_low_mode']}"
              f" / {detail['n_proteins']}")
        print(f"      proteins clear of the low mode : {detail['n_proteins_clear_of_low_mode']}"
              f" / {detail['n_proteins']}")
    print()
    print("  provenance caution:")
    print(f"    {audit['provenance_caution']}")
    print()

    (OUT / "stage1d_species_audit.json").write_text(
        json.dumps(audit, indent=1, ensure_ascii=False), encoding="utf-8")
    if args.audit_only:
        print("--audit-only: diagnostic not run.")
        return 0

    # --- frozen diagnostic: bovine-only subset --------------------------
    edges, edge_stats = load_similarity_edges(THRESHOLD)
    all_pairs = load_all_pair_alignments()
    from psbinder.homology_firewall import assign_folds_by_component, verify_firewall

    results: dict = {"audit": audit}

    for subset_name, subset in (
        ("mixed_species_reference", proteins_all),
        ("bovine_only", [p for p in proteins_all if species_of[p] == "Bos taurus"]),
    ):
        print("=" * 76)
        print(f"subset: {subset_name}   n={len(subset)}")
        print("=" * 76)

        # Own components and own folds: the subset's homology structure is not the full
        # set's with rows deleted, which would leave folds that no longer satisfy the
        # firewall. Components are rebuilt from exact alignments within the subset.
        subset_set = set(subset)
        subset_edges = [(a, b) for a, b in edges if a in subset_set and b in subset_set]
        components = components_from_edges(subset, subset_edges)

        fold_assignments = {str(seed): assign_folds_by_component(components, folds=FOLDS, seed=seed)
                            for seed in PARTITION_SEEDS}
        primary_seed = str(PARTITION_SEEDS[0])
        fold_of = fold_assignments[primary_seed]
        fold_sizes = dict(Counter(fold_of.values()))
        spanning = verify_no_fold_spans_a_component(fold_of, components)

        # Re-verify the firewall on this subset's own partition, using the recorded exact
        # alignments filtered to the subset.
        subset_set_for_pairs = set(subset)
        within_pairs = [pair for pair in all_pairs
                        if pair.query in subset_set_for_pairs and pair.target in subset_set_for_pairs]
        firewall_check = verify_firewall(within_pairs, fold_of, THRESHOLD)

        print(f"  components        : {len(set(components.values()))} "
              f"(sizes {dict(sorted(Counter(Counter(components.values()).values()).items()))})")
        print(f"  folds             : {fold_sizes}")
        print(f"  components spanning a fold : {len(spanning)}")
        print(f"  max cross-fold S_short     : {firewall_check['max_cross_fold_s_short']}")

        load_contrast = stage1_run.load_contrast
        load_embeddings = stage1_run.load_embeddings
        evaluate_contrast = stage1_run.evaluate_contrast
        summarise = stage1_run.summarise
        matrix_by_protein = load_embeddings(subset, eligible)
        matrix = np.asarray([matrix_by_protein[p] for p in subset], dtype=np.float64)
        targets_map = load_contrast("delta_plus_amine")

        payload = evaluate_contrast("delta_plus_amine", targets_map, subset, matrix, fold_of,
                                    folds=FOLDS, alpha=ALPHA, n_permutations=N_PERMUTATIONS,
                                    permutation_seed=PERMUTATION_SEED)
        summary = summarise("delta_plus_amine", payload["fold_payloads"], fold_sizes, ALPHA,
                            N_PERMUTATIONS, PERMUTATION_SEED)

        repeats = {}
        for seed in PARTITION_SEEDS[1:]:
            alternative = evaluate_contrast("delta_plus_amine", targets_map, subset, matrix,
                                            fold_assignments[str(seed)], folds=FOLDS,
                                            alpha=ALPHA, n_permutations=0, permutation_seed=0)
            alt = summarise("delta_plus_amine", alternative["fold_payloads"],
                            dict(Counter(fold_assignments[str(seed)].values())), ALPHA, 0, 0)
            repeats[str(seed)] = {"aggregate": alt["predeclared_weighted_aggregate"],
                                  "per_fold_rho": alt["per_fold_rho"],
                                  "positive_folds": alt["direction_stability"]["positive_folds"]}
        summary["repeat_partition_stability"] = repeats
        aggregates = [summary["predeclared_weighted_aggregate"]] + [
            r["aggregate"] for r in repeats.values() if r["aggregate"] is not None]
        summary["aggregate_across_partitions"] = {
            "values": aggregates,
            "all_same_sign": bool(aggregates) and (all(v > 0 for v in aggregates)
                                                   or all(v < 0 for v in aggregates)),
        }
        summary["subset"] = subset_name
        summary["n_proteins"] = len(subset)
        summary["n_components"] = len(set(components.values()))
        summary["fold_sizes"] = {str(k): v for k, v in sorted(fold_sizes.items())}
        summary["max_cross_fold_s_short"] = firewall_check["max_cross_fold_s_short"]
        summary["embedding_fingerprint"] = hashlib.sha256(
            np.ascontiguousarray(matrix).tobytes()).hexdigest()[:24]
        results[subset_name] = summary

        # Species-only diagnostic baseline, on the full mixed-species set only: inside the
        # bovine-only subset the indicator is constant and carries nothing by construction.
        if subset_name == "mixed_species_reference":
            targets = np.asarray([targets_map[p] for p in subset], dtype=float)
            fold_index = np.asarray([fold_of[p] for p in subset], dtype=int)
            porcine = np.asarray([1.0 if species_of[p] == "Sus scrofa" else 0.0
                                  for p in subset], dtype=float)
            baseline = species_only_baseline(targets, fold_index, porcine)
            results["species_only_baseline"] = baseline
            print(f"  species-only baseline aggregate : {baseline['aggregate']}")

        print(f"  per-fold rho      : "
              f"{[None if v is None else round(v,4) for v in summary['per_fold_rho']]}")
        print(f"  aggregate         : {summary['predeclared_weighted_aggregate']}")
        print(f"  null 95th         : {summary['permutation_null']['percentile_95']}")
        print(f"  empirical p       : {summary['permutation_null']['empirical_p_ge']}")
        print(f"  across partitions : "
              f"{[round(v,4) for v in summary['aggregate_across_partitions']['values']]}")
        print()

    payload = {
        "stage": "MORINGA-STAGE1D-SPECIES-SHORTCUT-DIAGNOSTIC",
        "purpose": "distinguish H_A (protein-specific surface response) from H_B (species shortcut)",
        "protocol_unchanged": {
            "esm_checkpoint": "facebook/esm2_t12_35M_UR50D",
            "head": "ridge, closed form",
            "alpha": ALPHA,
            "contrast": "delta_plus_amine, definition unchanged",
            "homology_threshold": THRESHOLD,
            "metric": "within-fold Spearman rho, test-size-weighted aggregate",
            "permutation": f"{N_PERMUTATIONS} draws, seed {PERMUTATION_SEED}",
            "partition_seeds": PARTITION_SEEDS,
        },
        "results": results,
        "elapsed_seconds": round(time.time() - started, 1),
    }
    out = OUT / "stage1d_results.json"
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

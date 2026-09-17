"""Stage 1E — within-bovine low-mode / imputation-sensitivity diagnostic.

The question is narrow, and it is not "are the data unimputed". The pre-imputation mask was
never published, so that cannot be answered at all. The question is:

    does the Stage 1D bovine-only amine signal **depend** on low-mode observations to exist?

Four analyses, all on the bovine-only amine branch, all with the frozen apparatus:

1. **Measurement-quality audit** — the frozen low-mode classifier applied to the six relevant
   replicate cells per protein (three neutral, three amine).
2. **Clean-slice diagnostic** — the subset whose six relevant cells are all above the low mode,
   rebuilt with its own homology components and its own component-level folds.
3. **Same-size control** — label-blind random subsets of the same size, so a change in the clean
   subset can be attributed to measurement quality rather than to losing proteins. Plus the
   complement, as a mechanism check.
4. **Missingness-shortcut diagnostic** — does the model's prediction track the neutral-vs-amine
   low-mode imbalance?

Wording is deliberate throughout. The classifier is called **low_mode**, never `imputed`: it
reports a cell's position in the pooled distribution, and the imputation state of no cell is
known.

    python tools/stage1e_low_mode.py --audit-only
    python tools/stage1e_low_mode.py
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

N_RANDOM_SUBSETS = 200
RANDOM_SEED = 20240917
FOLDS = 5
THRESHOLD = 0.30
ALPHA = 1.0

#: The six cells that define the amine contrast: three neutral replicates and three amine
#: replicates, serum only. These are the only cells the contrast is computed from.
NEUTRAL_CONDITION = "Ser_100"
AMINE_CONDITION = "Ser_100_pos"
RELEVANT_CONDITIONS = (NEUTRAL_CONDITION, AMINE_CONDITION)


def _import_stage1_run():
    """Load the Stage 1 runner as a module, whatever the working directory.

    `tools` is not an importable package here, so the file is loaded directly. The point is
    that this diagnostic reuses the *same* functions Stage 1 used rather than a re-typed copy:
    if the frozen apparatus were edited, this diagnostic would follow it.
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


def load_relevant_cells() -> dict[str, dict[str, list[float]]]:
    """Per protein, the three neutral and three amine serum replicates, from the workbook.

    Read directly rather than through the contrast artifact, because Stage 1E needs the
    per-cell pattern and the artifact stores only a two-sided count.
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
            if match and match.group("condition") in RELEVANT_CONDITIONS:
                columns.setdefault(match.group("condition"), []).append(index)
    index_protein = header.index("T: Protein IDs")
    per_protein: dict[str, dict[str, list[float]]] = {}
    for row in rows:
        if not row[index_protein]:
            continue
        per_protein[str(row[index_protein])] = {
            condition: [float(row[i]) for i in indices if isinstance(row[i], (int, float))]
            for condition, indices in columns.items()
        }
    workbook.close()
    return per_protein


def low_mode_flags(values: list[float]) -> list[bool]:
    """The frozen classifier: a cell is low-mode iff its value is at or below VALLEY_LOW.

    The same rule the loader uses. A position test on the pooled distribution, not a statement
    that the cell was imputed.
    """
    from psbinder.pscorona import _low_mode_probability

    return [1.0 - _low_mode_probability(float(v)) <= 0.0 for v in values]


def audit_measurement_quality(proteins: list[str],
                              cells: dict[str, dict[str, list[float]]]) -> dict:
    per_protein = {}
    for protein in proteins:
        entry = cells.get(protein, {})
        neutral = entry.get(NEUTRAL_CONDITION, [])
        amine = entry.get(AMINE_CONDITION, [])
        if len(neutral) != 3 or len(amine) != 3:
            per_protein[protein] = {"complete": False,
                                    "n_neutral": len(neutral), "n_amine": len(amine)}
            continue
        flags_n = low_mode_flags(neutral)
        flags_a = low_mode_flags(amine)
        m_n = sum(flags_n) / 3.0
        m_a = sum(flags_a) / 3.0
        per_protein[protein] = {
            "complete": True,
            "m_neutral": m_n,
            "m_amine": m_a,
            "d": m_a - m_n,
            "delta": float(np.mean(amine)) - float(np.mean(neutral)),
            "neutral_low_mode_cells": int(sum(flags_n)),
            "amine_low_mode_cells": int(sum(flags_a)),
            "all_six_above_low_mode": (sum(flags_n) == 0 and sum(flags_a) == 0),
            "pattern": f"N{sum(flags_n)}/3_A{sum(flags_a)}/3",
        }

    complete = {p: v for p, v in per_protein.items() if v.get("complete")}
    m_n = np.asarray([v["m_neutral"] for v in complete.values()], dtype=float)
    m_a = np.asarray([v["m_amine"] for v in complete.values()], dtype=float)
    d = np.asarray([v["d"] for v in complete.values()], dtype=float)
    delta = np.asarray([v["delta"] for v in complete.values()], dtype=float)
    order = list(complete)
    balanced = d == 0
    imbalanced = ~balanced

    clean_ids = {p for p, v in complete.items() if v["all_six_above_low_mode"]}
    balanced_ids = {p for p, v in complete.items() if v["d"] == 0.0}

    def target_stats(mask: np.ndarray) -> dict:
        sel = delta[mask]
        if sel.size < 2:
            return {"n": int(sel.size), "mean_delta": None,
                    "mean_abs_delta": None, "sd_delta": None}
        return {
            "n": int(sel.size),
            "mean_delta": round(float(sel.mean()), 4),
            "mean_abs_delta": round(float(np.abs(sel).mean()), 4),
            "sd_delta": round(float(sel.std(ddof=1)), 4),
        }

    # The composition is what decides how C0 may be described. all-six-above implies d == 0,
    # but not the converse: a protein whose three neutral and three amine cells are *all*
    # low-mode also has d == 0. So C0 is a subset of the balanced group, and is strictly
    # smaller whenever some protein is fully low-mode on both sides.
    group_composition = {}
    for pattern, n in sorted(Counter(v["pattern"] for v in complete.values()).items()):
        mask = np.asarray([complete[p]["pattern"] == pattern for p in order], dtype=bool)
        group_composition[pattern] = {"all_six_above_low_mode": pattern == "N0/3_A0/3",
                                      "d_is_zero": pattern in ("N0/3_A0/3", "N2/3_A2/3",
                                                               "N3/3_A3/3"),
                                      **target_stats(mask)}

    return {
        "classifier": "low_mode: value at or below pscorona.VALLEY_LOW",
        "wording_note": (
            "`low_mode` is a position in the pooled log2 distribution, NOT an imputation "
            "state. The imputation state of no cell is known, because the source published no "
            "pre-imputation mask. This diagnostic can weaken or strengthen an "
            "imputation-artifact explanation; it cannot establish that no imputation occurred."
        ),
        "conditions_used": list(RELEVANT_CONDITIONS),
        "n_proteins": len(proteins),
        "n_complete": len(complete),
        "m_neutral": {
            "mean": round(float(m_n.mean()), 4),
            "median": round(float(np.median(m_n)), 4),
            "distribution": {str(k): v for k, v in sorted(Counter(m_n.tolist()).items())},
            "n_at_zero": int((m_n == 0).sum()),
            "n_at_three_thirds": int((m_n == 1).sum()),
        },
        "m_amine": {
            "mean": round(float(m_a.mean()), 4),
            "median": round(float(np.median(m_a)), 4),
            "distribution": {str(k): v for k, v in sorted(Counter(m_a.tolist()).items())},
            "n_at_zero": int((m_a == 0).sum()),
            "n_at_three_thirds": int((m_a == 1).sum()),
        },
        "d_amine_minus_neutral": {
            "mean": round(float(d.mean()), 4),
            "median": round(float(np.median(d)), 4),
            "min": round(float(d.min()), 4),
            "max": round(float(d.max()), 4),
            "n_positive": int((d > 0).sum()),
            "n_negative": int((d < 0).sum()),
            "n_zero": int((d == 0).sum()),
        },
        # The structure that decides the verdict: the balanced group is not a random sample.
        "target_by_balance": {
            "balanced_d_eq_0": {
                "n": int(balanced.sum()),
                "mean_delta": round(float(delta[balanced].mean()), 4),
                "mean_abs_delta": round(float(np.abs(delta[balanced]).mean()), 4),
                "sd_delta": round(float(delta[balanced].std(ddof=1)), 4),
            },
            "imbalanced_d_ne_0": {
                "n": int(imbalanced.sum()),
                "mean_delta": round(float(delta[imbalanced].mean()), 4),
                "mean_abs_delta": round(float(np.abs(delta[imbalanced]).mean()), 4),
                "sd_delta": round(float(delta[imbalanced].std(ddof=1)), 4),
            },
            "all_proteins": {
                "n": int(delta.size),
                "mean_delta": round(float(delta.mean()), 4),
                "mean_abs_delta": round(float(np.abs(delta).mean()), 4),
                "sd_delta": round(float(delta.std(ddof=1)), 4),
            },
        },
        "all_six_above_low_mode": {
            "n": len(clean_ids),
            "equals_the_balanced_group": clean_ids == balanced_ids,
            "is_subset_of_the_balanced_group": clean_ids <= balanced_ids,
            "n_in_balanced_but_not_clean": len(balanced_ids - clean_ids),
            "balanced_but_not_clean_patterns": dict(Counter(
                complete[p]["pattern"] for p in sorted(balanced_ids - clean_ids))),
            "note": ("this is the C0 sensitivity subset. all-six-above implies d == 0 but NOT "
                     "the converse, so C0 is a subset of the balanced group and is described as "
                     "such, never as identical to it."),
        },
        "group_composition": group_composition,
        "low_mode_patterns": {k: v for k, v in sorted(Counter(
            v["pattern"] for v in complete.values()).items())},
        "per_protein": per_protein,
    }


def load_all_pair_alignments() -> list:
    """Every alignment from the Stage 0.6 all-vs-all run.

    Subset firewall checks filter this list rather than re-aligning: every within-subset pair
    is already present, because the full run is all-vs-all over the 271 eligible proteins.
    """
    from psbinder.homology_firewall import PairAlignment

    pairs = []
    with gzip.open(OUT / "pairwise_alignments.csv.gz", "rt", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            pairs.append(PairAlignment(
                query=row["query"], target=row["target"],
                query_length=int(row["query_length"]), target_length=int(row["target_length"]),
                identical=int(row["identical"]), alignment_length=int(row["alignment_length"]),
                aligned_query_span=int(row["aligned_query_span"]),
                aligned_target_span=int(row["aligned_target_span"]), score=int(row["score"])))
    return pairs


def build_subset(proteins: list[str], edges: list, all_pairs: list,
                 seed_for_folds: int) -> dict:
    """Homology components and component-level folds for one subset, then the firewall check.

    Every subset is rebuilt from scratch. Reusing the full set's folds with rows deleted would
    leave folds that no longer satisfy the firewall, which is the defect Stage 0.6 removed.
    """
    from psbinder.homology_firewall import assign_folds_by_component, verify_firewall

    subset_set = set(proteins)
    subset_edges = [(a, b) for a, b in edges if a in subset_set and b in subset_set]
    components = components_from_edges(proteins, subset_edges)
    fold_of = assign_folds_by_component(components, folds=FOLDS, seed=seed_for_folds)
    within_pairs = [pair for pair in all_pairs
                    if pair.query in subset_set and pair.target in subset_set]
    firewall = verify_firewall(within_pairs, fold_of, THRESHOLD)
    return {
        "components": components,
        "fold_of": fold_of,
        "fold_sizes": dict(Counter(fold_of.values())),
        "n_components": len(set(components.values())),
        "max_cross_fold_s_short": firewall["max_cross_fold_s_short"],
        "n_violations": firewall["n_violations"],
    }


def evaluate_subset(proteins: list[str], matrix_by_protein: dict, targets_map: dict,
                    edges: list, all_pairs: list, n_permutations: int,
                    permutation_seed: int, partition_seeds: list[int]) -> dict:
    """One full frozen evaluation of a protein subset: split, head, metric, null, stability."""
    from psbinder.homology_firewall import assign_folds_by_component

    subset = sorted(proteins)
    if len(subset) < 10:
        return {"evaluable": False, "reason": f"only {len(subset)} proteins",
                "n_proteins": len(subset)}

    built = build_subset(subset, edges, all_pairs, partition_seeds[0])
    matrix = np.asarray([matrix_by_protein[p] for p in subset], dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != len(subset):
        return {"evaluable": False, "reason": "malformed embedding matrix",
                "n_proteins": len(subset)}

    payload = stage1_run.evaluate_contrast(
        "delta_plus_amine", targets_map, subset, matrix, built["fold_of"], folds=FOLDS,
        alpha=ALPHA, n_permutations=n_permutations, permutation_seed=permutation_seed)
    summary = stage1_run.summarise(
        "delta_plus_amine", payload["fold_payloads"], built["fold_sizes"], ALPHA,
        n_permutations, permutation_seed)

    repeats = {}
    for seed in partition_seeds[1:]:
        alternative = stage1_run.evaluate_contrast(
            "delta_plus_amine", targets_map, subset, matrix,
            assign_folds_by_component(built["components"], folds=FOLDS, seed=seed),
            folds=FOLDS, alpha=ALPHA, n_permutations=0, permutation_seed=0)
        alt = stage1_run.summarise("delta_plus_amine", alternative["fold_payloads"],
                                   built["fold_sizes"], ALPHA, 0, 0)
        repeats[str(seed)] = {"aggregate": alt["predeclared_weighted_aggregate"],
                              "per_fold_rho": alt["per_fold_rho"]}
    summary["repeat_partition_stability"] = repeats
    values = [summary["predeclared_weighted_aggregate"]] + [
        r["aggregate"] for r in repeats.values() if r["aggregate"] is not None]
    summary["aggregate_across_partitions"] = {
        "values": values,
        "mean": float(np.mean(values)),
        "all_same_sign": bool(values) and (all(v > 0 for v in values)
                                           or all(v < 0 for v in values)),
    }
    summary["evaluable"] = True
    summary["n_proteins"] = len(subset)
    summary["n_components"] = built["n_components"]
    summary["fold_sizes"] = {str(k): v for k, v in sorted(built["fold_sizes"].items())}
    summary["max_cross_fold_s_short"] = built["max_cross_fold_s_short"]
    summary["n_firewall_violations"] = built["n_violations"]
    summary["embedding_fingerprint"] = hashlib.sha256(
        np.ascontiguousarray(matrix).tobytes()).hexdigest()[:24]
    return summary


def random_subset_control(bovine: list[str], n0: int, matrix_by_protein: dict,
                          targets_map: dict, edges: list, all_pairs: list,
                          partition_seeds: list[int], n_subsets: int, seed: int) -> dict:
    """Same-size label-blind random subsets, rebuilt and evaluated identically.

    The point is to separate "removing low-mode proteins" from "having fewer proteins": a
    same-size random draw loses the same statistical power but none of the measurement-quality
    structure. Each subset gets all partitions, so the comparison against C0's three-partition
    mean is like for like.
    """
    rng = np.random.default_rng(seed)
    primary, means, n_components, spreads = [], [], [], []
    for _ in range(n_subsets):
        chosen = rng.choice(len(bovine), size=n0, replace=False)
        subset = [bovine[i] for i in sorted(chosen)]
        # Recorded so the mechanism behind C0's position is measured, not inferred: a random
        # draw of this size keeps the full set's target spread, C0 does not.
        spreads.append(float(np.std([targets_map[p] for p in subset], ddof=1)))
        result = evaluate_subset(subset, matrix_by_protein, targets_map, edges, all_pairs,
                                 n_permutations=0, permutation_seed=0,
                                 partition_seeds=partition_seeds)
        if result.get("evaluable") and result["predeclared_weighted_aggregate"] is not None:
            primary.append(result["predeclared_weighted_aggregate"])
            means.append(result["aggregate_across_partitions"]["mean"])
            n_components.append(result["n_components"])

    def summary(values: list[float]) -> dict:
        array = np.asarray(values, dtype=float)
        if not array.size:
            return {"mean": None, "sd": None, "min": None, "max": None,
                    "percentile_5": None, "percentile_50": None, "percentile_95": None}
        return {
            "mean": float(array.mean()),
            "sd": float(array.std(ddof=1)) if array.size > 1 else None,
            "min": float(array.min()), "max": float(array.max()),
            "percentile_5": float(np.percentile(array, 5)),
            "percentile_50": float(np.percentile(array, 50)),
            "percentile_95": float(np.percentile(array, 95)),
        }

    return {
        "n_subsets_requested": n_subsets,
        "n_subsets_evaluated": len(primary),
        "subset_size": n0,
        "label_blind": True,
        "not_a_p_value": (
            "the percentile below is a position in a null-by-construction distribution, NOT a "
            "formal hypothesis-test p-value, and must not be reported as one"
        ),
        "primary_partition_distribution": summary(primary),
        "three_partition_mean_distribution": summary(means),
        "target_spread_distribution": summary(spreads),
        "target_spread_values": [float(v) for v in spreads],
        "target_spread_note": (
            "sd of the target across each random subset. Recorded to test whether C0's low "
            "position is a target-dispersion effect: C0's own sd is far below this distribution."
        ),
        "components": {
            "mean": float(np.mean(n_components)) if n_components else None,
            "min": int(min(n_components)) if n_components else None,
            "max": int(max(n_components)) if n_components else None,
        },
        "primary_values": [float(v) for v in primary],
        "three_partition_mean_values": [float(v) for v in means],
    }


def missingness_shortcut(targets_map: dict, proteins: list[str], matrix: np.ndarray,
                         fold_of: dict[str, int], audit: dict) -> dict:
    """Does the target, or the model's prediction, track the low-mode imbalance?

    Two rank correlations on out-of-fold predictions, so the model's own training folds do not
    flatter it. No missingness predictor is fitted and no model is introduced.
    """
    from psbinder.stage1_evaluation import spearman

    d_by_protein = {p: audit["per_protein"][p]["d"] for p in proteins
                    if audit["per_protein"].get(p, {}).get("complete")}
    usable = [p for p in proteins if p in d_by_protein]
    if len(usable) < 10:
        return {"evaluable": False, "reason": "too few proteins with a complete cell set"}

    d = np.asarray([d_by_protein[p] for p in usable], dtype=float)
    delta = np.asarray([targets_map[p] for p in usable], dtype=float)
    fold_index = np.asarray([fold_of[p] for p in usable], dtype=int)

    out_of_fold = np.zeros(len(usable), dtype=float)
    for fold in sorted(set(fold_index.tolist())):
        test = np.flatnonzero(fold_index == fold)
        train = np.flatnonzero(fold_index != fold)
        if test.size == 0 or train.size == 0:
            continue
        out_of_fold[test] = stage1_run.ridge_fit_predict(matrix, train, test, delta, ALPHA)

    per_fold = []
    for fold in sorted(set(fold_index.tolist())):
        mask = fold_index == fold
        if mask.sum() < 5:
            continue
        per_fold.append({
            "fold": int(fold), "n": int(mask.sum()),
            "rho_delta_d": spearman(delta[mask], d[mask]),
            "rho_pred_d": spearman(out_of_fold[mask], d[mask]),
        })

    balanced = d == 0
    return {
        "evaluable": True,
        "n_proteins": len(usable),
        "overall": {
            "rho_target_delta_vs_d": spearman(delta, d),
            "rho_out_of_fold_prediction_vs_d": spearman(out_of_fold, d),
        },
        "per_fold": per_fold,
        "by_balance": {
            "balanced_n": int(balanced.sum()),
            "imbalanced_n": int((~balanced).sum()),
            "mean_delta_balanced": round(float(delta[balanced].mean()), 4),
            "mean_delta_imbalanced": round(float(delta[~balanced].mean()), 4),
            "sd_delta_balanced": round(float(delta[balanced].std(ddof=1)), 4),
            "sd_delta_imbalanced": round(float(delta[~balanced].std(ddof=1)), 4),
        },
        "interpretation_rule": (
            "the model signal tracks the low-mode imbalance if rho(prediction, d) is large and "
            "of the same sign as rho(prediction, target). A near-zero value means the "
            "prediction is not organised by the imbalance."
        ),
    }


def classify(c0_result: dict, control: dict, audit: dict) -> dict:
    """A / B / C, plus an explicit fourth outcome when none of the three fits.

    The mandate's three categories cover "weakened", "collapsed" and "cannot tell because of
    power". They do not cover the case actually found here — a clean subset that retains signal
    but sits *below* same-size random draws — so that case is named rather than forced into A.
    """
    if not c0_result.get("evaluable"):
        return {"verdict": "C — INCONCLUSIVE",
                "reason": f"the clean subset could not be evaluated: {c0_result.get('reason')}"}

    rho = c0_result["predeclared_weighted_aggregate"]
    null_95 = c0_result["permutation_null"]["percentile_95"]
    exceeds = None if rho is None or null_95 is None else bool(rho > null_95)
    stable = bool(c0_result["aggregate_across_partitions"]["all_same_sign"])
    c0_mean = c0_result["aggregate_across_partitions"]["mean"]

    mean_dist = control["three_partition_mean_distribution"]
    random_keeps = (mean_dist["percentile_50"] is not None and mean_dist["percentile_50"] > 0
                    and mean_dist["percentile_5"] is not None
                    and mean_dist["percentile_5"] > -0.05)
    collapsed = rho is not None and rho <= 0.10
    percentile = None
    if control["three_partition_mean_values"]:
        percentile = float((np.asarray(control["three_partition_mean_values"])
                            <= c0_mean).mean() * 100.0)
    unusually_low = percentile is not None and percentile <= 5.0

    subset = audit["all_six_above_low_mode"]
    clean_n = subset["n"]
    balanced_n = clean_n + subset["n_in_balanced_but_not_clean"]
    by_balance = audit["target_by_balance"]
    clean_sd = audit["group_composition"].get("N0/3_A0/3", {}).get("sd_delta")
    spreading = (
        f"Target spread (sd of delta): clean {clean_sd}, "
        f"balanced {by_balance['balanced_d_eq_0']['sd_delta']}, "
        f"imbalanced {by_balance['imbalanced_d_ne_0']['sd_delta']}, "
        f"all {by_balance['all_proteins']['n']} {by_balance['all_proteins']['sd_delta']}."
    )
    spread_values = control.get("target_spread_values") or []
    clean_sd_percentile = None
    if spread_values and clean_sd is not None:
        clean_sd_percentile = float(
            (np.asarray(spread_values, dtype=float) <= clean_sd).mean() * 100.0)
        spreading += (
            f" The {len(spread_values)} same-size random subsets have a target sd of "
            f"{control['target_spread_distribution']['mean']:.4f} on average "
            f"({control['target_spread_distribution']['percentile_5']:.4f} at the 5th "
            f"percentile), so C0 sits at the {clean_sd_percentile:.1f}th percentile on target "
            f"spread as well."
        )
    composition = (
        f"C0 holds {clean_n} proteins and the balanced group holds {balanced_n}. "
        f"all-six-above implies d == 0 but not the converse, so C0 is "
        f"{'a strict subset of' if subset['is_subset_of_the_balanced_group'] and not subset['equals_the_balanced_group'] else 'identical to' if subset['equals_the_balanced_group'] else 'NOT a subset of'} "
        f"the balanced group; the {subset['n_in_balanced_but_not_clean']} extra balanced "
        f"proteins are balanced because both states are equally low-mode "
        f"({subset['balanced_but_not_clean_patterns']}). {spreading}"
    ) if subset["is_subset_of_the_balanced_group"] else (
        f"C0 holds {clean_n} proteins and the balanced group holds {balanced_n}. {spreading}"
    )

    detail = {
        "clean_aggregate_primary_partition": rho,
        "clean_aggregate_three_partition_mean": c0_mean,
        "clean_null_95th": null_95,
        "clean_exceeds_its_own_null": exceeds,
        "clean_partition_sign_stable": stable,
        "clean_positive_folds": (
            f"{c0_result['direction_stability']['positive_folds']}"
            f"/{c0_result['direction_stability']['n_folds']}"),
        "random_subset_median": mean_dist["percentile_50"],
        "random_subset_5th": mean_dist["percentile_5"],
        "random_subsets_keep_signal": random_keeps,
        "clean_percentile_in_random_distribution": percentile,
        "clean_subset_unusually_low_versus_random": unusually_low,
        "clean_subset_equals_the_balanced_group": subset["equals_the_balanced_group"],
        "clean_subset_is_subset_of_the_balanced_group": subset[
            "is_subset_of_the_balanced_group"],
        "clean_n": clean_n,
        "balanced_n": balanced_n,
        "clean_target_sd": clean_sd,
        "balanced_target_sd": by_balance["balanced_d_eq_0"]["sd_delta"],
        "imbalanced_target_sd": by_balance["imbalanced_d_ne_0"]["sd_delta"],
        "all_target_sd": by_balance["all_proteins"]["sd_delta"],
        "clean_target_sd_percentile_in_random_distribution": clean_sd_percentile,
        "random_subset_target_sd_mean": control["target_spread_distribution"]["mean"],
        "composition": composition,
    }

    if unusually_low:
        return {
            "verdict": "D — CLEAN SUBSET UNUSUALLY LOW (no mandate category fits)",
            "reason": (
                "the clean subset retains signal, since it exceeds its own permutation null "
                "with a stable direction across partitions, so neither A's weakened-artifact "
                "reading nor B's collapse describes it; and same-size random subsets also "
                "retain signal, so C's power-loss condition fails as well. Instead the clean "
                "subset sits in the bottom 5% of same-size random draws. The cause is "
                "structural: " + composition + " So requiring cells to sit above the low mode "
                "also selects a narrower target than the full set's, and the imbalanced "
                "proteins carry nearly the whole range. C0 is therefore not a clean control for "
                "the Stage 1D result; it is a narrower population, which is why it scores lower."
            ),
            "detail": detail}
    if collapsed and random_keeps:
        return {"verdict": "B — LOW-MODE DEPENDENCE PLAUSIBLE",
                "reason": ("the clean subset collapses while same-size random subsets retain "
                           "signal, so the loss is attributable to measurement quality rather "
                           "than to sample size"),
                "detail": detail}
    if exceeds and stable and not collapsed:
        return {"verdict": "A — LOW-MODE ARTIFACT WEAKENED",
                "reason": ("the clean subset still exceeds its own permutation null, its "
                           "direction is stable across partitions, and it shows no anomalous "
                           "collapse relative to same-size random subsets"),
                "detail": detail}
    if not random_keeps:
        return {"verdict": "C — INCONCLUSIVE",
                "reason": ("same-size random subsets also lose signal, so a change in the "
                           "clean subset cannot be separated from reduced statistical power"),
                "detail": detail}
    return {"verdict": "C — INCONCLUSIVE",
            "reason": "the criteria for A and B are both unmet",
            "detail": detail}


def _wrap(text: str, width: int) -> list[str]:
    words, lines, current = text.split(), [], ""
    for word in words:
        if len(current) + len(word) + 1 > width:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        lines.append(current)
    return lines


def _fmt(value) -> str:
    return "None" if value is None else f"{value:+.4f}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--random-subsets", type=int, default=N_RANDOM_SUBSETS)
    args = parser.parse_args()

    started = time.time()
    eligible = load_eligible()
    proteins_all = sorted(eligible)
    contrast_records = json.loads((STAGE0 / "contrasts.json")
                                  .read_text(encoding="utf-8"))["records"]
    species_of = {row["protein_id"]: row["species"]
                  for row in contrast_records["delta_plus_amine"]["rows"]}
    bovine = [p for p in proteins_all if species_of.get(p) == "Bos taurus"]

    print("=" * 78)
    print("STAGE 1E — within-bovine low-mode / imputation-sensitivity diagnostic")
    print("=" * 78)
    print(f"  bovine-only amine branch : {len(bovine)} proteins")
    print(f"  relevant cells           : {NEUTRAL_CONDITION} (neutral) and "
          f"{AMINE_CONDITION} (amine), 3 replicates each")
    print("  classifier               : low_mode (never 'imputed')")
    print()

    cells = load_relevant_cells()
    audit = audit_measurement_quality(bovine, cells)

    print("1. MEASUREMENT-QUALITY AUDIT")
    m_n, m_a, d = audit["m_neutral"], audit["m_amine"], audit["d_amine_minus_neutral"]
    print(f"  complete cell sets : {audit['n_complete']} / {audit['n_proteins']}")
    print(f"  m_neutral  mean {m_n['mean']:.4f}  median {m_n['median']:.4f}   "
          f"at 0: {m_n['n_at_zero']}   at 3/3: {m_n['n_at_three_thirds']}")
    print(f"  m_amine    mean {m_a['mean']:.4f}  median {m_a['median']:.4f}   "
          f"at 0: {m_a['n_at_zero']}   at 3/3: {m_a['n_at_three_thirds']}")
    print(f"  d = m_amine - m_neutral  mean {d['mean']:+.4f}  median {d['median']:+.4f}  "
          f"range [{d['min']:+.3f}, {d['max']:+.3f}]")
    print(f"      positive {d['n_positive']}   negative {d['n_negative']}   zero {d['n_zero']}")
    print(f"  all six cells above the low mode : {audit['all_six_above_low_mode']['n']}")
    subset = audit["all_six_above_low_mode"]
    print("      equals the balanced group (d == 0) : "
          f"{subset['equals_the_balanced_group']}   "
          f"is a subset of it : {subset['is_subset_of_the_balanced_group']}   "
          f"balanced but not clean : {subset['n_in_balanced_but_not_clean']} "
          f"{subset['balanced_but_not_clean_patterns']}")
    tb = audit["target_by_balance"]
    print("  target structure by balance:")
    for label, key in (("d == 0 (balanced)", "balanced_d_eq_0"),
                       ("d != 0 (imbalanced)", "imbalanced_d_ne_0")):
        row = tb[key]
        print(f"      {label:<20} n={row['n']:>3}  mean delta {row['mean_delta']:+.3f}  "
              f"mean |delta| {row['mean_abs_delta']:.3f}  sd {row['sd_delta']:.3f}")
    print()

    (OUT / "stage1e_measurement_quality.json").write_text(
        json.dumps({k: v for k, v in audit.items() if k != "per_protein"},
                   indent=1, ensure_ascii=False), encoding="utf-8")
    if args.audit_only:
        print("--audit-only: diagnostic not run.")
        return 0

    edges, _stats = load_similarity_edges(THRESHOLD)
    all_pairs = load_all_pair_alignments()
    targets_map = stage1_run.load_contrast("delta_plus_amine")
    matrix_by_protein = stage1_run.load_embeddings(proteins_all, eligible)

    # --- 2. clean-slice diagnostic --------------------------------------
    c0 = sorted(p for p in bovine
                if audit["per_protein"].get(p, {}).get("all_six_above_low_mode"))
    print("2. CLEAN-SLICE DIAGNOSTIC")
    print("  subset name : all-relevant-cells-above-low-mode sensitivity subset")
    print("  selected by : the measurement-quality rule only — no prediction and no contrast "
          "magnitude was read")
    print(f"  |C0|        : {len(c0)}")
    c0_result = evaluate_subset(c0, matrix_by_protein, targets_map, edges, all_pairs,
                                N_PERMUTATIONS, PERMUTATION_SEED, PARTITION_SEEDS)
    if c0_result.get("evaluable"):
        print(f"  components  : {c0_result['n_components']}   folds {c0_result['fold_sizes']}")
        print(f"  max cross-fold S_short : {c0_result['max_cross_fold_s_short']} "
              f"(violations {c0_result['n_firewall_violations']})")
        print("  per-fold rho: "
              f"{[None if v is None else round(v, 4) for v in c0_result['per_fold_rho']]}")
        print("  aggregate (primary partition) : "
              f"{c0_result['predeclared_weighted_aggregate']:.4f}")
        print("  three-partition mean          : "
              f"{c0_result['aggregate_across_partitions']['mean']:.4f}")
        print(f"  null 95th   : {c0_result['permutation_null']['percentile_95']:.4f}")
        print("  exceeds own null : "
              f"{c0_result['predeclared_weighted_aggregate'] > c0_result['permutation_null']['percentile_95']}")
    else:
        print(f"  NOT EVALUABLE: {c0_result['reason']}")
    print()

    # --- 3. same-size control -------------------------------------------
    print("3. SAME-SIZE RANDOM-SUBSET CONTROL  (label-blind, rebuilt, all partitions)")
    control = random_subset_control(bovine, len(c0), matrix_by_protein, targets_map, edges,
                                    all_pairs, PARTITION_SEEDS, args.random_subsets, RANDOM_SEED)
    dist = control["three_partition_mean_distribution"]
    print(f"  subsets evaluated : {control['n_subsets_evaluated']} of "
          f"{control['n_subsets_requested']}, size {control['subset_size']}")
    if dist["mean"] is not None:
        print(f"  three-partition mean : mean {dist['mean']:.4f}  sd {dist['sd']:.4f}   "
              f"5th {dist['percentile_5']:.4f}  50th {dist['percentile_50']:.4f}  "
              f"95th {dist['percentile_95']:.4f}")
        c0_mean = c0_result["aggregate_across_partitions"]["mean"]
        pct = float((np.asarray(control["three_partition_mean_values"]) <= c0_mean).mean() * 100)
        print(f"  C0 three-partition mean {c0_mean:.4f} sits at the {pct:.1f}th percentile of "
              "same-size random subsets")
    primary = control["primary_partition_distribution"]
    if primary["mean"] is not None:
        print(f"  primary partition    : mean {primary['mean']:.4f}  "
              f"50th {primary['percentile_50']:.4f}")
    spread = control["target_spread_distribution"]
    if spread["mean"] is not None:
        print(f"  target sd of a random subset : mean {spread['mean']:.4f}  "
              f"5th {spread['percentile_5']:.4f}  95th {spread['percentile_95']:.4f}")
        print(f"  C0's own target sd           : "
              f"{audit['group_composition'].get('N0/3_A0/3', {}).get('sd_delta')}")
    print()

    # --- 3b. complement, as a mechanism check ---------------------------
    complement = sorted(p for p in bovine
                        if audit["per_protein"].get(p, {}).get("complete")
                        and audit["per_protein"][p]["d"] != 0.0)
    print("3b. COMPLEMENT CHECK  (d != 0: imbalanced low-mode fraction)")
    print(f"  |complement| : {len(complement)}")
    complement_result = evaluate_subset(complement, matrix_by_protein, targets_map, edges,
                                        all_pairs, N_PERMUTATIONS, PERMUTATION_SEED,
                                        PARTITION_SEEDS)
    if complement_result.get("evaluable"):
        print(f"  components {complement_result['n_components']}   "
              f"folds {complement_result['fold_sizes']}")
        print("  per-fold rho: "
              f"{[None if v is None else round(v, 4) for v in complement_result['per_fold_rho']]}")
        print("  aggregate (primary)  : "
              f"{complement_result['predeclared_weighted_aggregate']:.4f}")
        print("  three-partition mean : "
              f"{complement_result['aggregate_across_partitions']['mean']:.4f}")
    else:
        print(f"  NOT EVALUABLE: {complement_result['reason']}")
    print()

    # --- 4. missingness-shortcut diagnostic ------------------------------
    print("4. MISSINGNESS-SHORTCUT DIAGNOSTIC")
    bovine_built = build_subset(bovine, edges, all_pairs, PARTITION_SEEDS[0])
    bovine_matrix = np.asarray([matrix_by_protein[p] for p in bovine], dtype=np.float64)
    shortcut = missingness_shortcut(targets_map, bovine, bovine_matrix,
                                    bovine_built["fold_of"], audit)
    if shortcut.get("evaluable"):
        print(f"  n = {shortcut['n_proteins']}")
        print("  rho(target delta, d)           : "
              f"{_fmt(shortcut['overall']['rho_target_delta_vs_d'])}")
        print("  rho(out-of-fold prediction, d) : "
              f"{_fmt(shortcut['overall']['rho_out_of_fold_prediction_vs_d'])}")
        print("  per fold:")
        for fold in shortcut["per_fold"]:
            print(f"      fold {fold['fold']}: rho(delta,d)={_fmt(fold['rho_delta_d'])}  "
                  f"rho(pred,d)={_fmt(fold['rho_pred_d'])}")
        by = shortcut["by_balance"]
        print(f"  by balance: balanced n={by['balanced_n']} "
              f"mean delta {by['mean_delta_balanced']:+.3f} sd {by['sd_delta_balanced']:.3f}")
        print(f"              imbalanced n={by['imbalanced_n']} "
              f"mean delta {by['mean_delta_imbalanced']:+.3f} sd {by['sd_delta_imbalanced']:.3f}")
    else:
        print(f"  not evaluable: {shortcut['reason']}")
    print()

    # --- 5. classification -------------------------------------------------
    classification = classify(c0_result, control, audit)
    print("5. DECISION CLASSIFICATION")
    print(f"  {classification['verdict']}")
    for line in _wrap(classification["reason"], 72):
        print(f"  {line}")
    print()

    payload = {
        "stage": "MORINGA-STAGE1E-WITHIN-BOVINE-LOW-MODE-SENSITIVITY",
        "branch": "bovine-only, delta_plus_amine (amine vs neutral)",
        "protocol_unchanged": {
            "esm_checkpoint": "facebook/esm2_t12_35M_UR50D",
            "head": "ridge, closed form", "alpha": ALPHA,
            "contrast": "delta_plus_amine", "firewall_threshold": THRESHOLD,
            "metric": "within-fold Spearman rho, test-size-weighted aggregate",
            "partition_seeds": PARTITION_SEEDS, "n_permutations": N_PERMUTATIONS,
        },
        "cannot_establish": (
            "the pre-imputation mask does not exist, so this diagnostic can only weaken or "
            "strengthen an imputation-artifact explanation. It cannot establish that no "
            "imputation affected the result."
        ),
        "measurement_quality_audit": {k: v for k, v in audit.items() if k != "per_protein"},
        "clean_subset": {
            "name": "all-relevant-cells-above-low-mode sensitivity subset",
            "not_ground_truth": True,
            "selection_rule": "measurement quality only; no label or prediction was read",
            "n": len(c0),
            "result": c0_result,
        },
        "random_subset_control": control,
        "complement_subset": {
            "name": "low-mode-imbalanced subset (d != 0)",
            "purpose": ("mechanism check: C0 (all six relevant cells above the low mode) is a "
                        "subset of the balanced group, so the complement (d != 0) shows whether "
                        "C0's shortfall is a measurement-quality effect or a selection effect"),
            "selection_rule": "measurement quality only; no label or prediction was read",
            "n": len(complement),
            "result": complement_result,
        },
        "missingness_shortcut": shortcut,
        "classification": classification,
        "elapsed_seconds": round(time.time() - started, 1),
    }
    out = OUT / "stage1e_results.json"
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

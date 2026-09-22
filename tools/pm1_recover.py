"""Recover the PM-1 downstream statistics from the cached primary folds.

The defect this repairs
-----------------------
The formal run loaded its primary stage from a cache written by an earlier code path. That
earlier payload recorded the fold entries in a form that lost some of the held-out rows, so the
per-protein error matrix had only 31 of the 146 proteins. Everything computed *from* that
matrix was therefore wrong: the paired bootstrap resampled 31 proteins instead of 153 homology
components, and the dominance check asked whether a single protein of 31 carried the result.

What is and is not affected. The **primary statistic** is computed from the fold entries
themselves — the mean paired difference over 25 folds — and its arithmetic is unaffected: all 25
folds are present, the error cells they carry are the ones that ran, and the mean over them is
the frozen quantity. The per-repeat values also stand. What this script recomputes is only what
depended on the incomplete per-protein matrix.

Why recovery rather than a rerun: the fold assignments, the injected-control draws and the
200-draw permutation null are deterministic functions of the frozen inputs and cost ~90 minutes
of wall clock. Recomputing the two derived statistics from the cached fold errors is exactly
equivalent to recomputing them inside the runner, because they are pure functions of the
per-protein differences and the component labels.

Usage:  python tools/pm1_recover.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

spec = importlib.util.spec_from_file_location("pm1_run", ROOT / "tools/pm1_run.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)

RESULTS = ROOT / "outputs/pm1/pm1_results.json"
PRIMARY_CACHE = ROOT / "outputs/pm1/pm1_stage_primary.json"
COMPONENTS = ROOT / "outputs/pm1/firewall.json"


def main() -> int:
    payload = json.loads(RESULTS.read_text(encoding="utf-8"))
    cache = json.loads(PRIMARY_CACHE.read_text(encoding="utf-8"))["value"]
    split = json.loads(COMPONENTS.read_text(encoding="utf-8"))
    dataset = runner.build_dataset(split)

    # Rebuild the comparison result from the same cells the formal run scored.
    comparison = runner.hydrate_comparison(cache, dataset)
    per_protein = runner.per_protein_difference(comparison, dataset)
    component_of = split["firewall"]["component_of"]

    print(f"proteins in the tensor:            {len(dataset['proteins'])}")
    print(f"proteins with a paired difference: {len(per_protein)}")
    print(f"homology components involved:      "
          f"{len({component_of[protein] for protein in per_protein})}")
    if len(per_protein) < len(dataset["proteins"]):
        raise SystemExit(
            f"only {len(per_protein)} of {len(dataset['proteins'])} proteins carry a paired "
            "difference; the fold payload is still incomplete and the downstream statistics "
            "must not be reported from it")

    bootstrap = runner.bootstrap_over_components(per_protein, component_of)
    dominance = runner.run_dominance(comparison, per_protein)
    print(f"\nbootstrap: observed {bootstrap['observed']:+.6f} "
          f"CI [{bootstrap['ci_low']:+.6f}, {bootstrap['ci_high']:+.6f}] "
          f"components {bootstrap['n_components']} proteins {bootstrap['n_proteins']}")
    print(f"dominance: mean {dominance['protein_difference_mean']:+.6f} "
          f"sd {dominance['protein_difference_sd']:.6f} "
          f"without largest {dominance['mean_without_the_largest_contributor']:+.6f}")

    # The frozen classification, re-evaluated with the corrected inputs.
    primary = payload["primary"]
    null = payload["permutation_null"]
    controls = payload["controls"]
    repeats_positive = sum(1 for row in primary["repeat_statistics"] if row["difference"] > 0)
    criteria = {
        "d_positive": bool(primary["mean_difference"] > 0),
        "bootstrap_lower_bound_above_zero": bool(bootstrap["ci_low_above_zero"]),
        "at_least_four_of_five_repeats_positive": bool(repeats_positive >= 4),
        "observed_above_permutation_95th": bool(
            primary["mean_difference"] > null["null_95th"]),
        "no_single_protein_carries_it": bool(
            dominance["mean_without_the_largest_contributor"] is not None
            and dominance["mean_without_the_largest_contributor"] > 0),
        "no_single_fold_carries_it": bool(
            dominance["mean_without_the_best_fold"] is not None
            and dominance["mean_without_the_best_fold"] > 0),
        "positive_control_recovered": bool(
            controls["positive_injected_interaction"]["recovered"]),
        "negative_control_does_not_win": not bool(
            controls["negative_permuted_within_protein"]["shows_a_win"]),
    }
    if not criteria["positive_control_recovered"]:
        verdict, reason = "INCONCLUSIVE", ("the positive control did not recover an injected "
                                           "interaction; no scientific conclusion may be drawn")
    elif all(criteria.values()):
        verdict, reason = "PASS", "every frozen PASS clause holds"
    elif (primary["mean_difference"] <= 0 or bootstrap["ci_contains_zero"]
          or repeats_positive < 4):
        verdict, reason = "FAIL", ("the paired difference is not positive, or its interval "
                                   "contains zero, or fewer than four of five repeats agree in "
                                   "direction")
    else:
        verdict, reason = "INCONCLUSIVE", ("the direction is consistent but a frozen PASS clause "
                                           "does not hold")

    print("\ncriteria:")
    for key, value in criteria.items():
        print(f"  {'PASS' if value else 'FAIL'}  {key}")
    print(f"\nverdict: {verdict} — {reason}")

    payload["bootstrap"] = bootstrap
    payload["dominance"] = dominance
    payload["classification"] = {"verdict": verdict, "reason": reason, "criteria": criteria,
                                 "repeats_positive": repeats_positive}
    payload["recovery"] = {
        "what": "the bootstrap and dominance statistics were recomputed from the cached fold "
                "errors after a stale-cache defect was found",
        "defect": "the primary stage was loaded from a cache written by an earlier code path "
                  "whose fold entries carried only 31 of the 146 held-out proteins, so the "
                  "bootstrap resampled 31 proteins and the dominance check saw 31",
        "unaffected": "the primary statistic over all 25 folds, the per-repeat values, the "
                      "permutation null and the controls; none of them reads the per-protein "
                      "matrix",
        "tool": "tools/pm1_recover.py",
    }
    RESULTS.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nrewrote {str(RESULTS)!a}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

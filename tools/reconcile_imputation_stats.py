"""Reconcile the imputation statistics that the PS-corona documents quote.

Three quantities are involved and the published text uses one phrase — "the
imputation share" — for all of them. This tool computes each from the workbook so a
claim can be attributed to the right statistic, and records which of them reproduce.

    statistic                     definition                                  pooled
    ----------------------------  ------------------------------------------  --------
    audit pooled mode share       cells in the dominant histogram bin         19.94%
    mode share per condition      mean over that condition's cells of the     13.8-26.1%
                                  same single global bin
    below-valley share            cells at or below pscorona.VALLEY_LOW,      45.77%
                                  which is what drives `reliability`

The provenance record's headline "19.9% of cells are imputation" reproduces exactly,
by three independent code paths. Its per-condition table does **not** reproduce as a
condition-level mean under either definition, and the traversal that produced those
numbers could not be recovered from the committed history. See
docs/STAGE0_VERIFICATION.md, escalation D3.

    python tools/reconcile_imputation_stats.py
"""

from __future__ import annotations

import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SOURCE = ROOT / "data" / "raw" / "ps_corona_brouwer_2024" / "12989_2024_563_MOESM2_ESM.xlsx"
CONDITION_PATTERN = re.compile(r"^LFQ intensity (?P<condition>.+)_(?P<replicate>\d+)$")

#: The per-condition shares printed in data/raw/PROVENANCE_ps_corona_brouwer_2024.md §5.5,
#: which outputs/ps_corona_audit.json also carries.
DOCUMENTED = {
    "Ser_100": 16.07, "Ser_100_pos": 15.71, "Ser_100_neg": 18.21, "Ser_1000": 16.07,
    "DIG_SER_100": 31.43, "DIG_SER_100_pos": 20.36, "DIG_SER_100_neg": 22.14,
    "DIG_SER_1000": 24.64,
}


def load_cells() -> dict[str, list[float]]:
    import openpyxl

    workbook = openpyxl.load_workbook(SOURCE, read_only=True, data_only=True)
    sheet = workbook["Raw data"]
    rows = sheet.iter_rows(values_only=True)
    header = list(next(rows))

    column_of: dict[str, list[int]] = defaultdict(list)
    for index, name in enumerate(header):
        if isinstance(name, str):
            match = CONDITION_PATTERN.match(name)
            if match:
                column_of[match.group("condition")].append(index)
    index_protein = header.index("T: Protein IDs")

    per_condition: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if not row[index_protein]:
            continue
        for condition, columns in column_of.items():
            for column in columns:
                value = row[column]
                if isinstance(value, (int, float)):
                    per_condition[condition].append(float(value))
    workbook.close()
    return per_condition


def main() -> int:
    from psbinder.pscorona import VALLEY_LOW

    per_condition = load_cells()
    every = np.asarray([v for values in per_condition.values() for v in values], dtype=float)

    low, high = float(every.min()), float(every.max())
    width = (high - low) / 22
    buckets = Counter(int((value - low) / width) for value in every)
    mode_bucket = max(buckets.items(), key=lambda item: item[1])[0]
    mode_low = low + mode_bucket * width
    mode_high = mode_low + width

    print(f"cells                     : {every.size}")
    print(f"log2 range                : {low:.4f} .. {high:.4f} (bin width {width:.4f})")
    print(f"dominant mode bin         : [{mode_low:.3f}, {mode_high:.3f})")
    print(f"  cells in it             : {buckets[mode_bucket]} = "
          f"{buckets[mode_bucket] / every.size:.4%}   "
          f"(provenance record says 19.9%)")
    print(f"pscorona.VALLEY_LOW       : {VALLEY_LOW}")
    print(f"  cells <= VALLEY_LOW     : {int((every <= VALLEY_LOW).sum())} = "
          f"{(every <= VALLEY_LOW).mean():.4%}")

    mode_share: dict[str, float] = {}
    floor_share: dict[str, float] = {}
    for condition in sorted(per_condition):
        array = np.asarray(per_condition[condition], dtype=float)
        mode_share[condition] = float(((array >= mode_low) & (array < mode_high)).mean())
        floor_share[condition] = float((array <= VALLEY_LOW).mean())

    print()
    header = (f"{'condition':<18}{'documented':>12}{'mode mean':>12}"
              f"{'below-valley':>14}{'reproduces?':>13}")
    print(header)
    print("-" * len(header))
    for condition in sorted(per_condition):
        claimed = DOCUMENTED.get(condition)
        agrees = (claimed is not None
                  and (abs(mode_share[condition] * 100 - claimed) < 0.05
                       or abs(floor_share[condition] * 100 - claimed) < 0.05))
        print(f"{condition:<18}{claimed if claimed is not None else float('nan'):>11.2f}%"
              f"{mode_share[condition]:>11.2%}{floor_share[condition]:>13.2%}"
              f"{'yes' if agrees else 'NO':>13}")

    def spread(shares: dict[str, float], prefix: str) -> tuple[float, float]:
        selected = [value for key, value in shares.items() if key.startswith(prefix)]
        return min(selected), max(selected)

    print()
    for label, shares in (("dominant-mode bin", mode_share),
                          ("at or below valley floor", floor_share)):
        serum = spread(shares, "Ser_")
        digested = spread(shares, "DIG_SER_")
        print(f"{label}: serum spread {100 * (serum[1] - serum[0]):.1f} points "
              f"({serum[0]:.2%}-{serum[1]:.2%}); "
              f"digested spread {100 * (digested[1] - digested[0]):.1f} points "
              f"({digested[0]:.2%}-{digested[1]:.2%}); "
              f"separation holds: {digested[0] > serum[1]}")

    reproduces = sum(
        1 for condition, claimed in DOCUMENTED.items()
        if abs(mode_share[condition] * 100 - claimed) < 0.05
        or abs(floor_share[condition] * 100 - claimed) < 0.05)

    print()
    print(f"per-condition table: {reproduces} of {len(DOCUMENTED)} documented values reproduce")
    print("  as a condition-level mean under either definition. The pooled headline does")
    print("  reproduce, so the two are not describing the same operation.")
    print()
    print("Consequence: `reliability` and `high_confidence` are built on the below-valley")
    print(f"  statistic, which classifies {(every <= VALLEY_LOW).mean():.1%} of cells as certainly")
    print("  imputed, 2.3x the audit's headline figure.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

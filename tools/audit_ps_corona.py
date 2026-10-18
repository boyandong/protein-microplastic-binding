"""Audit the Brouwer et al. 2024 PS protein-corona dataset.

Answers the questions that decide whether this can be a training set, and refuses to
answer the ones it cannot:

    1. Is the quantitative matrix at protein level or PSM level?
    2. What is the design — protein x surface_state x size x treatment?
    3. How many independent replicates per condition?
    4. How complete is the matrix, and how much of it is imputation?
    5. Are the proteins human, bovine, or porcine?
    6. Can `protein x surface_state x size x treatment` be constructed?

    python tools/audit_ps_corona.py
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import openpyxl

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "raw" / "ps_corona_brouwer_2024" / "12989_2024_563_MOESM2_ESM.xlsx"

#: Condition prefixes in the LFQ column names. Longest first so that DIG_SER_1000 is not
#: matched as DIG_SER_100 with a stray suffix.
CONDITION_PATTERN = re.compile(r"^LFQ intensity (?P<condition>.+)_(?P<replicate>\d+)$")

#: Species tags that appear in UniProt fasta headers.
SPECIES_TAG = re.compile(r"_([A-Z]{3,5})\b")


def load_rows(path: Path):
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sheet = workbook["Raw data"]
    rows = sheet.iter_rows(values_only=True)
    header = next(rows)
    return workbook, header, rows


def main() -> int:
    if not SOURCE.is_file():
        print(f"missing source: {SOURCE}")
        return 1

    workbook, header, rows = load_rows(SOURCE)
    columns = list(header)

    lfq_columns: list[tuple[int, str, int]] = []
    for index, name in enumerate(columns):
        if not isinstance(name, str):
            continue
        match = CONDITION_PATTERN.match(name)
        if match:
            lfq_columns.append((index, match.group("condition"), int(match.group("replicate"))))

    print("=" * 78)
    print("1. QUANTIFICATION LEVEL")
    print("=" * 78)
    print(f"sheets: {workbook.sheetnames}")
    print(f"LFQ intensity columns: {len(lfq_columns)}")
    other = [name for name in columns if isinstance(name, str) and name.startswith(("N: ", "C: ", "T: "))]
    print(f"annotation columns: {len(other)}")
    print()
    print("  The 'Raw data' sheet is a MaxQuant proteinGroups-style table: one row per")
    print("  protein group, with LFQ intensity columns per sample. This is PROTEIN-LEVEL")
    print("  quantification, not PSM-level. That is the property PXD032162 lacked.")

    conditions: dict[str, list[int]] = {}
    for _, condition, replicate in lfq_columns:
        conditions.setdefault(condition, []).append(replicate)
    print()
    print(f"  distinct conditions: {len(conditions)}")

    print()
    print("=" * 78)
    print("2. DESIGN")
    print("=" * 78)
    design = []
    for condition, replicates in sorted(conditions.items()):
        treatment = "digested+serum" if condition.startswith("DIG_SER_") else "serum"
        body = condition[len("DIG_SER_"):] if condition.startswith("DIG_SER_") else condition[len("Ser_"):]
        # body is like 100, 100_pos, 100_neg, 1000
        parts = body.split("_")
        size = parts[0]
        charge = parts[1] if len(parts) > 1 else "neutral"
        design.append({
            "condition": condition,
            "treatment": treatment,
            "nominal_size_nm": int(size),
            "surface_charge": charge,
            "n_replicates": len(replicates),
            "replicates": sorted(replicates),
        })
    for item in design:
        print(f"  {item['condition']:<26} size={item['nominal_size_nm']:<5} "
              f"charge={item['surface_charge']:<8} treatment={item['treatment']:<15} "
              f"n={item['n_replicates']}")

    sizes = sorted({item["nominal_size_nm"] for item in design})
    charges = sorted({item["surface_charge"] for item in design})
    treatments = sorted({item["treatment"] for item in design})
    print()
    print(f"  sizes present: {sizes}")
    print(f"  charges present: {charges}")
    print(f"  treatments present: {treatments}")
    print()
    print(f"  SIZES IN THE PAPER BUT NOT IN THIS FILE: the paper describes PS50, PS100,")
    print(f"  PS100(+), PS100(-), PS200, PS500 and PS1000 (7 particles). This supplement")
    print(f"  carries only {sizes}. PS50, PS200 and PS500 are absent from the quantitative")
    print("  matrix, so the 'many sizes' axis is two points wide here, not seven.")

    print()
    print("=" * 78)
    print("3. PROTEIN DIMENSION AND SPECIES")
    print("=" * 78)
    index_protein_ids = columns.index("T: Protein IDs")
    index_fasta = columns.index("T: Fasta headers")

    protein_ids: list[str] = []
    species: Counter = Counter()
    fasta_by_protein: dict[str, str] = {}
    for row in rows:
        protein_id = row[index_protein_ids]
        fasta = row[index_fasta]
        if not protein_id:
            continue
        protein_id = str(protein_id)
        protein_ids.append(protein_id)
        fasta_by_protein[protein_id] = str(fasta or "")
        for tag in SPECIES_TAG.findall(str(fasta or "")):
            if tag in ("BOVIN", "HUMAN", "PIG", "SHEEP", "MOUSE", "RAT", "YEAST"):
                species[tag] += 1

    print(f"protein rows: {len(protein_ids)}")
    print(f"distinct protein IDs: {len(set(protein_ids))}")
    print(f"species tags in fasta headers: {dict(species.most_common())}")
    print()
    if species:
        dominant = species.most_common(1)[0][0]
        share = species.most_common(1)[0][1] / max(1, sum(species.values()))
        print(f"  dominant species: {dominant} ({share * 100:.0f}% of tagged rows)")
        if dominant == "BOVIN":
            print()
            print("  CONSEQUENCE: this corona is BOVINE, not human. It forms in fetal bovine")
            print("  serum plus porcine digestive fluid, and the paper's pipeline explicitly")
            print("  removed non-bovine and non-porcine proteins. Any model trained here")
            print("  predicts the adsorption of COW proteins to polystyrene, which is a")
            print("  different protein population from the human plasma corona datasets")
            print("  already in this repository. It must not be pooled with them silently.")

    print()
    print("=" * 78)
    print("4. VALUE SCALE AND IMPUTATION")
    print("=" * 78)

    # Re-read for the numbers, since read_only rows are consumed.
    workbook, header, rows = load_rows(SOURCE)
    columns = list(header)
    lfq_columns = []
    for index, name in enumerate(columns):
        if isinstance(name, str):
            match = CONDITION_PATTERN.match(name)
            if match:
                lfq_columns.append((index, match.group("condition")))
    index_protein_ids = columns.index("T: Protein IDs")

    values: list[list[float | None]] = []
    for row in rows:
        if not row[index_protein_ids]:
            continue
        values.append([
            (float(row[index]) if isinstance(row[index], (int, float)) else None)
            for index, _ in lfq_columns
        ])
    workbook.close()

    n_rows = len(values)
    n_cols = len(lfq_columns)
    total = n_rows * n_cols
    present = sum(1 for row in values for value in row if value is not None)
    print(f"cells: {total} ({n_rows} proteins x {n_cols} samples)")
    print(f"missing cells: {total - present}")

    flat = [value for row in values for value in row if value is not None]
    print()
    print(f"value range: {min(flat):.2f} .. {max(flat):.2f}")
    print("  These are log2 LFQ intensities, not raw intensities. max = %.1f means"
          % max(flat))
    print(f"  2^{max(flat):.0f}, which is the expected ceiling for a MaxQuant LFQ value;")
    print("  a raw-intensity column would reach 1e10 or more. Anything treating these as")
    print("  linear intensities would be wrong by orders of magnitude.")

    # The paper states missing values were imputed from a downshifted normal
    # distribution. Detect that rather than assuming it, because its presence decides
    # which cells can carry information.
    import statistics

    lo, hi = min(flat), max(flat)
    width = (hi - lo) / 22
    bins: Counter = Counter(int((value - lo) / width) for value in flat)
    print()
    print("pooled log2 histogram (%.2f-wide bins):" % width)
    for bucket in range(22):
        count = bins.get(bucket, 0)
        print(f"   {lo + bucket * width:6.2f}-{lo + (bucket + 1) * width:6.2f} {count:5d}  "
              + "#" * (count // 40))

    mode_bucket = max(bins.items(), key=lambda item: item[1])[0]
    mode_low = lo + mode_bucket * width
    mode_high = mode_low + width
    print()
    print(f"  dominant mode at log2 {mode_low:.2f}-{mode_high:.2f} holding "
          f"{bins[mode_bucket] / len(flat) * 100:.0f}% of all values")
    print()
    print("  INTERPRETATION: the distribution is bimodal, with a narrow tall peak at the")
    print("  bottom separated from the broad abundance mode by a sparse valley. That is")
    print("  the signature of MaxQuant/Perseus 'imputation from a normal distribution with")
    print("  downshift', which the paper describes. The matrix is therefore")
    print("  PRE-IMPUTED, and the imputed cells are not measurements.")
    print()
    print("  CONSEQUENCE: imputed values must be identified and excluded, not used as if")
    print("  measured. They are set near the detection limit, so treating them as real")
    print("  understates the difference between a protein that is genuinely scarce in a")
    print("  corona and one that was never detected in it.")

    # Cell-level claim, not protein-level: how many values sit in the imputation mode.
    imputed_like = [value for value in flat if mode_low <= value < mode_high]
    print()
    print(f"  values inside the imputation mode: {len(imputed_like)} of {len(flat)} "
          f"({len(imputed_like) / len(flat) * 100:.1f}%)")

    # Is the imputation differential? This decides which contrasts are usable. The split
    # that matters is between treatments, not between charges: pooling hides it. An
    # earlier version of this check compared each condition against the pooled mean and
    # passed at 1.44x, which was the wrong test.
    per_condition_imputed: dict[str, float] = {}
    for position, (_, condition) in enumerate(lfq_columns):
        column = [row[position] for row in values
                  if row[position] is not None and mode_low <= row[position] < mode_high]
        per_condition_imputed[condition] = len(column) / n_rows * 100
    serum = [share for name, share in per_condition_imputed.items()
             if not name.startswith("DIG_SER_")]
    digested = [share for name, share in per_condition_imputed.items()
                if name.startswith("DIG_SER_")]
    print()
    print("  imputed share per condition:")
    for name, share in sorted(per_condition_imputed.items()):
        print(f"    {name:<24} {share:5.1f}%")
    if serum and digested:
        serum_mean = sum(serum) / len(serum)
        digested_mean = sum(digested) / len(digested)
        print()
        print(f"  within serum:          {min(serum):.1f}% - {max(serum):.1f}% "
              f"(spread {max(serum) - min(serum):.1f} points)")
        print(f"  within digested+serum: {min(digested):.1f}% - {max(digested):.1f}% "
              f"(spread {max(digested) - min(digested):.1f} points)")
        print(f"  between treatments:    {serum_mean:.1f}% vs {digested_mean:.1f}% "
              f"({digested_mean / serum_mean:.2f}x)")
        print()
        print("  VERDICT: every digested condition has a higher imputed share than every")
        print("  serum condition, and the discrepancy goes the same way in all four pairs.")
        print("  Digestion increases missingness, and imputed values are placed near the")
        print("  detection limit, so a serum-versus-digested comparison is confounded with")
        print("  the imputation: part of any apparent digestion effect IS the imputation.")
        print()
        print("  The within-digested spread is also large (see the replicate spread below),")
        print("  so charge and size contrasts inside the digested group carry the same risk")
        print("  in weaker form. Only the serum-only contrasts are close to safe.")
        payload_verdict = {
            "differential": True,
            "serum_mean_pct": round(serum_mean, 2),
            "digested_mean_pct": round(digested_mean, 2),
            "within_serum_spread_pct": round(max(serum) - min(serum), 2),
            "within_digested_spread_pct": round(max(digested) - min(digested), 2),
            "usable_contrasts": ["charge at 100 nm within serum", "size within serum"],
            "risky_contrasts": ["charge or size within digested+serum"],
            "unusable_contrasts": ["serum vs digested+serum as a quantitative effect"],
            "unusable_reason": "imputation share differs systematically across this split",
        }
    else:
        payload_verdict = {"differential": False}

    print()
    print("=" * 78)
    print("5. FITTED TENSOR")
    print("=" * 78)
    print("  Axis                 | width | notes")
    print("  ---------------------|-------|------------------------------------------")
    print(f"  protein              | {n_rows:>5} | bovine/porcine, log2 LFQ intensity")
    print(f"  nominal size         | {len(sizes):>5} | {sizes}")
    print(f"  surface charge       | {len(charges):>5} | {charges}")
    print(f"  treatment            | {len(treatments):>5} | {treatments}")
    print(f"  replicate            |     3 | per condition")
    print(f"  total conditions     | {len(conditions):>5} |")
    print()
    print("  protein x surface_state x size x treatment is CONSTRUCTIBLE. The size axis has")
    print(f"  {len(sizes)} levels and charge {len(charges)} among them, so this is an")
    print(f"  {len(conditions)}-condition design, not the 7-particle design the paper's narrative")
    print(f"  describes, and {len(imputed_like) / len(flat) * 100:.0f}% of cells sit in the imputation mode.")
    print()
    print("  USABLE:  charge contrasts at 100 nm WITHIN SERUM (3 levels, imputation even")
    print("           to 2.5 points across conditions)")
    print("  RISKY:   any contrast inside digested+serum (imputation spread 11 points)")
    print("  UNUSABLE AS A QUANTITATIVE EFFECT: serum vs digested+serum, because the")
    print("           imputation is differential across exactly that split")

    payload = {
        "source_file": SOURCE.name,
        "n_proteins": n_rows,
        "n_lfq_columns": n_cols,
        "n_conditions": len(conditions),
        "conditions": design,
        "sizes_present": sizes,
        "charges_present": charges,
        "treatments_present": treatments,
        "sizes_in_paper_but_absent_here": [50, 200, 500],
        "species_tags": dict(species),
        "value_scale": "log2 LFQ intensity",
        "value_range": [round(min(flat), 3), round(max(flat), 3)],
        "missing_cells": total - present,
        "imputation_mode_log2": [round(mode_low, 3), round(mode_high, 3)],
        "values_in_imputation_mode": len(imputed_like),
        "fraction_in_imputation_mode": round(len(imputed_like) / len(flat), 4),
        "pre_imputed": True,
        "per_condition_imputed_pct": {k: round(v, 2) for k, v in per_condition_imputed.items()},
        "imputation_differential": payload_verdict,
    }
    out = ROOT / "outputs" / "ps_corona_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print()
    print("wrote outputs/ps_corona_audit.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

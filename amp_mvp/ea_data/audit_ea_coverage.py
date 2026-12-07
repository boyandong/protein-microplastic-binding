"""Audit E/A coverage, multi-condition shift pairs, and batch/target heterogeneity in ea_measurements.parquet."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

PROC_DIR = Path(__file__).resolve().parent / "processed"


def main() -> None:
    pep = pd.read_parquet(PROC_DIR / "ea_peptides.parquet")
    df = pd.read_parquet(PROC_DIR / "ea_measurements.parquet")

    print(f"Peptides: {len(pep):,} | Measurements: {len(df):,}")
    print("\n--- Sources & Task Families ---")
    print(pd.crosstab(df["source_db"], df["task_family"], margins=True))

    print("\n--- E (Environment) Coverage within Antimicrobial (DBAASP + APEX) ---")
    am = df[df["task_family"] == "antimicrobial"]
    for col in ("medium_obs", "ph_obs", "salt_obs", "serum_obs", "cfu_obs", "unit_obs"):
        print(f"  {col:12s}: {int(am[col].sum()):,} / {len(am):,} ({100*am[col].mean():.1f}%)")
    print("  is_cation_adjusted dist:", am["is_cation_adjusted"].value_counts().to_dict())
    print("  Top 12 normalized media:", am["medium_norm"].value_counts().head(12).to_dict())
    print("  Top salt types:", am["salt_type_norm"].value_counts().head(8).to_dict())

    print("\n--- Same-(Peptide, Target) Paired E/A Condition Shifts (DBAASP antimicrobial) ---")
    db_am = am[am["source_db"] == "dbaasp_v3"].copy()
    grp = db_am.groupby(["peptide_key", "target_name_norm"])
    multi_pt = grp.filter(lambda g: len(g) >= 2)
    n_pairs_multi = multi_pt.groupby(["peptide_key", "target_name_norm"]).ngroups

    # Distinct medium pairs on same (peptide, target)
    diff_med = grp.filter(lambda g: g["medium_norm"].nunique() >= 2).groupby(["peptide_key", "target_name_norm"]).ngroups
    diff_salt = grp.filter(lambda g: g["salt_obs"].nunique() >= 2 or g["nacl_mM"].dropna().nunique() >= 2).groupby(["peptide_key", "target_name_norm"]).ngroups
    diff_ph = grp.filter(lambda g: g["ph_val"].dropna().nunique() >= 2).groupby(["peptide_key", "target_name_norm"]).ngroups
    diff_ep = grp.filter(lambda g: g["endpoint_norm"].nunique() >= 2).groupby(["peptide_key", "target_name_norm"]).ngroups
    print(f"  Repeated (peptide, species) groups: {n_pairs_multi:,}")
    print(f"    with >=2 different media:     {diff_med:,}")
    print(f"    with salt vs no-salt shift:   {diff_salt:,}")
    print(f"    with >=2 explicit pH values:  {diff_ph:,}")
    print(f"    with >=2 endpoints (MIC/MBC): {diff_ep:,}")

    # Quantitative spread inside repeated (peptide, species) groups
    spreads = grp["y_log10_uM"].agg(["count", "min", "max"])
    spreads = spreads[spreads["count"] >= 2]
    spreads["range_log10"] = spreads["max"] - spreads["min"]
    print(
        f"  Within-(peptide, species) log10(uM) spread: median={spreads['range_log10'].median():.3f}, "
        f"p75={spreads['range_log10'].quantile(0.75):.3f}, p90={spreads['range_log10'].quantile(0.90):.3f} "
        f"(frac >= 0.60 log10 [4x difference]: {(spreads['range_log10'] >= 0.60).mean():.1%})"
    )

    print("\n--- Hemolysis & Cytotoxicity Breakdown (DBAASP + Hemolytik2) ---")
    hm = df[df["task_family"].isin(["hemolysis", "hemolysis_pct_at_conc", "cytotoxicity"])]
    print("  Target class dist:", hm["target_class"].value_counts().to_dict())
    print("  Endpoint dist:", hm["endpoint_norm"].value_counts().head(10).to_dict())
    hm_ic = df[df["task_family"] == "hemolysis"]
    h_grp = hm_ic.groupby("peptide_key")
    h_spread = h_grp["y_log10_uM"].agg(["count", "min", "max"])
    h_spread = h_spread[h_spread["count"] >= 2]
    h_spread["range_log10"] = h_spread["max"] - h_spread["min"]
    print(
        f"  Repeated-peptide hemolysis IC50/HC50 groups: {len(h_spread):,} | "
        f"median spread={h_spread['range_log10'].median():.3f} log10, "
        f"p90={h_spread['range_log10'].quantile(0.90):.3f} log10 "
        f"(frac >= 0.60 [4x]: {(h_spread['range_log10'] >= 0.60).mean():.1%})"
    )

    # Check QMAP Split-0 alignment
    print("\n--- QMAP Split-0 Role Distribution ---")
    print(df.groupby(["source_db", "qmap_split0_role"]).size().unstack(fill_value=0))

    # Print 3 concrete real examples showing E/A explaining variance on same peptide
    print("\n--- Concrete Examples of Same Peptide + Species Shifting Across E/A ---")
    salt_groups = db_am.groupby(["peptide_key", "target_name_norm"]).filter(lambda g: g["salt_obs"].nunique() >= 2)
    shown = 0
    for (pk, tn), g in salt_groups.groupby(["peptide_key", "target_name_norm"]):
        print(f"  Example {shown+1}: seq={g['seq_upper'].iloc[0][:25]} | target={tn}")
        for _, row in g[["medium_norm", "salt_type_norm", "nacl_mM", "divalent_mM", "ph_val", "endpoint_norm", "y_val_uM", "batch_id"]].head(5).iterrows():
            print("   ", dict(row))
        shown += 1
        if shown >= 3:
            break

    summary = {
        "peptides": int(len(pep)),
        "measurements": int(len(df)),
        "repeated_peptide_target_groups": int(n_pairs_multi),
        "diff_media_groups": int(diff_med),
        "diff_salt_groups": int(diff_salt),
        "diff_ph_groups": int(diff_ph),
        "antimicrobial_repeated_ge_4x_frac": round(float((spreads["range_log10"] >= 0.60).mean()), 4),
        "hemolysis_repeated_groups": int(len(h_spread)),
        "hemolysis_repeated_ge_4x_frac": round(float((h_spread["range_log10"] >= 0.60).mean()), 4),
    }
    (PROC_DIR / "ea_audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

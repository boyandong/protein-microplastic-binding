#!/usr/bin/env python3
"""Generate the dataset audit from the registry.

Run with the project interpreter. Uses the isolated environment only if a
pretrained embedding backend is requested.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

for stream in (sys.stdout, sys.stderr):
    reconfigure = getattr(stream, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(errors="backslashreplace")

from psbinder.datasplits import assign_splits, audit_registry, check_split_leakage  # noqa: E402
from psbinder.datasets import build_registry  # noqa: E402


def main() -> int:
    registry, reports = build_registry(pepbd_limit_per_polymer=400)
    print("load reports:")
    for name, report in reports.items():
        if "error" in report:
            print(f"  {name}: ERROR {report['error']}")
            continue
        print(f"  {name}: {report['n_loaded']} loaded, {report['n_skipped']} skipped "
              f"{report['counts_by_tier']}")
        for note in report["notes"][:4]:
            print(f"      - {note}")

    out_dir = ROOT / "outputs" / "data_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    registry.to_json(out_dir / "registry.json")

    summary = {"registry": registry.to_json(out_dir / "registry.json").as_posix(),
               "load_reports": reports, "audits": {}}

    for tier_filter, name in (
        (None, "all"),
        (("PHAGE_DISPLAY_POSITIVE", "WEAK_NEGATIVE"), "psbinder_peptides"),
        (("SIMULATION",), "pepbd_simulation"),
    ):
        samples = (
            registry.samples if tier_filter is None
            else [s for s in registry.samples if s.tier in tier_filter]
        )
        if not samples:
            continue
        strategy = "study" if name == "pepbd_simulation" else "sequence_cluster"
        split = assign_splits(samples, strategy=strategy, seed=20240917)
        audit = audit_registry(registry, split) if tier_filter is None else _sub_audit(samples, split)
        audit["leakage_report"] = check_split_leakage(samples, split)
        audit["leakage_report"] = audit["leakage_report"][:8]
        summary["audits"][name] = audit
        print(f"\n[{name}] {audit['total_samples']} samples")
        print(f"  tiers      : {audit.get('by_tier', {})}")
        print(f"  polymers   : {audit.get('polymers', {})}")
        print(f"  lengths    : {audit.get('sequence_length', {})}")
        print(f"  splits     : {audit['splits']['counts']} (method {audit['splits']['method']})")
        print(f"  leakage    : {audit['leakage_report'] or 'none'}")

    (out_dir / "audit.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    print(f"\nWrote {out_dir / 'audit.json'} and {out_dir / 'registry.json'}")
    return 0


def _sub_audit(samples, split):
    """Audit a subset with the same code path as the whole registry."""
    from psbinder.registry import DatasetRegistry

    temp = DatasetRegistry()
    temp.add(samples)
    return audit_registry(temp, split)


if __name__ == "__main__":
    raise SystemExit(main())

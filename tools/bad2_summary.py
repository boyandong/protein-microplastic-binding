#!/usr/bin/env python3
"""Summarise the BAD 2.0 experiment with spreads, and check the key controls."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

for stream in (sys.stdout, sys.stderr):
    reconfigure = getattr(stream, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(errors="backslashreplace")

payload = json.loads((ROOT / "outputs" / "bad2_evaluation" / "evaluation.json").read_text(encoding="utf-8"))

print("BAD 2.0 experiment summary")
print(f"  records total {payload['records_total']}, used {payload['records_used']}")
print(f"  unique sequences embedded: {len({s for s in []}) or 'see below'}")
print()

print(f"  {'arm':<42} {'spearman':>18} {'within-study':>18}  width")
for name, entry in payload["arms"].items():
    s = entry["spearman_mean"]
    ss = entry["spearman_std"]
    w = entry["within_study_mean"]
    ws = entry["within_study_std"]
    s_text = "n/a" if s is None else f"{s:.3f} +/- {ss:.3f}"
    w_text = "n/a" if w is None else f"{w:.3f} +/- {ws:.3f}"
    print(f"  {name:<42} {s_text:>18} {w_text:>18}  {entry['n_features']}")

print()
print("CONTROLS")
arms = payload["arms"]
def gap(a, b):
    x, y = arms[a]["spearman_mean"], arms[b]["spearman_mean"]
    return None if x is None or y is None else x - y

print(f"  surface/environment vs same-width zero block : "
      f"{gap('esm_plus_surface_environment', 'esm_plus_zero_block_control'):+.3f}")
print(f"  prior as a constant feature (prior_only)     : {arms['prior_only']['spearman_mean']:.3f}")
print(f"  ESM alone                                    : {arms['esm_only']['spearman_mean']:.3f}")
print(f"  composition only (null baseline)             : {arms['protein_only_composition']['spearman_mean']:.3f}")

print()
print("EFFECTIVE DIVERSITY (this is the binding constraint)")
resolution = json.loads((ROOT / "outputs" / "bad2_evaluation" / "sequence_resolution.json").read_text(encoding="utf-8"))
resolved = [v for v in resolution.values() if not v.get("error")]
print(f"  distinct PDB entries resolved      : {len(resolved)}")
print(f"  distinct UniProt accessions        : {len({v['uniprot_accession'] for v in resolved if v.get('uniprot_accession')})}")
print(f"  distinct sequences                 : {len({v.get('construct_sequence') for v in resolved if v.get('construct_sequence')})}")
print(f"  distinct studies in the split      : {len(payload['split']['counts']) and payload['split']['counts']}")
print(f"  split units (studies)              : {len(payload['split']['notes']) and 'see notes'}")
for note in payload["split"]["notes"][:3]:
    print(f"    note: {note}")
print()
print("  condition columns that vary:", len(payload["condition_columns"]["varying"]))
print("  condition columns constant:", payload["condition_columns"]["n_constant"])

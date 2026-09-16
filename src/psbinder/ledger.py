"""The coefficient ledger: every number the system uses, and how much to trust it.

Command: ``psbinder ledger``

The point is to make it impossible for an assumed constant to quietly decide an
answer. Every entry states its value, its provenance and its source, and the
report flags any coefficient that materially influences a prediction while
carrying weaker provenance than ``literature``.
"""

from __future__ import annotations

import json
from pathlib import Path

from .mechanism import COEFFICIENT_PROVENANCE, coefficient_documentation
from .plastic import PRESETS
from .rigor import PROVENANCE_ORDER


def build_ledger() -> dict:
    entries: list[dict] = []
    for item in coefficient_documentation():
        entries.append({
            "section": "mechanism coefficient",
            "name": item["name"],
            "value": item["value"],
            "unit": item["unit"],
            "provenance": item["provenance"],
            "source": item["source"],
            "used_for": "mechanism branch",
        })

    # Structural and physical constants: fixed by definition or by measurement.
    fixed = [
        ("DEBYE_LENGTH", "nm", "definition", "electrostatics",
         "Debye-Huckel closed form for a 1:1 electrolyte at the stated ionic strength and temperature"),
        ("BJERRUM_LENGTH", "nm", "definition", "counterion release",
         "l_B = e^2 / (4 pi eps0 eps_r kT); 0.71 nm in water at 25 C"),
        ("GRAHAME_RELATION", "C/m^2 <-> V", "definition", "surface potential",
         "Gouy-Chapman surface charge/potential relation for a 1:1 electrolyte"),
        ("MAX_ASA", "A^2", "literature", "exposure normalisation",
         "Tien et al., PLoS ONE 8(11):e80635 (2013), maximum allowed solvent accessibilities"),
        ("VDW_RADII", "A", "literature", "SASA", "Bondi van der Waals radii"),
        ("WATER_RADIUS", "A", "literature", "SASA", "1.4 A probe radius, the standard convention"),
        ("SASA_POINTS", "count", "assumed", "SASA",
         "92 Fibonacci points per atom; a convergence choice, fixed so runs are reproducible"),
        ("PKA_SIDE", "pH", "literature", "charge",
         "free-amino-acid pKa values; a folded protein's pKa values differ, and no charge regulation is modelled"),
    ]
    for name, unit, provenance, used_for, source in fixed:
        entries.append({
            "section": "physical constant",
            "name": name,
            "value": None,
            "unit": unit,
            "provenance": provenance,
            "source": source,
            "used_for": used_for,
        })

    for key, preset in PRESETS.items():
        entries.append({
            "section": "plastic surface preset",
            "name": key,
            "value": preset["charge_density_c_m2"],
            "unit": "C/m^2",
            "provenance": "literature",
            "source": str(preset.get("note", "")),
            "used_for": "electrostatics when the user supplies no surface charge measurement",
            "band": list(preset.get("band", [])),
            "reference_zeta_mv": preset.get("zeta_mv"),
        })

    thresholds = [
        ("PH_TOLERANCE_CLOSE", 0.5, "pH", "assumed", "condition matching"),
        ("IONIC_STRENGTH_RATIO_CLOSE", 3.0, "ratio", "assumed", "condition matching"),
        ("TEMPERATURE_TOLERANCE_CLOSE", 5.0, "C", "assumed", "condition matching"),
        ("PROTEIN_IDENTITY_CLOSE", 0.90, "fraction", "assumed", "protein matching"),
        ("MIN_EXACT_COVERAGE", 0.98, "fraction", "assumed", "structure grading"),
        ("MIN_PARTIAL_COVERAGE", 0.15, "fraction", "assumed", "structure grading"),
        ("AGREEMENT_THRESHOLD", 1.5, "ordinal units", "assumed", "model/evidence comparison"),
        ("MAX_CONTACT_AREA_A2", 420.0, "A^2", "assumed", "contact patch cap"),
    ]
    for name, value, unit, provenance, used_for in thresholds:
        entries.append({
            "section": "threshold",
            "name": name,
            "value": value,
            "unit": unit,
            "provenance": provenance,
            "source": "chosen by the author; not calibrated against data",
            "used_for": used_for,
        })

    entries.append({
        "section": "predictive model",
        "name": "learned_residual_head",
        "value": 0.0,
        "unit": "logit",
        "provenance": "unknown",
        "source": (
            "the learned branch is implemented but untrained: no calibrated protein-on-plastic adsorption "
            "dataset exists in this repository, so it contributes exactly zero"
        ),
        "used_for": "learning patterns the mechanism branch does not encode",
    })

    by_provenance: dict[str, list[str]] = {key: [] for key in PROVENANCE_ORDER}
    for entry in entries:
        by_provenance.setdefault(entry["provenance"], []).append(entry["name"])

    fitted = by_provenance.get("fitted", [])
    return {
        "entries": entries,
        "counts_by_provenance": {key: len(value) for key, value in by_provenance.items() if value},
        "fitted_coefficients": fitted,
        "warning": (
            "no coefficient in this system has been fitted to a measured adsorption isotherm; every "
            "quantitative energy scale is either literature-derived or assumed"
            if not fitted else
            "fitted coefficients exist; verify their calibration data before trusting them out of domain"
        ),
        "by_provenance": {key: sorted(value) for key, value in by_provenance.items() if value},
    }


def write_ledger(path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(build_ledger(), ensure_ascii=False, indent=2), encoding="utf-8")
    return target


def render_ledger_text(ledger: dict | None = None) -> str:
    ledger = ledger or build_ledger()
    lines = ["COEFFICIENT LEDGER", ""]
    for section in ("predictive model", "mechanism coefficient", "physical constant",
                    "plastic surface preset", "threshold"):
        rows = [item for item in ledger["entries"] if item["section"] == section]
        if not rows:
            continue
        lines.append(f"-- {section} --")
        for item in rows:
            value = "" if item["value"] is None else f" = {item['value']}"
            lines.append(f"  {item['name']:<34}{value} {item['unit']:<14}[{item['provenance']}]")
            lines.append(f"      {item['source'][:150]}")
        lines.append("")
    lines.append(f"counts by provenance: {ledger['counts_by_provenance']}")
    lines.append(f"WARNING: {ledger['warning']}")
    return "\n".join(lines)

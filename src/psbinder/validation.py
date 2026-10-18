"""Diagnostic reference cases and sensitivity analysis.

The lysozyme cases are **diagnostics**, not fitting targets. They exist to expose
mechanisms the model is missing. Nothing here tunes a coefficient to make a case
come out a particular way, and a disagreement is reported as a finding rather
than as a failure.

Reported per case:

* the mechanistic (prior) prediction and its energy breakdown,
* the learned branch's contribution (currently exactly zero),
* the final model-only prediction,
* the experimental evidence, with match quality and curation status,
* the agreement or disagreement between the two, and the candidate drivers.

Plus a surface-charge sensitivity sweep, because surface charge is the largest
input uncertainty in the electrostatic term.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from .analysis import full_analysis, insufficient_data_model
from .inputs import environment_from_dict, surface_from_dict
from .models import Environment, PlasticSurface, ProteinRecord
from .observations import Observation
from .plastic import find_preset, load_presets
from .pipeline import constants_from_config, predict

RATING_SCALE = {
    "Very Low": 0.0, "Low": 1.0, "Low\u2013Medium": 2.0, "Medium": 3.0,
    "Medium\u2013High": 4.0, "High": 5.0, "Very High": 6.0,
}

OBSERVED_SCALE = {
    "high": 5.0, "strong": 5.0, "adsorbing": 4.0, "moderate": 3.0, "medium": 3.0,
    "weak": 1.5, "low": 1.0, "none_detected": 0.0, "non_adsorbing": 0.0,
}


def rating_value(label: str) -> float | None:
    return RATING_SCALE.get(label)


def load_reference_cases(path: str | Path, presets_directory: str | Path | None = None) -> list[dict]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    cases = payload["cases"] if isinstance(payload, dict) else payload
    presets = load_presets(presets_directory)
    resolved: list[dict] = []
    for case in cases:
        surface_payload = dict(case["surface"])
        if "preset" in surface_payload:
            preset_name = surface_payload.pop("preset")
            base = presets.get(preset_name)
            if base is None:
                raise ValueError(f"reference case '{case['case_id']}' names unknown preset '{preset_name}'")
            merged = {
                "label": preset_name,
                "charge_density_c_m2": base["charge_density_c_m2"],
                "water_contact_angle_deg": base.get("contact_angle_deg"),
            }
            merged.update(surface_payload)
            surface_payload = merged
        resolved.append({**case, "surface_object": surface_from_dict(surface_payload)})
    return resolved


def diagnose_case(
    case: dict,
    record: ProteinRecord,
    config: dict,
    observations: list[Observation],
    structure_directory: str | Path | None = None,
    cache_directory: str | Path | None = None,
) -> dict:
    """Run every branch on one diagnostic case and report them side by side."""
    from .protein_retrieval import retrieve

    surface = case["surface_object"]
    environment = environment_from_dict(case["environment"])
    if case.get("structure_path"):
        record = replace(record, structure_path=case["structure_path"])
    bundle = retrieve(
        record.scored_sequence,
        cache_directory=Path(cache_directory or "cache/http"),
        structure_directory=Path(structure_directory or "structures/fetched"),
        protein_id=record.protein_id,
        polymer=surface.polymer,
        observations_path=None,
        surface=surface,
        environment=environment,
    )
    analysis = full_analysis(
        record, surface, environment, config,
        observations=observations,
        structure_dir=structure_directory,
        evidence_bundle=bundle,
    )
    model = analysis.model_only
    conflict = analysis.conflict
    observed_label = case["observed"].get("label", "unknown")
    observed_value = OBSERVED_SCALE.get(observed_label)
    model_value = rating_value(model.rating)
    direction_agree = None
    if observed_value is not None and model_value is not None:
        direction_agree = (model_value >= 3.0) == (observed_value >= 3.0)
    elif observed_value is not None:
        direction_agree = False
    return {
        "case_id": case["case_id"],
        "description": case.get("description", ""),
        "protein_id": record.protein_id,
        "observed_label": observed_label,
        "observed_detail": case["observed"].get("detail", ""),
        "observed_source": case["observed"].get("source", ""),
        "mechanism_rating": model.mechanism.rating,
        "mechanism_total_kt": model.mechanism.total_kt,
        "mechanism_prior_score": model.mechanism.prior_score,
        "mechanism_contributions": [
            {"name": item.name, "value": item.value, "provenance": item.provenance}
            for item in model.mechanism.contributions
        ],
        "weakest_coefficient_provenance": model.mechanism.weakest_provenance,
        "learned_state": model.learned.state,
        "learned_residual_logit": model.learned.residual_logit,
        "model_only_rating": model.rating,
        "model_only_score": model.model_score,
        "model_only_confidence": model.confidence,
        "direction_agreement": direction_agree,
        "evidence_grade": bundle.structure.grade,
        "evidence_stars": bundle.structure.stars,
        "evidence_structure": bundle.structure.identifier,
        "evidence_identity": bundle.structure.sequence_identity,
        "evidence_coverage": bundle.structure.coverage,
        "agreement": conflict.agreement,
        "disagreement_magnitude": conflict.disagreement_magnitude,
        "evidence_informed_assessment": conflict.evidence_informed_assessment,
        "driver_axes": [f"[{item.axis}] {item.possible_explanation}" for item in conflict.drivers],
        "main_uncertainty": conflict.main_uncertainty,
        "next_experiment": conflict.next_experiment,
        "missing_information": model.missing_information,
        "surface_charge_density_c_m2": model.provenance.get("provenance_by_value"),
    }


def run_all_diagnostics(
    cases: list[dict],
    sequence_lookup: dict[str, ProteinRecord],
    config: dict,
    presets_directory: str | Path | None = None,
    observations: list[Observation] | None = None,
    structure_directory: str | Path | None = None,
    cache_directory: str | Path | None = None,
) -> dict:
    """Diagnostics for every case plus sensitivity sweeps."""
    observations = observations or []
    diagnostics = []
    for case in cases:
        protein_id = case["protein_id"]
        if protein_id not in sequence_lookup:
            raise ValueError(f"reference case '{case['case_id']}' references unknown protein_id '{protein_id}'")
        diagnostics.append(
            diagnose_case(
                case, sequence_lookup[protein_id], config, observations,
                structure_directory=structure_directory,
                cache_directory=cache_directory,
            )
        )

    comparable = [item for item in diagnostics if item["direction_agreement"] is not None]
    agreed = sum(1 for item in comparable if item["direction_agreement"])
    breakdown: dict[str, int] = {}
    for item in diagnostics:
        breakdown[item["agreement"]] = breakdown.get(item["agreement"], 0) + 1

    sweeps = []
    presets_directory = presets_directory
    for case in cases:
        if not case.get("sensitivity", True):
            continue
        record = sequence_lookup[case["protein_id"]]
        if case.get("structure_path"):
            record = replace(record, structure_path=case["structure_path"])
        try:
            report = sensitivity(
                record, case["surface_object"], environment_from_dict(case["environment"]),
                config, presets_directory=presets_directory,
            )
        except ValueError as exc:
            report = {"error": str(exc)}
        report["case_id"] = case["case_id"]
        sweeps.append(report)

    return {
        "diagnostics": diagnostics,
        "model_only_agreement": f"{agreed}/{len(comparable)}" if comparable else "0/0",
        "agreement_breakdown": breakdown,
        "sensitivity": sweeps,
        "note": (
            "These cases are diagnostics. They were not used to fit any coefficient, and the model is "
            "allowed to disagree with them. Agreement is not accuracy; a disagreement is a finding about a "
            "missing mechanism, and the candidate drivers are listed per case."
        ),
    }


def sensitivity(
    record: ProteinRecord,
    surface: PlasticSurface,
    environment: Environment,
    config: dict,
    charge_band: tuple[float, float] | None = None,
    ionic_strengths: tuple[float, ...] = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1),
    presets_directory: str | Path | None = None,
) -> dict:
    presets = load_presets(presets_directory)
    if charge_band is None:
        found = find_preset(surface, presets)
        if found is None:
            raise ValueError(f"no preset for surface {surface.label}; supply an explicit charge band")
        charge_band = tuple(found[1]["band"])
    low, high = charge_band
    grid: list[dict] = []
    for ionic in ionic_strengths:
        for charge in (low, (low + high) / 2.0, high):
            variant = replace(surface, surface_charge_density_c_m2=charge)
            variant_environment = replace(environment, ionic_strength_m=ionic)
            prediction = predict(record, variant, variant_environment, config)
            grid.append({
                "ionic_strength_m": ionic,
                "charge_density_c_m2": charge,
                "debye_length_nm": (
                    prediction.interaction.debye_length_nm if prediction.interaction else None
                ),
                "surface_potential_mv": (
                    prediction.interaction.surface_potential_mv if prediction.interaction else None
                ),
                "total_interaction_kt": (
                    prediction.interaction.total_interaction_kt if prediction.interaction else None
                ),
                "final_rating": prediction.final_rating,
            })
    ratings = {entry["final_rating"] for entry in grid}
    adsorbing = {rating_value(rating) is not None and rating_value(rating) >= 3.0 for rating in ratings}
    return {
        "charge_band_c_m2": charge_band,
        "ionic_strengths_m": list(ionic_strengths),
        "grid": grid,
        "distinct_final_ratings": sorted(ratings),
        "band_stable": len(adsorbing) == 1,
        "note": (
            "band_stable is True when every point inside the plausible surface-charge band and the swept "
            "ionic strengths lands on the same side of the adsorbing/non-adsorbing divide."
        ),
    }

"""Artifacts for the V0.2 model: CSV, JSON, Markdown cards and an HTML report."""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path

from .models import UNKNOWN, Prediction, RankedProteinV2

PROTEIN_FIELDS = [
    "rank", "percentile", "protein_id", "name", "uniprot_id", "organism", "source_type",
    "length", "mode", "structure_kind", "structure_identifier", "structure_resolution_a",
    "evidence_grade", "evidence_stars", "evidence_identity", "evidence_coverage",
    "evidence_alternatives", "direct_experiment", "direct_experiment_detail",
    "direct_experiment_citation", "retrieval_missing",
    "intrinsic_rating", "intrinsic_index", "compatibility_rating", "compatibility_index",
    "condition_rating", "condition_index", "final_rating", "final_index", "final_confidence",
    "surface_label", "polymer", "surface_form", "functional_group", "particle_diameter_nm",
    "zeta_potential_mv", "surface_charge_density_c_m2", "surface_potential_mv",
    "contact_angle_deg", "aged", "ph", "ionic_strength_m", "debye_length_nm", "temperature_c",
    "protein_concentration_mg_ml", "plastic_concentration_mg_ml", "incubation_time_h", "buffer",
    "net_charge", "exposed_hydrophobic_area_a2", "exposed_aromatic_area_a2",
    "contact_area_a2", "aromatic_residues_exposed", "aromatic_residues_total",
    "hydrophobic_residues_exposed", "hydrophobic_residues_total",
    "hydrophobic_drive_kt", "electrostatic_min_kt", "dielectric_self_energy_kt",
    "counterion_release_kt", "total_interaction_kt",
    "missing_information", "reasons", "warnings", "removal_rating",
]


def _evidence_columns(metadata: dict) -> dict[str, object]:
    evidence = metadata.get("evidence") or {}
    alternatives = evidence.get("structure_alternatives") or []
    summary = "; ".join(
        f"{item.get('identifier')}:{item.get('grade')}"
        f"({item.get('identity')}/{item.get('coverage')})"
        for item in alternatives[:5]
    )
    return {
        "evidence_grade": evidence.get("structure_grade", ""),
        "evidence_stars": evidence.get("structure_stars", ""),
        "evidence_identity": _number(evidence.get("structure_identity"), 3),
        "evidence_coverage": _number(evidence.get("structure_coverage"), 3),
        "evidence_alternatives": summary,
        "direct_experiment": (metadata.get("direct_experiment_override") or {}).get("outcome_label", ""),
        "direct_experiment_detail": (metadata.get("direct_experiment_override") or {}).get("outcome_detail", ""),
        "direct_experiment_citation": (metadata.get("direct_experiment_override") or {}).get("source", ""),
        "retrieval_missing": "; ".join(evidence.get("missing", []) or []),
    }


def _number(value: object, digits: int = 4) -> object:
    if value is None:
        return ""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return round(float(value), digits)
    return value


def protein_row(item: RankedProteinV2) -> dict[str, object]:
    prediction: Prediction = item.prediction
    surface, environment = item.surface, item.environment
    interaction = prediction.interaction
    metadata = prediction.metadata
    components = prediction.components
    layers = prediction.layers
    return {
        "rank": item.rank,
        "percentile": round(item.percentile, 2),
        "protein_id": item.record.protein_id,
        "name": item.record.name,
        "uniprot_id": item.record.uniprot_id,
        "organism": item.record.organism,
        "source_type": item.record.source_type,
        "length": len(item.record.scored_sequence),
        "mode": metadata.get("mode", ""),
        "structure_kind": metadata.get("structure_kind", ""),
        "structure_identifier": metadata.get("structure_identifier", ""),
        "structure_resolution_a": metadata.get("structure_resolution_a"),
        **_evidence_columns(metadata),
        "intrinsic_rating": layers["intrinsic"].rating,
        "intrinsic_index": _number(layers["intrinsic"].score, 2),
        "compatibility_rating": layers["compatibility"].rating,
        "compatibility_index": _number(layers["compatibility"].score, 2),
        "condition_rating": layers["condition"].rating,
        "condition_index": _number(layers["condition"].score, 2),
        "final_rating": prediction.final_rating,
        "final_index": _number(prediction.final_index, 2),
        "final_confidence": prediction.final_confidence,
        "surface_label": surface.label,
        "polymer": surface.polymer,
        "surface_form": surface.form or "",
        "functional_group": surface.functional_group,
        "particle_diameter_nm": surface.particle_diameter_nm,
        "zeta_potential_mv": surface.zeta_potential_mv,
        "surface_charge_density_c_m2": _number(components.get("surface_charge_density_c_m2"), 6),
        "surface_potential_mv": _number(interaction.surface_potential_mv if interaction else None, 2),
        "contact_angle_deg": surface.water_contact_angle_deg,
        "aged": surface.aged if surface.aged is not None else "",
        "ph": environment.ph,
        "ionic_strength_m": environment.ionic_strength_m,
        "debye_length_nm": _number(interaction.debye_length_nm if interaction else None, 3),
        "temperature_c": environment.temperature_c,
        "protein_concentration_mg_ml": environment.protein_concentration_mg_ml,
        "plastic_concentration_mg_ml": environment.plastic_concentration_mg_ml,
        "incubation_time_h": environment.incubation_time_h,
        "buffer": environment.buffer,
        "net_charge": _number(components.get("net_charge"), 3),
        "exposed_hydrophobic_area_a2": _number(
            layers["intrinsic"].components.get("exposed_hydrophobic_area_a2"), 1
        ),
        "exposed_aromatic_area_a2": _number(
            layers["intrinsic"].components.get("exposed_aromatic_area_a2"), 1
        ),
        "contact_area_a2": _number(components.get("contact_area_a2"), 1),
        "aromatic_residues_exposed": _number(
            layers["intrinsic"].components.get("aromatic_residues_exposed"), 0
        ),
        "aromatic_residues_total": _number(
            layers["intrinsic"].components.get("aromatic_residues_total"), 0
        ),
        "hydrophobic_residues_exposed": _number(
            layers["intrinsic"].components.get("hydrophobic_residues_exposed"), 0
        ),
        "hydrophobic_residues_total": _number(
            layers["intrinsic"].components.get("hydrophobic_residues_total"), 0
        ),
        "hydrophobic_drive_kt": _number(interaction.hydrophobic_drive_kt if interaction else None, 2),
        "electrostatic_min_kt": _number(interaction.electrostatic_min_kt if interaction else None, 2),
        "dielectric_self_energy_kt": _number(
            interaction.dielectric_self_energy_kt if interaction else None, 2
        ),
        "counterion_release_kt": _number(components.get("counterion_release_kt"), 2),
        "total_interaction_kt": _number(interaction.total_interaction_kt if interaction else None, 2),
        "missing_information": "; ".join(prediction.missing_information),
        "reasons": "; ".join(prediction.reasons),
        "warnings": "; ".join(prediction.warnings),
        "removal_rating": UNKNOWN,
    }


def write_proteins_csv(path: Path, items: list[RankedProteinV2]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PROTEIN_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(protein_row(item) for item in items)


def write_patches_csv(path: Path, items: list[RankedProteinV2]) -> None:
    fields = [
        "protein_id", "patch_kind", "patch_id", "sequence_positions", "residues",
        "n_residues", "total_accessible_area_a2", "hydrophobic_area_a2", "aromatic_area_a2",
        "contact_score", "positive_charge", "negative_charge",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in items:
            exposure = item.prediction.exposure
            if exposure is None:
                continue
            for kind, patches in (("apolar contact cluster", exposure.contact_clusters),
                                  ("surface region", exposure.patches)):
                for patch in patches:
                    writer.writerow({
                        "protein_id": item.record.protein_id,
                        "patch_kind": kind,
                        "patch_id": patch.patch_id,
                        "sequence_positions": (
                            f"{min(patch.sequence_positions)}-{max(patch.sequence_positions)}"
                            if patch.sequence_positions else ""
                        ),
                        "residues": patch.residues,
                        "n_residues": patch.n_residues,
                        "total_accessible_area_a2": round(patch.total_accessible_area, 1),
                        "hydrophobic_area_a2": round(patch.hydrophobic_area, 1),
                        "aromatic_area_a2": round(patch.aromatic_area, 1),
                        "contact_score": round(patch.contact_score, 3),
                        "positive_charge": round(patch.positive_charge, 2),
                        "negative_charge": round(patch.negative_charge, 2),
                    })


def write_exposure_csv(path: Path, items: list[RankedProteinV2]) -> None:
    fields = [
        "protein_id", "residue_index", "residue_number", "residue", "accessible_area_a2",
        "relative_accessibility", "charge_at_ph", "classification",
    ]
    threshold = 0.25
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in items:
            exposure = item.prediction.exposure
            if exposure is None:
                continue
            for residue in exposure.residues:
                accessible = residue.relative_accessibility >= threshold
                writer.writerow({
                    "protein_id": item.record.protein_id,
                    "residue_index": residue.index,
                    "residue_number": residue.residue_number,
                    "residue": residue.one_letter,
                    "accessible_area_a2": round(residue.accessible_area, 1),
                    "relative_accessibility": round(residue.relative_accessibility, 3),
                    "charge_at_ph": round(residue.charge, 3),
                    "classification": "exposed" if accessible else "buried",
                })


def write_details_json(path: Path, items: list[RankedProteinV2], context: dict) -> None:
    payload = {
        "context": context,
        "proteins": [
            {
                "protein_id": item.record.protein_id,
                "rank": item.rank,
                "layers": {
                    name: {
                        "rating": layer.rating,
                        "index": layer.score,
                        "confidence": layer.confidence,
                        "components": layer.components,
                        "notes": layer.notes,
                    }
                    for name, layer in item.prediction.layers.items()
                },
                "final": {
                    "rating": item.prediction.final_rating,
                    "index": item.prediction.final_index,
                    "confidence": item.prediction.final_confidence,
                },
                "missing_information": item.prediction.missing_information,
                "reasons": item.prediction.reasons,
                "warnings": item.prediction.warnings,
                "metadata": item.prediction.metadata,
                "interaction": (
                    {
                        "debye_length_nm": item.prediction.interaction.debye_length_nm,
                        "surface_potential_mv": item.prediction.interaction.surface_potential_mv,
                        "surface_potential_source": item.prediction.interaction.surface_potential_source,
                        "hydrophobic_drive_kt": item.prediction.interaction.hydrophobic_drive_kt,
                        "electrostatic_min_kt": item.prediction.interaction.electrostatic_min_kt,
                        "electrostatic_barrier_kt": item.prediction.interaction.electrostatic_barrier_kt,
                        "dielectric_self_energy_kt": item.prediction.interaction.dielectric_self_energy_kt,
                        "total_interaction_kt": item.prediction.interaction.total_interaction_kt,
                        "contact_area_a2": item.prediction.interaction.contact_area_a2,
                        "best_separation_nm": item.prediction.interaction.best_separation_nm,
                        "notes": item.prediction.interaction.notes,
                    }
                    if item.prediction.interaction
                    else None
                ),
                "access": (
                    {
                        "kinetic_access_index": item.prediction.access.kinetic_access_index,
                        "surface_availability_index": item.prediction.access.surface_availability_index,
                        "blocking_factors": item.prediction.access.blocking_factors,
                        "predicted_surface_excess_mg_m2": item.prediction.access.predicted_surface_excess_mg_m2,
                        "predicted_depletion_fraction": item.prediction.access.predicted_depletion_fraction,
                        "notes": item.prediction.access.notes,
                    }
                    if item.prediction.access
                    else None
                ),
                "top_contact_clusters": [
                    {
                        "patch_id": patch.patch_id,
                        "residues": patch.residues,
                        "sequence_positions": patch.sequence_positions,
                        "hydrophobic_area_a2": patch.hydrophobic_area,
                        "aromatic_area_a2": patch.aromatic_area,
                        "contact_score": patch.contact_score,
                    }
                    for patch in (
                        item.prediction.exposure.contact_clusters[:5]
                        if item.prediction.exposure
                        else []
                    )
                ],
            }
            for item in items
        ],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def write_cards(path: Path, items: list[RankedProteinV2], limit: int | None = None) -> None:
    lines = [
        "# PS adsorption-potential cards (V0.2)",
        "",
        "> Four layers are reported separately. None of the numbers is a probability, and Removal is never inferred.",
        "",
    ]
    for item in (items[:limit] if limit else items):
        prediction = item.prediction
        layers = prediction.layers
        evidence = prediction.metadata.get("evidence") or {}
        structure = evidence.get("structure") or {}
        override = prediction.metadata.get("direct_experiment_override") or {}
        lines.extend([
            f"## {item.record.protein_id} \u2014 {item.record.name or 'Unnamed protein'}",
            "",
            f"- **Retrieved identity:** {evidence.get('identified_as') or 'not resolved'}"
            f" \u00b7 {evidence.get('structure_identifier') or 'no structure'}"
            f" ({evidence.get('structure_grade') or 'no evidence'},"
            f" {evidence.get('structure_stars') or 0}/5 stars)",
            f"- **Evidence match:** identity {evidence.get('structure_identity', 0) * 100:.0f}%,"
            f" coverage {evidence.get('structure_coverage', 0) * 100:.0f}%"
            + (f", model region {structure.get('template_region')}" if structure.get("template_region") else ""),
        ])
        if override:
            lines.append(
                f"- **DIRECT EXPERIMENTAL EVIDENCE ({override.get('outcome_label')}):** "
                f"{override.get('outcome_detail')} \u2014 {override.get('source')}"
            )
        lines.extend([
            f"- **Intrinsic PS-contact potential:** {layers['intrinsic'].rating}"
            + ("" if layers['intrinsic'].score is None else f" (index {layers['intrinsic'].score:.0f}/100)")
            + f" \u00b7 confidence {layers['intrinsic'].confidence}",
            f"- **Protein\u2013surface compatibility:** {layers['compatibility'].rating}"
            + ("" if layers['compatibility'].score is None else f" (index {layers['compatibility'].score:.0f}/100)"),
            f"- **Condition compatibility:** {layers['condition'].rating}"
            + ("" if layers['condition'].score is None else f" (index {layers['condition'].score:.0f}/100)"),
            f"- **Final adsorption potential:** **{prediction.final_rating}** \u00b7 confidence {prediction.final_confidence}",
            "- Removal: **Unknown**",
            "",
            f"- Plastic surface: {item.surface.label} ({item.surface.polymer}, {item.surface.form or 'form not stated'}, "
            f"{item.surface.functional_group})",
            f"- Conditions: pH {item.environment.ph}, I = {item.environment.ionic_strength_m} M, "
            f"T = {item.environment.temperature_c} \u00b0C, incubation {item.environment.incubation_time_h} h",
        ])
        if structure.get("alternatives"):
            lines.append(
                "- Other candidate structures considered: "
                + "; ".join(
                    f"{alt.get('identifier')} ({alt.get('grade')}, id {alt.get('identity')}, cov {alt.get('coverage')})"
                    for alt in structure["alternatives"][:4]
                )
            )
        if evidence.get("structure_notes"):
            lines.append("- Structure notes: " + "; ".join(evidence["structure_notes"][:3]))
        if prediction.interaction is not None:
            interaction = prediction.interaction
            lines.extend([
                f"- Contact patch: {interaction.contact_area_a2:.0f} \u00c5\u00b2; hydrophobic drive "
                f"{interaction.hydrophobic_drive_kt:+.1f} kT; screened electrostatics "
                f"{interaction.electrostatic_min_kt:+.1f} kT; total {interaction.total_interaction_kt:+.1f} kT",
                f"- Debye length {interaction.debye_length_nm:.2f} nm; diffuse-layer potential "
                f"{interaction.surface_potential_mv:+.1f} mV",
            ])
        if prediction.missing_information:
            lines.append(f"- Missing information: {'; '.join(prediction.missing_information)}")
        if prediction.reasons:
            lines.append(f"- Main drivers: {'; '.join(prediction.reasons)}")
        if prediction.warnings:
            lines.append(f"- Caveats: {'; '.join(prediction.warnings)}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_html(path: Path, items: list[RankedProteinV2], context: dict, config: dict) -> None:
    def esc(value: object) -> str:
        return html.escape(str(value))

    def pill(rating: str) -> str:
        key = {
            "Very High": "vh", "High": "high", "Medium\u2013High": "mh", "Medium": "med",
            "Low\u2013Medium": "lm", "Low": "low", "Very Low": "vl", UNKNOWN: "unknown",
        }.get(rating, "unknown")
        return f"<span class='pill {key}'>{esc(rating)}</span>"

    rows = []
    for item in items:
        prediction = item.prediction
        layers = prediction.layers
        rows.append(
            "<tr>"
            f"<td>{item.rank}</td><td>{esc(item.record.protein_id)}</td>"
            f"<td class='seq'>{esc(prediction.metadata.get('mode', ''))}</td>"
            f"<td>{pill(layers['intrinsic'].rating)}</td>"
            f"<td>{pill(layers['compatibility'].rating)}</td>"
            f"<td>{pill(layers['condition'].rating)}</td>"
            f"<td>{pill(prediction.final_rating)}</td>"
            f"<td>{esc(prediction.final_confidence)}</td>"
            f"<td>{'' if prediction.interaction is None else f'{prediction.interaction.total_interaction_kt:+.1f}'}</td>"
            f"<td>{esc('; '.join(prediction.missing_information))}</td>"
            f"<td>{esc('; '.join(prediction.reasons[:2]))}</td>"
            "</tr>"
        )
    surface = context.get("surface", {})
    environment = context.get("environment", {})
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PS adsorption-potential report (V0.2)</title>
<style>
:root{{--ink:#17202a;--muted:#667085;--paper:#f7f8f5;--card:#fff}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--paper);color:var(--ink);font:15px/1.55 system-ui,"Microsoft YaHei",sans-serif}}
main{{max-width:1500px;margin:auto;padding:36px 22px}} h1{{font-size:clamp(26px,3.5vw,42px);margin:0 0 8px}}
.lede{{color:var(--muted);max-width:1000px}}
.notice{{background:#fff5d9;border-left:4px solid #ad6b00;padding:14px 18px;margin:22px 0;border-radius:8px}}
.facts{{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px;margin:18px 0 30px}}
.facts div{{background:var(--card);padding:14px 16px;border-radius:12px;box-shadow:0 4px 16px #17202a12}}
.facts b{{display:block;font-size:12px;text-transform:uppercase;color:var(--muted);margin-bottom:4px}}
.table-wrap{{overflow:auto;background:white;border-radius:14px;box-shadow:0 5px 20px #17202a12}}
table{{border-collapse:collapse;width:100%;min-width:1200px}}
th,td{{padding:9px 11px;text-align:left;border-bottom:1px solid #e7e8e5;vertical-align:top;font-size:14px}}
th{{position:sticky;top:0;background:#202b35;color:white}}
.seq{{font-family:ui-monospace,Consolas,monospace}}
.pill{{padding:2px 8px;border-radius:99px;color:white;font-weight:600;white-space:nowrap;font-size:12.5px}}
.vh{{background:#14432c}} .high{{background:#26734d}} .mh{{background:#4c8a5a}} .med{{background:#ad6b00}}
.lm{{background:#c08a2e}} .low{{background:#a13d3d}} .vl{{background:#6b2020}} .unknown{{background:#6b7280}}
footer{{color:var(--muted);margin-top:22px}}
</style></head><body><main>
<h1>PS adsorption-potential report (V0.2)</h1>
<p class="lede">{len(items)} protein(s) \u00b7 {esc(config.get('model_name',''))} v{esc(config.get('model_version',''))} \u00b7
protein \u00d7 plastic surface \u00d7 environment</p>
<div class="notice"><b>Scope:</b> this model reports four separate layers. None of them is a calibrated binding
probability, none of them is a removal prediction, and a final rating of <i>Unknown</i> means the inputs cannot
support an adsorption call.</div>
<div class="facts">
<div><b>Plastic surface</b>{esc(surface.get('label',''))} \u00b7 {esc(surface.get('polymer',''))} \u00b7
{esc(surface.get('form') or 'form not stated')} \u00b7 {esc(surface.get('functional_group',''))}
<br>charge density {esc(surface.get('charge_density_c_m2'))} C/m\u00b2
<br>source: {esc(surface.get('charge_density_source',''))}</div>
<div><b>Environment</b>pH {esc(environment.get('ph'))} \u00b7 I = {esc(environment.get('ionic_strength_m'))} M
<br>Debye length {esc(environment.get('debye_length_nm'))} nm
<br>T = {esc(environment.get('temperature_c'))} \u00b0C \u00b7 {esc(environment.get('buffer',''))}</div>
<div><b>Conditions supplied</b>protein {esc(environment.get('protein_concentration_mg_ml'))} mg/mL \u00b7
plastic {esc(environment.get('plastic_concentration_mg_ml'))} mg/mL
<br>volume {esc(environment.get('solution_volume_ml'))} mL \u00b7 incubation {esc(environment.get('incubation_time_h'))} h</div>
</div>
<div class="table-wrap"><table><thead><tr>
<th>#</th><th>ID</th><th>mode</th><th>Intrinsic</th><th>Surface</th><th>Condition</th><th>Final</th>
<th>Conf.</th><th>\u0394G (kT)</th><th>Missing information</th><th>Main drivers</th>
</tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<footer>Archive run_manifest.json together with the experimental record. Intrinsic, compatibility and condition
layers must be reported separately; collapsing them back into one number re-creates the V1 failure mode.</footer>
</main></body></html>"""
    path.write_text(document, encoding="utf-8")


def write_manifest(path: Path, manifest: dict) -> None:
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

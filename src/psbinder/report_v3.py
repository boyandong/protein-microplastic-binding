"""The redesigned report: three branches, never merged, with value provenance.

Every quantity in the output is labelled as one of:

``measured``    supplied by the user or reported by a study
``retrieved``   fetched from a database (structure, annotation, chemistry)
``inferred``    derived by a documented calculation from the above
``predicted``   produced by a model, prior or learned, with no measurement behind it
``unknown``     not available

The model-only assessment, the experimental evidence and the comparison are
printed as three separate sections. The evidence-informed assessment is added
*after* them and never replaces the model-only prediction.
"""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path

from .models import UNKNOWN

ORIGIN_LABEL = {
    "measured": "measured",
    "retrieved": "retrieved",
    "inferred": "inferred",
    "predicted": "predicted",
    "unknown": "unknown",
}


def _fmt(value, digits: int = 3, unit: str = "") -> str:
    if value is None:
        return "Unknown"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)):
        text = f"{value:.{digits}g}" if abs(value) < 1e-3 or abs(value) >= 1e5 else f"{value:.{digits}f}".rstrip("0").rstrip(".")
        return f"{text}{(' ' + unit) if unit else ''}"
    return str(value)


def render_analysis_text(analysis, *, include_evidence: bool = True, surface=None,
                         environment=None) -> str:
    """The required section layout, as plain text.

    ``surface`` and ``environment`` are passed in rather than read off
    ``analysis`` so that the same renderer works for a bare model-only assessment.
    """
    model = analysis.model_only
    conflict = analysis.conflict
    synthesis = analysis.synthesis

    lines: list[str] = []
    add = lines.append

    add("=" * 78)
    add(f"PROTEIN {model.protein_id}")
    add("=" * 78)
    add("")

    # ---------------- MODEL-ONLY ------------------------------------------
    assessment_state = model.overall_state
    add("MODEL-ONLY ASSESSMENT  [predicted]")
    if assessment_state == "available":
        add(f"  Overall assessment     : {model.rating}  ({model.rating_qualifier})")
    else:
        add(f"  Overall assessment     : {model.rating}")
        add("    no studied branch could run: the structure-supported branch is unavailable and no trained")
        add("    deep model is loaded. The sequence heuristic is a prior and does not carry the verdict.")
    add(f"  Confidence             : {model.confidence}")
    if model.uncertainty:
        add(f"  Limiting factor        : {model.uncertainty.limiting_factor}")
    if model.model_score is None:
        add("  Model score            : not issued (no studied branch produced one)")
    else:
        add(f"  Model score            : {_fmt(model.model_score)}"
            "   <- uncalibrated_propensity, NOT a probability")
    add("  Calibrated probability : "
        f"{_fmt(model.calibrated_probability) if model.calibrated_probability is not None else 'unavailable'}")
    add(f"    calibration state    : {model.calibration.get('state', 'unavailable')}")
    for note in (model.calibration.get("notes") or [])[:1]:
        add(f"    {note}")
    add("")
    add(f"  Endpoint               : {model.endpoint}")
    add(f"    applicable prior     : {model.applicable_prior}"
        f"  ({'applicable' if model.prior_applicable else 'NOT applicable to this endpoint'})")
    add("")
    add("  Branch capability")
    for name, capability in model.branch_capabilities.items():
        add(f"    {name:<26} {capability.get('state', 'unknown'):<12} {capability.get('method', '')}")
        if capability.get("role"):
            add(f"      role  : {capability['role']}")
        if capability.get("caveat"):
            add(f"      caveat: {capability['caveat']}")
    add("")
    add("  Known-mechanism prediction  [inferred]")
    for contribution in model.mechanism.contributions:
        note = contribution.signed_label
        add(f"    {contribution.name:<32} {_fmt(contribution.value, 3):>9} {contribution.unit:<4} "
            f"[{contribution.provenance}] {note}")
    add(f"    {'TOTAL':<32} {_fmt(model.mechanism.total_kt, 3):>9} kT")
    add(f"    prior logit {_fmt(model.mechanism.prior_logit)}, "
        f"prior score {_fmt(model.mechanism.prior_score)} (uncalibrated propensity)")
    add(f"    weakest coefficient provenance: {model.mechanism.weakest_provenance}")
    add("")
    if model.sequence_branch is not None:
        add("  Sequence-only branch (runs when no structure is available)")
        for contribution in model.sequence_branch.contributions:
            add(f"    {contribution.name:<32} {_fmt(contribution.value, 3):>9} {contribution.unit:<4} "
                f"[{contribution.provenance}]")
        add(f"    sequence band: {model.sequence_branch.rating}"
            "  (ordinal; this branch produces no probability)")
        for note in model.sequence_branch.notes[:2]:
            add(f"    note: {note}")
        add("")
    add("  Deep-model correction")
    add(f"    state            : {model.learned.state}")
    add(f"    backend          : {model.learned.backend}")
    add(f"    residual (logit) : {_fmt(model.learned.residual_logit, 3)}  "
        f"(bounded by lambda_max = {_fmt(model.learned.lambda_max, 2)})")
    for note in model.learned.notes[:2]:
        add(f"    note             : {note}")
    add("")
    add(f"  Final model-only score : {_fmt(model.model_score)}  -> {model.rating}"
        f"  ({model.rating_qualifier})")
    add("")

    if not include_evidence:
        return "\n".join(lines)

    # ---------------- PROTEIN EVIDENCE ------------------------------------
    retrieval = analysis.evidence_retrieval or {}
    add("PROTEIN EVIDENCE")
    add(f"  Exact identity      : {retrieval.get('identified_as') or 'not resolved'}")
    add(f"  Identity method     : {retrieval.get('identity_method') or 'unknown'}  [retrieved]")
    add(f"  Structure source    : {retrieval.get('structure_identifier') or 'none'}"
        f" ({retrieval.get('structure_method') or 'n/a'})  [retrieved]")
    add(f"  Structure grade     : {model.structure_grade} ({model.structure_stars}/5 stars)"
        f"  identity {_fmt(retrieval.get('structure_identity'))},"
        f" coverage {_fmt(retrieval.get('structure_coverage'))}")
    region = retrieval.get("structure_template_region")
    if region:
        add(f"  Mapped region       : model residues {region}  [inferred]")
    alternatives = retrieval.get("structure_alternatives") or []
    if alternatives:
        add("  Homolog evidence    : " + "; ".join(
            f"{item.get('identifier')} ({item.get('grade')}, id {_fmt(item.get('identity'), 2)}, "
            f"cov {_fmt(item.get('coverage'), 2)})" for item in alternatives[:4]
        ))
    add("")

    # ---------------- PLASTIC / SURFACE -----------------------------------
    if surface is not None:
        add("PLASTIC / SURFACE")
        add(f"  Polymer             : {surface.polymer}  [measured]")
        add(f"  Surface chemistry   : {surface.functional_group}  [measured]")
        add(f"  Surface form        : {surface.form or 'not stated'}")
        add(f"  Particle size       : {_fmt(surface.particle_diameter_nm, 4, 'nm')}")
        add(f"  Contact angle       : {_fmt(surface.water_contact_angle_deg, 3, 'deg')}")
        origin = "measured" if model.surface_charge_provenance == "measured" else "retrieved"
        add(f"  Surface charge      : {_fmt(model.resolved_surface_charge_c_m2, 4, 'C/m2')}  [{origin}]")
        add(f"    source            : {model.surface_charge_source or 'unavailable'}")
        add(f"    is a preset       : {'yes' if model.surface_charge_is_preset else 'no'}"
            "   (a preset is a literature value for a reference material, not a measurement of this sample)")
        if model.surface_potential_mv is not None:
            add(f"    diffuse-layer potential: {_fmt(model.surface_potential_mv, 3, 'mV')}  [inferred]")
        if model.debye_length_nm is not None:
            add(f"    Debye length      : {_fmt(model.debye_length_nm, 3, 'nm')}  [inferred]")
        add("")

    # ---------------- ENVIRONMENT -----------------------------------------
    if environment is not None:
        add("ENVIRONMENT")
        add(f"  pH                  : {_fmt(environment.ph, 3)}  [measured]")
        add(f"  Ionic strength      : {_fmt(environment.ionic_strength_m, 3, 'M')}")
        add(f"  Temperature         : {_fmt(environment.temperature_c, 3, 'C')}")
        add(f"  Protein conc.       : {_fmt(environment.protein_concentration_mg_ml, 3, 'mg/mL')}  [measured]")
        add(f"  Plastic conc.       : {_fmt(environment.plastic_concentration_mg_ml, 3, 'mg/mL')}")
        add(f"  Incubation time     : {_fmt(environment.incubation_time_h, 3, 'h')}")
        add(f"  Missing variables   : {'; '.join(model.missing_information) or 'none'}")
        add("")

    # ---------------- EXPERIMENTAL EVIDENCE -------------------------------
    add("EXPERIMENTAL EVIDENCE  [measured, retrieved from the literature]")
    if not analysis.evidence:
        add("  none matched this protein and surface")
    for index, observation in enumerate(analysis.evidence, start=1):
        targets = "; ".join(
            f"{target.kind}={target.qualitative_label}"
            + (f" ({_fmt(target.value)} {target.unit})" if target.value is not None else "")
            + f" [{target.measurement_type}]"
            for target in observation.targets
        ) or "no endpoint recorded"
        add(f"  Study {index}: {observation.observation_id}")
        add(f"    result          : {targets}")
        add(f"    condition match : protein={observation.conditions.get('_protein_match')}, "
            f"surface={observation.conditions.get('_surface_match')}, "
            f"condition={observation.conditions.get('_condition_match')}")
        quality = observation.quality.score()
        add(f"    evidence quality: {_fmt(quality, 2) if quality is not None else 'not assessed'}"
            f"  review_status={observation.review_status}  split={observation.split}")
        failures = observation.quality.failed()
        if failures:
            add(f"    quality caveats : {'; '.join(failures[:3])}")
        add(f"    source          : {observation.citation}")
    add("")

    # ---------------- COMPARISON ------------------------------------------
    add("MODEL <-> EVIDENCE COMPARISON")
    add(f"  Agreement           : {conflict.agreement}")
    add(f"  Detail              : {conflict.agreement_detail}")
    if conflict.drivers:
        add("  Possible disagreement drivers:")
        for position, driver in enumerate(conflict.drivers, start=1):
            add(f"    {position}. [{driver.axis}] {driver.possible_explanation}")
    if conflict.unverifiable:
        add(f"  Could not be checked : {'; '.join(conflict.unverifiable)}")
    add("")

    # ---------------- SYNTHESIS -------------------------------------------
    add("FINAL SYNTHESIS")
    add(f"  Model-only assessment      : {synthesis['model_only_assessment']}"
        f" (confidence {synthesis['model_only_confidence']})")
    add(f"  Evidence-informed assessment: {synthesis['evidence_informed_assessment']}")
    add(f"  Basis                      : {conflict.basis}")
    add(f"  Main uncertainty           : {synthesis['main_uncertainty']}")
    add(f"  Most informative next experiment: {synthesis['most_informative_next_experiment']}")
    add("")
    add(f"  {synthesis['statement']}")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# CSV
# --------------------------------------------------------------------------

SUMMARY_FIELDS = [
    "protein_id", "rank",
    # model-only
    "model_only_rating", "model_only_rating_qualifier", "model_only_score",
    "calibrated_probability", "calibration_state", "model_only_confidence",
    "limiting_uncertainty_factor",
    "sequence_branch_state", "sequence_heuristic_band", "structure_branch_state",
    "deep_branch_state", "overall_assessment_state",
    "mechanism_total_kt", "mechanism_prior_score", "mechanism_rating",
    "weakest_coefficient_provenance",
    "learned_state", "learned_residual_logit",
    # evidence
    "retrieved_identity", "structure_identifier", "structure_grade", "structure_stars",
    "structure_identity", "structure_coverage", "structure_region",
    "evidence_count", "closest_observation", "closest_outcome", "closest_quality",
    "closest_review_status", "closest_split",
    # comparison
    "agreement", "disagreement_magnitude", "evidence_informed_assessment",
    "driver_axes", "main_uncertainty", "next_experiment",
    # endpoints
    "binding", "aggregation", "removal",
    "missing_information",
]


def _target_label(observation, kind: str) -> str:
    if observation is None:
        return UNKNOWN
    target = observation.target(kind)
    if target is None:
        return UNKNOWN
    if target.value is not None and target.unit:
        return f"{target.qualitative_label} ({target.value} {target.unit})"
    return target.qualitative_label


def summary_row(item) -> dict:
    analysis = item.analysis
    model = analysis.model_only
    conflict = analysis.conflict
    retrieval = analysis.evidence_retrieval or {}
    closest = analysis.evidence[0] if analysis.evidence else None
    quality = closest.quality.score() if closest is not None else None
    return {
        "protein_id": model.protein_id,
        "rank": item.rank,
        "model_only_rating": model.rating,
        "model_only_rating_qualifier": model.rating_qualifier,
        "model_only_score": "" if model.model_score is None else round(model.model_score, 4),
        "calibrated_probability": (
            "" if model.calibrated_probability is None else round(model.calibrated_probability, 4)
        ),
        "calibration_state": model.calibration.get("state", "unavailable"),
        "model_only_confidence": model.confidence,
        "limiting_uncertainty_factor": model.uncertainty.limiting_factor if model.uncertainty else "",
        "sequence_branch_state": model.sequence_branch_state,
        "sequence_heuristic_band": (
            model.sequence_branch.rating if model.sequence_branch else ""
        ),
        "deep_branch_state": model.deep_branch_state,
        "overall_assessment_state": model.overall_state,
        "sequence_branch_rating": model.sequence_branch.rating if model.sequence_branch else "",
        "structure_branch_state": model.structure_branch_state,
        "mechanism_total_kt": round(model.mechanism.total_kt, 3),
        "mechanism_prior_score": (
            "" if model.mechanism.prior_score is None else round(model.mechanism.prior_score, 4)
        ),
        "mechanism_rating": model.mechanism.rating,
        "weakest_coefficient_provenance": model.mechanism.weakest_provenance,
        "learned_state": model.learned.state,
        "learned_residual_logit": round(model.learned.residual_logit, 4),
        "retrieved_identity": retrieval.get("identified_as", ""),
        "structure_identifier": retrieval.get("structure_identifier", ""),
        "structure_grade": retrieval.get("structure_grade", ""),
        "structure_stars": retrieval.get("structure_stars", ""),
        "structure_identity": retrieval.get("structure_identity", ""),
        "structure_coverage": retrieval.get("structure_coverage", ""),
        "structure_region": retrieval.get("structure_template_region", ""),
        "evidence_count": len(analysis.evidence),
        "closest_observation": closest.observation_id if closest else "",
        "closest_outcome": _target_label(closest, "binding"),
        "closest_quality": "" if quality is None else round(quality, 3),
        "closest_review_status": closest.review_status if closest else "",
        "closest_split": closest.split if closest else "",
        "agreement": conflict.agreement,
        "disagreement_magnitude": (
            "" if conflict.disagreement_magnitude is None else round(conflict.disagreement_magnitude, 2)
        ),
        "evidence_informed_assessment": conflict.evidence_informed_assessment,
        "driver_axes": "; ".join(driver.axis for driver in conflict.drivers),
        "main_uncertainty": conflict.main_uncertainty,
        "next_experiment": conflict.next_experiment,
        "binding": _target_label(closest, "binding"),
        "aggregation": _target_label(closest, "aggregation"),
        "removal": _target_label(closest, "removal"),
        "missing_information": "; ".join(model.missing_information),
    }


def write_summary_csv(path: Path, items: list) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for item in items:
            writer.writerow(summary_row(item))


def write_details(path: Path, items: list, context: dict) -> None:
    payload = {"context": context, "proteins": [item.analysis.as_dict() for item in items]}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def write_cards(path: Path, items: list) -> None:
    blocks: list[str] = [
        "# Evidence-aware adsorption assessment",
        "",
        "> Three branches are reported separately and are never merged: the model-only prediction, the",
        "> experimental evidence, and the comparison between them.",
        "",
    ]
    for item in items:
        blocks.append(render_analysis_text(
            item.analysis, surface=item.surface, environment=item.environment
        ))
        blocks.append("")
    path.write_text("\n".join(blocks), encoding="utf-8")


# --------------------------------------------------------------------------
# HTML
# --------------------------------------------------------------------------

ORIGIN_CLASS = {
    "measured": "measured",
    "retrieved": "retrieved",
    "inferred": "inferred",
    "predicted": "predicted",
    "unknown": "unknown",
}


def _badge(origin: str) -> str:
    return f"<span class='badge {ORIGIN_CLASS.get(origin, 'unknown')}'>{html.escape(origin)}</span>"


def write_html(path: Path, items: list, context: dict, config: dict, ledger: dict | None = None) -> None:
    def esc(value) -> str:
        return html.escape(str(value))

    sections: list[str] = []
    for item in items:
        analysis = item.analysis
        model = analysis.model_only
        conflict = analysis.conflict
        retrieval = analysis.evidence_retrieval or {}

        contribution_rows = "".join(
            f"<tr><td class='seq'>{esc(c.name)}</td>"
            f"<td class='num'>{c.value:+.3f}</td><td>{esc(c.unit)}</td>"
            f"<td>{_badge('inferred')}</td><td>{esc(c.provenance)}</td>"
            f"<td class='note'>{esc('; '.join(c.notes[:1]))}</td></tr>"
            for c in model.mechanism.contributions
        )
        evidence_blocks = []
        for index, observation in enumerate(analysis.evidence, start=1):
            targets = "".join(
                f"<li><b>{esc(t.kind)}</b>: {esc(t.qualitative_label)}"
                + (f" ({esc(t.value)} {esc(t.unit)})" if t.value is not None else "")
                + f" <span class='mut'>[{esc(t.measurement_type)}]</span></li>"
                for t in observation.targets
            ) or "<li>no endpoint recorded</li>"
            quality = observation.quality.score()
            evidence_blocks.append(
                f"<div class='evidence'><h4>Study {index}: {esc(observation.observation_id)} "
                f"{_badge('measured')}</h4><ul>{targets}</ul>"
                f"<p class='mut'>condition match: protein={esc(observation.conditions.get('_protein_match'))}, "
                f"surface={esc(observation.conditions.get('_surface_match'))}, "
                f"condition={esc(observation.conditions.get('_condition_match'))}<br>"
                f"evidence quality: {esc('n/a' if quality is None else f'{quality:.2f}')} &middot; "
                f"review_status={esc(observation.review_status)} &middot; split={esc(observation.split)}<br>"
                f"source: {esc(observation.citation)}</p></div>"
            )
        driver_items = "".join(
            f"<li><b>[{esc(d.axis)}]</b> {esc(d.possible_explanation)} "
            f"<span class='mut'>({esc(d.confidence)})</span></li>"
            for d in conflict.drivers
        ) or "<li>none identified</li>"

        sections.append(f"""
<section class="protein">
  <h2>{esc(model.protein_id)}</h2>
  <div class="cols">
    <div class="card">
      <h3>Model-only assessment {_badge('predicted')}</h3>
      <p class="big">{esc(model.rating)}</p>
      <p class="mut">confidence {esc(model.confidence)}
        {f"&middot; limiting factor: {esc(model.uncertainty.limiting_factor)}" if model.uncertainty else ""}</p>
      <table>
        <tr><th>known-mechanism term</th><th>kT</th><th>unit</th><th>origin</th><th>coefficient</th><th>note</th></tr>
        {contribution_rows}
        <tr class="total"><td>TOTAL</td><td class="num">{model.mechanism.total_kt:+.3f}</td>
            <td>kT</td><td>{_badge('inferred')}</td><td></td><td></td></tr>
      </table>
      <p class="mut">prior score (uncalibrated) {esc(f"{model.mechanism.prior_score:.3f}" if model.mechanism.prior_score is not None else "n/a")}
        &middot; weakest coefficient provenance: <b>{esc(model.mechanism.weakest_provenance)}</b></p>
      <p class="mut">deep-model correction: state <b>{esc(model.learned.state)}</b>,
        residual {model.learned.residual_logit:+.3f} logit
        (bounded by &lambda;<sub>max</sub> = {model.learned.lambda_max:g})</p>
      <p class="final">model score (not a probability): {esc(f"{model.model_score:.3f}" if model.model_score is not None else "Unknown")}
        &rarr; <b>{esc(model.rating)}</b></p>
    </div>
    <div class="card">
      <h3>Evidence</h3>
      <p class="mut">identity {esc(retrieval.get('identified_as') or 'not resolved')} &middot;
        structure {esc(retrieval.get('structure_identifier') or 'none')}
        ({esc(retrieval.get('structure_grade') or 'none')}, {esc(retrieval.get('structure_stars') or 0)}/5 stars)
        {_badge('retrieved')}</p>
      <p class="mut">identity {esc(f"{retrieval.get('structure_identity'):.2f}" if isinstance(retrieval.get('structure_identity'), float) else retrieval.get('structure_identity') or 'n/a')}
        &middot; coverage {esc(f"{retrieval.get('structure_coverage'):.2f}" if isinstance(retrieval.get('structure_coverage'), float) else retrieval.get('structure_coverage') or 'n/a')}
        {f"&middot; region {esc(retrieval.get('structure_template_region'))}" if retrieval.get('structure_template_region') else ""}</p>
      {''.join(evidence_blocks) or "<p class='mut'>no published observation matched this system</p>"}
    </div>
  </div>
  <div class="card compare">
    <h3>Model &harr; evidence comparison</h3>
    <p><b>Agreement:</b> {esc(conflict.agreement)} &mdash; {esc(conflict.agreement_detail)}</p>
    <p><b>Evidence-informed assessment:</b> {esc(conflict.evidence_informed_assessment)}
      <span class="mut">(the model-only prediction above is not modified)</span></p>
    <p><b>Possible disagreement drivers:</b></p>
    <ul>{driver_items}</ul>
    {f"<p class='mut'>could not be checked: {esc('; '.join(conflict.unverifiable))}</p>" if conflict.unverifiable else ""}
    <p><b>Main uncertainty:</b> {esc(conflict.main_uncertainty)}</p>
    <p><b>Most informative next experiment:</b> {esc(conflict.next_experiment)}</p>
    <p><b>Binding / aggregation / removal:</b> {esc(summary_binding(analysis))} &middot;
      {esc(summary_target(analysis, 'aggregation'))} &middot; {esc(summary_target(analysis, 'removal'))}</p>
  </div>
</section>""")

    provenance_legend = "".join(
        f"{_badge(name)} " for name in ("measured", "retrieved", "inferred", "predicted", "unknown")
    )
    ledger_note = ""
    if ledger:
        ledger_note = (
            f"<p class='mut'>coefficient ledger: {esc(ledger['counts_by_provenance'])} &middot; "
            f"{esc(ledger['warning'])}</p>"
        )
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Evidence-aware adsorption assessment</title>
<style>
:root{{--ink:#17202a;--muted:#667085;--paper:#f7f8f5;--card:#fff;--line:#e7e8e5}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--paper);color:var(--ink);font:15px/1.55 system-ui,"Microsoft YaHei",sans-serif}}
main{{max-width:1400px;margin:auto;padding:32px 20px}}
h1{{font-size:clamp(24px,3.2vw,38px);margin:0 0 6px}}
h2{{font-size:22px;margin:30px 0 12px;border-bottom:2px solid var(--line);padding-bottom:6px}}
h3{{font-size:15px;text-transform:uppercase;letter-spacing:.04em;color:var(--muted);margin:0 0 10px}}
.lede{{color:var(--muted);max-width:1000px}}
.notice{{background:#fff5d9;border-left:4px solid #ad6b00;padding:13px 16px;margin:20px 0;border-radius:8px}}
.cols{{display:grid;grid-template-columns:repeat(auto-fit,minmax(430px,1fr));gap:14px}}
.card{{background:var(--card);padding:16px;border-radius:12px;box-shadow:0 4px 16px #17202a12}}
.compare{{margin-top:14px}}
table{{border-collapse:collapse;width:100%;font-size:13.5px}}
th,td{{padding:6px 8px;text-align:left;border-bottom:1px solid var(--line);vertical-align:top}}
th{{color:var(--muted);font-weight:600}}
td.num{{text-align:right;font-variant-numeric:tabular-nums}}
tr.total td{{font-weight:700;border-top:2px solid var(--line)}}
.seq{{font-family:ui-monospace,Consolas,monospace}}
.note{{color:var(--muted);font-size:12.5px}}
.mut{{color:var(--muted)}}
.big{{font-size:30px;margin:2px 0 4px;font-weight:700}}
.final{{margin-top:10px;padding-top:8px;border-top:1px solid var(--line)}}
.badge{{display:inline-block;padding:1px 7px;border-radius:99px;font-size:11px;font-weight:600;color:#fff;text-transform:uppercase;letter-spacing:.03em}}
.measured{{background:#26734d}} .retrieved{{background:#2f6f9f}} .inferred{{background:#7a5ca8}}
.predicted{{background:#ad6b00}} .unknown{{background:#6b7280}}
.evidence{{border-left:3px solid #2f6f9f;padding:6px 10px;margin:8px 0;background:#f4f8fb;border-radius:6px}}
.evidence h4{{margin:0 0 4px;font-size:13.5px}}
.evidence ul{{margin:4px 0;padding-left:18px}}
footer{{color:var(--muted);margin-top:26px;font-size:13px}}
</style></head><body><main>
<h1>Evidence-aware adsorption assessment</h1>
<p class="lede">{len(items)} protein(s) &middot; {esc(config.get('model_name',''))} v{esc(config.get('model_version',''))}
&middot; retrieve &rarr; evaluate &rarr; predict independently &rarr; compare &rarr; explain &rarr; synthesise</p>
<div class="notice"><b>How to read this:</b> the model-only prediction and the experimental evidence are produced
independently and are never merged. The comparison section explains any disagreement. Every quantity is tagged
{provenance_legend} so a measured value is never mistaken for a prediction. Removal is never inferred from binding.</div>
{ledger_note}
{''.join(sections)}
<footer>Archive <code>run_manifest.json</code>, <code>details.json</code> and the coefficient ledger with the
experimental record.</footer>
</main></body></html>"""
    path.write_text(document, encoding="utf-8")


def summary_binding(analysis) -> str:
    return f"binding: {summary_target(analysis, 'binding')}"


def summary_target(analysis, kind: str) -> str:
    for observation in analysis.evidence:
        target = observation.target(kind)
        if target is not None:
            return f"{kind}: {target.qualitative_label}"
    return f"{kind}: Unknown"


def write_manifest(path: Path, manifest: dict) -> None:
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

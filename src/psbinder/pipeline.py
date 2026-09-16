"""V0.2 pipeline: protein x plastic surface x environment -> four layers."""

from __future__ import annotations

from pathlib import Path

from .environment import ionic_strength_from_composition
from .evidence import EvidenceBundle, grade_stars
from .features import window_features
from .geometry import AROMATIC, HYDROPHOBIC, clamp
from .interaction import PLASTIC_DIELECTRIC, born_transfer_energy_kt, evaluate_interaction
from .layers import (
    access_layer,
    compatibility_layer,
    condition_layer,
    final_layer,
    intrinsic_layer,
    rating_from_index,
)
from .models import (
    UNKNOWN,
    AccessResult,
    Environment,
    ExposureAnalysis,
    InteractionResult,
    LayerResult,
    PlasticSurface,
    Prediction,
    ProteinRecord,
    RankedProteinV2,
    StructureSource,
)
from .plastic import resolve_surface_charge
from .structio import discover_structure, fetch_structure, parse_pdb
from .surface import analyse_exposure, analyse_region_exposure, patch_composition

DEFAULT_CONSTANTS: dict[str, float] = {
    "dielectric_water": 78.4,
    "plastic_dielectric": 2.5,
    "hydrophobic_kt_per_a2": 0.02,
    "aromatic_kt_per_a2": 0.03,
    "hbond_kt_per_a2": 0.008,
    "contact_area_sufficiency_a2": 300.0,
    "self_penalty_normaliser_kt": 12.0,
    "compatibility_midpoint_kt": -8.0,
    "compatibility_slope_kt": 3.5,
    "access_midpoint_kt": 1.0,
    "access_slope_kt": 3.0,
    "access_blocking_threshold": 0.35,
    "monolayer_surface_excess_mg_m2": 2.0,
    "min_footprints_for_detectable_coverage": 1.0,
    "intrinsic_weight_hydrophobic": 0.40,
    "intrinsic_weight_aromatic": 0.20,
    "intrinsic_weight_hbond": 0.15,
    "intrinsic_weight_contact_area": 0.25,
    "peptide_max_length": 50,
    "peptide_window_sizes": [9, 15, 21, 31],
}


def constants_from_config(config: dict) -> dict[str, float]:
    merged = dict(DEFAULT_CONSTANTS)
    merged.update(config.get("constants", {}))
    return merged


def analyse_structure(
    record: ProteinRecord,
    ph: float,
    structure_dir: str | Path | None,
    fetch_missing: bool,
    fetch_dir: str | Path | None,
    chain_id: str | None = None,
    point_count: int = 92,
    evidence: EvidenceBundle | None = None,
) -> tuple[ExposureAnalysis | None, StructureSource, list[str]]:
    """Locate coordinates, compute exposure, and report how they were obtained.

    When an evidence bundle is supplied, its retrieved structure is used and the
    exposure is restricted to the region of the model that actually matches the
    query. Otherwise a local file is used and nothing is downloaded.
    """
    notes: list[str] = []
    path: Path | None = None

    if evidence is not None and evidence.structure.available:
        path = Path(evidence.structure.path)
        source = StructureSource(
            kind="predicted" if evidence.structure.source_kind == "alphafold" else "experimental",
            identifier=evidence.structure.identifier,
            path=str(path),
            method=evidence.structure.method,
            resolution_a=evidence.structure.resolution_a,
            note=(
                f"retrieved evidence grade {evidence.structure.grade} "
                f"({evidence.structure.stars}/5 stars); identity "
                f"{evidence.structure.sequence_identity * 100:.0f}%, coverage "
                f"{evidence.structure.coverage * 100:.0f}%"
            ),
        )
        region_start = region_end = None
        if evidence.structure.template_region:
            try:
                start_text, _, end_text = evidence.structure.template_region.partition("-")
                region_start, region_end = int(start_text), int(end_text)
            except ValueError:
                region_start = region_end = None
        analysis = analyse_region_exposure(
            *parse_pdb(path, chain_id=chain_id),
            ph=ph,
            region_start=region_start,
            region_end=region_end,
            sequence=record.scored_sequence,
            point_count=point_count,
        )
        analysis.source.note = (analysis.source.note + "; " + source.note).strip("; ")
        analysis.source.identifier = source.identifier
        analysis.source.method = source.method
        analysis.source.resolution_a = source.resolution_a
        analysis.source.kind = source.kind
        notes.extend(evidence.retrieval_notes)
        return analysis, analysis.source, notes

    if record.structure_path:
        candidate = Path(record.structure_path)
        if candidate.is_file():
            path = candidate
        else:
            notes.append(f"structure_path '{record.structure_path}' does not exist")
    if path is None and structure_dir:
        discovered = discover_structure(record.protein_id, record.uniprot_id, structure_dir)
        if discovered is not None:
            path = discovered
            notes.append(f"structure auto-discovered at {discovered}")
    if path is None and structure_dir:
        # Nothing matched by name, so align the query against whatever local
        # structure files exist. This is the no-network path.
        from .protein_retrieval import match_local_structures

        matched = match_local_structures(record.scored_sequence, Path(structure_dir))
        if matched is not None:
            path = Path(matched.path)
            notes.append(
                f"local structure matched by alignment: {matched.identifier} "
                f"({matched.grade}, identity {matched.sequence_identity * 100:.0f}%, "
                f"coverage {matched.coverage * 100:.0f}%)"
            )
    if path is None and fetch_missing:
        fetched = fetch_structure(record.protein_id, record.uniprot_id, fetch_dir or "structures/fetched")
        if fetched is not None:
            path = fetched
            notes.append(f"structure retrieved from a public database at {fetched}")
    if path is None:
        notes.append(
            "no 3D structure available; supply a structure column, drop a PDB in the structures directory, "
            "or run with --fetch-structures"
        )
        return None, StructureSource(kind="none"), notes

    residues, source = parse_pdb(path, chain_id=chain_id)
    if path.stem.upper().startswith("AF-"):
        source.kind = "predicted"
        source.note = (source.note + "; AlphaFold-style identifier").strip("; ")
    analysis = analyse_exposure(
        residues, source, ph, sequence=record.scored_sequence, point_count=point_count
    )
    return analysis, source, notes


def peptide_sequence_assessment(sequence: str, ph: float, constants: dict[str, float]) -> dict[str, float]:
    """Sequence-window assessment, valid for short peptides only.

    A chain below the peptide cutoff has no stable fold that could bury its
    aromatics, so the linear-window description used by PSBinder-style peptide
    models is the appropriate level of detail. This path is never used for a
    long chain unless the caller explicitly opts in.
    """
    sizes = [int(size) for size in constants.get("peptide_window_sizes", [9, 15, 21, 31])]
    best = 0.0
    best_window = ""
    for size in sizes:
        effective = min(size, len(sequence))
        if effective <= 0:
            continue
        for start in range(0, len(sequence) - effective + 1):
            subsequence = sequence[start:start + effective]
            features = window_features(subsequence, ph)
            score = (
                0.34 * features["hydrophobicity"]
                + 0.34 * features["aromaticity"]
                + 0.16 * features["positive_charge"]
                + 0.10 * features["hbond_potential"]
                + 0.06 * features["amphipathicity"]
            )
            if score > best:
                best = score
                best_window = f"aa {start + 1}-{start + effective}: {subsequence}"
    aromatic_fraction = sum(aa in AROMATIC for aa in sequence) / max(1, len(sequence))
    hydrophobic_fraction = sum(aa in HYDROPHOBIC for aa in sequence) / max(1, len(sequence))
    return {
        "best_window_score": best,
        "best_window": best_window,
        "aromatic_fraction": aromatic_fraction,
        "hydrophobic_fraction": hydrophobic_fraction,
    }


def _peptide_intrinsic_layer(
    sequence: str, ph: float, constants: dict[str, float], mode: str
) -> LayerResult:
    assessment = peptide_sequence_assessment(sequence, ph, constants)
    index = clamp(
        0.45 * assessment["best_window_score"]
        + 0.30 * clamp(assessment["aromatic_fraction"] / 0.15)
        + 0.25 * clamp(assessment["hydrophobic_fraction"] / 0.45)
    )
    if mode == "peptide-sequence":
        notes = [
            f"peptide mode: {len(sequence)} aa is below the {int(constants.get('peptide_window_sizes', [50]) and constants.get('peptide_max_length', 50))} aa cutoff, "
            "so a chain this short has no stable fold and sequence windows are the appropriate description",
            f"best window {assessment['best_window']}",
        ]
        confidence = "Low"
    else:
        notes = [
            "SEQUENCE-ONLY FALLBACK was explicitly enabled: aromatic and hydrophobic content are "
            "sequence-level counts and cannot distinguish solvent-exposed residues from buried ones",
            "this mode reproduces V1 behaviour and should not be used for a folded globular protein",
        ]
        confidence = "Very Low"
    return LayerResult(
        name="intrinsic",
        score=100.0 * index,
        rating=rating_from_index(index),
        confidence=confidence,
        components=assessment,
        notes=notes,
    )


def predict(
    record: ProteinRecord,
    surface: PlasticSurface,
    environment: Environment,
    config: dict,
    structure_dir: str | Path | None = None,
    fetch_missing: bool = False,
    fetch_dir: str | Path | None = None,
    chain_id: str | None = None,
    allow_sequence_fallback: bool = False,
    evidence: EvidenceBundle | None = None,
) -> Prediction:
    constants = constants_from_config(config)
    sequence = record.scored_sequence
    missing: list[str] = []
    warnings: list[str] = []

    if environment.ph is None:
        missing.append("pH")
        warnings.append("pH was not supplied; 7.0 was assumed for residue charges and is reported as an assumption")
    ph = environment.ph if environment.ph is not None else 7.0

    analysis, source, structure_notes = analyse_structure(
        record, ph, structure_dir, fetch_missing, fetch_dir, chain_id=chain_id, evidence=evidence
    )
    structure_kind = source.kind
    peptide_max = int(constants.get("peptide_max_length", 50))
    is_peptide = len(sequence) <= peptide_max
    if analysis is not None:
        mode = "structure"
    elif is_peptide:
        mode = "peptide-sequence"
    elif allow_sequence_fallback:
        mode = "sequence-only-fallback"
    else:
        mode = "structure-required"
    if analysis is None:
        missing.append("3D structure (experimental or predicted)")

    ionic = ionic_strength_from_composition(environment)
    resolved_environment = Environment(
        **{
            field: getattr(environment, field)
            for field in Environment.__dataclass_fields__
            if field not in ("labels", "ionic_strength_m")
        },
        ionic_strength_m=ionic["value"],
        labels=environment.labels,
    )
    if environment.ionic_strength_m is None and ionic["value"] is None:
        missing.append("ionic strength")
    if environment.temperature_c is None:
        missing.append("temperature")
    if environment.protein_concentration_mg_ml is None:
        missing.append("protein concentration")
    if environment.incubation_time_h is None:
        missing.append("incubation time")

    charge_info = resolve_surface_charge(surface, resolved_environment)
    surface_charge_known = charge_info["value"] is not None
    if not surface_charge_known:
        missing.append("plastic surface charge")
    if surface.form in (None, "", "unknown"):
        missing.append("plastic form (planar film vs particle)")
    if surface.functional_group in (None, "", "unknown"):
        missing.append("plastic surface functionalization")
    if surface.water_contact_angle_deg is None:
        missing.append("plastic water contact angle")

    interaction: InteractionResult | None = None
    raw: dict[str, float] = {}
    intrinsic_dielectric_penalty_kt = 0.0
    if analysis is not None:
        intrinsic_dielectric_penalty_kt = born_transfer_energy_kt(
            analysis, dielectric_plastic=PLASTIC_DIELECTRIC
        )
        interaction, raw = evaluate_interaction(analysis, surface, resolved_environment, constants)

    intrinsic = intrinsic_layer(
        analysis,
        constants,
        structure_kind,
        len(sequence),
        peptide_max,
        contact_area_a2=raw.get("contact_area_a2", 0.0),
        self_energy_kt=intrinsic_dielectric_penalty_kt,
    )
    compatibility = compatibility_layer(interaction, analysis, constants)

    if analysis is not None:
        access: AccessResult = access_layer(
            analysis, interaction, resolved_environment, surface, charge_info["value"], constants
        )
    else:
        access = AccessResult(
            kinetic_access_index=None,
            surface_availability_index=None,
            blocking_factors=["no structure available: the access layer needs a protein footprint"],
            notes=["the condition layer needs a contact footprint, which requires a structure"],
        )
        if mode in ("peptide-sequence", "sequence-only-fallback"):
            intrinsic = _peptide_intrinsic_layer(sequence, ph, constants, mode)
            compatibility = LayerResult(
                name="compatibility",
                score=None,
                rating=UNKNOWN,
                confidence="Low",
                components=intrinsic.components,
                notes=[
                    "without coordinates there is no interaction energy against this specific surface; "
                    "the reported number above is a sequence heuristic, not a surface-compatibility result"
                ],
            )

    condition = condition_layer(access, resolved_environment)

    rating, confidence, final_index, final_notes = final_layer(
        intrinsic,
        compatibility,
        condition,
        access,
        surface_charge_known=surface_charge_known,
        structure_kind=structure_kind,
        conditions_complete=not any(
            field in missing for field in ("ionic strength", "temperature", "protein concentration")
        ),
    )

    reasons = _reasons(intrinsic, compatibility, condition, analysis, interaction, access)

    evidence_summary: dict | None = None
    direct_override: dict | None = None
    if evidence is not None:
        evidence_summary = evidence.summary()
        evidence_summary["structure_notes"] = evidence.structure.notes
        evidence_summary["material"] = {
            "polymer": evidence.material.polymer,
            "repeat_unit": evidence.material.repeat_unit,
            "aromatic": evidence.material.aromatic,
            "polar": evidence.material.polar,
            "notes": evidence.material.notes,
        }
        grade = evidence.structure.grade
        stars = grade_stars(grade)
        if grade in ("partial_homolog", "fragment_predicted"):
            missing.append(
                f"structure coverage: only {evidence.structure.coverage * 100:.0f}% of the query sequence is "
                "represented by the retrieved structure"
            )
            warnings.append(
                "PARTIAL STRUCTURAL EVIDENCE: exposure was computed over the matched region only; nothing can "
                "be concluded about the uncovered part of the sequence"
            )
        if stars <= 2:
            confidence = "Low"
        elif stars == 3:
            confidence = confidence if confidence == "Low" else "Low"
        # Direct experimental evidence outranks every model layer.
        direct = evidence.direct_experiment
        if direct is not None:
            direct_override = {
                "observation_id": direct.observation_id,
                "outcome_label": direct.outcome_label,
                "outcome_detail": direct.outcome_detail,
                "protein_match": direct.protein_match,
                "surface_match": direct.surface_match,
                "condition_match": direct.condition_match,
                "source": direct.source.identifier if direct.source else "",
                "source_url": direct.source.url if direct.source else "",
            }
            rating = "High" if direct.outcome_label == "adsorbing" else "Low"
            confidence = "High"
            final_notes.append(
                "DIRECT EXPERIMENTAL EVIDENCE retrieved and closely matched; the mechanistic model is reported "
                "as supporting information only"
            )
            reasons.insert(0, f"retrieved experiment: {direct.outcome_detail or direct.outcome_label}")

    warnings.extend(structure_notes)
    if mode == "structure-required":
        warnings.append(
            "this chain is longer than the peptide cutoff and no structure was supplied: V0.2 refuses to "
            "substitute sequence aromatic counts for measured surface exposure, so no adsorption call is made"
        )
    if analysis is not None:
        warnings.extend(analysis.warnings)
    if interaction is not None:
        warnings.extend(note for note in interaction.notes if "band" in note or "Debye" in note)

    components: dict[str, float] = dict(raw)
    components.update({f"intrinsic_{key}": value for key, value in intrinsic.components.items()})
    components.update({f"compatibility_{key}": value for key, value in compatibility.components.items()})

    return Prediction(
        protein_id=record.protein_id,
        layers={"intrinsic": intrinsic, "compatibility": compatibility, "condition": condition},
        final_rating=rating,
        final_confidence=confidence,
        intrinsic_index=intrinsic.score,
        compatibility_index=compatibility.score,
        condition_index=condition.score,
        final_index=final_index,
        interaction=interaction,
        access=access,
        exposure=analysis,
        missing_information=sorted(set(missing)),
        reasons=reasons,
        warnings=sorted(set(warnings)),
        components=components,
        metadata={
            "mode": mode,
            "structure_kind": structure_kind,
            "structure_identifier": source.identifier,
            "structure_path": source.path,
            "structure_method": source.method,
            "structure_resolution_a": source.resolution_a,
            "structure_note": source.note,
            "evidence": evidence_summary,
            "direct_experiment_override": direct_override,
            "ph_assumed": environment.ph is None,
            "ionic_strength_source": ionic["source"],
            "ionic_strength_components": ionic["components"],
            "surface_charge_source": charge_info["source"],
            "surface_charge_band": charge_info.get("band"),
            "surface_preset": charge_info.get("preset", ""),
            "final_layer_notes": final_notes,
        },
    )


def _reasons(
    intrinsic: LayerResult,
    compatibility: LayerResult,
    condition: LayerResult,
    analysis: ExposureAnalysis | None,
    interaction: InteractionResult | None,
    access: AccessResult,
) -> list[str]:
    reasons: list[str] = []
    if analysis is not None:
        exposure = patch_composition(analysis)
        reasons.append(
            f"{exposure['aromatic_residues_exposed']:.0f}/{exposure['aromatic_residues_total']:.0f} aromatics "
            f"and {exposure['hydrophobic_residues_exposed']:.0f}/{exposure['hydrophobic_residues_total']:.0f} "
            "hydrophobic residues are solvent exposed"
        )
    if interaction is not None:
        reasons.append(
            f"hydrophobic contact {interaction.hydrophobic_drive_kt:+.1f} kT over "
            f"{interaction.contact_area_a2:.0f} A^2; screened electrostatics "
            f"{interaction.electrostatic_min_kt:+.1f} kT at Debye length {interaction.debye_length_nm:.2f} nm"
        )
        reasons.append(
            f"surface potential {interaction.surface_potential_mv:+.1f} mV "
            f"({interaction.surface_potential_source})"
        )
    if access.blocking_factors:
        reasons.extend(access.blocking_factors[:2])
    if not reasons:
        reasons.append("no layer could be evaluated from the supplied inputs")
    return reasons


def rank_proteins_v2(
    records: list[ProteinRecord],
    surface: PlasticSurface,
    environment: Environment,
    config: dict,
    structure_dir: str | Path | None = None,
    fetch_missing: bool = False,
    fetch_dir: str | Path | None = None,
    allow_sequence_fallback: bool = False,
    retrieve_evidence: bool = False,
    cache_dir: str | Path | None = None,
    observations_path: str | Path | None = None,
    offline: bool = False,
    refresh: bool = False,
    sequence_search: bool = True,
) -> list[RankedProteinV2]:
    ranked: list[RankedProteinV2] = []
    for record in records:
        bundle: EvidenceBundle | None = None
        if retrieve_evidence:
            from .protein_retrieval import retrieve

            bundle = retrieve(
                record.scored_sequence,
                cache_directory=Path(cache_dir or "cache/http"),
                structure_directory=Path(structure_dir or "structures"),
                protein_id=record.protein_id,
                polymer=surface.polymer,
                offline=offline,
                sequence_search=sequence_search,
                refresh=refresh,
                observations_path=Path(observations_path) if observations_path else None,
                surface=surface,
                environment=environment,
            )
            if record.uniprot_id and not bundle.identity.get("accession"):
                bundle.identity["accession"] = record.uniprot_id
        prediction = predict(
            record,
            surface,
            environment,
            config,
            structure_dir=structure_dir,
            fetch_missing=fetch_missing,
            fetch_dir=fetch_dir,
            allow_sequence_fallback=allow_sequence_fallback,
            evidence=bundle,
        )
        ranked.append(
            RankedProteinV2(record=record, surface=surface, environment=environment, prediction=prediction)
        )
    known = sorted(
        (item for item in ranked if item.prediction.final_index is not None),
        key=lambda item: (-item.prediction.final_index, item.record.protein_id),
    )
    unknown = [item for item in ranked if item.prediction.final_index is None]
    ordered = known + unknown
    total = len(ordered)
    for index, item in enumerate(ordered, start=1):
        item.rank = index
        item.percentile = 100.0 * (total - index + 1) / total if total else 0.0
    return ordered

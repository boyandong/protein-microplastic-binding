"""The four reported layers.

V0.2 deliberately splits one opaque 0-100 number into four answers:

1. ``intrinsic``     - does this protein have PS-contact potential at all?
                       Property of the protein alone; no plastic, no conditions.
2. ``compatibility`` - does it match *this* plastic surface?
3. ``condition``     - can it actually reach and occupy the surface under these
                       experimental conditions?
4. ``final``         - the adsorption call, or ``Unknown`` when the inputs
                       cannot support one.

None of the indices are probabilities. Each layer is reported with the
components that produced it, and any layer that cannot be evaluated is reported
as ``Unknown`` together with the specific missing input.
"""

from __future__ import annotations

import math

from .environment import available_surface_area_m2, debye_length_nm
from .geometry import AROMATIC, HYDROPHOBIC, clamp, safe_ratio, soft_index
from .models import (
    UNKNOWN,
    AccessResult,
    Environment,
    ExposureAnalysis,
    InteractionResult,
    LayerResult,
    PlasticSurface,
)
from .surface import patch_composition

RATING_BANDS = (
    (0.80, "Very High"),
    (0.65, "High"),
    (0.50, "Medium\u2013High"),
    (0.35, "Medium"),
    (0.20, "Low\u2013Medium"),
    (0.08, "Low"),
    (0.00, "Very Low"),
)


def rating_from_index(index: float | None) -> str:
    if index is None:
        return UNKNOWN
    for threshold, label in RATING_BANDS:
        if index >= threshold:
            return label
    return "Very Low"


def intrinsic_layer(
    analysis: ExposureAnalysis | None,
    constants: dict[str, float],
    structure_kind: str,
    sequence_length: int,
    peptide_max_length: int,
    contact_area_a2: float = 0.0,
    self_energy_kt: float = 0.0,
) -> LayerResult:
    """Layer 1: protein-only PS-contact potential."""
    weights = {
        "exposed_hydrophobic": constants.get("intrinsic_weight_hydrophobic", 0.40),
        "aromatic_exposure": constants.get("intrinsic_weight_aromatic", 0.20),
        "hbond_availability": constants.get("intrinsic_weight_hbond", 0.15),
        "contact_area_sufficiency": constants.get("intrinsic_weight_contact_area", 0.25),
    }
    weight_total = sum(weights.values()) or 1.0

    if analysis is None or not analysis.available:
        return LayerResult(
            name="intrinsic",
            score=None,
            rating=UNKNOWN,
            confidence="Low",
            components={},
            notes=[
                "no 3D structure available, so exposure cannot be measured",
                "V0.2 does not substitute sequence-only aromatic/hydrophobic counts for a globular "
                "protein: a buried tryptophan cannot contact the plastic",
                f"supply a structure file, or set source_type/peptide mode for a peptide of <= {peptide_max_length} aa",
            ],
        )

    exposure = patch_composition(analysis)
    contact_target = constants.get("contact_area_sufficiency_a2", 300.0)
    normaliser_kt = constants.get("self_penalty_normaliser_kt", 12.0)
    self_penalty = clamp(self_energy_kt / max(normaliser_kt, 1e-6), 0.0, 0.6)
    # Larger proteins bury more charge and are less destabilised by interfacial
    # desolvation, so the normaliser scales weakly with size.
    size_factor = clamp(math.sqrt(max(analysis.total_asa, 1.0) / 4000.0), 0.5, 1.6)
    self_penalty /= size_factor

    components = {
        "exposed_hydrophobic_fraction": exposure["hydrophobic_exposed_fraction"],
        "aromatic_residue_exposure": exposure["aromatic_residue_exposure"],
        "polar_exposed_fraction_of_max": exposure["polar_exposed_fraction_of_max"],
        "contact_area_sufficiency": clamp(contact_area_a2 / max(contact_target, 1e-6)),
        "self_energy_penalty": self_penalty,
        "exposed_hydrophobic_area_a2": analysis.hydrophobic_asa,
        "exposed_aromatic_area_a2": analysis.aromatic_asa,
        "contact_area_a2": contact_area_a2,
        "total_asa_a2": analysis.total_asa,
    }
    raw = (
        weights["exposed_hydrophobic"] * components["exposed_hydrophobic_fraction"]
        + weights["aromatic_exposure"] * components["aromatic_residue_exposure"]
        + weights["hbond_availability"] * components["polar_exposed_fraction_of_max"]
        + weights["contact_area_sufficiency"] * components["contact_area_sufficiency"]
    ) / weight_total
    index = clamp(raw - self_penalty)

    confidence = {"experimental": "Medium", "predicted": "Low"}.get(structure_kind, "Low")
    polarity = "charged" if abs(analysis.net_charge) / max(1.0, len(analysis.residues)) > 0.20 else "moderately charged"
    notes = [
        f"{exposure['aromatic_residues_exposed']:.0f} of {exposure['aromatic_residues_total']:.0f} aromatic residues are solvent exposed",
        f"{exposure['hydrophobic_residues_exposed']:.0f} of {exposure['hydrophobic_residues_total']:.0f} hydrophobic residues are solvent exposed",
        f"largest apolar contact cluster: {contact_area_a2:.0f} A^2 "
        f"({len(analysis.contact_clusters)} apolar clusters, {len(analysis.patches)} surface regions)",
        f"surface is {polarity} (net charge {analysis.net_charge:+.2f} at the stated pH)",
    ]
    if structure_kind == "predicted":
        notes.append("exposure comes from a predicted model; side-chain placement is less reliable than an experimental structure")
    notes.extend(analysis.warnings)
    return LayerResult(
        name="intrinsic",
        score=100.0 * index,
        rating=rating_from_index(index),
        confidence=confidence,
        components=components,
        notes=notes,
    )


def compatibility_layer(
    interaction: InteractionResult | None,
    analysis: ExposureAnalysis | None,
    constants: dict[str, float],
) -> LayerResult:
    """Layer 2: does this protein match *this* plastic surface?"""
    if interaction is None or analysis is None:
        return LayerResult(
            name="compatibility",
            score=None,
            rating=UNKNOWN,
            confidence="Low",
            notes=["no interaction could be evaluated"],
        )
    midpoint = constants.get("compatibility_midpoint_kt", 0.0)
    slope = constants.get("compatibility_slope_kt", 3.0)
    index = soft_index(interaction.total_interaction_kt, midpoint, slope)
    components = {
        "total_interaction_kt": interaction.total_interaction_kt,
        "hydrophobic_drive_kt": interaction.hydrophobic_drive_kt,
        "electrostatic_min_kt": interaction.electrostatic_min_kt,
        "electrostatic_barrier_kt": interaction.electrostatic_barrier_kt,
        "dielectric_self_energy_kt": interaction.dielectric_self_energy_kt,
        "contact_area_a2": interaction.contact_area_a2,
        "surface_potential_mv": interaction.surface_potential_mv,
        "debye_length_nm": interaction.debye_length_nm,
    }
    notes = list(interaction.notes)
    notes.append(
        f"net interaction energy: {interaction.total_interaction_kt:+.2f} kT "
        f"(hydrophobic {interaction.hydrophobic_drive_kt:+.2f}, electrostatic {interaction.electrostatic_min_kt:+.2f})"
    )
    surface_charge = components["surface_potential_mv"]
    if not math.isnan(surface_charge):
        sign = "negative" if surface_charge < 0 else "positive"
        notes.append(f"diffuse-layer potential {surface_charge:+.1f} mV ({sign} surface)")
    return LayerResult(
        name="compatibility",
        score=100.0 * index,
        rating=rating_from_index(index),
        confidence="Low",
        components=components,
        notes=notes,
    )


def access_layer(
    analysis: ExposureAnalysis | None,
    interaction: InteractionResult | None,
    environment: Environment,
    surface: PlasticSurface,
    surface_charge_density_c_m2: float | None,
    constants: dict[str, float],
) -> AccessResult:
    """Layer 3: can the protein reach and occupy the surface?"""
    notes: list[str] = []
    blocking: list[str] = []
    kinetic: float | None = None
    availability: float | None = None
    max_excess: float | None = None
    predicted_excess: float | None = None
    depletion: float | None = None

    if interaction is None or analysis is None:
        return AccessResult(None, None, ["no interaction could be evaluated"], notes=notes)

    if environment.ionic_strength_m is None or environment.ionic_strength_m <= 0:
        blocking.append("ionic strength not stated: the electrostatic access barrier cannot be evaluated")
    else:
        barrier = interaction.dielectric_self_energy_kt
        drive = abs(interaction.hydrophobic_drive_kt) + max(0.0, -interaction.electrostatic_min_kt)
        net = barrier - drive
        kinetic = soft_index(net, constants.get("access_midpoint_kt", 1.0), constants.get("access_slope_kt", 3.0))
        notes.append(
            f"access: unfavourable self/ion terms {barrier:.2f} kT against a favourable drive of {drive:.2f} kT"
        )
        if kinetic < constants.get("access_blocking_threshold", 0.35):
            blocking.append(
                "electrostatic access penalty exceeds the available driving force at this ionic strength"
            )

    area = available_surface_area_m2(surface, environment)
    if area["value"] is None:
        blocking.append(f"available surface area could not be computed: {area['note']}")
    else:
        area_m2 = float(area["value"])
        area_nm2 = area_m2 * 1e18
        monolayer_mass = constants.get("monolayer_surface_excess_mg_m2", 2.0)
        max_excess = monolayer_mass
        monolayer_capacity_mg = monolayer_mass * area_m2 * 1000.0
        protein_mass_mg = None
        if environment.protein_concentration_mg_ml is not None and environment.solution_volume_ml is not None:
            protein_mass_mg = environment.protein_concentration_mg_ml * environment.solution_volume_ml
        if protein_mass_mg:
            depletion = clamp(monolayer_capacity_mg / protein_mass_mg)
            predicted_excess = monolayer_mass * min(1.0, monolayer_capacity_mg / max(protein_mass_mg, 1e-12))
        else:
            predicted_excess = monolayer_mass
        # Relative availability: how much of the protein's own footprint could be
        # accommodated, saturating once the surface can host many monolayers.
        footprint_nm2 = max(interaction.contact_area_a2, 100.0)
        capacity_monolayers = area_nm2 / footprint_nm2
        availability = clamp(math.log10(1.0 + capacity_monolayers) / 6.0)
        notes.append(
            f"surface area {area_m2 * 1e4:.3g} cm^2 from {area['source']}; "
            f"capacity ~{capacity_monolayers:.3g} contact footprints"
        )
        if capacity_monolayers < constants.get("min_footprints_for_detectable_coverage", 1.0):
            blocking.append("available plastic surface area is too small to accommodate even one protein footprint")

    if kinetic is None:
        condition = None
    elif availability is None:
        condition = kinetic
    else:
        condition = math.sqrt(max(kinetic, 0.0) * max(availability, 0.0))
    return AccessResult(
        kinetic_access_index=kinetic,
        surface_availability_index=availability,
        blocking_factors=blocking,
        max_surface_excess_mg_m2=max_excess,
        predicted_surface_excess_mg_m2=predicted_excess,
        predicted_depletion_fraction=depletion,
        notes=notes,
    )


def condition_layer(access: AccessResult, environment: Environment) -> LayerResult:
    index = access.kinetic_access_index
    if access.surface_availability_index is not None and index is not None:
        index = math.sqrt(max(index, 0.0) * max(access.surface_availability_index, 0.0))
    elif index is None:
        index = access.surface_availability_index
    notes = list(access.notes)
    notes.extend(access.blocking_factors)
    if environment.incubation_time_h is not None and environment.incubation_time_h < 1.0:
        notes.append(
            f"stated incubation time is short ({environment.incubation_time_h:g} h); slow barrier-limited "
            "adsorption may not reach equilibrium"
        )
    return LayerResult(
        name="condition",
        score=None if index is None else 100.0 * index,
        rating=rating_from_index(index),
        confidence="Low",
        components={
            "kinetic_access_index": access.kinetic_access_index if access.kinetic_access_index is not None else float("nan"),
            "surface_availability_index": access.surface_availability_index
            if access.surface_availability_index is not None else float("nan"),
            "capacity_monolayers": access.predicted_surface_excess_mg_m2 or float("nan"),
        },
        notes=notes,
    )


def final_layer(
    intrinsic: LayerResult,
    compatibility: LayerResult,
    condition: LayerResult,
    access: AccessResult,
    surface_charge_known: bool,
    structure_kind: str,
    conditions_complete: bool,
) -> tuple[str, str, float | None, list[str]]:
    """Combine the layers into the adsorption call."""
    missing: list[str] = []
    if structure_kind == "none":
        missing.append("3D structure (experimental or predicted)")
    if not surface_charge_known:
        missing.append("plastic surface charge (zeta potential, charge density, or titratable group density)")
    if condition.score is None:
        missing.append("environmental conditions that allow the access layer to be evaluated")
    if missing:
        return (
            UNKNOWN,
            "Low",
            None,
            [
                "the adsorption call requires all three layers; with an input missing the honest answer is Unknown",
                "the intrinsic layer above is still reported: it is a property of the protein alone",
            ],
        )

    if access.blocking_factors:
        return (
            "Low",
            "Low",
            100.0 * min(compatibility.score or 0.0, condition.score or 0.0) / 100.0,
            ["the condition layer blocks adsorption: " + "; ".join(access.blocking_factors)],
        )

    compatibility_index = clamp((compatibility.score or 0.0) / 100.0)
    intrinsic_index = clamp((intrinsic.score or 0.0) / 100.0)
    combined = math.sqrt(max(compatibility_index, 0.0) * max(intrinsic_index, 0.0))
    # Condition acts as a gate rather than a free multiplier: a favourable
    # surface cannot be reached if access is blocked, and vice versa.
    condition_factor = 0.35 + 0.65 * clamp((condition.score or 0.0) / 100.0)
    index = clamp(combined * condition_factor)
    rating = rating_from_index(index)
    notes = [
        f"final index combines intrinsic {intrinsic.score:.1f}, compatibility {compatibility.score:.1f} "
        f"and condition {condition.score:.1f} (uncalibrated ordinal combination, not a probability)",
    ]
    confidence = "Low"
    if structure_kind == "experimental" and conditions_complete and surface_charge_known:
        confidence = "Medium"
    return rating, confidence, 100.0 * index, notes

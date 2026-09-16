"""Interaction energetics: screened electrostatics + hydrophobic contact.

This module is the part of V0.2 that replaces "positive charge is good" with
"protein charge distribution x plastic surface charge x ionic strength".

Model and its limits
--------------------
*   The plastic surface is an infinite plane carrying a diffuse double layer.
    Its charge density sigma is set in :mod:`psbinder.plastic`; a measured zeta
    potential is never promoted to a surface potential, so sigma is the single
    fitted-or-measured electrostatic input.
*   The protein approaches as a charged body of radius ``a`` and net charge
    ``q``. Its interaction with the diffuse layer is the linearised
    Poisson-Boltzmann result for a plate and a sphere:

        U_net(z) = q * A * exp(-kappa * z) / (1 + kappa * a)
        A        = sigma / (eps0 * eps_r * kappa)     [potential per unit charge]

    ``A`` carries the sign of sigma, so one formula gives attraction for an
    oppositely charged surface and repulsion for a like-charged one. Note that
    ``A`` is the *potential* of the charged plate at the plane, so no additional
    factor of two enters.
*   ``q * A`` is the smeared-charge approximation of the same integral that a
    sum over discrete surface charges evaluates, so the discrete sum is used
    only as a *residual* correction for charge inhomogeneity; it is never added
    on top of the net-charge term.
*   Counterion release from an oppositely charged surface is favourable and
    grows with kappa (Bjerrum-length formulation).
*   The one remaining unfavourable charge term is the reduced screening of the
    protein's own ion cloud near a low-permittivity interface, modelled with the
    Born-transfer form and a screening volume ratio. The environment-independent
    dielectric transfer penalty lives in :func:`born_transfer_energy_kt` and is
    reported in the intrinsic layer instead.

The chain reproduces the qualitative physics the lysozyme case demands: a
strongly charged protein at very low ionic strength is penalised as it
approaches the surface, while a strongly charged surface can pay that penalty
back through the net-charge term and counterion release. It is *not* calibrated
to any specific measurement - see ``docs/CALIBRATION_V0_2.md``.
"""

from __future__ import annotations

import math

from .environment import debye_length_nm
from .geometry import kt_to_kjmol
from .models import Environment, ExposureAnalysis, InteractionResult, PlasticSurface, SurfacePatch
from .plastic import EPSILON_0, resolve_surface_charge

AVERAGE_GROUP_RADIUS_NM = 0.38    # mean radius assigned to one ionisable group
SEPARATION_MIN_NM = 0.20
SEPARATION_MAX_NM = 22.0
SEPARATION_STEP_NM = 0.05
MAX_CONTACT_AREA_A2 = 420.0       # cap on the footprint a rigid globular protein flattens onto a plane
INTERFACE_SCREENING_RATIO = 2.25  # (kappa_bulk / kappa_interface)^3; see docstring and calibration doc
PLASTIC_DIELECTRIC = 2.5          # relative permittivity of polystyrene (PE/PET/PMMA are all ~2.2-3.5)
INTERFACIAL_PENALTY_DAMPING = 0.35  # see born_transfer_energy_kt
BORN_REFERENCE_GAP_NM = 3.0       # gap beyond which the interfacial dielectric penalty is taken as zero


def bjerrum_length_nm(temperature_c: float = 25.0, dielectric: float = 78.4) -> float:
    """Bjerrum length l_B = e^2 / (4 pi eps0 eps_r kT), in nanometres."""
    from .plastic import BOLTZMANN, ELEMENTARY_CHARGE

    temperature_k = temperature_c + 273.15
    return (
        ELEMENTARY_CHARGE ** 2
        / (4.0 * math.pi * EPSILON_0 * dielectric * BOLTZMANN * temperature_k)
        * 1e9
    )


def _sphere_potential_v(net_charge: float, radius_nm: float, kappa_per_nm: float,
                        ionic_strength_m: float, temperature_c: float, dielectric: float) -> float:
    """Debye-Huckel surface potential of a charged sphere, in volts."""
    from .plastic import BOLTZMANN, ELEMENTARY_CHARGE

    del ionic_strength_m  # kappa already carries the ionic strength dependence
    temperature_k = temperature_c + 273.15
    prefactor = ELEMENTARY_CHARGE / (4.0 * math.pi * EPSILON_0 * dielectric * BOLTZMANN * temperature_k)
    return prefactor * net_charge * math.exp(-kappa_per_nm * radius_nm) / (1.0 + kappa_per_nm * radius_nm) \
        / (radius_nm * 1e-9)


def born_transfer_energy_kt(
    analysis: ExposureAnalysis,
    surface_charge_density_c_m2: float = 0.0,
    dielectric_plastic: float = PLASTIC_DIELECTRIC,
    dielectric_water: float = 78.4,
    gap_nm: float = 0.30,
    damping: float = INTERFACIAL_PENALTY_DAMPING,
) -> float:
    """Interfacial dielectric penalty for a charged body near a low-permittivity plane.

    The reference state for each ionisable group is the *same* group at the same
    distance from the surface but with the surface absent (epsilon = water
    everywhere). Only the image self-energy of the group's own charge is kept,
    because the pairwise direct interactions between groups cancel in the
    difference. The leading term of that difference is proportional to the total
    surface charge density, which would make a clearly non-dielectric effect
    (a neutral wall) look like a dielectric one, so the sigma-proportional part
    is removed and only the sigma-independent transfer term is reported here.

    This is the environment-independent part of the desolvation penalty: it does
    not depend on pH or ionic strength and therefore belongs to the intrinsic
    layer, not to the surface-compatibility layer.

    `damping` accounts for the fact that a discrete-point-charge Born model
    applied at crystallographic atom positions overestimates the penalty: real
    surface side chains are mobile, water penetrates crevices, and the effective
    dielectric discontinuity is far softer than the sharp-interface model.
    """
    del surface_charge_density_c_m2  # see docstring: the sigma-proportional part is removed
    if not analysis.charges:
        return 0.0
    factor = (1.0 / dielectric_plastic - 1.0 / dielectric_water) / (8.0 * math.pi)
    group_radius_nm = AVERAGE_GROUP_RADIUS_NM
    total = 0.0
    for charge in analysis.charges:
        bare = factor * charge.charge ** 2 / group_radius_nm
        at_gap = factor * charge.charge ** 2 / (2.0 * max(gap_nm, 0.05))
        at_reference = factor * charge.charge ** 2 / (2.0 * BORN_REFERENCE_GAP_NM)
        total += bare + at_gap - at_reference
    if total < 0.0:
        return 0.0
    return damping * total


def contact_patch(analysis: ExposureAnalysis) -> SurfacePatch | None:
    """The apolar contact cluster with the largest hydrophobic+aromatic area.

    ``analysis.contact_clusters`` is built from exposed apolar residues with a
    4.5 A link distance, so it reflects a real footprint rather than the whole
    protein surface.
    """
    best: SurfacePatch | None = None
    best_area = -1.0
    for patch in analysis.contact_clusters or analysis.patches:
        area = patch.hydrophobic_area + patch.aromatic_area
        if area > best_area:
            best, best_area = patch, area
    return best


def hydrophobic_driving_force_kt(analysis: ExposureAnalysis, coefficient_kt_per_a2: float) -> tuple[float, float]:
    """Return (energy_kt, contact_area_a2) for the hydrophobic contact term."""
    patch = contact_patch(analysis)
    if patch is None:
        return 0.0, 0.0
    area = min(MAX_CONTACT_AREA_A2, patch.hydrophobic_area + patch.aromatic_area)
    return -coefficient_kt_per_a2 * area, area


def electrostatic_profile(
    analysis: ExposureAnalysis,
    surface_charge_density_c_m2: float,
    ionic_strength_m: float,
    temperature_c: float,
    dielectric: float,
    protein_radius_nm: float,
    net_charge: float,
    bjerrum_nm: float,
    contact_area_a2: float = 0.0,
    protein_potential_v: float = 0.0,
) -> dict[str, float]:
    """Electrostatic interaction energy (kT) versus separation from the plane.

    ``contact_area_a2`` and ``protein_potential_v`` are carried for reporting
    and are not used by the energy expression.
    """
    debye_nm = debye_length_nm(ionic_strength_m, temperature_c, dielectric)
    kappa = 1.0 / debye_nm
    kt_kj = kt_to_kjmol(temperature_c)
    thermal_j = kt_kj * 1e3

    # A = sigma / (eps0 * eps_r * kappa) is the potential of the charged plate at
    # the plane, in volts (this is exactly the inverse of the Grahame relation in
    # the low-potential limit). Dividing by the thermal voltage kT/e converts
    # volts into kT per unit charge.
    from .plastic import FARADAY, GAS_CONSTANT

    thermal_voltage_v = GAS_CONSTANT * (temperature_c + 273.15) / FARADAY
    a_volts = surface_charge_density_c_m2 / (EPSILON_0 * dielectric * (kappa * 1e9))
    a_kt_per_charge = a_volts / thermal_voltage_v
    finite_size = 1.0 / (1.0 + kappa * protein_radius_nm)

    # Residual charge inhomogeneity: the smeared body already covers sum(q_i).
    exposed_total = sum(charge.charge for charge in analysis.charges if charge.exposed)
    residual = (exposed_total - net_charge) * finite_size * a_kt_per_charge * math.exp(-kappa * protein_radius_nm)

    # Favourable counterion release from the oppositely charged surface.
    opposite_patch_charge = 0.0
    if surface_charge_density_c_m2 < 0:
        opposite_patch_charge = sum(max(0.0, patch.positive_charge) for patch in analysis.patches)
    elif surface_charge_density_c_m2 > 0:
        opposite_patch_charge = sum(abs(min(0.0, patch.negative_charge)) for patch in analysis.patches)
    patch_release = opposite_patch_charge * bjerrum_nm * kappa / (1.0 + kappa * 1.0)
    net_release = abs(net_charge) * bjerrum_nm * kappa * 0.5 * finite_size

    # NOTE: an explicit Derjaguin disjoining-pressure term for the confinement
    # of the diffuse-layer ions was evaluated and removed. The closed form used
    # there assumes two like-charged plates, so it produced a spurious large
    # repulsion for an *oppositely* charged (attractive) surface. The
    # electrostatic repulsion between like-charged bodies is already carried by
    # the net-charge term, so no separate ion-entropy term is added.
    ion_entropy = 0.0

    # Reduced screening of the protein's own ion cloud near the low-permittivity
    # interface: always unfavourable, grows with q^2 and with how unscreened the
    # bulk solution is (kappa^3 scaling of the transfer volume ratio).
    self_energy = (
        bjerrum_nm * net_charge * net_charge / (2.0 * max(protein_radius_nm, 0.5))
        * (INTERFACE_SCREENING_RATIO - 1.0)
    )

    best_separation = SEPARATION_MIN_NM
    best_energy = math.inf
    contact_energy = 0.0
    maximum = -math.inf
    separation = SEPARATION_MIN_NM
    while separation <= SEPARATION_MAX_NM + 1e-9:
        net_term = net_charge * a_kt_per_charge * math.exp(-kappa * separation) * finite_size
        residual_term = residual * math.exp(-kappa * separation)
        energy = net_term + residual_term - patch_release - net_release + ion_entropy + self_energy
        if energy < best_energy:
            best_energy = energy
            best_separation = separation
        if abs(separation - SEPARATION_MIN_NM) < 1e-9:
            contact_energy = energy
        maximum = max(maximum, energy)
        separation += SEPARATION_STEP_NM

    return {
        "minimum_kt": best_energy,
        "minimum_separation_nm": best_separation,
        "contact_kt": contact_energy,
        "barrier_kt": maximum - best_energy,
        "counterion_release_kt": -(patch_release + net_release),
        "ion_entropy_kt": ion_entropy,
        "self_energy_kt": self_energy,
        "kappa_per_nm": kappa,
        "a_kt_per_charge": a_kt_per_charge,
        "debye_length_nm": debye_nm,
    }


def evaluate_interaction(
    analysis: ExposureAnalysis,
    surface: PlasticSurface,
    environment: Environment,
    constants: dict[str, float],
) -> tuple[InteractionResult, dict[str, float]]:
    """Combine the hydrophobic and electrostatic terms into one prediction."""
    temperature = environment.temperature_c if environment.temperature_c is not None else 25.0
    dielectric = constants.get("dielectric_water", 78.4)
    ionic_strength = environment.ionic_strength_m
    charge = resolve_surface_charge(surface, environment)
    notes: list[str] = []

    if charge["value"] is None:
        notes.append(f"surface charge unavailable: {charge['note']}")
        charge_density = 0.0
    else:
        charge_density = float(charge["value"])
        notes.append(f"surface charge from {charge['source']}")
    if charge.get("band"):
        band = charge["band"]
        notes.append(f"plausible surface-charge band: {band[0]:.4g} to {band[1]:.4g} C/m2")

    hydrophobic_kt, contact_area = hydrophobic_driving_force_kt(
        analysis, constants.get("hydrophobic_kt_per_a2", 0.02)
    )
    protein_radius = constants.get(
        "protein_radius_nm", max(1.2, math.sqrt(analysis.total_asa / (4.0 * math.pi)))
    )
    from .plastic import surface_potential_mv

    potential = surface_potential_mv(charge_density, ionic_strength, temperature, dielectric)
    bjerrum = bjerrum_length_nm(temperature, dielectric)

    result = InteractionResult(
        debye_length_nm=debye_length_nm(ionic_strength, temperature, dielectric),
        surface_potential_mv=potential,
        surface_potential_source=str(charge["source"]),
        hydrophobic_drive_kt=hydrophobic_kt,
        electrostatic_min_kt=0.0,
        electrostatic_at_contact_kt=0.0,
        electrostatic_barrier_kt=0.0,
        dielectric_self_energy_kt=0.0,
        total_interaction_kt=hydrophobic_kt,
        best_separation_nm=SEPARATION_MIN_NM,
        contact_area_a2=contact_area,
        notes=notes,
    )
    raw: dict[str, float] = {
        "hydrophobic_drive_kt": hydrophobic_kt,
        "contact_area_a2": contact_area,
        "counterion_release_kt": 0.0,
        "self_energy_kt": 0.0,
        "ion_entropy_kt": 0.0,
        "net_charge": analysis.net_charge,
        "protein_radius_nm": protein_radius,
        "surface_charge_density_c_m2": charge_density,
        "surface_potential_mv": potential,
        "debye_length_nm": result.debye_length_nm,
    }

    if ionic_strength is None or ionic_strength <= 0:
        notes.append(
            "ionic strength unavailable: the electrostatic barrier cannot be evaluated, so the final "
            "prediction is reported as Unknown"
        )
        return result, raw

    profile = electrostatic_profile(
        analysis=analysis,
        surface_charge_density_c_m2=charge_density,
        ionic_strength_m=ionic_strength,
        temperature_c=temperature,
        dielectric=dielectric,
        protein_radius_nm=protein_radius,
        net_charge=analysis.net_charge,
        bjerrum_nm=bjerrum,
        contact_area_a2=contact_area,
        protein_potential_v=_sphere_potential_v(
            analysis.net_charge, protein_radius, 1.0 / result.debye_length_nm,
            ionic_strength, temperature, dielectric,
        ),
    )
    result.electrostatic_min_kt = profile["minimum_kt"]
    result.electrostatic_at_contact_kt = profile["contact_kt"]
    result.electrostatic_barrier_kt = profile["barrier_kt"]
    result.dielectric_self_energy_kt = profile["self_energy_kt"]
    result.best_separation_nm = profile["minimum_separation_nm"]
    result.total_interaction_kt = hydrophobic_kt + profile["minimum_kt"]
    raw.update({
        "electrostatic_min_kt": profile["minimum_kt"],
        "electrostatic_at_contact_kt": profile["contact_kt"],
        "electrostatic_barrier_kt": profile["barrier_kt"],
        "counterion_release_kt": profile["counterion_release_kt"],
        "self_energy_kt": profile["self_energy_kt"],
        "ion_entropy_kt": profile["ion_entropy_kt"],
        "bjerrum_length_nm": bjerrum,
        "debye_length_nm": result.debye_length_nm,
        "surface_potential_mv": potential,
        "surface_charge_density_c_m2": charge_density,
    })

    if result.debye_length_nm > 20.0:
        notes.append(
            f"Debye length is {result.debye_length_nm:.1f} nm: electrostatic interactions are essentially "
            "unscreened over the protein's own size"
        )
    if profile["self_energy_kt"] > abs(hydrophobic_kt):
        notes.append("reduced-screening self-energy exceeds the hydrophobic driving force at this ionic strength")
    if profile["counterion_release_kt"] < -2.0:
        notes.append("counterion release from the oppositely charged surface is a major favourable term here")
    return result, raw

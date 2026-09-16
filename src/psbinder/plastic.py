"""The plastic surface layer.

V1 treated "PS" as a single input. V0.2 makes the surface a first-class object:
morphology, functional group, charge density, zeta potential, wettability and
aging all enter the prediction, and every one of them can be *missing* rather
than silently defaulted.

Surface potential from surface charge uses the Grahame equation (Gouy-Chapman
theory for a 1:1 electrolyte):

    sigma = sqrt(8 * eps0 * eps_r * R * T * c) * sinh(z * F * psi / (2 * R * T))

Preset values below are literature-informed starting points with an explicit
uncertainty band. They are *not* measurements of the user's material, and the
sensitivity of the final answer to this term is reported by ``validate``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from .models import Environment, PlasticSurface

FARADAY = 96485.33212          # C/mol
GAS_CONSTANT = 8.314462618     # J/(mol K)
EPSILON_0 = 8.8541878128e-12   # F/m
ELEMENTARY_CHARGE = 1.602176634e-19
AVOGADRO = 6.02214076e23
BOLTZMANN = 1.380649e-23


def solvent_dielectric(environment: Environment | None) -> float:
    """Relative permittivity of the solvent.

    H2O and D2O differ by well under 1% at 25 C (about 78.4 vs 78.1), so the
    isotope effect on electrostatics is negligible compared with the
    uncertainty on surface charge. D2O is therefore treated as water for the
    electrostatic terms and this approximation is reported.
    """
    return 78.4


def thermal_kt_j(temperature_c: float) -> float:
    return BOLTZMANN * (temperature_c + 273.15)


def charge_density_from_potential(potential_v: float, ionic_strength_m: float, dielectric: float = 78.4,
                                  temperature_c: float = 25.0) -> float:
    """Grahame equation: surface charge density (C/m^2) from surface potential."""
    if ionic_strength_m <= 0:
        raise ValueError("ionic strength must be positive to convert a potential into a charge density")
    temperature_k = temperature_c + 273.15
    prefactor = math.sqrt(8.0 * EPSILON_0 * dielectric * GAS_CONSTANT * temperature_k * ionic_strength_m * 1000.0)
    argument = FARADAY * potential_v / (2.0 * GAS_CONSTANT * temperature_k)
    return prefactor * math.sinh(argument)


def potential_from_charge_density(charge_density_c_m2: float, ionic_strength_m: float,
                                  dielectric: float = 78.4, temperature_c: float = 25.0) -> float:
    """Invert the Grahame equation; returns the diffuse-layer potential in volts."""
    if ionic_strength_m <= 0:
        return float("nan")
    temperature_k = temperature_c + 273.15
    prefactor = math.sqrt(8.0 * EPSILON_0 * dielectric * GAS_CONSTANT * temperature_k * ionic_strength_m * 1000.0)
    if prefactor <= 0:
        return float("nan")
    ratio = charge_density_c_m2 / prefactor
    return 2.0 * GAS_CONSTANT * temperature_k / FARADAY * math.asinh(ratio)


# --------------------------------------------------------------------------
# Preset library
# --------------------------------------------------------------------------
# ``charge_density_c_m2`` is the nominal diffuse-layer charge density in water
# near neutral pH. It is the primary parameter of the electrostatic model.
# ``zeta_mv`` is a typical *measured* zeta potential for the same material and
# is stored for reference and for the consistency check in
# ``tests/test_presets.py``: converting the charge density through Grahame at
# 1 mM should land within about 20 mV of the quoted zeta, because that is the
# ionic strength at which latex zeta potentials are usually reported.
# ``band`` is the plausible range that ``validate`` sweeps.

PRESETS: dict[str, dict[str, object]] = {
    "PS|none|film": {
        "charge_density_c_m2": -0.0015,
        "band": (-0.0050, -0.0002),
        "zeta_mv": -40.0,
        "band_mv": (-60.0, -20.0),
        "contact_angle_deg": 90.0,
        "note": (
            "Unfunctionalised polystyrene: weak, batch-dependent negative charge arising mainly from hydroxide "
            "and ion adsorption rather than from covalently bound groups. The nominal value reproduces a "
            "typical measured zeta potential of roughly -40 mV after Grahame conversion at 1 mM. The real "
            "magnitude depends strongly on preparation (spin-coated film vs surfactant-free latex) and on "
            "ion-specific adsorption at hydrophobic surfaces, and it dominates the uncertainty of the V0.2 "
            "electrostatic term."
        ),
    },
    "PS|sulfate|particle": {
        "charge_density_c_m2": -0.0050,
        "band": (-0.0100, -0.0015),
        "zeta_mv": -70.0,
        "band_mv": (-85.0, -50.0),
        "contact_angle_deg": 85.0,
        "note": (
            "Sulfate-terminated PS latex: strong-acid groups, essentially fully ionised above pH 3, so the "
            "charge density is pH-independent. Nominal value corresponds to roughly 0.03 sulfate groups per "
            "nm2, in the range quoted for commercial sulfate latices, and reproduces a typical measured zeta "
            "potential of about -70 mV at 1 mM. About three times the charge density of a plain PS surface."
        ),
    },
    "PS|carboxyl|particle": {
        "charge_density_c_m2": -0.0035,
        "band": (-0.0080, -0.0010),
        "zeta_mv": -60.0,
        "band_mv": (-75.0, -35.0),
        "contact_angle_deg": 80.0,
        "note": "Carboxyl-terminated PS latex. Weak acid groups, so the charge density falls strongly as pH drops below about 5.",
    },
    "PS|amine|particle": {
        "charge_density_c_m2": 0.0015,
        "band": (0.0004, 0.0040),
        "zeta_mv": 35.0,
        "band_mv": (15.0, 55.0),
        "contact_angle_deg": 75.0,
        "note": "Amino-functionalised PS. Positive over the acidic-to-neutral range.",
    },
    "PS|hydroxyl|particle": {
        "charge_density_c_m2": -0.0018,
        "band": (-0.0050, -0.0005),
        "zeta_mv": -45.0,
        "band_mv": (-60.0, -25.0),
        "contact_angle_deg": 70.0,
        "note": "Hydroxyl-rich / mildly oxidised PS. More hydrophilic than plain PS, still weakly negative.",
    },
    "PE|none|film": {
        "charge_density_c_m2": -0.0012,
        "band": (-0.0040, -0.0002),
        "zeta_mv": -40.0,
        "band_mv": (-60.0, -20.0),
        "contact_angle_deg": 95.0,
        "note": "Unfunctionalised polyethylene. Hydrophobic but with no strong acid/base groups.",
    },
    "PET|none|film": {
        "charge_density_c_m2": -0.0025,
        "band": (-0.0070, -0.0005),
        "zeta_mv": -50.0,
        "band_mv": (-70.0, -30.0),
        "contact_angle_deg": 75.0,
        "note": "Polyethylene terephthalate: ester groups hydrolyse slowly, giving a weakly negative, pH-dependent surface.",
    },
    "PMMA|none|particle": {
        "charge_density_c_m2": -0.0020,
        "band": (-0.0060, -0.0004),
        "zeta_mv": -45.0,
        "band_mv": (-65.0, -25.0),
        "contact_angle_deg": 72.0,
        "note": "Poly(methyl methacrylate): moderately hydrophilic, weakly negative.",
    },
}

PRESET_DIRECTORY_NAME = "plastic_presets"


def load_presets(config_directory: str | Path | None = None) -> dict[str, dict[str, object]]:
    """Merge the built-in presets with any user preset file found in config/."""
    presets = {key: dict(value) for key, value in PRESETS.items()}
    if config_directory:
        path = Path(config_directory) / PRESET_DIRECTORY_NAME / "plastic_surfaces.json"
        if path.is_file():
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return presets
            for key, value in payload.items():
                if isinstance(value, dict):
                    merged = dict(presets.get(key, {}))
                    merged.update(value)
                    merged["origin"] = "user preset file"
                    presets[key] = merged
    return presets


def preset_key(surface: PlasticSurface) -> str:
    return f"{surface.polymer.upper()}|{surface.functional_group.lower()}|{surface.form or 'unknown'}"


def find_preset(surface: PlasticSurface, presets: dict[str, dict[str, object]]) -> tuple[str, dict[str, object]] | None:
    polymer = surface.polymer.upper()
    group = surface.functional_group.lower()
    form = (surface.form or "").lower()
    for candidate in (f"{polymer}|{group}|{form}", f"{polymer}|{group}|film", f"{polymer}|{group}|particle", f"{polymer}|{group}|unknown"):
        if candidate in presets:
            return candidate, presets[candidate]
    for candidate in (f"{polymer}|none|film", f"{polymer}|none|particle"):
        if candidate in presets:
            return candidate, presets[candidate]
    return None


def film_contact_area_cm2(environment: Environment, diameter_cm: float = 1.0) -> float:
    """Geometric area of a round planar film, used when no area is supplied."""
    radius = diameter_cm / 2.0
    return math.pi * radius * radius


def specific_area_from_diameter(diameter_nm: float, density_g_cm3: float = 1.05) -> float:
    """Specific surface area (m^2/g) of non-porous spheres of the given diameter.

    For spheres, S/M = 6 / (rho * d). With d in cm and rho in g/cm^3 the result
    is in cm^2/g, so the final factor of 1e-4 converts it to m^2/g. A 100 nm
    polystyrene sphere therefore has about 57 m^2/g, which is the value used to
    turn a plastic concentration into an available surface area.
    """
    if diameter_nm <= 0:
        raise ValueError("particle diameter must be positive")
    diameter_cm = diameter_nm * 1e-7
    return 6.0 / (density_g_cm3 * diameter_cm) * 1e-4


def material_density(polymer: str) -> float:
    return {
        "PS": 1.05, "PE": 0.94, "PET": 1.38, "PMMA": 1.18,
        "PVC": 1.40, "PP": 0.90,
    }.get(polymer.upper(), 1.05)


def resolve_surface_charge(
    surface: PlasticSurface,
    environment: Environment,
    presets: dict[str, dict[str, object]] | None = None,
) -> dict[str, object]:
    """Determine the diffuse-layer charge density and how it was obtained.

    Resolution order (highest priority first):
      1. a supplied surface charge density;
      2. a supplied titratable-group density times the pH-dependent ionisation of
         that group (specific chemistry beats a generic preset);
      3. a supplied zeta potential converted with Grahame at the stated ionic
         strength;
      4. a literature preset for polymer x functional group x morphology.

    A preset's own reference zeta potential is used only in the consistency test
    in the test suite; it is never promoted to a simulated *measurement*.
    """
    presets = presets or PRESETS
    ionic_strength = environment.ionic_strength_m
    temperature = environment.temperature_c if environment.temperature_c is not None else 25.0
    dielectric = solvent_dielectric(environment)
    result: dict[str, object] = {
        "value": None,
        "source": "unavailable",
        "ionic_strength_m": ionic_strength,
        "temperature_c": temperature,
        "dielectric": dielectric,
        "band": None,
        "note": "",
        "preset": "",
        "is_preset": False,
    }

    if surface.surface_charge_density_c_m2 is not None:
        result.update({
            "value": float(surface.surface_charge_density_c_m2),
            "source": "supplied surface charge density",
            "note": "used as given; no preset substituted",
        })
        return result

    if surface.titratable_group_density_nm2 is not None:
        if environment.ph is None:
            result.update({
                "source": "titratable group density supplied but pH missing",
                "note": "group titration needs a pH",
            })
            return result
        group = surface.functional_group.lower()
        ph = float(environment.ph)
        if group == "sulfate":
            ionised = 1.0 / (1.0 + 10.0 ** (1.0 - ph))       # strong acid, pKa ~ 1
            charge_per_group = -1.0
        elif group == "carboxyl":
            ionised = 1.0 / (1.0 + 10.0 ** (4.5 - ph))
            charge_per_group = -1.0
        elif group in ("amine", "amino"):
            ionised = 1.0 / (1.0 + 10.0 ** (ph - 9.0))
            charge_per_group = 1.0
        elif group == "hydroxyl":
            ionised = 1.0 / (1.0 + 10.0 ** (10.0 - ph))
            charge_per_group = -1.0
        else:
            result.update({
                "source": f"titratable group density supplied for unsupported group '{group}'",
                "note": "supported groups: sulfate, carboxyl, amine, hydroxyl",
            })
            return result
        density_m2 = float(surface.titratable_group_density_nm2) * 1e18
        charge = charge_per_group * ionised * density_m2 * ELEMENTARY_CHARGE
        result.update({
            "value": charge,
            "source": (
                f"{surface.titratable_group_density_nm2:g} groups/nm2 of {group} at pH {ph:g} "
                f"({ionised:.3f} ionised)"
            ),
            "note": "pH-dependent group titration, no preset substituted",
        })
        return result

    if surface.zeta_potential_mv is not None:
        if ionic_strength is None or ionic_strength <= 0:
            result.update({
                "source": "zeta potential supplied but ionic strength missing",
                "note": (
                    "converting a zeta potential into a surface charge density requires the ionic strength; "
                    "supply ionic_strength_m to use the measured zeta potential"
                ),
            })
            return result
        potential_v = float(surface.zeta_potential_mv) * 1e-3
        charge = charge_density_from_potential(potential_v, ionic_strength, dielectric, temperature)
        result.update({
            "value": charge,
            "source": f"zeta potential {surface.zeta_potential_mv:g} mV via Grahame equation at I={ionic_strength:g} M",
            "note": "zeta potential is treated as the diffuse-layer potential",
        })
        return result

    preset = find_preset(surface, presets)
    if preset is None:
        result.update({
            "source": "no preset available",
            "note": f"no literature preset for {preset_key(surface)}; supply a charge density or zeta potential",
        })
        return result
    key, values = preset
    result.update({
        "value": float(values["charge_density_c_m2"]),
        "source": f"literature preset '{key}'",
        "band": tuple(values.get("band", ())),
        "note": str(values.get("note", "")),
        "preset": key,
        "preset_zeta_mv": values.get("zeta_mv"),
        "preset_contact_angle_deg": values.get("contact_angle_deg"),
        "preset_origin": values.get("origin", "built-in literature preset"),
        "is_preset": True,
    })
    return result


def surface_potential_mv(charge_density_c_m2: float, ionic_strength_m: float | None,
                         temperature_c: float = 25.0, dielectric: float = 78.4) -> float:
    if ionic_strength_m is None or ionic_strength_m <= 0:
        return float("nan")
    return 1000.0 * potential_from_charge_density(charge_density_c_m2, ionic_strength_m, dielectric, temperature_c)


def describe_surface(surface: PlasticSurface, environment: Environment,
                     presets: dict[str, dict[str, object]] | None = None) -> dict[str, object]:
    charge = resolve_surface_charge(surface, environment, presets)
    potential = surface_potential_mv(
        charge["value"], environment.ionic_strength_m,
        environment.temperature_c if environment.temperature_c is not None else 25.0,
        charge["dielectric"],
    ) if charge["value"] is not None else float("nan")
    return {
        "label": surface.label,
        "polymer": surface.polymer,
        "form": surface.form,
        "functional_group": surface.functional_group,
        "particle_diameter_nm": surface.particle_diameter_nm,
        "contact_angle_deg": surface.water_contact_angle_deg,
        "zeta_potential_mv": surface.zeta_potential_mv,
        "charge_density_c_m2": charge["value"],
        "charge_density_source": charge["source"],
        "charge_density_band": charge["band"],
        "charge_density_note": charge["note"],
        "preset": charge.get("preset", ""),
        "preset_origin": charge.get("preset_origin", ""),
        "surface_potential_mv": potential,
        "aged": surface.aged,
        "supplier": surface.supplier,
        "missing": surface.missing_fields(),
    }

"""The environment layer: pH, ionic strength, temperature, concentrations.

The Debye length derived here is the single most important coupling between the
environment and the interaction model, because it sets how far electrostatic
effects reach from the plastic surface.
"""

from __future__ import annotations

import math
import re

from .models import Environment, PlasticSurface
from .plastic import (
    AVOGADRO,
    EPSILON_0,
    ELEMENTARY_CHARGE,
    BOLTZMANN,
    film_contact_area_cm2,
    material_density,
    solvent_dielectric,
    specific_area_from_diameter,
)

# Buffer recognition: name pattern -> (pKa values, charge magnitudes).
# Only used to *estimate* ionic strength, and the estimate is always labelled.
BUFFER_PATTERNS: list[tuple[re.Pattern[str], tuple[float, ...], str]] = [
    (re.compile(r"phosphate|pbs|\bpi\b", re.IGNORECASE), (2.15, 7.20, 12.35), "phosphate"),
    (re.compile(r"tris", re.IGNORECASE), (8.06,), "tris"),
    (re.compile(r"hepes", re.IGNORECASE), (7.55,), "hepes"),
    (re.compile(r"\bmops\b", re.IGNORECASE), (7.20,), "mops"),
    (re.compile(r"\bmes\b", re.IGNORECASE), (6.10,), "mes"),
    (re.compile(r"acetate|acetic", re.IGNORECASE), (4.76,), "acetate"),
    (re.compile(r"citrate|citric", re.IGNORECASE), (3.13, 4.76, 6.40), "citrate"),
    (re.compile(r"borate|boric", re.IGNORECASE), (9.24,), "borate"),
    (re.compile(r"\bnaoh\b|\bkoh\b", re.IGNORECASE), (), "strong base"),
]

CONCENTRATION_PATTERN = re.compile(
    r"(\d+(?:\.\d+)?)\s*(mm|mM|uM|µM|nM|\bm\b|M)?", re.IGNORECASE
)


def _to_molar(value: float, unit: str | None) -> float:
    unit = (unit or "m").lower()
    if unit in ("m", ""):
        return value
    if unit == "mm":
        return value * 1e-3
    if unit in ("um", "µm"):
        return value * 1e-6
    if unit == "nm":
        return value * 1e-9
    return value


def parse_buffer(buffer: str) -> dict[str, object]:
    """Best-effort interpretation of a free-text buffer description."""
    text = (buffer or "").strip()
    result: dict[str, object] = {
        "text": text,
        "recognised": False,
        "concentration_m": None,
        "estimated_ionic_strength_m": None,
        "salt_m": None,
        "salt_name": "",
        "note": "",
    }
    if not text:
        return result

    for pattern, pka_values, name in BUFFER_PATTERNS:
        if pattern.search(text):
            result["recognised"] = True
            result["buffer_name"] = name
            result["pka_values"] = pka_values
            break

    match = CONCENTRATION_PATTERN.search(text)
    if match:
        result["concentration_m"] = _to_molar(float(match.group(1)), match.group(2))

    # A salt may be written either way round: "150 mM NaCl" or "NaCl 150 mM".
    # Getting this wrong silently drops the largest contribution to ionic
    # strength, so both orderings are handled explicitly.
    salt_names = (
        "nacl|kcl|licl|nano3|kno3|na2so4|mgcl2|cacl2|ammonium acetate|"
        "sodium chloride|potassium chloride|magnesium chloride|calcium chloride|sodium sulfate"
    )
    amount_first = re.search(
        rf"([\d.]+)\s*(mm|µm|um|nm|m)\s+(?:of\s+)?({salt_names})\b",
        text,
        re.IGNORECASE,
    )
    name_first = re.search(
        rf"\b({salt_names})\s*([\d.]+)?\s*(mm|µm|um|nm|m)?\b",
        text,
        re.IGNORECASE,
    )

    def _molarity(amount: str | None, unit: str | None) -> float | None:
        if amount is None or not str(amount).strip():
            return None
        return _to_molar(float(amount), unit or "m")

    def _multiplicity(name: str) -> int:
        normalised = name.lower()
        return {
            "nacl": 1, "kcl": 1, "licl": 1, "nano3": 1, "kno3": 1,
            "sodium chloride": 1, "potassium chloride": 1,
            "na2so4": 3, "mgcl2": 3, "cacl2": 3,
            "magnesium chloride": 3, "calcium chloride": 3,
            "sodium sulfate": 3, "ammonium acetate": 1,
        }.get(normalised, 1)

    salt_molar: float | None = None
    salt_name = ""
    if amount_first:
        salt_molar, salt_name = _molarity(amount_first.group(1), amount_first.group(2)), amount_first.group(3)
    elif name_first:
        salt_molar, salt_name = _molarity(name_first.group(2), name_first.group(3)), name_first.group(1)
    if salt_molar:
        result["salt_m"] = salt_molar
        result["salt_name"] = salt_name.lower()
        result["estimated_ionic_strength_m"] = salt_molar * _multiplicity(salt_name)
    return result


def ionic_strength_from_composition(environment: Environment) -> dict[str, object]:
    """Estimate ionic strength when it is not stated, and say how."""
    if environment.ionic_strength_m is not None and environment.ionic_strength_m > 0:
        return {
            "value": float(environment.ionic_strength_m),
            "source": "supplied",
            "note": "",
            "components": [],
        }

    parsed = parse_buffer(environment.buffer)
    components: list[str] = []
    total = 0.0
    if parsed.get("salt_m") and parsed.get("estimated_ionic_strength_m"):
        total += float(parsed["estimated_ionic_strength_m"])
        components.append(f"{parsed['salt_name']} {parsed['salt_m']:.3g} M -> I={float(parsed['estimated_ionic_strength_m']):.3g} M")

    concentration = parsed.get("concentration_m")
    if parsed.get("recognised") and concentration:
        pka_values = parsed.get("pka_values") or ()
        ph = environment.ph if environment.ph is not None else 7.0
        buffer_charge = 0.0
        for pka in pka_values:
            buffer_charge += 1.0 / (1.0 + 10.0 ** (pka - ph))
        if pka_values:
            # Buffer is supplied as its acid form; the conjugate base needed to
            # reach the stated pH is what carries ionic strength.
            buffer_charge += 1.0 / (1.0 + 10.0 ** (ph - pka_values[-1]))
        species_terms = sum(
            (1.0 / (1.0 + 10.0 ** (pka - ph)) if index == 1 else 1.0) * (
                1.0 / (1.0 + 10.0 ** (pka - ph))
            )
            for index, pka in enumerate(pka_values, start=1)
        )
        ionic = 0.5 * concentration * species_terms
        if ionic > 0:
            total += ionic
            components.append(f"{parsed.get('buffer_name')} {concentration:.3g} M -> I~{ionic:.3g} M")

    if total > 0:
        return {
            "value": total,
            "source": "estimated from the stated buffer",
            "note": "ionic strength was not supplied; this estimate is approximate and is labelled as such",
            "components": components,
        }

    return {
        "value": None,
        "source": "unavailable",
        "note": (
            "ionic strength was not supplied and could not be estimated from the buffer text; "
            "the Debye length and the electrostatic terms cannot be evaluated"
        ),
        "components": components,
    }


def debye_length_nm(ionic_strength_m: float | None, temperature_c: float = 25.0,
                    dielectric: float = 78.4) -> float:
    """Debye screening length for a 1:1 electrolyte, in nanometres."""
    if ionic_strength_m is None or ionic_strength_m <= 0:
        return float("nan")
    temperature_k = temperature_c + 273.15
    numerator = dielectric * EPSILON_0 * BOLTZMANN * temperature_k
    denominator = 2.0 * (ELEMENTARY_CHARGE ** 2) * AVOGADRO * ionic_strength_m * 1000.0
    return math.sqrt(numerator / denominator) * 1e9


def available_surface_area_m2(surface: PlasticSurface, environment: Environment) -> dict[str, object]:
    """Total plastic surface area offered to the protein solution."""
    if environment.available_surface_area_m2 is not None:
        return {
            "value": float(environment.available_surface_area_m2),
            "source": "supplied",
            "note": "",
        }
    if environment.plastic_concentration_mg_ml is None:
        return {
            "value": None,
            "source": "unavailable",
            "note": (
                "plastic concentration (or an explicit available_surface_area_m2) is required to compute "
                "the surface area available for adsorption"
            ),
        }
    volume_ml = environment.solution_volume_ml
    if volume_ml is None:
        return {
            "value": None,
            "source": "unavailable",
            "note": "solution volume is required to convert a plastic concentration into an available area",
        }
    mass_g = environment.plastic_concentration_mg_ml * volume_ml / 1000.0

    if surface.form == "particle" or (surface.form is None and surface.particle_diameter_nm is not None):
        diameter = surface.particle_diameter_nm
        if diameter is None:
            return {"value": None, "source": "unavailable", "note": "particle diameter is required for a particulate surface"}
        specific = surface.specific_area_m2_per_g or specific_area_from_diameter(diameter, material_density(surface.polymer))
        sources = "geometric sphere area from the supplied particle diameter"
        if surface.specific_area_m2_per_g:
            sources = "supplied specific surface area"
        return {
            "value": mass_g * specific * 1e-3,
            "source": sources,
            "note": f"{mass_g * 1000:.4g} mg plastic, {specific:.4g} m2/g",
        }

    if surface.form == "film" or surface.form is None:
        area_cm2 = film_contact_area_cm2(environment)
        return {
            "value": area_cm2 * 1e-4,
            "source": "geometric area of a 1 cm diameter film (no film area supplied)",
            "note": "supply available_surface_area_m2 for the real coupon geometry",
        }
    return {"value": None, "source": "unavailable", "note": f"unsupported surface form '{surface.form}'"}


def describe_environment(environment: Environment, surface: PlasticSurface) -> dict[str, object]:
    ionic = ionic_strength_from_composition(environment)
    temperature = environment.temperature_c if environment.temperature_c is not None else 25.0
    dielectric = solvent_dielectric(environment)
    debye = debye_length_nm(ionic["value"], temperature, dielectric)
    area = available_surface_area_m2(surface, environment)
    notes: list[str] = []
    if environment.solvent.lower() in ("d2o", "heavy water"):
        notes.append(
            "solvent is D2O: treated numerically as water for electrostatics (relative permittivity differs by "
            "well under 1%), but D2O isotope effects on pKa, protein stability and hydrophobic hydration are "
            "not modelled"
        )
    if environment.ionic_strength_m is None and ionic["value"] is not None:
        notes.append("ionic strength was estimated rather than stated")
    if environment.temperature_c is None:
        notes.append("temperature not stated; 25 C assumed for the Debye length")
    return {
        "ph": environment.ph,
        "ionic_strength_m": ionic["value"],
        "ionic_strength_source": ionic["source"],
        "ionic_strength_note": ionic["note"],
        "buffer": environment.buffer,
        "buffer_parsed": ionic["components"],
        "temperature_c": environment.temperature_c,
        "debye_length_nm": debye,
        "dielectric": dielectric,
        "protein_concentration_mg_ml": environment.protein_concentration_mg_ml,
        "plastic_concentration_mg_ml": environment.plastic_concentration_mg_ml,
        "solution_volume_ml": environment.solution_volume_ml,
        "incubation_time_h": environment.incubation_time_h,
        "available_surface_area_m2": area["value"],
        "available_surface_area_source": area["source"],
        "available_surface_area_note": area["note"],
        "solvent": environment.solvent,
        "missing": environment.missing_fields(),
        "notes": notes,
    }

"""SystemState: the single place where raw inputs become physical variables.

**Why this module exists.** The previous architecture let several code paths read
the same raw input independently. pH was used as a feature *and* inside a charge
calculation; ionic strength had its own effect *and* changed screening; aromatic
content was counted in a global term *and* again in a contact term. That is double
counting, and it makes the model's own explanations untrue.

The rule now enforced:

    every mechanism reads the SystemState, never the raw inputs

so each physical variable has exactly one definition and one consumer.

Identifiability is explicit
---------------------------
Every state field carries ``provenance`` and an ``identifiable`` flag. A quantity
this project cannot determine from the available data is marked
``latent/unidentified`` and is **not** given a plausible-looking number. That is the
difference between "we do not know the surface potential" and "the surface potential
is -0.002 C/m^2 because a table said so".

Corrected assumptions recorded here
-----------------------------------
* **zeta potential is not the surface potential.** It is the potential at the
  slipping plane. Anything built on it is labelled an ``electrostatic_proxy``, never
  a free energy.
* **ionic strength acts once**, through the Debye screening length. There is no
  separate ionic-strength score.
* **pH acts once**, by setting residue protonation, which then feeds charge.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from .environment import debye_length_nm, ionic_strength_from_composition
from .geometry import PKA_SIDE, VALID_AA
from .netio import HttpCache
from .plastic import resolve_surface_charge

# --------------------------------------------------------------------------
# Physical constants and conventions, defined once
# --------------------------------------------------------------------------

DEBYE_CONSTANT_NM_SQRT_M = 0.304   # lambda_D(nm) ~= 0.304 / sqrt(I/M) in water at 25 C
THERMAL_VOLTAGE_V_25C = 0.025693

#: Term used for anything this project cannot determine from the data it has.
UNIDENTIFIED = "latent/unidentified"

#: Free-solution pKa of the backbone termini. These are separate titratable groups
#: from any side chain and are counted once each, at the first and last residue.
PKA_ALPHA_AMINO = 8.0
PKA_ALPHA_CARBOXYL = 3.1


@dataclass
class StateField:
    """One physical variable, with how it was obtained and whether it is identified."""

    name: str
    value: Any
    unit: str = ""
    provenance: str = "inferred"       # measured | retrieved | inferred | assumed | latent/unidentified
    identifiable: bool = True
    source: str = ""
    note: str = ""

    def as_dict(self) -> dict:
        return {
            "name": self.name, "value": self.value, "unit": self.unit,
            "provenance": self.provenance, "identifiable": self.identifiable,
            "source": self.source, "note": self.note,
        }


# --------------------------------------------------------------------------
# Protein state
# --------------------------------------------------------------------------


@dataclass
class ProteinState:
    sequence: str = ""
    mature_sequence: str = ""
    mature_sequence_source: str = "unknown"
    length: int = 0
    knowledge: dict = field(default_factory=dict)
    structure_grade: str = "none"
    structure_path: str = ""
    structure_coverage: float = 0.0
    #: charge is defined here, once, at the query pH
    residue_charges: list[float] = field(default_factory=list)
    net_charge: float = 0.0
    charge_provenance: str = "inferred"
    fields: list[StateField] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "length": self.length,
            "mature_sequence_source": self.mature_sequence_source,
            "structure_grade": self.structure_grade,
            "structure_coverage": self.structure_coverage,
            "net_charge": self.net_charge,
            "charge_provenance": self.charge_provenance,
            "fields": [item.as_dict() for item in self.fields],
        }


# --------------------------------------------------------------------------
# Material state
# --------------------------------------------------------------------------


@dataclass
class MaterialState:
    """Polymer-intrinsic chemistry and sample-specific surface state, separated."""

    polymer: str = ""
    # intrinsic
    repeat_unit: str = ""
    aromatic: bool | None = None
    aromaticity_index: float | None = None      # A_M in the contact model, 0..1
    polar: bool | None = None
    hbond_donor: float | None = None            # D_M, 0..1
    hbond_acceptor: float | None = None         # A_M^HB, 0..1
    glass_transition_c: float | None = None
    density_g_cm3: float | None = None
    # sample specific
    form: str = ""
    functional_group: str = ""
    particle_diameter_nm: float | None = None
    water_contact_angle_deg: float | None = None
    aged: bool | None = None
    zeta_potential_mv: float | None = None
    surface_charge_density_c_m2: float | None = None
    surface_charge_provenance: str = "unknown"
    surface_charge_is_preset: bool = False
    #: the slip-plane potential, explicitly NOT the surface potential
    electrostatic_proxy_scale_v: float | None = None
    fields: list[StateField] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "polymer": self.polymer,
            "repeat_unit": self.repeat_unit,
            "aromatic": self.aromatic,
            "aromaticity_index": self.aromaticity_index,
            "hbond_donor": self.hbond_donor,
            "hbond_acceptor": self.hbond_acceptor,
            "form": self.form,
            "functional_group": self.functional_group,
            "particle_diameter_nm": self.particle_diameter_nm,
            "water_contact_angle_deg": self.water_contact_angle_deg,
            "zeta_potential_mv": self.zeta_potential_mv,
            "surface_charge_density_c_m2": self.surface_charge_density_c_m2,
            "surface_charge_provenance": self.surface_charge_provenance,
            "surface_charge_is_preset": self.surface_charge_is_preset,
            "electrostatic_proxy_scale_v": self.electrostatic_proxy_scale_v,
            "fields": [item.as_dict() for item in self.fields],
        }


# --------------------------------------------------------------------------
# Environment state
# --------------------------------------------------------------------------


@dataclass
class CausalPath:
    """One physical pathway from a raw input variable to a derived state.

    The no-double-counting rule is about the **raw input**, not about the number of
    mechanisms it may drive. Ionic strength is parsed once from whatever the source
    reported; it may then generate several derived states, each through a named pathway,
    and each mechanism reading one of those states is not double counting. What would be
    double counting is two mechanism terms both reading the *raw* ionic strength as if each
    had discovered it independently.

    V1 models only Debye screening, and that is a statement about what is currently
    supported by evidence, not a claim that ionic strength cannot act in any other way.
    Recording the unmodelled pathways explicitly keeps the physics open: adding
    Hofmeister behaviour or a stability term later is filling in a declared path, not
    contradicting a rule that said it could never exist.
    """

    raw: str                    # the input variable, parsed exactly once
    derives: str                # the derived state it produces
    mechanism: str              # what that derived state physically does
    modelled: bool = False
    reason: str = ""

    def as_dict(self) -> dict:
        return {
            "raw": self.raw,
            "derives": self.derives,
            "mechanism": self.mechanism,
            "modelled": self.modelled,
            "reason": self.reason,
        }


#: Ionic strength pathways. Exactly one raw parse; several legitimate derived states.
IONIC_PATHS: tuple[dict, ...] = (
    {"derives": "kappa_per_nm / debye_length_nm", "mechanism": "electrostatic screening",
     "modelled": True,
     "reason": "an exact consequence of ionic strength and dielectric constant"},
    {"derives": "hofmeister_series_position",
     "mechanism": "ion-specific salting-in / salting-out at the interface",
     "modelled": False,
     "reason": "needs the identity and concentration of each ion, which most sources do not "
               "report; ionic strength alone cannot determine it"},
    {"derives": "protein_stability_shift",
     "mechanism": "screening of intramolecular charge-charge interactions, changing folding "
                  "stability and therefore the population available to adsorb",
     "modelled": False,
     "reason": "needs a stability model or measured dTm against salt, which is not available "
               "for the query proteins"},
    {"derives": "surface_group_ionisation",
     "mechanism": "shifts in the apparent pKa of surface functional groups with ionic strength",
     "modelled": False,
     "reason": "surface pKa values for the material presets are not established"},
    {"derives": "hydration_water_structure",
     "mechanism": "changes in the structured water layer at a hydrophobic surface",
     "modelled": False,
     "reason": "no model available; would require interfacial water data"},
)

#: pH pathways. Also one raw parse, several derived states.
PH_PATHS: tuple[dict, ...] = (
    {"derives": "protein residue protonation", "mechanism": "side-chain and terminus charge",
     "modelled": True,
     "reason": "Henderson-Hasselbalch on the mature sequence"},
    {"derives": "surface functional-group protonation",
     "mechanism": "charge and hydrogen-bond donor/acceptor character of the surface",
     "modelled": False,
     "reason": "handled only through the preset functional group; a surface pKa is not "
               "available for these materials"},
    {"derives": "protein conformational state",
     "mechanism": "pH-driven unfolding or molten-globule formation, changing the exposed "
                  "contact area",
     "modelled": False,
     "reason": "requires a stability curve or structure ensemble, neither of which is in hand"},
)


@dataclass
class EnvironmentState:
    ph: float | None = None
    ionic_strength_m: float | None = None
    ionic_strength_source: str = "unknown"
    ionic_components: list[dict] = field(default_factory=list)
    debye_length_nm: float | None = None
    kappa_per_nm: float | None = None
    temperature_c: float | None = None
    protein_concentration_mg_ml: float | None = None
    plastic_concentration_mg_ml: float | None = None
    incubation_time_h: float | None = None
    mixing: str = ""                    # still | shaken | flow | unknown
    available_surface_area_m2: float | None = None
    #: Every pathway each raw variable opens, whether or not it is currently modelled.
    causal_paths: list[CausalPath] = field(default_factory=list)
    fields: list[StateField] = field(default_factory=list)

    def modelled_paths(self) -> list[CausalPath]:
        return [item for item in self.causal_paths if item.modelled]

    def unmodelled_paths(self) -> list[CausalPath]:
        return [item for item in self.causal_paths if not item.modelled]

    def consumers_of(self, raw: str) -> list[CausalPath]:
        return [item for item in self.causal_paths if item.raw == raw]

    def as_dict(self) -> dict:
        return {
            "ph": self.ph,
            "ionic_strength_m": self.ionic_strength_m,
            "ionic_strength_source": self.ionic_strength_source,
            "debye_length_nm": self.debye_length_nm,
            "kappa_per_nm": self.kappa_per_nm,
            "temperature_c": self.temperature_c,
            "protein_concentration_mg_ml": self.protein_concentration_mg_ml,
            "plastic_concentration_mg_ml": self.plastic_concentration_mg_ml,
            "incubation_time_h": self.incubation_time_h,
            "mixing": self.mixing,
            "available_surface_area_m2": self.available_surface_area_m2,
            "causal_paths": [item.as_dict() for item in self.causal_paths],
            "fields": [item.as_dict() for item in self.fields],
        }


# --------------------------------------------------------------------------
# The state
# --------------------------------------------------------------------------


@dataclass
class SystemState:
    """Z = G(P, M, E). Every mechanism reads this and nothing else."""

    query_id: str = ""
    endpoint: str = "direct_adsorption"
    protein: ProteinState = field(default_factory=ProteinState)
    material: MaterialState = field(default_factory=MaterialState)
    environment: EnvironmentState = field(default_factory=EnvironmentState)
    unidentified: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "query_id": self.query_id,
            "endpoint": self.endpoint,
            "protein": self.protein.as_dict(),
            "material": self.material.as_dict(),
            "environment": self.environment.as_dict(),
            "unidentified": self.unidentified,
            "notes": self.notes,
        }


# --------------------------------------------------------------------------
# Builders
# --------------------------------------------------------------------------


def residue_charges(sequence: str, ph: float) -> list[float]:
    """Henderson-Hasselbalch charge per residue. The definition of pH's effect.

    Used when no structure-aware protonation is available. With a structure, the
    project should prefer a structure-aware calculation (for example PDB2PQR); that
    path is not implemented here and is reported as such rather than silently
    substituted by this approximation.
    """
    charges: list[float] = []
    for index, residue in enumerate(sequence):
        if residue not in VALID_AA:
            charges.append(0.0)
            continue
        if residue in ("K", "R", "H"):
            value = 1.0 / (1.0 + 10.0 ** (ph - PKA_SIDE[residue]))
        elif residue in ("D", "E", "C", "Y"):
            value = -1.0 / (1.0 + 10.0 ** (PKA_SIDE[residue] - ph))
        else:
            value = 0.0
        # Termini are separate groups from the side chains. Written as two independent
        # contributions so a one-residue sequence, where both termini land on the same
        # residue, cannot have one silently overwrite the other.
        alpha_amino = 1.0 / (1.0 + 10.0 ** (ph - PKA_ALPHA_AMINO))
        alpha_carboxyl = -1.0 / (1.0 + 10.0 ** (PKA_ALPHA_CARBOXYL - ph))
        if index == 0:
            value += alpha_amino
        if index == len(sequence) - 1:
            value += alpha_carboxyl
        charges.append(value)
    return charges


#: Polymer-intrinsic chemistry. Retrieved chemistry, not a measurement of a sample.
POLYMER_CHEMISTRY: dict[str, dict] = {
    "PS":   {"repeat_unit": "C8H8", "aromatic": True,  "aromaticity_index": 1.00,
             "polar": False, "hbond_donor": 0.0, "hbond_acceptor": 0.0,
             "glass_transition_c": 100.0, "density_g_cm3": 1.05,
             "source": "repeat-unit chemistry: aromatic pendant ring, no polar group"},
    "PE":   {"repeat_unit": "C2H4", "aromatic": False, "aromaticity_index": 0.0,
             "polar": False, "hbond_donor": 0.0, "hbond_acceptor": 0.0,
             "glass_transition_c": -120.0, "density_g_cm3": 0.94,
             "source": "repeat-unit chemistry: pure aliphatic"},
    "PET":  {"repeat_unit": "C10H8O4", "aromatic": True, "aromaticity_index": 0.55,
             "polar": True, "hbond_donor": 0.0, "hbond_acceptor": 0.6,
             "glass_transition_c": 76.0, "density_g_cm3": 1.38,
             "source": "repeat-unit chemistry: aromatic ring plus ester carbonyl"},
    "PMMA": {"repeat_unit": "C5H8O2", "aromatic": False, "aromaticity_index": 0.0,
             "polar": True, "hbond_donor": 0.0, "hbond_acceptor": 0.7,
             "glass_transition_c": 105.0, "density_g_cm3": 1.18,
             "source": "repeat-unit chemistry: ester side chain"},
    "PVC":  {"repeat_unit": "C2H3Cl", "aromatic": False, "aromaticity_index": 0.0,
             "polar": True, "hbond_donor": 0.0, "hbond_acceptor": 0.2,
             "glass_transition_c": 82.0, "density_g_cm3": 1.40,
             "source": "repeat-unit chemistry: polar C-Cl, weak acceptor"},
    "PP":   {"repeat_unit": "C3H6", "aromatic": False, "aromaticity_index": 0.0,
             "polar": False, "hbond_donor": 0.0, "hbond_acceptor": 0.0,
             "glass_transition_c": -10.0, "density_g_cm3": 0.90,
             "source": "repeat-unit chemistry: aliphatic"},
    "PLA":  {"repeat_unit": "C3H4O2", "aromatic": False, "aromaticity_index": 0.0,
             "polar": True, "hbond_donor": 0.0, "hbond_acceptor": 0.7,
             "glass_transition_c": 60.0, "density_g_cm3": 1.24,
             "source": "repeat-unit chemistry: aliphatic ester"},
    "PA":   {"repeat_unit": "C6H11NO", "aromatic": False, "aromaticity_index": 0.0,
             "polar": True, "hbond_donor": 0.8, "hbond_acceptor": 0.7,
             "glass_transition_c": 47.0, "density_g_cm3": 1.13,
             "source": "repeat-unit chemistry: amide, both donor and acceptor"},
}


def build_material_state(surface, environment) -> MaterialState:
    """Turn a surface descriptor into physical material variables, once."""
    state = MaterialState(
        polymer=(surface.polymer or "").upper(),
        form=surface.form or "unknown",
        functional_group=surface.functional_group or "unknown",
        particle_diameter_nm=surface.particle_diameter_nm,
        water_contact_angle_deg=surface.water_contact_angle_deg,
        aged=surface.aged,
        zeta_potential_mv=surface.zeta_potential_mv,
        surface_charge_density_c_m2=surface.surface_charge_density_c_m2,
    )
    chemistry = POLYMER_CHEMISTRY.get(state.polymer)
    if chemistry:
        state.repeat_unit = chemistry["repeat_unit"]
        state.aromatic = chemistry["aromatic"]
        state.aromaticity_index = chemistry["aromaticity_index"]
        state.polar = chemistry["polar"]
        state.hbond_donor = chemistry["hbond_donor"]
        state.hbond_acceptor = chemistry["hbond_acceptor"]
        state.glass_transition_c = chemistry["glass_transition_c"]
        state.density_g_cm3 = chemistry["density_g_cm3"]
        state.fields.append(StateField(
            "polymer_chemistry", chemistry["repeat_unit"], provenance="retrieved",
            source=chemistry["source"],
            note="polymer-intrinsic chemistry; independent of the specific sample",
        ))
    else:
        state.fields.append(StateField(
            "polymer_chemistry", None, provenance=UNIDENTIFIED, identifiable=False,
            note=f"no repeat-unit chemistry recorded for '{state.polymer or 'unspecified'}'",
        ))

    if surface.functional_group and surface.functional_group.lower() not in ("none", "unknown"):
        # A functional group changes the surface chemistry, so the intrinsic
        # aromaticity/hydrogen-bond indices from the bare polymer are adjusted
        # explicitly rather than left to look like the unmodified material.
        group = surface.functional_group.lower()
        if group == "sulfate":
            state.hbond_acceptor = max(state.hbond_acceptor or 0.0, 0.5)
        elif group in ("carboxyl", "carboxylic", "cooh"):
            state.hbond_donor = max(state.hbond_donor or 0.0, 0.5)
            state.hbond_acceptor = max(state.hbond_acceptor or 0.0, 0.6)
        elif group in ("amine", "amino"):
            state.hbond_donor = max(state.hbond_donor or 0.0, 0.7)
        state.fields.append(StateField(
            "functional_group_effect", group, provenance="retrieved",
            source="declared surface functionalisation",
            note="modifies the hydrogen-bond indices above; recorded so the adjustment is visible",
        ))

    charge = resolve_surface_charge(surface, environment)
    state.surface_charge_provenance = (
        "literature" if charge.get("is_preset") else ("measured" if charge["value"] is not None else UNIDENTIFIED)
    )
    state.surface_charge_is_preset = bool(charge.get("is_preset"))
    if charge["value"] is not None:
        state.surface_charge_density_c_m2 = float(charge["value"])
    state.fields.append(StateField(
        "surface_charge_density", state.surface_charge_density_c_m2, "C/m^2",
        provenance=state.surface_charge_provenance,
        identifiable=charge["value"] is not None,
        source=str(charge["source"]),
        note="" if charge["value"] is not None else str(charge.get("note", "")),
    ))

    # The electrostatic proxy scale. zeta is the slip-plane potential, so this is a
    # proxy for the approach interaction, NOT an electrostatic free energy.
    if surface.zeta_potential_mv is not None:
        state.electrostatic_proxy_scale_v = float(surface.zeta_potential_mv) * 1e-3
        state.fields.append(StateField(
            "electrostatic_proxy_scale", state.electrostatic_proxy_scale_v, "V",
            provenance="measured", source="supplied zeta potential",
            note="zeta is the slipping-plane potential, not the surface potential; used only as a proxy",
        ))
    else:
        state.fields.append(StateField(
            "electrostatic_proxy_scale", None, "V", provenance=UNIDENTIFIED, identifiable=False,
            note="no zeta potential supplied; the electrostatic proxy cannot be scaled from measurement",
        ))
    return state


def build_environment_state(environment, surface) -> EnvironmentState:
    """Turn conditions into physical variables.

    Each raw input is parsed exactly once, and every pathway it opens is recorded as a
    :class:`CausalPath` whether or not it is modelled. Parsing once is what prevents double
    counting; recording the unmodelled pathways is what prevents a future mechanism from
    being blocked by a rule that was only ever meant to describe V1's coverage.
    """
    ionic = ionic_strength_from_composition(environment)
    state = EnvironmentState(
        ph=environment.ph,
        ionic_strength_m=ionic["value"],
        ionic_strength_source=ionic["source"],
        ionic_components=[{"detail": item} for item in ionic.get("components", [])],
        temperature_c=environment.temperature_c,
        protein_concentration_mg_ml=environment.protein_concentration_mg_ml,
        plastic_concentration_mg_ml=environment.plastic_concentration_mg_ml,
        incubation_time_h=environment.incubation_time_h,
        mixing=(environment.labels or {}).get("mixing", "unknown"),
    )
    state.causal_paths.extend(
        CausalPath(raw="ionic_strength_m", **item) for item in IONIC_PATHS
    )
    state.causal_paths.extend(CausalPath(raw="ph", **item) for item in PH_PATHS)

    temperature = environment.temperature_c if environment.temperature_c is not None else 25.0
    if ionic["value"]:
        state.debye_length_nm = debye_length_nm(ionic["value"], temperature, 78.4)
        state.kappa_per_nm = 1.0 / state.debye_length_nm
        state.fields.append(StateField(
            "debye_length", state.debye_length_nm, "nm", provenance="inferred",
            source=ionic["source"],
            note="ionic strength is parsed once from the source and this is its modelled "
                 "consequence; no separate ionic-strength score exists anywhere. Other "
                 "declared ionic pathways are listed in causal_paths and are not modelled.",
        ))
    else:
        state.fields.append(StateField(
            "debye_length", None, "nm", provenance=UNIDENTIFIED, identifiable=False,
            note="ionic strength is unavailable, so screening is unidentified and electrostatics "
                 "cannot be evaluated",
        ))
    if state.mixing in ("", "unknown"):
        state.fields.append(StateField(
            "mixing_regime", "unknown", provenance=UNIDENTIFIED, identifiable=False,
            note="mixing is not stated, so no transport model can be selected; encounter is reported "
                 "as transport_uncertain rather than assuming one k_on",
        ))
    return state


def build_system_state(
    record,
    surface,
    environment,
    endpoint: str = "direct_adsorption",
    knowledge=None,
    analysis=None,
    structure_grade: str = "none",
    cache: HttpCache | None = None,
    retrieve_knowledge: bool = False,
) -> SystemState:
    """Assemble Z = G(P, M, E).

    ``retrieve_knowledge`` is opt-in because it needs the network. Descriptive
    knowledge only: no outcome is ever fetched here.
    """
    state = SystemState(query_id=record.protein_id, endpoint=endpoint)

    # --- protein ----------------------------------------------------------
    protein = ProteinState(sequence=record.scored_sequence, length=len(record.scored_sequence))
    protein.structure_grade = structure_grade
    if analysis is not None:
        protein.structure_path = getattr(analysis.source, "path", "") if analysis.source else ""
        protein.structure_coverage = (
            getattr(analysis, "sequence_coverage", 0.0) or 1.0
        )
        protein.mature_sequence = "".join(residue.one_letter for residue in analysis.residues)
        protein.mature_sequence_source = "modelled chain in the retrieved structure"
    else:
        protein.mature_sequence = protein.sequence
        protein.mature_sequence_source = "query sequence (no structure, so no chain boundaries)"

    if retrieve_knowledge and cache is not None:
        from .knowledge import fetch_knowledge, mature_sequence

        retrieved = fetch_knowledge(
            cache, accession=getattr(record, "uniprot_id", "") or "",
            sequence=record.scored_sequence, protein_name=getattr(record, "name", "") or "",
            organism=getattr(record, "organism", "") or "",
        )
        protein.knowledge = retrieved.as_dict()
        if retrieved.sequence:
            sequence, source = mature_sequence(retrieved)
            if sequence:
                protein.mature_sequence = sequence
                protein.mature_sequence_source = source
                protein.fields.append(StateField(
                    "mature_sequence", f"{len(sequence)} aa", provenance="retrieved", source=source,
                    note="the mature chain is what an experiment would contain; a precursor would give "
                         "a wrong accessible surface",
                ))
        for name in retrieved.unavailable:
            state.unidentified.append(f"protein.{name}")

    ph_for_charge = environment.ph if environment.ph is not None else 7.0
    protein.residue_charges = residue_charges(protein.mature_sequence, ph_for_charge)
    protein.net_charge = sum(protein.residue_charges)
    protein.charge_provenance = "inferred"
    protein.fields.append(StateField(
        "net_charge", protein.net_charge, "e", provenance="inferred",
        source="Henderson-Hasselbalch on the mature sequence",
        note="structure-aware protonation (for example PDB2PQR) is not implemented; if a structure is "
             "available this approximation is the honest fallback and is reported as one",
    ))
    state.protein = protein

    # --- material and environment ----------------------------------------
    # Order matters: the surface-charge proxy is screened by the Debye length, so the
    # environment must be resolved before the material. Building the material first
    # raises, which is how this ordering error surfaced.
    state.environment = build_environment_state(environment, surface)
    state.material = build_material_state(surface, environment)

    for collection in (state.material.fields, state.environment.fields, protein.fields):
        for item in collection:
            if not item.identifiable:
                state.unidentified.append(f"{item.name}")
    state.unidentified = sorted(set(state.unidentified))
    return state

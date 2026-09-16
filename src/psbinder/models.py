"""Data structures for the V0.2 protein x plastic surface x environment model."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

UNKNOWN = "Unknown"
# A first-class outcome distinct from Unknown: the system has partial evidence
# but no branch strong enough to carry an overall assessment. Used when the only
# thing that could run is a hand-written heuristic prior.
UNRESOLVED = "Unresolved"

RATINGS = ("Very Low", "Low", "Low\u2013Medium", "Medium", "Medium\u2013High", "High", "Very High", UNKNOWN)


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------


@dataclass
class ProteinRecord:
    protein_id: str
    sequence: str
    name: str = ""
    uniprot_id: str = ""
    organism: str = ""
    source_type: str = "natural protein"
    construct_sequence: str = ""
    prior_evidence: str = "unknown"
    feasibility: float | None = None
    structure_path: str = ""

    @property
    def scored_sequence(self) -> str:
        return self.construct_sequence or self.sequence


@dataclass
class PlasticSurface:
    """One explicitly described plastic surface.

    Every field is optional. A field left as ``None`` is reported as missing
    information rather than silently replaced by a default that would look like
    a measurement.
    """

    label: str = "PS_plain"
    polymer: str = "PS"
    form: str | None = None                 # film | particle | unknown
    functional_group: str = "none"          # none | sulfate | carboxyl | amine | hydroxyl | other
    particle_diameter_nm: float | None = None
    specific_area_m2_per_g: float | None = None
    titratable_group_density_nm2: float | None = None
    surface_charge_density_c_m2: float | None = None
    zeta_potential_mv: float | None = None
    water_contact_angle_deg: float | None = None
    aged: bool | None = None
    supplier: str = ""
    provenance: dict[str, str] = field(default_factory=dict)

    def missing_fields(self, require_particle_size: bool = True) -> list[str]:
        missing: list[str] = []
        if self.functional_group in (None, "", "unknown"):
            missing.append("surface functionalization")
        if self.surface_charge_density_c_m2 is None and self.zeta_potential_mv is None \
                and self.titratable_group_density_nm2 is None:
            missing.append("surface charge density (or zeta potential, or titratable group density)")
        if self.form in (None, "", "unknown"):
            missing.append("surface form (planar film vs particle)")
        if require_particle_size and self.form == "particle" and self.particle_diameter_nm is None:
            missing.append("particle diameter")
        if self.water_contact_angle_deg is None:
            missing.append("water contact angle")
        return missing


@dataclass
class Environment:
    """Experimental conditions. ``None`` means genuinely not stated."""

    ph: float | None = None
    ionic_strength_m: float | None = None
    temperature_c: float | None = None
    protein_concentration_mg_ml: float | None = None
    plastic_concentration_mg_ml: float | None = None
    incubation_time_h: float | None = None
    buffer: str = ""
    solvent: str = "water"
    solution_volume_ml: float | None = None
    available_surface_area_m2: float | None = None
    labels: dict[str, str] = field(default_factory=dict)

    def missing_fields(self) -> list[str]:
        missing: list[str] = []
        if self.ph is None:
            missing.append("pH")
        if self.ionic_strength_m is None:
            missing.append("ionic strength")
        if self.temperature_c is None:
            missing.append("temperature")
        if self.protein_concentration_mg_ml is None:
            missing.append("protein concentration")
        if self.incubation_time_h is None:
            missing.append("incubation time")
        return missing


# --------------------------------------------------------------------------
# Structure analysis
# --------------------------------------------------------------------------


@dataclass
class Atom:
    serial: int
    name: str
    residue_name: str
    chain_id: str
    residue_number: int
    element: str
    x: float
    y: float
    z: float
    b_factor: float
    radius: float
    exposure: float = 0.0
    accessible_area: float = 0.0

    @property
    def coord(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.z)


@dataclass
class Residue:
    index: int                 # 1-based position in the modelled chain
    residue_number: int
    name: str                  # three-letter code
    one_letter: str
    chain_id: str
    atoms: list[Atom] = field(default_factory=list)
    accessible_area: float = 0.0
    relative_accessibility: float = 0.0
    charge: float = 0.0
    is_n_terminal: bool = False
    is_c_terminal: bool = False


@dataclass
class AtomCharge:
    """One ionisable group placed in 3D, used for electrostatics."""

    residue_index: int
    residue: str
    atom_name: str
    coord: tuple[float, float, float]
    charge: float
    exposed: bool


@dataclass
class SurfacePatch:
    """A spatially contiguous cluster of exposed residues on the protein surface."""

    patch_id: int
    residue_indices: list[int]
    sequence_positions: list[int]
    residues: str                     # one-letter sequence of the patch
    center: tuple[float, float, float]
    total_accessible_area: float
    hydrophobic_area: float
    aromatic_area: float
    polar_area: float
    positive_charge: float
    negative_charge: float
    contact_score: float              # fraction of patch area that is hydrophobic/aromatic
    aromatic_residues: int
    n_residues: int


@dataclass
class StructureSource:
    """Where the 3D coordinates came from, so confidence can be graded."""

    kind: str = "none"                # experimental | predicted | none
    identifier: str = ""
    path: str = ""
    method: str = ""
    resolution_a: float | None = None
    chain_id: str = ""
    n_residues: int = 0
    note: str = ""


@dataclass
class ExposureAnalysis:
    """Everything derived from 3D coordinates for one protein."""

    source: StructureSource
    residues: list[Residue] = field(default_factory=list)
    charges: list[AtomCharge] = field(default_factory=list)
    patches: list[SurfacePatch] = field(default_factory=list)
    contact_clusters: list[SurfacePatch] = field(default_factory=list)
    total_asa: float = 0.0
    hydrophobic_asa: float = 0.0
    aromatic_asa: float = 0.0
    polar_asa: float = 0.0
    charged_asa: float = 0.0
    buried_hydrophobic_asa: float = 0.0
    net_charge: float = 0.0
    radius_of_gyration: float = 0.0
    max_dimension: float = 0.0
    sequence_coverage: float = 0.0
    warnings: list[str] = field(default_factory=list)

    @property
    def available(self) -> bool:
        return bool(self.residues)


# --------------------------------------------------------------------------
# Outputs
# --------------------------------------------------------------------------


@dataclass
class LayerResult:
    name: str
    score: float | None               # 0..100 index, None when not computable
    rating: str
    confidence: str
    components: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


@dataclass
class InteractionResult:
    """Screened-electrostatics and hydrophobic contact energetics."""

    debye_length_nm: float
    surface_potential_mv: float
    surface_potential_source: str
    hydrophobic_drive_kt: float
    electrostatic_min_kt: float
    electrostatic_at_contact_kt: float
    electrostatic_barrier_kt: float
    dielectric_self_energy_kt: float
    total_interaction_kt: float
    best_separation_nm: float
    contact_area_a2: float
    notes: list[str] = field(default_factory=list)


@dataclass
class AccessResult:
    """Condition-layer result: can the protein reach and occupy the surface?"""

    kinetic_access_index: float | None
    surface_availability_index: float | None
    blocking_factors: list[str] = field(default_factory=list)
    max_surface_excess_mg_m2: float | None = None
    predicted_surface_excess_mg_m2: float | None = None
    predicted_depletion_fraction: float | None = None
    notes: list[str] = field(default_factory=list)


@dataclass
class Prediction:
    protein_id: str
    layers: dict[str, LayerResult]
    final_rating: str
    final_confidence: str
    intrinsic_index: float | None
    compatibility_index: float | None
    condition_index: float | None
    final_index: float | None
    interaction: InteractionResult | None = None
    access: AccessResult | None = None
    exposure: ExposureAnalysis | None = None
    missing_information: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    components: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Contribution:
    """One signed, named term of the mechanism branch.

    Convention: negative values favour adsorption, positive values oppose it.
    Every contribution carries the provenance of the coefficient that produced
    it, so an assumed constant can never silently drive the result.
    """

    name: str
    value: float
    unit: str = "kT"
    provenance: str = "assumed"
    source: str = ""
    coefficient: float | None = None
    coefficient_unit: str = ""
    index: float | None = None          # this term alone, mapped onto 0..1
    notes: list[str] = field(default_factory=list)

    @property
    def signed_label(self) -> str:
        if self.value < 0:
            return "favours adsorption"
        if self.value > 0:
            return "opposes adsorption"
        return "neutral"


@dataclass
class MechanismPrediction:
    """The known-mechanism branch: interpretable, signed, separately reportable."""

    contributions: list[Contribution] = field(default_factory=list)
    total_kt: float = 0.0
    prior_logit: float = 0.0
    # NOT a probability. A monotone transform of an uncalibrated energy whose
    # coefficients are declared assumed/literature. See psbinder.calibration.
    prior_score: float | None = None
    rating: str = UNKNOWN
    confidence: str = "Low"
    weakest_provenance: str = "unknown"
    provenance_summary: dict[str, list[str]] = field(default_factory=dict)
    labels: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def term(self, name: str) -> "Contribution | None":
        for item in self.contributions:
            if item.name == name:
                return item
        return None

    def as_dict(self) -> dict[str, Any]:
        return {
            "total_kt": self.total_kt,
            "prior_logit": self.prior_logit,
            "prior_score": self.prior_score,
            "prior_score_label": "uncalibrated_propensity",
            "rating": self.rating,
            "rating_qualifier": "uncalibrated",
            "confidence": self.confidence,
            "weakest_provenance": self.weakest_provenance,
            "provenance_summary": self.provenance_summary,
            "contributions": [
                {
                    "name": item.name,
                    "value": item.value,
                    "unit": item.unit,
                    "index": item.index,
                    "provenance": item.provenance,
                    "source": item.source,
                    "coefficient": item.coefficient,
                    "coefficient_unit": item.coefficient_unit,
                    "signed_label": item.signed_label,
                    "notes": item.notes,
                }
                for item in self.contributions
            ],
            "labels": self.labels,
            "notes": self.notes,
        }


@dataclass
class RankedProteinV2:
    record: ProteinRecord
    surface: PlasticSurface
    environment: Environment
    prediction: Prediction
    rank: int = 0
    percentile: float = 0.0
    panel_role: str = ""
    analysis: Any = None


# --------------------------------------------------------------------------
# V1 compatibility
# --------------------------------------------------------------------------
# The V1 sequence-only ranker is retained under `psbinder rank-v1` so that
# earlier runs stay reproducible. It is not the default path any more.


@dataclass
class Hotspot:
    start: int
    end: int
    sequence: str
    window_size: int
    score: float
    features: dict[str, float]


@dataclass
class RankedProtein:
    record: ProteinRecord
    score: float
    rank: int = 0
    percentile: float = 0.0
    binding_rank: str = "Medium"
    confidence: str = "Low"
    features: dict[str, float] = field(default_factory=dict)
    hotspots: list[Hotspot] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    panel_role: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

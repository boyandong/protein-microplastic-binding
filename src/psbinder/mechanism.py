"""The known-mechanism branch.

This branch states what we currently believe we understand, in a form where each
term can be inspected, signed and traced to a coefficient with declared
provenance. It does **not** claim to be the answer: the learned branch may
disagree with it, and that disagreement is the most informative output the
system produces.

Convention: in this branch **negative energies favour adsorption**.

Everything the branch produces is a *concept-level* quantity, not a single
opaque score. The list below is what a reader is entitled to see:

============================  ==================================================
concept                       what it measures
============================  ==================================================
aliphatic_contact             exposed apolar area able to make van der Waals contact
aromatic_contact              exposed aromatic (W/F/Y) area in the contact patch
aromatic_anchoring            extra aromatic preference over aliphatic contact
hydrogen_bond_potential       exposed polar/H-bonding area in the contact patch
electrostatic_interaction     protein net charge against the diffuse layer
charge_complementarity        counterion release from oppositely charged patches
interfacial_dielectric        desolvation penalty near a low-permittivity surface
surface_accessibility         can the protein reach and occupy the surface
============================  ==================================================
"""

from __future__ import annotations

import math

from .evidence import GRADE_STARS
from .geometry import HBOND, MAX_ASA, clamp
from .interaction import (
    born_transfer_energy_kt,
    contact_patch,
    electrostatic_profile,
    evaluate_interaction,
    hydrophobic_driving_force_kt,
    bjerrum_length_nm,
)
from .layers import rating_from_index
from .models import (
    UNKNOWN,
    Contribution,
    Environment,
    ExposureAnalysis,
    InteractionResult,
    MechanismPrediction,
    PlasticSurface,
)
from .plastic import surface_potential_mv
from .rigor import Value, summarise_provenance, weakest_provenance

# --------------------------------------------------------------------------
# Coefficient provenance
# --------------------------------------------------------------------------
# Every coefficient used by this branch is declared here with the strongest
# honest label. "fitted" is reserved for constants calibrated against data, and
# none currently qualify, so the branch reports "assumed" as its weakest link
# whenever it runs.

COEFFICIENT_PROVENANCE: dict[str, tuple[str, float, str, str]] = {
    # name: (provenance, default value, unit, source)
    "hydrophobic_kt_per_a2": (
        "literature", 0.02,
        "kT / A^2",
        "macroscopic hydrophobic free-energy scale of roughly 20-50 mJ/m^2 converted to kT/A^2; "
        "a range from physical chemistry, not a fit to adsorption data",
    ),
    "aromatic_kt_per_a2": (
        "literature", 0.03,
        "kT / A^2",
        "aromatic residues are enriched at polystyrene-binding interfaces in peptide-binding datasets, so the "
        "per-area rate is set above the aliphatic rate (1.5x). The size of that preference is a hypothesis.",
    ),
    "hbond_kt_per_a2": (
        "assumed", 0.004,
        "kT / A^2",
        "polar contact contribution on a hydrophobic surface; chosen small because polar groups are largely "
        "desolvated at a polystyrene interface and burying a charged group there is unfavourable. No "
        "independent constraint.",
    ),
    "prior_midpoint_kt": (
        "assumed", -8.0,
        "kT",
        "energy at which the prior branch is indifferent. Chosen so that a protein with a small apolar contact "
        "patch (about 200 A^2) lands near the decision boundary. Placeholder until calibration data exists.",
    ),
    "prior_slope_kt": (
        "assumed", 3.5,
        "kT",
        "logistic slope of the prior branch; placeholder until calibration data exists",
    ),
    "self_penalty_normaliser_kt": (
        "assumed", 12.0,
        "kT",
        "normaliser for the dielectric penalty inside the intrinsic index",
    ),
    "contact_area_sufficiency_a2": (
        "assumed", 300.0,
        "A^2",
        "reference contact patch size; a scale choice, not a measurement",
    ),
    "interface_screening_ratio": (
        "assumed", 2.25,
        "dimensionless",
        "reduced screening of the protein ion cloud at the interface; chosen to give a 1-3 kT penalty "
        "for a protein like lysozyme, and the single most in need of independent constraint",
    ),
    "interfacial_penalty_damping": (
        "assumed", 0.35,
        "dimensionless",
        "discrete-point Born models overestimate the interfacial penalty; damping is a correction "
        "factor with no independent calibration",
    ),
}


def coefficient(name: str) -> Value:
    provenance, default, unit, source = COEFFICIENT_PROVENANCE[name]
    return Value(name=name, value=default, unit=unit, provenance=provenance, source=source)


def coefficient_documentation() -> list[dict]:
    return [
        {
            "name": name,
            "provenance": provenance,
            "value": default,
            "unit": unit,
            "source": source,
        }
        for name, (provenance, default, unit, source) in COEFFICIENT_PROVENANCE.items()
    ]


def _coefficient_values(constants: dict[str, float]) -> dict[str, Value]:
    values: dict[str, Value] = {}
    for name in COEFFICIENT_PROVENANCE:
        config_key = {
            "hydrophobic_kt_per_a2": "hydrophobic_kt_per_a2",
            "aromatic_kt_per_a2": "aromatic_kt_per_a2",
            "hbond_kt_per_a2": "hbond_kt_per_a2",
            "prior_midpoint_kt": "compatibility_midpoint_kt",
            "prior_slope_kt": "compatibility_slope_kt",
            "self_penalty_normaliser_kt": "self_penalty_normaliser_kt",
            "contact_area_sufficiency_a2": "contact_area_sufficiency_a2",
            "interface_screening_ratio": "interface_screening_ratio",
            "interfacial_penalty_damping": "interfacial_penalty_damping",
        }[name]
        declared = coefficient(name)
        if config_key in constants:
            setattr(declared, "value", float(constants[config_key]))
            declared.notes.append(f"value taken from config key '{config_key}'")
        values[name] = declared
    return values


# --------------------------------------------------------------------------
# Concept extraction
# --------------------------------------------------------------------------


def _patch_split(analysis: ExposureAnalysis) -> tuple[float, float, float, float]:
    """Return (aliphatic area, aromatic area, cluster polar area, total cluster area).

    ``HYDROPHOBIC`` in this project is the aliphatic set (A V L I M C) and
    ``AROMATIC`` is F W Y, so the two are already disjoint and no subtraction is
    needed. They must stay disjoint: a residue counted in both sets would be
    counted twice in the total energy.
    """
    patch = contact_patch(analysis)
    if patch is None:
        return 0.0, 0.0, 0.0, 0.0
    return patch.hydrophobic_area, patch.aromatic_area, patch.polar_area, patch.total_accessible_area


def _neighbourhood_polar_area(analysis: ExposureAnalysis, clusters) -> float:
    """Exposed polar area in the surface region around the apolar contact cluster.

    A cluster contains only apolar residues by construction, so its own polar
    area is zero. The H-bonding opportunity at a contact site is therefore
    measured over the residues near the cluster in 3D, which is the surface
    region the plastic would actually face.
    """
    cluster = clusters[0] if clusters else None
    if cluster is None:
        return 0.0
    centre = cluster.center
    radius = 6.0
    radius_squared = radius * radius
    total = 0.0
    for residue in analysis.residues:
        if residue.one_letter not in HBOND:
            continue
        if residue.relative_accessibility < 0.5:
            continue
        for atom in residue.atoms:
            if atom.name != "CA":
                continue
            distance_squared = (
                (atom.x - centre[0]) ** 2 + (atom.y - centre[1]) ** 2 + (atom.z - centre[2]) ** 2
            )
            if distance_squared <= radius_squared:
                total += residue.accessible_area
            break
    return total


def build_mechanism_prediction(
    analysis: ExposureAnalysis | None,
    surface: PlasticSurface,
    environment: Environment,
    constants: dict[str, float],
    interaction: InteractionResult | None = None,
    evidence_grade: str = "none",
) -> MechanismPrediction:
    """Assemble the known-mechanism branch for one protein/surface/condition."""
    values = _coefficient_values(constants)
    contributions: list[Contribution] = []
    notes: list[str] = []
    labels: list[str] = []

    if analysis is None or not analysis.available:
        return MechanismPrediction(
            contributions=[],
            total_kt=0.0,
            prior_logit=0.0,
            prior_score=None,
            rating=UNKNOWN,
            confidence="Low",
            weakest_provenance="unknown",
            provenance_summary={},
            labels=["mechanism branch not evaluated"],
            notes=[
                "no 3D structure is available, so no exposed contact patch can be measured",
                "this branch refuses to substitute sequence-level aromatic counts for measured exposure",
            ],
        )

    if interaction is None:
        interaction, _raw = evaluate_interaction(analysis, surface, environment, constants)

    aliphatic_area, aromatic_area, _cluster_polar, patch_area = _patch_split(analysis)

    # 1. aliphatic contact
    hydrophobic_value = values["hydrophobic_kt_per_a2"]
    contributions.append(
        Contribution(
            name="aliphatic_contact",
            value=-float(hydrophobic_value.value) * aliphatic_area,
            provenance=hydrophobic_value.provenance,
            source=hydrophobic_value.source,
            coefficient=float(hydrophobic_value.value),
            coefficient_unit=hydrophobic_value.unit,
            notes=[f"{aliphatic_area:.0f} A^2 of exposed aliphatic contact area"],
        )
    )

    # 2. aromatic contact (separate because aromatics are enriched at PS interfaces)
    aromatic_value = values["aromatic_kt_per_a2"]
    contributions.append(
        Contribution(
            name="aromatic_contact",
            value=-float(aromatic_value.value) * aromatic_area,
            provenance=aromatic_value.provenance,
            source=aromatic_value.source,
            coefficient=float(aromatic_value.value),
            coefficient_unit=aromatic_value.unit,
            notes=[f"{aromatic_area:.0f} A^2 of exposed aromatic contact area"],
        )
    )

    # 3. how much of the aromatic term comes from the aromatic *preference*
    #    rather than from generic apolar contact. Reported for interpretation
    #    only: the energy is already inside aromatic_contact, so this term is
    #    zero-valued and is deliberately excluded from the total.
    anchoring_rate = max(0.0, float(aromatic_value.value) - float(hydrophobic_value.value))
    contributions.append(
        Contribution(
            name="aromatic_anchoring",
            value=0.0,
            provenance="assumed",
            source=(
                "the aromatic rate above the aliphatic rate, times the aromatic contact area; "
                "the size of that preference is a hypothesis"
            ),
            coefficient=anchoring_rate,
            coefficient_unit="kT / A^2",
            index=clamp(anchoring_rate * aromatic_area / 2.0),
            notes=[
                f"{anchoring_rate * aromatic_area:.2f} kT of the aromatic_contact term is attributable to the "
                "aromatic preference over aliphatic contact",
                "reported for interpretation only and NOT added to the total",
            ],
        )
    )

    # 4. hydrogen bonding. The contact cluster is built from apolar residues, so
    #    the polar chemistry of the same surface region is not in the cluster
    #    itself: it is measured over the cluster's axial neighbourhood instead.
    polar_area = _neighbourhood_polar_area(analysis, analysis.contact_clusters)
    hbond_value = values["hbond_kt_per_a2"]
    contributions.append(
        Contribution(
            name="hydrogen_bond_potential",
            value=-float(hbond_value.value) * polar_area,
            provenance=hbond_value.provenance,
            source=hbond_value.source,
            coefficient=float(hbond_value.value),
            coefficient_unit=hbond_value.unit,
            notes=[f"{polar_area:.0f} A^2 of exposed polar area in the contact patch"],
        )
    )

    # 5. electrostatic interaction with the diffuse layer
    contributions.append(
        Contribution(
            name="electrostatic_interaction",
            value=interaction.electrostatic_min_kt,
            provenance="literature",
            source=(
                "linearised Poisson-Boltzmann (Debye-Huckel) between a charged body and a diffuse layer; "
                "mean-field, no charge regulation"
            ),
            coefficient=None,
            notes=[
                f"net charge {analysis.net_charge:+.2f}, diffuse-layer potential "
                f"{interaction.surface_potential_mv:+.1f} mV, Debye length {interaction.debye_length_nm:.2f} nm",
                "mean-field theory is weakest for a highly charged protein at low ionic strength, "
                "which is exactly the regime of the plain-PS low-salt diagnostic case",
            ],
        )
    )

    # 6. charge complementarity / counterion release, reported separately from
    #    the net-charge term so the two mechanisms are not conflated.
    patch = contact_patch(analysis)
    potential_known = isinstance(interaction.surface_potential_mv, float) and (
        interaction.surface_potential_mv == interaction.surface_potential_mv
    )
    opposite = 0.0
    release = 0.0
    if patch is not None and potential_known:
        kappa = 1.0 / max(interaction.debye_length_nm, 1e-9)
        bjerrum = bjerrum_length_nm(
            environment.temperature_c if environment.temperature_c is not None else 25.0,
            constants.get("dielectric_water", 78.4),
        )
        if interaction.surface_potential_mv < 0:
            opposite = max(0.0, patch.positive_charge)
        else:
            opposite = abs(min(0.0, patch.negative_charge))
        release = -opposite * bjerrum * kappa / (1.0 + kappa * 1.0)
    contributions.append(
        Contribution(
            name="charge_complementarity",
            value=release,
            provenance="assumed",
            source=(
                "counterion release from oppositely charged surface groups, Bjerrum formulation; "
                "the prefactor is a model choice"
            ),
            coefficient=None,
            notes=[f"{opposite:.2f} opposite charges in the contact patch"],
        )
    )

    # 7. interfacial dielectric penalty (environment-independent part)
    dielectric_penalty = born_transfer_energy_kt(
        analysis, dielectric_plastic=constants.get("plastic_dielectric", 2.5)
    )
    contributions.append(
        Contribution(
            name="interfacial_dielectric",
            value=dielectric_penalty,
            provenance=values["interfacial_penalty_damping"].provenance,
            source=values["interfacial_penalty_damping"].source,
            coefficient=float(values["interfacial_penalty_damping"].value),
            coefficient_unit="dimensionless damping",
            notes=["cost of moving the protein's charge distribution next to a low-permittivity surface"],
        )
    )

    # 8. reduced-screening self-energy (grows with charge squared and with how
    #    unscreened the solution is)
    contributions.append(
        Contribution(
            name="reduced_screening_self_energy",
            value=interaction.dielectric_self_energy_kt,
            provenance=values["interface_screening_ratio"].provenance,
            source=values["interface_screening_ratio"].source,
            coefficient=float(values["interface_screening_ratio"].value),
            coefficient_unit="dimensionless volume ratio",
            notes=[
                f"net charge squared drives this term; at {interaction.debye_length_nm:.2f} nm Debye length "
                f"the ion cloud is {'strongly' if interaction.debye_length_nm > 5 else 'weakly'} confined"
            ],
        )
    )

    # 9. surface accessibility is reported as a label, not folded into the energy,
    #    because it is a different kind of statement (kinetic/geometric).
    if environment.ionic_strength_m is None:
        labels.append("surface accessibility not evaluated: ionic strength missing")
    else:
        labels.append(
            f"surface accessibility depends on a {interaction.debye_length_nm:.2f} nm Debye length "
            f"at I = {environment.ionic_strength_m:g} M"
        )

    total = sum(item.value for item in contributions)
    midpoint = values["prior_midpoint_kt"]
    slope = values["prior_slope_kt"]
    prior_logit = -(total - float(midpoint.value)) / max(float(slope.value), 1e-6)
    prior_score = 1.0 / (1.0 + math.exp(-prior_logit))
    index = clamp(prior_score)

    # Only coefficients that act as energies (kT per A^2) are judged as energies;
    # dimensionless ratios and normalisers are not comparable quantities.
    energy_coefficients = [
        values[name] for name in (
            "hydrophobic_kt_per_a2", "aromatic_kt_per_a2", "hbond_kt_per_a2", "prior_slope_kt",
        )
    ]
    weakest = weakest_provenance(energy_coefficients)
    provenance_summary = summarise_provenance(list(values.values()))

    confidence = "Low"
    if interaction.debye_length_nm < 3.0 and abs(analysis.net_charge) < 15:
        confidence = "Low"
    if evidence_grade != "none" and GRADE_STARS.get(evidence_grade, 0) >= 4:
        notes.append(
            f"structural evidence grade is {evidence_grade}; the mechanism branch uses those coordinates, "
            "so its exposure terms inherit that grade while its coefficients do not"
        )
    notes.append(
        f"weakest coefficient provenance in this branch: {weakest}; no coefficient in this branch has been "
        "fitted to a measured isotherm"
    )
    notes.append(
        "aromatic_contact already contains aromatic_anchoring; the two are listed separately for "
        "interpretation and must not be summed twice"
    )

    return MechanismPrediction(
        contributions=contributions,
        total_kt=total,
        prior_logit=prior_logit,
        prior_score=prior_score,
        rating=rating_from_index(index),
        confidence=confidence,
        weakest_provenance=weakest,
        provenance_summary=provenance_summary,
        labels=labels,
        notes=notes,
    )


# --------------------------------------------------------------------------
# Sequence-only branch
# --------------------------------------------------------------------------
# When no reliable structure is available, the system must not fall silent.
# Most natural proteins have no experimental structure and no high-confidence
# predicted model, and refusing to assess them would defeat the purpose of the
# tool. The sequence branch therefore computes what can honestly be computed from
# sequence alone, and says exactly which terms are proxies.


def build_sequence_prediction(
    sequence: str,
    ph: float,
    constants: dict[str, float],
    structure_available: bool = False,
    endpoint: str = "direct_adsorption",
) -> MechanismPrediction:
    """Structure-free contact propensity from sequence composition.

    Every term here is a **proxy** derived from residue counts and reference
    accessibilities, not a measurement of an exposed surface. They are graded as
    such and the branch is reported separately from the structure-supported one.
    """
    from .features import window_features
    from .geometry import APOLAR, AROMATIC, HBOND

    values = _coefficient_values(constants)
    contributions: list[Contribution] = []
    if not sequence:
        return MechanismPrediction(
            rating=UNKNOWN, prior_score=None,
            labels=["sequence branch not evaluated: empty sequence"],
            notes=["no sequence was supplied"],
        )

    length = len(sequence)
    # Reference-accessibility weighted composition divided by chain length, so
    # the result is a *composition* rather than a total area. This matters: the
    # prior was parameterised for a contact patch of a few hundred square
    # angstroms, and a whole-chain reference area would scale with length and
    # saturate the logistic for every large protein. The contact propensity is
    # per residue, and the effective contact area below is bounded the same way
    # the structure branch bounds a real footprint.
    reference_total = sum(MAX_ASA.get(residue, 200.0) for residue in sequence)
    apolar_reference = sum(MAX_ASA.get(r, 200.0) for r in sequence if r in APOLAR)
    aromatic_reference = sum(MAX_ASA.get(r, 200.0) for r in sequence if r in AROMATIC)
    polar_reference = sum(MAX_ASA.get(r, 200.0) for r in sequence if r in HBOND)
    aliphatic_reference = max(0.0, apolar_reference - aromatic_reference)

    # A folded protein buries most of its apolar surface. 0.35 is the share that
    # remains available in a typical globular fold; it is an assumed constant and
    # is recorded as one.
    exposed_fraction = float(constants.get("sequence_exposed_fraction", 0.35))
    # How much of the chain's surface can be in contact with the plastic at once.
    # The floor keeps a minimum footprint so a small peptide is not zeroed out.
    footprint_floor = float(constants.get("sequence_footprint_floor_a2", 120.0))
    footprint_cap = float(constants.get("max_contact_area_a2", 420.0))

    def effective_area(reference: float) -> float:
        if reference_total <= 0:
            return 0.0
        propensity = reference / reference_total          # fraction of the chain's reference surface
        return float(min(footprint_cap, max(footprint_floor, footprint_cap * propensity * exposed_fraction * 3.0)))

    aliphatic_area = effective_area(aliphatic_reference)
    aromatic_area = effective_area(aromatic_reference)
    polar_area = effective_area(polar_reference)
    del length

    hydrophobic_value = values["hydrophobic_kt_per_a2"]
    aromatic_value = values["aromatic_kt_per_a2"]
    hbond_value = values["hbond_kt_per_a2"]

    contributions.append(Contribution(
        name="sequence_aliphatic_proxy",
        value=-float(hydrophobic_value.value) * aliphatic_area,
        provenance="assumed",
        source=(
            f"apolar reference accessibility x assumed exposed fraction {exposed_fraction:g}; "
            "a PROXY for exposed contact area, not a measurement"
        ),
        coefficient=float(hydrophobic_value.value),
        coefficient_unit=hydrophobic_value.unit,
        notes=[f"{aliphatic_area:.0f} A^2 of presumed aliphatic contact area"],
    ))
    contributions.append(Contribution(
        name="sequence_aromatic_proxy",
        value=-float(aromatic_value.value) * aromatic_area,
        provenance="assumed",
        source="aromatic reference accessibility x assumed exposed fraction; a PROXY",
        coefficient=float(aromatic_value.value),
        coefficient_unit=aromatic_value.unit,
        notes=[f"{aromatic_area:.0f} A^2 of presumed aromatic contact area"],
    ))
    contributions.append(Contribution(
        name="sequence_hbond_proxy",
        value=-float(hbond_value.value) * polar_area,
        provenance="assumed",
        source="polar reference accessibility x assumed exposed fraction; a PROXY",
        coefficient=float(hbond_value.value),
        coefficient_unit=hbond_value.unit,
        notes=[f"{polar_area:.0f} A^2 of presumed polar contact area"],
    ))

    # Sequence-window scan: the best local window, which is meaningful for short
    # peptides and weakly informative for folded chains.
    sizes = [int(size) for size in constants.get("peptide_window_sizes", [9, 15, 21, 31])]
    best_window = 0.0
    best_text = ""
    for size in sizes:
        effective = min(size, len(sequence))
        for start in range(0, max(1, len(sequence) - effective + 1)):
            subsequence = sequence[start:start + effective]
            features = window_features(subsequence, ph)
            score = (
                0.34 * features["hydrophobicity"]
                + 0.34 * features["aromaticity"]
                + 0.16 * features["positive_charge"]
                + 0.10 * features["hbond_potential"]
                + 0.06 * features["amphipathicity"]
            )
            if score > best_window:
                best_window = score
                best_text = f"aa {start + 1}-{start + effective}: {subsequence}"
    contributions.append(Contribution(
        name="sequence_hotspot_window",
        value=0.0,
        provenance="assumed",
        source="best linear window from a peptide-oriented scoring scheme; reported, not added",
        index=clamp(best_window),
        notes=[f"best window {best_text or 'n/a'}", "a sequence hotspot is not a surface hotspot"],
    ))

    total = sum(item.value for item in contributions)

    # Proxies systematically overestimate exposure in a folded protein, so the
    # sequence branch's total is compressed by a soft saturation rather than
    # clipped. A hard clip would make every apolar-rich sequence identical and
    # destroy exactly the differences this branch exists to expose.
    floor_kt = float(constants.get("sequence_branch_floor_kt", -6.0))
    if total < floor_kt:
        compressed = floor_kt + (total - floor_kt) * 0.25
        contributions.append(Contribution(
            name="sequence_proxy_saturation",
            value=compressed - total,
            unit="kT",
            provenance="assumed",
            source=(
                "the sequence proxies are composition-based and overestimate exposed apolar area, so their "
                "total is compressed towards a floor instead of being used at face value"
            ),
            coefficient=floor_kt,
            coefficient_unit="kT floor",
            notes=[f"uncapped {total:+.2f} kT compressed to {compressed:+.2f} kT"],
        ))
        total = compressed

    # The patch-calibrated logistic must NOT be applied here. Its midpoint was
    # chosen for a contact patch of a few hundred square angstroms, and a
    # whole-chain composition proxy has a different and much narrower dynamic
    # range; pushing it through that logistic saturates and reports "Very High"
    # for every sequence, including poly-aspartate. The sequence branch therefore
    # reports an explicit ordinal band from a bounded propensity index, and says
    # that a calibrated score is out of its scope.
    apolar_fraction = apolar_reference / max(1.0, reference_total)
    aromatic_fraction = aromatic_reference / max(1.0, reference_total)
    polar_fraction = polar_reference / max(1.0, reference_total)
    propensity_index = clamp(
        0.55 * clamp(apolar_fraction / 0.45)
        + 0.35 * clamp(aromatic_fraction / 0.15)
        - 0.30 * clamp(polar_fraction / 0.55)
    )
    band_thresholds = constants.get("sequence_band_thresholds", [0.45, 0.70])
    low, high = float(band_thresholds[0]), float(band_thresholds[1])
    if propensity_index < low:
        band = "Weak"
    elif propensity_index < high:
        band = "Possible"
    else:
        band = "Likely"
    contributions.append(Contribution(
        name="sequence_propensity_index",
        value=0.0,
        provenance="assumed",
        source=(
            "bounded index from the apolar, aromatic and polar reference fractions; the band thresholds are "
            "chosen constants, not calibrated cut-offs"
        ),
        index=propensity_index,
        notes=[
            f"apolar {apolar_fraction:.3f}, aromatic {aromatic_fraction:.3f}, polar {polar_fraction:.3f}",
            f"band '{band}' from thresholds {low:g}/{high:g}",
            "reported as an ordinal band, NOT as a probability",
        ],
    ))
    # Kept for API compatibility; the fused score is not used for this branch.
    prior_logit = 0.0
    prior_score = None

    # Endpoint-specific prior declaration. If no prior is applicable to this
    # endpoint, the branch says so and reports no propensity rather than silently
    # emitting a number built from inapplicable physics.
    from .priors import declaration_for, prior_terms

    declaration = declaration_for(endpoint)
    endpoint_terms: dict[str, float] = {}
    endpoint_propensity: float | None = None
    if declaration.applicable and declaration.prior != "none":
        endpoint_terms, endpoint_propensity = prior_terms(endpoint, sequence, ph, constants)
    if not declaration.applicable:
        notes_extra = [
            f"endpoint '{endpoint}': no prior is applicable ({declaration.prior}). The direct-contact "
            "terms above are reported for transparency only and do not define a propensity for this "
            "endpoint.",
            f"reason: {declaration.rationale}",
        ]
        contributions.append(Contribution(
            name="endpoint_prior_applicability",
            value=0.0,
            provenance="assumed",
            source=f"prior '{declaration.prior}' declared inapplicable to endpoint '{endpoint}'",
            notes=notes_extra,
        ))
    elif declaration.prior == "corona_competition":
        contributions.append(Contribution(
            name="endpoint_prior_terms",
            value=0.0,
            provenance="assumed",
            source=(
                "competitive-corona prior: size and bulk composition proxies. This is a placeholder for "
                "a prior that cannot be built without source-fluid abundance data."
            ),
            index=endpoint_propensity,
            notes=[
                f"endpoint '{endpoint}' uses the corona prior, not the direct-contact prior",
                "missing inputs: " + ", ".join(declaration.missing_inputs),
            ],
        ))
        band_thresholds = constants.get("sequence_band_thresholds", [0.45, 0.70])
        low, high = float(band_thresholds[0]), float(band_thresholds[1])
        propensity_index = endpoint_propensity if endpoint_propensity is not None else propensity_index
        band = "Weak" if propensity_index < low else ("Possible" if propensity_index < high else "Likely")

    notes = [
        "SEQUENCE-ONLY BRANCH: every contact term here is a proxy computed from residue composition and "
        "reference accessibilities, not from a measured exposed surface",
        "for a folded protein this branch systematically overestimates exposure; it is reported separately "
        "from the structure-supported branch and must not be read as that branch",
        f"assumed exposed fraction {exposed_fraction:g}, footprint floor {footprint_floor:g} A^2 and band "
        f"thresholds {low:g}/{high:g} are all uncalibrated",
        "the branch reports an ordinal band and deliberately produces no probability; a sequence-only "
        "probability requires a trained model, which does not exist here yet",
    ]
    if not structure_available:
        notes.append(
            "no reliable structure is available for this protein; this is the only mechanism-based branch "
            "that can run, so the overall prediction rests on proxies alone and confidence is capped at Low"
        )
    return MechanismPrediction(
        contributions=contributions,
        total_kt=total,
        prior_logit=prior_logit,
        prior_score=prior_score,
        # The band is the branch's actual verdict. It is not a rating on the
        # structure branch's scale and must be reported with its own wording.
        rating=band,
        confidence="Low",
        weakest_provenance="assumed",
        provenance_summary=summarise_provenance(list(values.values())),
        labels=["sequence-only branch", f"ordinal band: {band}",
                f"endpoint: {endpoint}", f"prior: {declaration.prior}"],
        notes=notes,
    )

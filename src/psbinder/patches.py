"""Surface patches and the mechanistic state graph.

Two things this module implements, both from the corrected formulation.

**Patches, not a whole-protein vector.** A protein is a set of surface patches
``P = {P_1 ... P_J}``, each with descriptors that are **orthogonalised for accounting**:

* ``H_j`` non-aromatic hydrophobic surface fraction, with W/F/Y **excluded**;
* ``A_j`` aromatic surface fraction, paired with the polymer's aromaticity so that
  many aromatics do not automatically score;
* ``D_j`` / ``A_HB_j`` exposed hydrogen-bond donors and acceptors, paired against the
  surface's own donor/acceptor character so a polar protein gets no free bonus on a
  non-polar plastic;
* ``x_el`` an explicitly named **electrostatic proxy**, because zeta is the
  slip-plane potential and not the surface potential.

**The orthogonalisation is an accounting device, not a physical claim.** W, F and Y are
removed from ``H`` so that a residue is not counted in two additive terms at once. It does
**not** mean aromatic residues lack hydrophobic character — they have plenty, and
tryptophan is among the most hydrophobic residues. The two terms are therefore not
independent physical free energies and must not be fitted as though they were; see the note
on ``NON_AROMATIC_HYDROPHOBIC``.

Van der Waals is deliberately **not** scored as a separate term. It overlaps almost
entirely with contact area, hydrophobic and aromatic terms, and scoring it separately
would charge the same physical contact three times.

**A state graph, not a five-stage pipeline.** The earlier
Encounter -> Approach -> Contact -> Adaptation -> Retention chain implied a strictly
sequential physical path. Real adsorption is not like that: rearrangement can begin
before full contact, orientation and spreading are coupled, and adsorption and
desorption can alternate. The stages are therefore represented as states with
transitions, and a transition may be skipped or reversed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from .geometry import AROMATIC, KYTE_DOOLITTLE
from .systemstate import MaterialState, ProteinState, SystemState, UNIDENTIFIED

#: Residues counted as non-aromatic hydrophobic in ``H_j``.
#:
#: IMPORTANT — this is an **accounting** decomposition, not a physical one. W, F and Y are
#: excluded from ``H`` and counted only in ``A`` so that a residue cannot be priced twice in
#: the same additive model. That says nothing about the physics: aromatic side chains
#: certainly do make hydrophobic and dispersion contributions, and tryptophan is one of the
#: most hydrophobic residues there is.
#:
#: The consequence is that ``x_hydrophobic`` and ``x_aromatic`` are **not** two independent
#: physical free-energy terms and must never be fitted as if they were. Any move to real
#: free-energy parameters has to abandon this orthogonalisation and handle the overlap
#: explicitly, for example by grouping aromatic-plus-aliphatic contact into one dispersion
#: term and treating ring stacking as a separate orientational term.
NON_AROMATIC_HYDROPHOBIC = set("AVLIMC")

#: Donor and acceptor roles of ionisable and polar side chains, for pairing.
HBOND_DONORS = set("KRHNQSTWY")
HBOND_ACCEPTORS = set("DEHNQSTY")

PATCH_RADIUS_A = 10.0        # default; exposed for sensitivity analysis
PATCH_LINK_A = 8.0
EXPOSURE_THRESHOLD = 0.25
#: patch-level score temperature used by the log-sum-exp pooling
DEFAULT_TAU = 0.35


@dataclass
class Patch:
    """One surface patch with its accounting-orthogonalised descriptors.

    ``H`` and ``A`` partition the apolar surface for counting purposes. They are not two
    independent physical contributions: an aromatic side chain is also hydrophobic, and the
    split exists only so that no residue is priced twice in one additive model.
    """

    patch_id: int
    residue_positions: list[int] = field(default_factory=list)
    residues: str = ""
    accessible_area_a2: float = 0.0
    #: accounting-orthogonalised apolar composition; see NON_AROMATIC_HYDROPHOBIC
    H: float = 0.0                 # non-aromatic hydrophobic fraction
    A: float = 0.0                 # aromatic fraction
    D: float = 0.0                 # exposed donor fraction
    A_hb: float = 0.0              # exposed acceptor fraction
    net_charge_e: float = 0.0      # sum of residue charges in the patch
    exposed_charge_e: float = 0.0
    contact_area_a2: float = 0.0
    centre: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @property
    def composition_sums_to_one(self) -> bool:
        """H + A cannot exceed the patch, so no residue is counted in both."""
        return self.H + self.A <= 1.0 + 1e-9

    def as_dict(self) -> dict:
        return {
            "patch_id": self.patch_id,
            "n_residues": len(self.residue_positions),
            "residues": self.residues,
            "accessible_area_a2": round(self.accessible_area_a2, 1),
            "H_nonaromatic_hydrophobic": round(self.H, 4),
            "A_aromatic": round(self.A, 4),
            "D_donor": round(self.D, 4),
            "A_hb_acceptor": round(self.A_hb, 4),
            "net_charge_e": round(self.net_charge_e, 3),
            "exposed_charge_e": round(self.exposed_charge_e, 3),
            "contact_area_a2": round(self.contact_area_a2, 1),
        }


@dataclass
class PatchMechanism:
    """Patch x material mechanistic features. No hand-chosen weighted sum.

    A term is ``None`` when the data cannot identify it. It is deliberately **not**
    ``nan``: a ``nan`` propagates silently through every later sum, so a downstream
    model returns ``nan`` for every protein without saying why. ``None`` forces the
    caller to decide, and ``unidentified`` names the terms that were dropped.
    """

    patch_id: int
    x_electrostatic_proxy: float | None
    x_hydrophobic: float
    x_aromatic: float | None
    x_hbond: float | None
    interaction_terms: dict[str, float] = field(default_factory=dict)
    unidentified: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "patch_id": self.patch_id,
            "x_electrostatic_proxy": _rounded(self.x_electrostatic_proxy),
            "x_hydrophobic": _rounded(self.x_hydrophobic),
            "x_aromatic": _rounded(self.x_aromatic),
            "x_hbond": _rounded(self.x_hbond),
            "interaction_terms": {k: _rounded(v) for k, v in self.interaction_terms.items()},
            "unidentified": list(self.unidentified),
        }


def _rounded(value: float | None) -> float | None:
    return None if value is None else round(value, 6)


# --------------------------------------------------------------------------
# Patch construction
# --------------------------------------------------------------------------


def patches_from_exposure(analysis, radius: float = PATCH_RADIUS_A,
                          link: float = PATCH_LINK_A) -> list[Patch]:
    """Build patches from an exposure analysis (structure available).

    The patch unit is a **contact cluster**: exposed residues connected spatially at
    a tight link distance. Using the generic surface-region clustering instead
    collapses most of a small globular protein into one region, which is not a
    contact site and makes the patch-level descriptors meaningless.

    Descriptors are computed from accessible areas only, so a buried aromatic
    contributes nothing, and W/F/Y are counted in ``A`` and excluded from ``H``.
    """
    from .geometry import APOLAR
    from .surface import CONTACT_LINK_DISTANCE_A, find_patches

    residues = analysis.residues
    clusters = find_patches(
        residues, analysis.charges,
        threshold=EXPOSURE_THRESHOLD, link_distance=min(link, CONTACT_LINK_DISTANCE_A),
        residue_filter=APOLAR,
    )
    patches: list[Patch] = []
    for cluster in clusters:
        members = [residues[index - 1] for index in cluster.residue_indices
                   if 1 <= index <= len(residues)]
        if not members:
            continue
        total_area = sum(residue.accessible_area for residue in members) or 1.0
        non_aromatic = sum(residue.accessible_area for residue in members
                           if residue.one_letter in NON_AROMATIC_HYDROPHOBIC)
        aromatic = sum(residue.accessible_area for residue in members
                       if residue.one_letter in AROMATIC)
        donor = sum(residue.accessible_area for residue in members
                    if residue.one_letter in HBOND_DONORS)
        acceptor = sum(residue.accessible_area for residue in members
                       if residue.one_letter in HBOND_ACCEPTORS)
        charges = [residue.charge for residue in members]
        exposed_charge = sum(
            charge for residue, charge in zip(members, charges, strict=True)
            if residue.relative_accessibility >= EXPOSURE_THRESHOLD
        )
        patches.append(Patch(
            patch_id=cluster.patch_id,
            residue_positions=list(cluster.sequence_positions),
            residues=cluster.residues,
            accessible_area_a2=total_area,
            # W/F/Y are excluded from H: they are counted in A instead. Charging them
            # in both is the double count this formulation exists to prevent.
            H=non_aromatic / total_area,
            A=aromatic / total_area,
            D=donor / total_area,
            A_hb=acceptor / total_area,
            net_charge_e=sum(charges),
            exposed_charge_e=exposed_charge,
            contact_area_a2=non_aromatic + aromatic,
            centre=cluster.center,
        ))
    return patches


def patches_from_sequence(sequence: str, ph: float,
                          window: int = 9) -> list[Patch]:
    """Sequence-only patches.

    A sliding window is not a surface patch, and this function says so by returning
    patches whose ``accessible_area_a2`` is a *nominal* value and whose composition
    is sequence composition rather than measured exposure. It exists so a protein
    without a structure still produces a patch-level object, labelled as a proxy.
    """
    from .systemstate import residue_charges

    sequence = sequence.upper()
    if not sequence:
        return []
    size = min(window, len(sequence))
    charges = residue_charges(sequence, ph)
    patches: list[Patch] = []
    step = max(1, size // 2)
    for index, start in enumerate(range(0, max(1, len(sequence) - size + 1), step), start=1):
        fragment = sequence[start:start + size]
        if not fragment:
            continue
        length = len(fragment)
        nominal_area = 40.0 * length      # a nominal scale, not a measurement
        patches.append(Patch(
            patch_id=index,
            residue_positions=list(range(start + 1, start + length + 1)),
            residues=fragment,
            accessible_area_a2=nominal_area,
            H=sum(1 for r in fragment if r in NON_AROMATIC_HYDROPHOBIC) / length,
            A=sum(1 for r in fragment if r in AROMATIC) / length,
            D=sum(1 for r in fragment if r in HBOND_DONORS) / length,
            A_hb=sum(1 for r in fragment if r in HBOND_ACCEPTORS) / length,
            net_charge_e=sum(charges[start:start + length]),
            exposed_charge_e=sum(charges[start:start + length]),
            contact_area_a2=nominal_area * (
                sum(1 for r in fragment if r in NON_AROMATIC_HYDROPHOBIC | AROMATIC) / length
            ),
        ))
    return patches


# --------------------------------------------------------------------------
# Patch x material mechanism
# --------------------------------------------------------------------------


def patch_mechanism(patch: Patch, material: MaterialState,
                    state: SystemState) -> PatchMechanism:
    """Compute patch x material mechanistic features.

    Only physically meaningful combinations are formed. The aromatic term requires a
    compatible surface; the hydrogen-bond term requires complementary donor/acceptor
    roles on the two sides. Neither a protein's aromatic content nor its polar
    content scores on its own.
    """
    environment = state.environment
    kappa = environment.kappa_per_nm
    notes: list[str] = []
    unidentified: list[str] = []

    # --- electrostatic proxy ---------------------------------------------
    if material.electrostatic_proxy_scale_v is not None and kappa:
        approach_gap_nm = 1.0
        x_el = -patch.exposed_charge_e * (material.electrostatic_proxy_scale_v / 0.025693) * math.exp(
            -kappa * approach_gap_nm
        )
        notes.append(
            "electrostatic_proxy, NOT an electrostatic free energy: it is scaled by the slip-plane "
            "(zeta) potential, which is not the surface potential"
        )
    else:
        x_el = None
        unidentified.append("x_electrostatic_proxy")
        notes.append(
            "electrostatic proxy unidentified: no zeta potential or no ionic strength"
        )

    # --- hydrophobic ------------------------------------------------------
    surface_hydrophobicity = 1.0
    if material.water_contact_angle_deg is not None:
        surface_hydrophobicity = max(0.0, min(1.0, (material.water_contact_angle_deg - 40.0) / 60.0))
    x_hyd = patch.H * surface_hydrophobicity

    # --- aromatic: requires a compatible surface --------------------------
    a_surface = material.aromaticity_index
    if a_surface is None:
        x_pi = None
        unidentified.append("x_aromatic")
        notes.append("aromatic compatibility unidentified: polymer aromaticity unknown")
    else:
        x_pi = patch.A * a_surface

    # --- hydrogen bonding: complementary roles only -----------------------
    d_surface = material.hbond_donor
    a_surface_hb = material.hbond_acceptor
    if d_surface is None or a_surface_hb is None:
        x_hb = None
        unidentified.append("x_hbond")
        notes.append("hydrogen-bond compatibility unidentified: surface donor/acceptor roles unknown")
    else:
        x_hb = patch.D * a_surface_hb + patch.A_hb * d_surface

    # --- allowed interaction terms ---------------------------------------
    interactions: dict[str, float] = {}
    if x_el is not None:
        # protein charge x surface charge x screening: the physically meaningful
        # combination. Screening enters only through kappa.
        screening = math.exp(-(kappa or 0.0) * 1.0)
        interactions["charge_x_charge_x_screening"] = (
            patch.exposed_charge_e * (material.surface_charge_density_c_m2 or 0.0) * screening
        )
    if a_surface is not None and x_pi is not None:
        interactions["aromatic_patch_x_polymer_aromaticity"] = x_pi
    if d_surface is not None and a_surface_hb is not None and x_hb is not None:
        interactions["donor_acceptor_complementarity"] = x_hb
    return PatchMechanism(
        patch_id=patch.patch_id,
        x_electrostatic_proxy=x_el,
        x_hydrophobic=x_hyd,
        x_aromatic=x_pi,
        x_hbond=x_hb,
        interaction_terms=interactions,
        unidentified=unidentified,
        notes=notes,
    )


# --------------------------------------------------------------------------
# Protein-level pooling
# --------------------------------------------------------------------------


def pool_patch_scores(scores: list[float], tau: float = DEFAULT_TAU) -> tuple[float, str]:
    """Pool patch scores with a normalised log-sum-exp.

    Taking a plain maximum would make a protein with many patches more likely to
    contain one spuriously high patch. The ``1/J`` normalisation removes the patch-count
    dependence, and ``tau`` acts as an inverse temperature:

    * ``tau -> 0``: the best patch, ``max``.
    * equal patches: ``max`` exactly, for any ``tau``.
    * ``tau -> inf``: the average over candidate orientations, ``mean``.

    The result therefore always lies in ``[mean, max]`` and never exceeds ``max``.
    A protein cannot inflate its contact score merely by presenting more patches.

    An empty patch set returns 0.0. It must not propagate ``nan``: arithmetic on
    ``nan`` silently produces ``nan`` for a whole prediction instead of raising.
    """
    finite = [score for score in scores if score is not None and not math.isnan(score)]
    if not finite:
        return 0.0, "no evaluable patches"
    if tau <= 0:
        return max(finite), "tau<=0: maximum patch"
    maximum = max(finite)
    scaled = sum(math.exp((score - maximum) / tau) for score in finite) / len(finite)
    pooled = maximum + tau * math.log(scaled)
    return pooled, f"normalised log-sum-exp over {len(finite)} patches, tau={tau:g}"


# --------------------------------------------------------------------------
# Mechanistic state graph
# --------------------------------------------------------------------------


@dataclass
class StateNode:
    name: str
    description: str
    evidence: list[str] = field(default_factory=list)
    identifiable: bool = True
    unidentifiable_reason: str = ""

    def as_dict(self) -> dict:
        return {
            "name": self.name, "description": self.description, "evidence": self.evidence,
            "identifiable": self.identifiable, "unidentifiable_reason": self.unidentifiable_reason,
        }


@dataclass
class StateTransition:
    source: str
    target: str
    description: str
    parameters: list[str] = field(default_factory=list)
    identifiable: bool = False
    unidentifiable_reason: str = ""

    def as_dict(self) -> dict:
        return {
            "source": self.source, "target": self.target, "description": self.description,
            "parameters": self.parameters, "identifiable": self.identifiable,
            "unidentifiable_reason": self.unidentifiable_reason,
        }


@dataclass
class MechanisticStateGraph:
    """States and transitions, deliberately NOT a linear pipeline."""

    nodes: list[StateNode] = field(default_factory=list)
    transitions: list[StateTransition] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "nodes": [item.as_dict() for item in self.nodes],
            "transitions": [item.as_dict() for item in self.transitions],
            "notes": self.notes,
        }


def build_state_graph(state: SystemState, has_structure: bool) -> MechanisticStateGraph:
    """Assemble the mechanistic state graph for one query.

    The five familiar stages appear, but as a graph: rearrangement can begin before
    full contact, and every transition is reversible unless the data says otherwise.
    Kinetic parameters are marked unidentifiable because a single endpoint measurement
    cannot determine rate constants.
    """
    environment = state.environment
    transport_known = environment.mixing not in ("", "unknown")
    structure_note = (
        "structure available" if has_structure
        else "no usable structure; patch descriptors are sequence proxies"
    )
    nodes = [
        StateNode("solution", "protein free in solution",
                  evidence=[structure_note]),
        StateNode("encounter", "protein and particle meet by diffusion or convection",
                  evidence=["mixing regime: " + (environment.mixing or "not stated")],
                  identifiable=transport_known,
                  unidentifiable_reason="" if transport_known
                  else "mixing is not stated, so no transport model can be selected"),
        StateNode("approach", "protein traverses the screened double layer",
                  evidence=[
                      f"Debye length {environment.debye_length_nm:.2f} nm"
                      if environment.debye_length_nm else "Debye length unknown"
                  ],
                  identifiable=environment.debye_length_nm is not None,
                  unidentifiable_reason="" if environment.debye_length_nm is not None
                  else "ionic strength unavailable, so screening is unknown"),
        StateNode("contact", "a patch engages the surface in some orientation"),
        StateNode("rearrangement", "loose contact may relax, spread or unfold",
                  identifiable=False,
                  unidentifiable_reason="conformational stability of this protein on this surface is not "
                                         "measured and is not predicted here"),
        StateNode("retention", "adsorbed protein stays for the duration of the experiment",
                  evidence=[f"incubation {environment.incubation_time_h} h"
                            if environment.incubation_time_h else "incubation time not stated"]),
    ]
    transitions = [
        StateTransition("solution", "encounter", "diffusive or convective arrival",
                        parameters=["k_diffusion", "k_convection", "boundary layer"],
                        identifiable=False,
                        unidentifiable_reason="transport parameters are not identifiable from an "
                                              "equilibrium adsorption value"),
        StateTransition("encounter", "approach", "reversible encounter complex",
                        parameters=["k_on", "k_off"], identifiable=False,
                        unidentifiable_reason="k_on and k_off cannot both be identified from a single "
                                              "endpoint measurement"),
        StateTransition("approach", "contact", "barrier crossing once screening allows it",
                        parameters=["barrier_height", "sigma_0"], identifiable=False,
                        unidentifiable_reason="surface potential is unidentified; zeta is a slip-plane "
                                              "proxy and does not determine the barrier"),
        StateTransition("contact", "rearrangement", "relaxation to a lower-energy contact state",
                        parameters=["k_r", "Gamma_2_max"], identifiable=False,
                        unidentifiable_reason="requires a time series, not a single endpoint"),
        StateTransition("rearrangement", "contact", "reverse relaxation", parameters=["k_-r"],
                        identifiable=False, unidentifiable_reason="same as above"),
        StateTransition("contact", "solution", "desorption", parameters=["k_desorption"],
                        identifiable=False, unidentifiable_reason="not identifiable from an endpoint value"),
        StateTransition("contact", "retention", "occupancy persists to the measurement time", parameters=[]),
    ]
    notes = [
        "this is a state graph, not a linear pipeline: rearrangement may begin before full contact, "
        "orientation and spreading are coupled, and adsorption and desorption alternate",
        "kinetic parameters are marked unidentifiable because one endpoint adsorption value cannot "
        "identify rate constants; the model must not report k_on or k_off from such data",
    ]
    if state.unidentified:
        notes.append(
            "unidentified quantities in this query: " + ", ".join(state.unidentified)
        )
    if UNIDENTIFIED not in " ".join(notes):
        notes.append("identifiability assessed per transition")
    return MechanisticStateGraph(nodes=nodes, transitions=transitions, notes=notes)


def transport_regime(state: SystemState) -> dict:
    """Which transport model applies, or an explicit refusal to pick one.

    Smoluchowski encounter rates apply to spherical particles under diffusion-limited
    idealisation; planar films under still conditions follow a different accumulation
    law; stirring, flow and boundary layers change both. Without a stated mixing regime
    the honest answer is ``transport_uncertain``.
    """
    environment = state.environment
    material = state.material
    if environment.mixing in ("", "unknown"):
        return {
            "regime": "transport_uncertain",
            "model": None,
            "reason": "mixing regime is not stated, so no transport model is selected",
            "identifiable": False,
        }
    if material.form == "particle" and environment.mixing in ("still", "shaken"):
        return {
            "regime": "spherical_particle_diffusion" if environment.mixing == "still" else "particle_with_convection",
            "model": "Smoluchowski encounter rate k = 4 pi (D_P + D_M)(R_P + R_M)",
            "reason": "spherical particles with a stated mixing regime",
            "identifiable": False,
            "note": "the rate constant still needs diffusion coefficients, which are not supplied",
        }
    if material.form == "film":
        return {
            "regime": "planar_diffusion_limited" if environment.mixing == "still" else "film_with_convection",
            "model": "N(t)/A proportional to 2 C sqrt(D t / pi) for a perfect sink",
            "reason": "planar surface with a stated mixing regime",
            "identifiable": False,
            "note": "the proportionality constant needs a diffusion coefficient, which is not supplied",
        }
    return {
        "regime": "transport_uncertain",
        "model": None,
        "reason": "surface form or mixing regime is not established well enough to choose a model",
        "identifiable": False,
    }

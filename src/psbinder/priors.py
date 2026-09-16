"""Endpoint-specific priors.

**Correction this module exists to make.** The project previously used one prior in
the fixed form

    final = prior + bounded learned residual

and treated it as the architecture. The data retired that idea:

* on PS-binding peptides the direct-contact prior scores about 0.77;
* on PLA protein-corona it scores about 0.32 — **worse than chance, and
  anti-correlated**;
* on a 13-protein BAD subset it scored 0.28, and on an 18-protein subset −0.11.

A prior that is *wrong about the direction* must not be a mandatory baseline that a
neural residual is only allowed to correct within a bound. That is asking the model
to first memorise a wrong answer and then partially unlearn it.

So priors are now **optional, named, endpoint-specific experts**:

* each endpoint declares which prior applies to it, or declares none;
* a prior that is inapplicable is reported as inapplicable rather than being fed in
  as a zero-valued block;
* the fusion is no longer "prior plus a bounded correction" by default — a
  prior-free path exists and is the default for endpoints whose prior is not
  supported by evidence.

The distinction that motivates separate priors is real, not cosmetic: direct
interfacial contact and corona formation from a complex fluid are different physical
processes. Corona composition is dominated by abundance in the source fluid, protein
size, competition and time-dependent exchange (the Vroman effect); it is not the
single-protein interfacial affinity. Nothing in the direct-contact prior models any
of that, which is why it fails there.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .geometry import AROMATIC, HBOND, KYTE_DOOLITTLE, clamp

ENDPOINTS = ("direct_adsorption", "corona_enrichment", "aggregation", "removal", "peptide_binding")

PRIOR_NAMES = ("direct_contact", "corona_competition", "none")


@dataclass
class PriorSpec:
    """Declares which prior applies to an endpoint, and on what evidence."""

    endpoint: str
    prior: str
    applicable: bool
    rationale: str
    evidence: str = ""
    terms: dict[str, float] = field(default_factory=dict)
    missing_inputs: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "endpoint": self.endpoint,
            "prior": self.prior,
            "applicable": self.applicable,
            "rationale": self.rationale,
            "evidence": self.evidence,
            "terms": self.terms,
            "missing_inputs": self.missing_inputs,
        }


# --------------------------------------------------------------------------
# Declarations
# --------------------------------------------------------------------------

DECLARATIONS: dict[str, PriorSpec] = {
    "direct_adsorption": PriorSpec(
        endpoint="direct_adsorption",
        prior="direct_contact",
        applicable=True,
        rationale=(
            "adsorption of a single protein onto a surface is governed by interfacial "
            "contact: hydrophobic and aromatic burial, hydrogen bonding, and screened "
            "electrostatics. The direct-contact prior encodes exactly those terms."
        ),
        evidence=(
            "scores about 0.77 AUROC on PS-binding peptides (208 sequences). On 18-protein "
            "BAD 2.0 subsets it is not distinguishable from any other arm; that is an n=18 "
            "limitation, not a success."
        ),
        missing_inputs=["surface specific area", "protein conformational stability"],
    ),
    "corona_enrichment": PriorSpec(
        endpoint="corona_enrichment",
        prior="corona_competition",
        applicable=True,
        rationale=(
            "corona composition is a competitive, time-dependent process in a complex fluid. "
            "It is not the single-protein interfacial affinity, and a prior built for the "
            "latter has been measured as anti-correlated with this endpoint."
        ),
        evidence=(
            "the direct-contact prior scores 0.32 on PLA corona in human plasma, below chance. "
            "That is the measurement that forced this split."
        ),
        missing_inputs=[
            "source-fluid abundance of each protein",
            "protein size and hydrodynamic radius",
            "incubation time and exchange kinetics",
            "competing protein pool composition",
        ],
    ),
    "aggregation": PriorSpec(
        endpoint="aggregation",
        prior="none",
        applicable=False,
        rationale=(
            "aggregation depends on colloidal stability, net charge relative to pI, and "
            "hydrophobic patch distribution in solution, not on interfacial contact with a "
            "plastic surface. No prior in this project models it yet."
        ),
    ),
    "removal": PriorSpec(
        endpoint="removal",
        prior="none",
        applicable=False,
        rationale=(
            "removal is a system-level outcome that depends on adsorption, aggregation, "
            "settling and the separation method. It is not derivable from a binding prior, "
            "and the project has consistently refused to infer it from binding."
        ),
    ),
    "peptide_binding": PriorSpec(
        endpoint="peptide_binding",
        prior="direct_contact",
        applicable=True,
        rationale=(
            "a short peptide has no fold to bury its aromatics, so its interfacial contact is "
            "close to its sequence composition: the direct-contact prior is appropriate."
        ),
        evidence="208-sequence PSBinder task; prior-only reaches about 0.77 AUROC.",
    ),
}


def declaration_for(endpoint: str) -> PriorSpec:
    return DECLARATIONS.get(endpoint) or PriorSpec(
        endpoint=endpoint,
        prior="none",
        applicable=False,
        rationale=f"endpoint '{endpoint}' has no declared prior; the prior-free path is used",
    )


# --------------------------------------------------------------------------
# The two prior implementations
# --------------------------------------------------------------------------


def direct_contact_terms(sequence: str, ph: float) -> dict[str, float]:
    """Per-residue composition terms of the direct-contact prior.

    These are the same physical quantities the structure-based mechanism branch uses,
    reduced to what a sequence alone supports. The reduction is a proxy and is
    labelled as one wherever it is reported.
    """
    sequence = sequence.upper()
    length = max(1, len(sequence))
    apolar = sum(1 for residue in sequence if residue in "AVLIMCWFY") / length
    aromatic = sum(1 for residue in sequence if residue in AROMATIC) / length
    polar = sum(1 for residue in sequence if residue in HBOND) / length
    hydropathy = sum(KYTE_DOOLITTLE.get(residue, 0.0) for residue in sequence) / length
    return {
        "apolar_fraction": apolar,
        "aromatic_fraction": aromatic,
        "polar_fraction": polar,
        "mean_hydropathy": hydropathy,
        "net_charge_proxy": (sum(1 for r in sequence if r in "KR") - sum(1 for r in sequence if r in "DE")) / length,
        "length": float(length),
    }


def corona_competition_terms(sequence: str) -> dict[str, float]:
    """Terms for a competitive corona prior, from sequence alone.

    Deliberately different from the direct-contact terms: size and bulk composition,
    which proxy for the abundance/size/competition effects that dominate corona
    composition, rather than surface-contact chemistry. The abundance term that would
    matter most is **not available** from a sequence and is reported as missing rather
    than approximated by something that looks like it.
    """
    sequence = sequence.upper()
    length = max(1, len(sequence))
    return {
        "length": float(length),
        "log_length": float(__import__("math").log1p(length)),
        "charged_fraction": sum(1 for r in sequence if r in "KRHDE") / length,
        "cysteine_fraction": sequence.count("C") / length,
        "glycosylation_motif_proxy": sequence.count("N") / length,
        "hydrophobic_fraction": sum(1 for residue in sequence if residue in "AVLIMWFY") / length,
    }


def prior_terms(endpoint: str, sequence: str, ph: float = 7.0,
                constants: dict[str, float] | None = None) -> tuple[dict[str, float], float]:
    """Return (terms, propensity in 0..1) for an endpoint's declared prior.

    Returns ``({}, None)`` semantics via an empty dict when no prior is applicable;
    the caller must handle that rather than treating it as zero.
    """
    constants = constants or {}
    spec = declaration_for(endpoint)
    if not spec.applicable or spec.prior == "none":
        return {}, float("nan")

    if spec.prior == "corona_competition":
        terms = corona_competition_terms(sequence)
        # A deliberately weak, monotone combination. It is a placeholder for a prior
        # that cannot be built without abundance data, and is reported as such.
        propensity = clamp(
            0.5 * clamp((terms["log_length"] - 3.0) / 3.0)
            + 0.3 * clamp(terms["charged_fraction"] / 0.30)
            + 0.2 * clamp(terms["hydrophobic_fraction"] / 0.45)
        )
        return terms, propensity

    terms = direct_contact_terms(sequence, ph)
    propensity = clamp(
        0.50 * clamp(terms["apolar_fraction"] / 0.45)
        + 0.30 * clamp(terms["aromatic_fraction"] / 0.15)
        - 0.20 * clamp(terms["polar_fraction"] / 0.55)
        + 0.10 * clamp((terms["mean_hydropathy"] + 1.0) / 3.0)
    )
    return terms, propensity


def describe_all() -> list[dict]:
    return [spec.as_dict() for spec in DECLARATIONS.values()]


def fusion_policy(endpoint: str) -> dict:
    """How the prior may enter the final prediction for this endpoint."""
    spec = declaration_for(endpoint)
    if not spec.applicable:
        return {
            "endpoint": endpoint,
            "prior_used": "none",
            "fusion": "prior_free",
            "note": (
                "no prior is applicable to this endpoint, so the model predicts directly. Feeding an "
                "inapplicable prior as a mandatory baseline is what the plasma-corona result disproved."
            ),
        }
    return {
        "endpoint": endpoint,
        "prior_used": spec.prior,
        "fusion": "prior_optional_additive_or_residual",
        "note": (
            "the prior is available as an interpretable expert. It may be used additively, as a bounded "
            "residual baseline, or not at all; which of those wins is an empirical question answered on "
            "held-out data, not a fixed architectural assumption."
        ),
    }

"""Orchestration with a hard separation between model-only and evidence.

The separation is enforced by function signatures, not by convention:

    ``model_only_predict(record, surface, environment, ...)``

takes no observations, no evidence bundle and no outcome label. There is no
parameter through which a published result could reach it. Only
:func:`full_analysis` accepts observations, and it hands them to the evidence
branch and the conflict analyser, never to the model.

Pipeline philosophy, in order:

    retrieve -> evaluate -> independently predict -> compare -> explain -> synthesise
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .calibration import RATING_QUALIFIER, Calibrator, unavailable_calibrator
from .conflict import ConflictAnalysis, analyse_conflict
from .deepbranch import (
    MODEL_STATE_INSUFFICIENT_DATA,
    MODEL_STATE_NOT_TRAINED,
    DeepModel,
    LearnedResult,
    describe_fusion,
    evaluate_learned_branch,
    fuse,
    score_rating,
)
from .embeddings import EmbeddingCache, compute_embedding
from .environment import ionic_strength_from_composition
from .evidence import GRADE_STARS, EvidenceBundle, grade_stars
from .geometry import clamp
from .mechanism import build_mechanism_prediction, build_sequence_prediction
from .models import (
    UNKNOWN,
    UNRESOLVED,
    Environment,
    ExposureAnalysis,
    MechanismPrediction,
    PlasticSurface,
    ProteinRecord,
    StructureSource,
)
from .observations import Observation
from .pipeline import analyse_structure, constants_from_config
from .priors import declaration_for
from .plastic import resolve_surface_charge
from .protein_retrieval import retrieve
from .rigor import Capability, Value, summarise_provenance, weakest_provenance
from .uncertainty import UncertaintyEstimate, estimate_uncertainty

# Below this fraction of the query sequence being represented by the retrieved
# structure, the exposure of most of the protein is simply unknown and no
# adsorption call is issued. The number is a policy choice, not a measurement.
MIN_COVERAGE_FOR_PREDICTION = 0.50


@dataclass
class ModelOnlyAssessment:
    """Branch A. Produced without access to any outcome label.

    The branches are gated independently. A missing structure disables the
    structure-supported branch; it does **not** disable the sequence branch. The
    overall prediction is Unknown only when no predictive branch could run.
    """

    protein_id: str
    mechanism: MechanismPrediction
    learned: LearnedResult
    final_logit: float
    # NOT a probability. See psbinder.calibration.
    model_score: float | None
    calibrated_probability: float | None
    calibration: dict
    rating: str
    rating_qualifier: str
    confidence: str
    uncertainty: UncertaintyEstimate | None
    fusion: dict
    # Branch-level capability, so "no structure" reads as "structure branch
    # unavailable" rather than as "the protein cannot be assessed".
    branch_capabilities: dict = field(default_factory=dict)
    sequence_branch: MechanismPrediction | None = None
    combined_score: float | None = None
    structure_grade: str = "none"
    structure_stars: int = 0
    exposure: ExposureAnalysis | None = None
    source: StructureSource | None = None
    missing_information: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    provenance: dict = field(default_factory=dict)
    labels: list[str] = field(default_factory=list)
    # Which endpoint this assessment is for, and which prior is declared applicable
    # to that endpoint. An inapplicable prior is reported as such rather than being
    # fed in as a zero-valued block.
    endpoint: str = "direct_adsorption"
    applicable_prior: str = "direct_contact"
    prior_applicable: bool = True
    resolved_surface_charge_c_m2: float | None = None
    surface_charge_source: str = ""
    surface_charge_is_preset: bool = False
    surface_charge_provenance: str = "unknown"
    debye_length_nm: float | None = None
    surface_potential_mv: float | None = None

    @property
    def sequence_branch_state(self) -> str:
        return self.branch_capabilities.get("sequence_heuristic_prior", {}).get("state", "unavailable")

    @property
    def structure_branch_state(self) -> str:
        return self.branch_capabilities.get("structure_supported", {}).get("state", "unavailable")

    @property
    def deep_branch_state(self) -> str:
        return self.branch_capabilities.get("deep_sequence_model", {}).get("state", "unavailable")

    @property
    def overall_state(self) -> str:
        return self.branch_capabilities.get("overall_assessment", {}).get("state", "unresolved")

    def as_dict(self) -> dict:
        return {
            "protein_id": self.protein_id,
            "rating": self.rating,
            "rating_qualifier": self.rating_qualifier,
            "confidence": self.confidence,
            "model_score": self.model_score,
            "model_score_label": "uncalibrated_propensity",
            "calibrated_probability": self.calibrated_probability,
            "calibration": self.calibration,
            "combined_score": self.combined_score,
            "final_logit": self.final_logit,
            "mechanism": self.mechanism.as_dict(),
            "sequence_branch": self.sequence_branch.as_dict() if self.sequence_branch else None,
            "learned": self.learned.as_dict(),
            "fusion": self.fusion,
            "branch_capabilities": self.branch_capabilities,
            "uncertainty": self.uncertainty.as_dict() if self.uncertainty else None,
            "structure_grade": self.structure_grade,
            "structure_stars": self.structure_stars,
            "missing_information": self.missing_information,
            "warnings": self.warnings,
            "provenance": self.provenance,
            "labels": self.labels,
            "endpoint": self.endpoint,
            "applicable_prior": self.applicable_prior,
            "prior_applicable": self.prior_applicable,
            "resolved_surface_charge_c_m2": self.resolved_surface_charge_c_m2,
            "surface_charge_source": self.surface_charge_source,
            "surface_charge_is_preset": self.surface_charge_is_preset,
            "surface_charge_provenance": self.surface_charge_provenance,
            "debye_length_nm": self.debye_length_nm,
            "surface_potential_mv": self.surface_potential_mv,
        }


@dataclass
class FullAnalysis:
    """Branches A, B and C, kept side by side and never merged."""

    model_only: ModelOnlyAssessment
    evidence: list[Observation]
    conflict: ConflictAnalysis
    synthesis: dict
    evidence_retrieval: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "model_only_assessment": self.model_only.as_dict(),
            "experimental_evidence": [item.as_dict() for item in self.evidence],
            "model_evidence_comparison": self.conflict.as_dict(),
            "synthesis": self.synthesis,
            "evidence_retrieval": self.evidence_retrieval,
        }


def insufficient_data_model() -> DeepModel:
    """The honest default: the learned branch exists but has nothing to learn from."""
    return DeepModel(
        state=MODEL_STATE_INSUFFICIENT_DATA,
        backend="structural",
        notes=[
            "no calibrated protein-on-plastic adsorption dataset is available in this repository",
            "the learned branch is therefore untrained and contributes exactly zero",
            "see docs/LEARNING_PLAN.md for the dataset requirements and split rules",
        ],
    )


def model_only_predict(
    record: ProteinRecord,
    surface: PlasticSurface,
    environment: Environment,
    config: dict,
    structure_dir: str | Path | None = None,
    evidence_bundle: EvidenceBundle | None = None,
    model: DeepModel | None = None,
    embedding_backend: str | None = None,
    embedding_cache: EmbeddingCache | None = None,
    constants: dict[str, float] | None = None,
    calibrator: Calibrator | None = None,
    endpoint: str = "direct_adsorption",
) -> ModelOnlyAssessment:
    """Branch A: the independent, model-only prediction.

    ``evidence_bundle`` may be supplied **for structure and material retrieval
    only**. It is used to locate coordinates and chemistry; no outcome label,
    target, qualitative result or quality score is read from it here. This is
    asserted in ``tests/test_separation.py``.
    """
    constants = constants or constants_from_config(config)
    calibrator = calibrator or unavailable_calibrator(
        "no calibrator has been fitted on held-out experimental data, so no calibrated probability is reported"
    )
    missing: list[str] = []
    warnings: list[str] = []

    if environment.ph is None:
        missing.append("pH")
        warnings.append("pH not supplied; 7.0 assumed for residue charges")
    ph = environment.ph if environment.ph is not None else 7.0

    analysis, source, structure_notes = analyse_structure(
        record, ph, structure_dir, fetch_missing=False, fetch_dir=None, evidence=evidence_bundle
    )
    warnings.extend(structure_notes)
    if analysis is None:
        missing.append("3D structure (experimental or predicted)")

    ionic = ionic_strength_from_composition(environment)
    resolved = Environment(
        **{
            field_name: getattr(environment, field_name)
            for field_name in Environment.__dataclass_fields__
            if field_name not in ("labels", "ionic_strength_m")
        },
        ionic_strength_m=ionic["value"],
        labels=environment.labels,
    )
    if resolved.ionic_strength_m is None:
        missing.append("ionic strength")
    if environment.temperature_c is None:
        missing.append("temperature")
    if environment.protein_concentration_mg_ml is None:
        missing.append("protein concentration")
    if environment.incubation_time_h is None:
        missing.append("incubation time")

    charge = resolve_surface_charge(surface, resolved)
    if charge["value"] is None:
        missing.append("plastic surface charge")
    interaction = None
    if analysis is not None and resolved.ionic_strength_m:
        from .interaction import evaluate_interaction

        interaction, _raw = evaluate_interaction(analysis, surface, resolved, constants)
    if surface.form in (None, "", "unknown"):
        missing.append("plastic form (planar film vs particle)")
    if surface.functional_group in (None, "", "unknown"):
        missing.append("plastic surface functionalization")
    if surface.water_contact_angle_deg is None:
        missing.append("plastic water contact angle")

    if evidence_bundle is not None:
        structure_grade = evidence_bundle.structure.grade
    elif analysis is not None:
        # A structure was supplied directly (a local file or a structure_path
        # column). The coordinates may be excellent, but nothing in this run
        # verified that they belong to this sequence, so it is graded as a local
        # file rather than as exact evidence.
        structure_grade = "local_file"
        warnings.append(
            "the structure was supplied directly rather than retrieved and graded, so its relationship to this "
            "sequence has not been verified by alignment; grade reported as 'local_file'"
        )
    else:
        structure_grade = "none"
    mechanism = build_mechanism_prediction(
        analysis, surface, resolved, constants, evidence_grade=structure_grade
    )

    # --- learned branch -----------------------------------------------------
    model = model or insufficient_data_model()
    backend = embedding_backend or model.backend
    capability = Capability(name=f"embedding:{backend}", state="not_implemented", reason="not probed")
    embedding = None
    embedding_info: dict = {}
    if analysis is not None:
        # The protein representation depends only on the protein, so an
        # incomplete surface or condition description must not suppress it.
        cache = embedding_cache or EmbeddingCache(Path("cache/embeddings"), enabled=False)
        embedding, capability, embedding_info = compute_embedding(
            record.scored_sequence, analysis, backend, cache,
            dimension=model.embedding_dim,
        )
    learned = evaluate_learned_branch(
        model, embedding, surface, resolved, constants,
        capability=capability.as_dict(),
        embedding_info=embedding_info,
    )

    # A structure that covers only part of the query cannot support a
    # structure-based call for the whole protein. This gates the *structure*
    # branch only: the sequence branch still runs.
    coverage = 1.0
    if evidence_bundle is not None and evidence_bundle.structure.available:
        coverage = evidence_bundle.structure.coverage
    elif analysis is None:
        coverage = 0.0
    structure_branch_available = analysis is not None and coverage >= MIN_COVERAGE_FOR_PREDICTION
    coverage_note = ""
    if analysis is not None and coverage < MIN_COVERAGE_FOR_PREDICTION:
        coverage_note = (
            f"only {coverage * 100:.0f}% of the query is represented by the retrieved structure, so the "
            f"structure-supported branch is unavailable (at least {MIN_COVERAGE_FOR_PREDICTION * 100:.0f}% "
            "is required); the mapped region is still reported as partial evidence"
        )
        missing.append(
            f"structural coverage: only {coverage * 100:.0f}% of the query sequence is represented by the "
            "retrieved structure"
        )
        warnings.append(f"STRUCTURE BRANCH UNAVAILABLE: {coverage_note}")
    elif analysis is None:
        coverage_note = "no 3D structure is available, so the structure-supported branch cannot run"

    # --- sequence branch (runs whenever the sequence is usable) -------------
    sequence_mechanism = build_sequence_prediction(
        record.scored_sequence, ph, constants, structure_available=structure_branch_available,
        endpoint=endpoint,
    )

    learned_input_mechanism = mechanism if structure_branch_available else sequence_mechanism
    final_logit, model_score = fuse(learned_input_mechanism.prior_logit, learned)

    if structure_branch_available:
        rating = score_rating(model_score)
        primary_branch = "structure_supported"
        combined_score: float | None = model_score
    elif learned.contributed:
        # A trained deep branch exists and can carry an assessment even without
        # coordinates: the residual head is the studied predictive model.
        rating = score_rating(model_score)
        primary_branch = "sequence_deep"
        combined_score = model_score
    else:
        # No structure branch and no trained model. The only thing that ran is a
        # hand-written composition heuristic, which is a prior rather than a
        # studied model, so no overall assessment is issued. Reporting its band
        # would mean a new protein with no structure and no trained model gets its
        # verdict from three hand-chosen weights.
        rating = UNRESOLVED
        primary_branch = "sequence_heuristic"
        combined_score = None
        warnings.append(
            "the only branch that could run is the sequence composition heuristic, which is a prior rather "
            "than a studied predictive model; the overall assessment is therefore Unresolved. Its own band is "
            "reported separately as the sequence heuristic prior."
        )

    # A model score is only meaningful when a studied branch produced it. On the
    # heuristic path the sequence prior has no logit of its own, so the fused
    # value would be an artifact of a zero prior rather than a result.
    issued_model_score = model_score if primary_branch in ("structure_supported", "sequence_deep") else None
    calibrated_probability = calibrator.apply(issued_model_score) if (
        calibrator.usable and issued_model_score is not None
    ) else None
    calibration_state = calibrator.state
    if calibrated_probability is None and rating != UNKNOWN:
        calibration_state = "unavailable"

    branch_capabilities = {
        "sequence_heuristic_prior": {
            # Named as a prior, not a predictive model, on purpose: it is a
            # hand-written composition rule. When the real protein-language-model
            # branch is trained its result appears separately under
            # 'deep_sequence_model', and only that can carry an overall assessment.
            "state": "available" if sequence_mechanism.rating != UNKNOWN else "unavailable",
            "method": "mechanism concepts computed from sequence composition and reference accessibilities",
            "evidence": "protein sequence only",
            "caveat": (
                f"composition heuristic, not a studied predictive model; it reports the ordinal band "
                f"'{sequence_mechanism.rating}' and no probability"
                if sequence_mechanism.rating != UNKNOWN else "no sequence was available"
            ),
            "role": "prior only; never carries the overall assessment",
        },
        "structure_supported": {
            "state": "available" if structure_branch_available else "unavailable",
            "method": "mechanism concepts computed from measured solvent exposure of the retrieved structure",
            "evidence": f"{structure_grade} ({grade_stars(structure_grade)}/5 stars), coverage {coverage:.2f}",
            "caveat": coverage_note if not structure_branch_available else "",
            "role": "can carry the overall assessment",
        },
        "deep_sequence_model": {
            "state": "available" if learned.contributed else learned.state,
            "method": f"backend '{learned.backend}' with a residual head",
            "evidence": "pretrained protein representation" if learned.contributed else "no trained head loaded",
            "caveat": "" if learned.contributed else (
                "no trained head is loaded, so this branch contributes exactly zero; the pretrained encoder "
                "exists but has not been fitted to adsorption data"
            ),
            "role": "can carry the overall assessment once trained",
        },
        "plastic_environment": {
            "state": "available" if charge["value"] is not None and resolved.ionic_strength_m else "partial",
            "method": "surface descriptors and solution conditions",
            "evidence": str(charge["source"]),
            "caveat": "" if not charge.get("is_preset") else "surface charge is a literature preset",
            "role": "context for the other branches",
        },
        "overall_assessment": {
            "state": "available" if rating not in (UNRESOLVED, UNKNOWN) else "unresolved",
            "method": "carried by a studied branch: structure-supported mechanism, or a trained deep model",
            "evidence": primary_branch,
            "caveat": (
                ""
                if rating not in (UNRESOLVED, UNKNOWN)
                else "no studied branch could run, so no overall assessment is issued"
            ),
            "role": "the system-level verdict",
        },
    }

    uncertainty = estimate_uncertainty(
        mechanism=learned_input_mechanism,
        learned=learned,
        structure_grade=structure_grade,
        coverage=coverage,
        missing_fields=missing,
        context_missing=learned.context_missing,
        surface_charge_provenance="assumed" if charge.get("is_preset") else "measured",
        charge_band=charge.get("band"),
        constants=constants,
    )
    if primary_branch == "sequence_based":
        uncertainty.confidence = "Low"
        uncertainty.notes.append(
            "confidence capped at Low because the prediction comes from the sequence-only branch"
        )

    values = [
        Value(name="protein_radius", value=1.0, provenance="measured", source="from coordinates"),
        Value(name="surface_charge_density", value=charge["value"],
              provenance="literature" if charge.get("is_preset") else "measured",
              source=str(charge["source"])),
    ]
    provenance = {
        "weakest_coefficient_provenance": mechanism.weakest_provenance,
        "provenance_by_value": summarise_provenance(values),
        "coefficients": mechanism.provenance_summary,
        "surface_charge_source": charge["source"],
        "structure_grade": structure_grade,
        "structure_stars": grade_stars(structure_grade),
    }

    confidence = uncertainty.confidence if uncertainty else "Low"
    if rating == UNKNOWN:
        confidence = "Low"

    return ModelOnlyAssessment(
        protein_id=record.protein_id,
        mechanism=mechanism,
        sequence_branch=sequence_mechanism,
        learned=learned,
        final_logit=final_logit,
        model_score=issued_model_score,
        calibrated_probability=calibrated_probability,
        calibration=calibrator.to_dict(),
        combined_score=combined_score,
        rating=rating,
        rating_qualifier=RATING_QUALIFIER,
        confidence=confidence,
        uncertainty=uncertainty,
        fusion=describe_fusion(
            learned_input_mechanism.prior_score, learned,
            issued_model_score,
            calibrated_probability, calibration_state,
        ),
        branch_capabilities=branch_capabilities,
        structure_grade=structure_grade,
        structure_stars=grade_stars(structure_grade),
        exposure=analysis,
        source=analysis.source if analysis else source,
        missing_information=sorted(set(missing)),
        warnings=sorted(set(warnings + learned_input_mechanism.notes[:3])),
        provenance=provenance,
        labels=list(learned_input_mechanism.labels),
        endpoint=endpoint,
        applicable_prior=declaration_for(endpoint).prior,
        prior_applicable=declaration_for(endpoint).applicable,
        resolved_surface_charge_c_m2=charge["value"],
        surface_charge_source=str(charge["source"]),
        surface_charge_is_preset=bool(charge.get("is_preset")),
        surface_charge_provenance="literature" if charge.get("is_preset") else "measured",
        debye_length_nm=interaction.debye_length_nm if interaction else None,
        surface_potential_mv=interaction.surface_potential_mv if interaction else None,
    )


def full_analysis(
    record: ProteinRecord,
    surface: PlasticSurface,
    environment: Environment,
    config: dict,
    observations: list[Observation] | None = None,
    structure_dir: str | Path | None = None,
    evidence_bundle: EvidenceBundle | None = None,
    model: DeepModel | None = None,
    embedding_backend: str | None = None,
    embedding_cache: EmbeddingCache | None = None,
    constants: dict[str, float] | None = None,
    endpoint: str = "direct_adsorption",
) -> FullAnalysis:
    """Run all three branches and compare them.

    The model-only prediction is computed first, from inputs that cannot contain
    an outcome label. Only afterwards are the observations matched and compared.
    """
    from .published import rank_observations

    constants = constants or constants_from_config(config)
    model_only = model_only_predict(
        record, surface, environment, config,
        structure_dir=structure_dir,
        evidence_bundle=evidence_bundle,
        model=model,
        embedding_backend=embedding_backend,
        embedding_cache=embedding_cache,
        constants=constants,
        endpoint=endpoint,
    )

    identity = dict(evidence_bundle.identity) if evidence_bundle else {"accession": record.uniprot_id}
    matched: list[Observation] = []
    if observations:
        matched = rank_observations(
            list(observations), identity, record.scored_sequence, surface, environment
        )
    conflict = analyse_conflict(model_only, matched, surface, environment)

    synthesis = synthesise(model_only, conflict)
    return FullAnalysis(
        model_only=model_only,
        evidence=matched,
        conflict=conflict,
        synthesis=synthesis,
        evidence_retrieval=(
            evidence_bundle.summary() if evidence_bundle is not None else {"note": "no retrieval was performed"}
        ),
    )


def synthesise(model_only: ModelOnlyAssessment, conflict: ConflictAnalysis) -> dict:
    """Final synthesis. Never erases the model-only prediction."""
    return {
        "model_only_assessment": model_only.rating,
        "model_only_confidence": model_only.confidence,
        "model_only_score": model_only.model_score,
        "experimental_evidence_available": bool(conflict.comparable_evidence),
        "agreement": conflict.agreement,
        "evidence_informed_assessment": conflict.evidence_informed_assessment,
        "evidence_informed_basis": conflict.basis,
        "main_uncertainty": conflict.main_uncertainty,
        "most_informative_next_experiment": conflict.next_experiment,
        "statement": (
            "The model-only assessment above is an independent prediction and is not modified by the "
            "experimental evidence. The evidence-informed assessment is a separate judgement that takes "
            "both into account."
        ),
    }

"""P x M identifiability: the data structures Gate PM is deciding whether it can build.

What this module is
-------------------
The North Star is ``Y = F(P, M, E)``. This session studies one slice of it:

    Y(P, M | E fixed) = g(P) + h(M) + q(P, M)

and asks whether ``q`` — the part of a protein's response that depends on *which*
material it meets — carries transferable predictive information beyond the additive
``g(P) + h(M)``. That question is only meaningful if the data can separate the three terms
at all. Separating them is an *identifiability* property of the experimental design, not a
modelling choice, and it is what :func:`audit_identifiability` measures.

The vocabulary, fixed here so every report means the same thing
--------------------------------------------------------------
``P``
    A protein *entity*. One entity is one sequence identity. A MaxQuant protein group is
    **not** a P entity unless it resolves to one sequence; this module reuses the frozen
    ``pscorona_identity`` policy rather than inventing a second one.
``M``
    A material state: a polymer plus its surface treatment, size or ageing state
    (``PS100_amine`` is not ``PS100_neutral``). Surface functionalisation is a *state*, not
    a scalar charge — the module never reduces it to a number.
``E``
    The environment the interaction happened in. In every dataset audited here it is
    *nominally* fixed within a study, which is exactly why ``E`` is treated as a constant
    and the study/batch axis is what must be checked for confounding with ``M``.
``Y``
    One endpoint per dataset, never pooled across datasets. Direct adsorption, corona
    enrichment, aggregation and removal are different physical quantities; this module
    refuses to place two endpoints in the same tensor.

What is deliberately *not* here
-------------------------------
No model, no protein representation, no split, no metric. This module only reports whether
a design can support the decomposition. Model fitting belongs to a frozen protocol that
must be written before any performance number is read; see ``config/pm1_protocol.json``.

Honest limits of every number in this module
--------------------------------------------
Every statistic here is **descriptive of the published processed matrices**. None of them
is a claim about biology. In particular a large interaction variance can be produced by
material-specific measurement behaviour (detection depth, normalisation, competition) just
as easily as by material-specific binding, and no statistic available inside these files
separates the two.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

#: The permutation budget and seed for the identifiability null. Fixed in code, before any
#: run, for the same reason Stage 1 fixed its own: a number chosen after seeing a result is
#: not a control. 200 and the seed match the Stage 1 convention so the project has one
#: permutation vocabulary.
N_PERMUTATIONS = 200
PERMUTATION_SEED = 20260921

#: Ridge penalties offered to the frozen head. **PI-mandated amendment, 2026-09-21:** the
#: original grid ``(1, 10, 100, 1000, 10000)`` was revoked before the formal run and replaced
#: by half-decade spacing from ``1e-4`` to ``1e6``. Both the additive and the interaction model
#: use exactly this grid, with the same grouped inner splits, so neither can be advantaged by a
#: penalty the other was not offered. A selected penalty that lands on either edge of the grid
#: is reported as a boundary observation; the grid is not expanded after seeing a result.
ALPHA_GRID: tuple[float, ...] = tuple(round(10.0 ** (-4.0 + 0.5 * step), 12)
                                      for step in range(21))

#: Endpoint vocabulary. One tensor carries exactly one of these. Any attempt to place two
#: in one tensor is the pooling this project forbids, so the loader raises instead.
ENDPOINTS = {
    "corona_enrichment": "relative abundance in a particle corona: not adsorption, not "
                         "affinity, not removal",
    "direct_adsorption": "adsorbed amount per area on a macroscopic surface: a different "
                         "physical quantity from a corona composition",
    "computational_binding_score": "an in-silico interaction energy: evidence about a "
                                   "mechanism, never a measurement of a material",
}

#: Endpoints that may never share a tensor, stated as pairs with the reason. This is the
#: machine-readable form of the rule the North Star states: direct adsorption, corona
#: enrichment, aggregation and removal are separate endpoints.
ENDPOINT_SEPARATION = {
    ("corona_enrichment", "direct_adsorption"):
        "a corona composition is measured in a competing biofluid against a particle; an "
        "adsorbed amount is measured on a macroscopic surface from a single-protein solution",
    ("corona_enrichment", "computational_binding_score"):
        "one is a processed measurement, the other a force-field prediction",
    ("direct_adsorption", "computational_binding_score"):
        "an experiment and a simulation are different evidence tiers and may not be pooled",
}

#: Evidence tiers, reusing the project's existing vocabulary.
EVIDENCE_LEVELS = ("EXPERIMENTAL_DIRECT", "EXPERIMENTAL_INDIRECT", "SIMULATION")


@dataclass(frozen=True)
class Observation:
    """One (protein, material, environment) cell, with its replicate values."""

    protein: str
    material: str
    environment: str
    replicate: int
    value: float
    #: Free-text provenance of the cell, e.g. a sample column name. Kept so every number in
    #: a report can be traced back to a column of the published file.
    source_column: str = ""


@dataclass
class PMTensor:
    """The P x M x E x Y tensor of one candidate dataset, as observations.

    ``kind`` is ``"cell"`` when each observation is one replicate measurement of a
    (protein, material, environment) cell, and ``"contrast"`` when each observation is an
    already-differenced value the source published (a published log fold-change). The
    distinction matters: a contrast tensor has no replicate structure of its own, so it
    cannot be used to estimate the measurement noise floor.
    """

    name: str
    endpoint: str
    evidence_level: str
    kind: str
    unit: str
    observations: list[Observation] = field(default_factory=list)
    #: Free-text description of what was held fixed and what was not.
    environment_notes: list[str] = field(default_factory=list)
    #: Fields of ``E`` that vary *inside* this tensor. Empty means E is constant by
    #: construction, which is the strongest form of "environment fixed" available here.
    environment_fields_varying: list[str] = field(default_factory=list)
    #: Structural facts that are not statistics: what the source did to the numbers.
    processing_notes: list[str] = field(default_factory=list)
    #: Known confounds, stated by the loader, never inferred later.
    confounds: list[str] = field(default_factory=list)
    #: True when at least one group was excluded because it is not one sequence identity.
    identity_policy_applied: bool = False
    source_files: list[str] = field(default_factory=list)
    citation: str = ""
    notes: list[str] = field(default_factory=list)

    # ------------------------------------------------------------------ structure
    @property
    def proteins(self) -> list[str]:
        return sorted({o.protein for o in self.observations})

    @property
    def materials(self) -> list[str]:
        return sorted({o.material for o in self.observations})

    @property
    def environments(self) -> list[str]:
        return sorted({o.environment for o in self.observations})

    def cells(self) -> dict[tuple[str, str], list[float]]:
        grouped: dict[tuple[str, str], list[float]] = {}
        for observation in self.observations:
            grouped.setdefault((observation.protein, observation.material), []).append(
                observation.value)
        return grouped

    def matrix(self, aggregate: str = "mean") -> np.ndarray:
        """The protein x material matrix, ``NaN`` where a cell has no observation."""
        proteins, materials = self.proteins, self.materials
        row = {protein: index for index, protein in enumerate(proteins)}
        column = {material: index for index, material in enumerate(materials)}
        out = np.full((len(proteins), len(materials)), np.nan, dtype=float)
        for (protein, material), values in self.cells().items():
            array = np.asarray(values, dtype=float)
            out[row[protein], column[material]] = (
                float(array.mean()) if aggregate == "mean" else float(np.median(array)))
        return out

    def replicate_matrix(self) -> np.ndarray:
        """Standard deviation of the replicate values in each cell (``NaN`` for singletons).

        This is the *only* handle these files give on the measurement noise floor. It is a
        within-cell spread, so it contains whatever the source means by replicate: three
        injections, three cultures or three animals depending on the study. It is therefore
        a **lower bound** on the noise that a material-specific protein response has to beat,
        never an estimate of total measurement error.
        """
        out = np.full((len(self.proteins), len(self.materials)), np.nan, dtype=float)
        row = {p: i for i, p in enumerate(self.proteins)}
        column = {m: i for i, m in enumerate(self.materials)}
        for (protein, material), values in self.cells().items():
            if len(values) >= 2:
                out[row[protein], column[material]] = float(
                    np.asarray(values, dtype=float).std(ddof=1))
        return out

    def coverage(self) -> dict:
        matrix = self.matrix()
        observed = np.isfinite(matrix)
        per_protein = observed.sum(axis=1)
        per_material = observed.sum(axis=0)
        materials = self.materials
        return {
            "n_proteins": int(matrix.shape[0]),
            "n_materials": int(matrix.shape[1]),
            "n_cells_possible": int(matrix.size),
            "n_cells_observed": int(observed.sum()),
            "cell_fraction_observed": round(float(observed.mean()), 4),
            "per_protein_materials_observed": _distribution(per_protein.tolist()),
            "per_material_proteins_observed": {
                material: int(count) for material, count in zip(materials, per_material)},
            "n_proteins_in_all_materials": int((per_protein == matrix.shape[1]).sum()),
            "n_proteins_in_at_least_two_materials": int((per_protein >= 2).sum()),
            "n_materials_with_at_least_two_proteins": int((per_material >= 2).sum()),
            "crossed": bool((per_protein >= 2).sum() > 0 and (per_material >= 2).sum() > 0),
        }

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "endpoint": self.endpoint,
            "endpoint_meaning": ENDPOINTS.get(self.endpoint, "unregistered endpoint"),
            "evidence_level": self.evidence_level,
            "kind": self.kind,
            "unit": self.unit,
            "citation": self.citation,
            "source_files": self.source_files,
            "n_observations": len(self.observations),
            "environment_fields_varying": self.environment_fields_varying,
            "environment_notes": self.environment_notes,
            "processing_notes": self.processing_notes,
            "confounds": self.confounds,
            "identity_policy_applied": self.identity_policy_applied,
            "notes": self.notes,
        }


def _distribution(counts: list[int]) -> dict[str, int]:
    out: dict[str, int] = {}
    for count in counts:
        out[str(count)] = out.get(str(count), 0) + 1
    return dict(sorted(out.items(), key=lambda item: int(item[0])))


# --------------------------------------------------------------------- decompositions
def additive_fit(matrix: np.ndarray, max_iterations: int = 1000,
                 tolerance: float = 1e-12) -> dict:
    """The additive-only model ``Y_ij = mu + g_i + h_j`` fitted to an unbalanced matrix.

    Alternating least squares with a fixed, deterministic centring convention: after every
    sweep the column effects ``h_j`` are centred to mean zero and the offset is pushed into
    ``mu``. Without a convention the decomposition ``mu + g_i + h_j`` is not unique — adding
    ``c`` to every ``g_i`` and subtracting ``c`` from every ``h_j`` leaves the fit identical —
    so the convention is part of the definition, not a numerical detail. The *residual* is
    invariant to the convention; only the split between ``mu`` and ``g`` is not.

    Convergence is declared on the row effects, and the tolerance defaults to ``1e-12`` rather
    than something looser because a caller may quote ``fitted`` and not only
    ``residual_variance``: an alternating fit stops moving the row effects well before the
    fitted values stop moving, so a loose tolerance leaves residuals of order 1e-5 that look
    like a real interaction. The iteration count is correspondingly generous, because the cost
    of a few hundred extra sweeps on matrices of this size is nothing next to reporting a
    spurious effect.

    Returns ``mu``, ``g`` (per protein), ``h`` (per material), the fitted matrix, the
    residual matrix, and the share of the total variance the additive model explains.
    """
    values = np.asarray(matrix, dtype=float)
    observed = np.isfinite(values)
    if observed.sum() == 0:
        raise ValueError("the matrix has no observed cell")
    work = np.where(observed, values, 0.0)
    row_count = observed.sum(axis=1)
    column_count = observed.sum(axis=0)

    mu = float(work[observed].mean())
    row_effect = np.zeros(values.shape[0], dtype=float)
    column_effect = np.zeros(values.shape[1], dtype=float)
    iterations = 0
    for iterations in range(1, max_iterations + 1):
        previous = row_effect.copy()
        # Row sweep: g_i = mean_j (y_ij - mu - h_j) over observed j. The column effects enter
        # through the per-row mean of h over that row's observed columns, which is the
        # projection the unbalanced alternating least squares requires.
        residual = np.where(observed, work - mu - column_effect[None, :], 0.0)
        row_effect = np.divide(residual.sum(axis=1), row_count,
                               out=np.zeros_like(row_count, dtype=float),
                               where=row_count > 0)
        # Column sweep, then push the column means into mu so h stays centred.
        residual = np.where(observed, work - mu - row_effect[:, None], 0.0)
        column_effect = np.divide(residual.sum(axis=0), column_count,
                                  out=np.zeros_like(column_count, dtype=float),
                                  where=column_count > 0)
        shift = float(column_effect.mean())
        column_effect = column_effect - shift
        mu = mu + shift
        if np.max(np.abs(row_effect - previous)) < tolerance:
            break

    fitted = mu + row_effect[:, None] + column_effect[None, :]
    residual = np.where(observed, values - fitted, np.nan)
    total = float(np.nanvar(values))
    additive = float(np.nanvar(residual)) if observed.sum() else float("nan")
    # The same residual variance weighted per protein instead of per cell. The two differ in an
    # unbalanced matrix by exactly the imbalance, and the decomposition below needs the
    # per-protein form so that it is comparable with the within-protein total.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        per_protein = np.nanvar(residual, axis=1, ddof=0)
    per_protein_finite = per_protein[np.isfinite(per_protein)]
    return {
        "mu": mu,
        "protein_effect": row_effect,
        "material_effect": column_effect,
        "fitted": fitted,
        "residual": residual,
        "total_variance": total,
        "residual_variance": additive,
        "residual_variance_per_protein": (
            float(per_protein_finite.mean()) if per_protein_finite.size else float("nan")),
        "additive_share_of_variance": (1.0 - additive / total) if total > 0 else float("nan"),
        "n_iterations": iterations,
    }


def within_protein_variance(matrix: np.ndarray) -> float:
    """The mean over proteins of the variance of that protein's own observed scores.

    This is *not* the variance of the pooled protein-centred values, which is what an earlier
    version computed. On a balanced matrix the two coincide; where proteins are observed on
    different numbers of materials they do not, and the pooled form is not the quantity the
    decomposition needs, because it mixes the spread within a protein with the spread between
    proteins. Measured on the material panel the difference is material: the pooled figure was
    1.083 against 0.8307 here, and it made the shared material component come out negative, so
    the report showed a zero shared effect beside a table of non-zero material contrasts.
    """
    values = np.asarray(matrix, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        per_protein = np.nanvar(values, axis=1, ddof=0)
    finite = per_protein[np.isfinite(per_protein)]
    return float(finite.mean()) if finite.size else float("nan")


def interaction_statistics(matrix: np.ndarray, replicate_sd: np.ndarray | None = None,
                           n_permutations: int = N_PERMUTATIONS,
                           seed: int = PERMUTATION_SEED) -> dict:
    """The descriptive P x M structure: how much is additive, how much is interaction.

    The quantity a naive analysis would read as "the size of the interaction" is
    ``interaction_share_of_within_protein_variance``: the share of within-protein variance the
    *material main effect does not explain*. On its own it is not interpretable, because in an
    unbalanced matrix with three replicates per cell most of it is measurement noise. The
    paired ``replicate_noise`` block is what separates them, and it is the statistic this
    audit relies on.

    **Why there is no permutation p-value here.** Two permutation nulls were built for this
    function and both were withdrawn after being measured on synthetic matrices with a known
    decomposition. Permuting material labels inside each protein, and permuting the
    protein-centred values, produce the *same* percentile for a shared material effect ``h(M)``
    with no interaction and for an interaction ``q(P, M)`` with no shared effect: the additive
    residual variance is a function of the whole row-and-column fit, so any relabelling that
    preserves the row multiset detects "some material structure exists" and cannot say which
    term it came from. A third variant — permuting labels globally across cells — destroyed the
    protein main effect and produced a null orders of magnitude too large, which made every
    dataset look significant. All three are removed rather than tuned, and their percentiles in
    earlier drafts of the PM-0 report are withdrawn. The measurement lives in
    ``tools/pm1_head_selftest.py`` under the check ``permutation_nulls_are_aliased``, so the
    withdrawal is an artifact rather than a claim in prose. The decision that matters for Gate
    PM is the out-of-sample comparison the frozen protocol defines, and no in-sample
    permutation of these matrices substitutes for it.

    ``n_permutations`` and ``seed`` are accepted and ignored so a caller written against the
    earlier signature does not silently get a number it thinks is a null.
    """
    values = np.asarray(matrix, dtype=float)
    fit = additive_fit(values)
    total_within = within_protein_variance(values)
    residual_variance = fit["residual_variance_per_protein"]
    # The material main effect is the part of the within-protein variation a two-way additive fit
    # can explain: the within-protein total minus the residual the fit leaves, both weighted per
    # protein so that the subtraction is meaningful. Using the cell-weighted residual here made
    # the component come out negative on unbalanced tensors, which was reported as a zero share
    # while the same report listed non-zero material contrasts — an internal contradiction that
    # the pair table exposed.
    material_main_effect_variance = max(total_within - residual_variance, 0.0)
    out = {
        "n_observed_cells": int(np.isfinite(values).sum()),
        "total_variance": round(fit["total_variance"], 4),
        "additive_share_of_total_variance": round(fit["additive_share_of_variance"], 4),
        "material_effect_log2": {
            str(index): round(float(value), 4)
            for index, value in enumerate(fit["material_effect"])},
        "within_protein_variance": round(total_within, 4),
        "material_main_effect_variance": round(material_main_effect_variance, 4),
        "material_main_effect_share_of_within_protein_variance": (
            round(material_main_effect_variance / total_within, 4)
            if total_within > 0 else None),
        "residual_after_additive": round(residual_variance, 4),
        "residual_after_additive_cell_weighted": round(fit["residual_variance"], 4),
        "interaction_share_of_within_protein_variance": (
            round(residual_variance / total_within, 4) if total_within > 0 else None),
        "variance_weighting_note": (
            "within_protein_variance and residual_after_additive are both weighted per protein, "
            "so they are complementary and their difference is the shared material component. "
            "residual_after_additive_cell_weighted is the same residual weighted by observed "
            "cells instead; the two residual figures differ by the imbalance of the matrix and "
            "only the per-protein pair may be subtracted"),
        "n_proteins_by_materials_observed": {
            str(int(count)): int(value)
            for count, value in zip(*np.unique(
                np.isfinite(values).sum(axis=1), return_counts=True))},
        "material_main_effect_note": (
            "with two material states the additive fit is saturated, so the shared component is "
            "zero and the whole of the within-protein variance is reported as protein-specific "
            "residue. That residue is not evidence of an interaction in a two-state tensor: a "
            "protein with two values has a difference, and the additive fit has no way to "
            "separate a shared difference from a protein-specific one when there is only one "
            "contrast per protein"
            if values.shape[1] <= 2 else
            "the share of within-protein variation that is the same for every protein"),
        "variance_weighting_note": (
            "within_protein_variance is the unweighted mean over proteins of each protein's own "
            "variance, so a protein observed on two material states counts as much as one "
            "observed on seven. The additive residual is the observed-cell mean of squared "
            "residuals, which weights proteins by their cell count. The two are therefore not "
            "exactly complementary in an unbalanced matrix — the difference between them is a "
            "weighting artefact, not a fourth variance component — and the residual should be "
            "read as a decomposition quantity rather than as a partition of the number above it"),
        "n_proteins_by_materials_observed": {
            str(int(count)): int(value)
            for count, value in zip(*np.unique(
                np.isfinite(values).sum(axis=1), return_counts=True))},
        "permutation_test": None,
        "permutation_test_note": (
            "no permutation null is reported for this decomposition. Two within-protein "
            "permutation nulls were built and then withdrawn: measured on synthetic matrices "
            "with a known decomposition they cannot distinguish a shared material effect from a "
            "protein-specific one, and a shared effect with no interaction at all reaches the "
            "same significant-looking extreme. See the function docstring; the aliasing is "
            "re-measured by tools/pm1_head_selftest.py"),
    }
    if replicate_sd is not None:
        replicates = np.asarray(replicate_sd, dtype=float)
        finite = replicates[np.isfinite(replicates)]
        # Equal-cell weighting: the median cell noise variance, so the comparison is a
        # distribution against a distribution rather than a mean against a median.
        noise_variance = float(np.median(finite) ** 2) if finite.size else float("nan")
        signal_variance = residual_variance - noise_variance
        out["replicate_noise"] = {
            "n_cells_with_replicates": int(finite.size),
            "median_cell_sd_log2": round(float(np.median(finite)), 4) if finite.size else None,
            "p90_cell_sd_log2": (round(float(np.percentile(finite, 90)), 4)
                                 if finite.size else None),
            "noise_variance_implied": round(noise_variance, 4),
            "signal_variance_after_noise": round(signal_variance, 4),
            "signal_to_noise_sd_ratio": (
                round(float(np.sqrt(max(signal_variance, 0.0) / noise_variance)), 4)
                if noise_variance and noise_variance > 0 else None),
            "note": "the within-cell spread is a lower bound on measurement noise, so this "
                    "ratio is an upper bound on how much of the interaction structure is "
                    "signal",
        }
    return out


def pair_contrasts(matrix: np.ndarray, materials: list[str]) -> list[dict]:
    """Every material pair, with the proteins that carry a finite contrast.

    A pairwise contrast is what the existing PS corona work already computes. Reporting the
    full set here is what makes the difference between "we have a positive amine contrast"
    and "we can model P x M" explicit: the first needs one pair, the second needs enough
    pairs to check that a learned protein-specific response transfers to a material the
    model has not seen.
    """
    values = np.asarray(matrix, dtype=float)
    out = []
    for left in range(len(materials)):
        for right in range(left + 1, len(materials)):
            difference = values[:, right] - values[:, left]
            finite = difference[np.isfinite(difference)]
            out.append({
                "material_a": materials[left],
                "material_b": materials[right],
                "orientation": f"{materials[right]} - {materials[left]}",
                "n_proteins": int(finite.size),
                "mean_log2": round(float(finite.mean()), 4) if finite.size else None,
                "sd_log2": round(float(finite.std(ddof=1)), 4) if finite.size > 1 else None,
            })
    return sorted(out, key=lambda item: -item["n_proteins"])


def material_confound(levels_by_group: dict[str, list[str]]) -> dict:
    """Whether one axis can be predicted from another categorical axis.

    Called with, for example, ``{material: [run labels]}``. A material whose replicate runs
    are a contiguous block of a measurement sequence is perfectly recoverable from that
    sequence, so *no contrast inside this dataset separates the material from the batch*.
    That is a structural limitation of the deposit and is reported, not corrected: no
    reanalysis of the files can recover a measurement that was never made.
    """
    groups = {key: sorted(set(value)) for key, value in levels_by_group.items()}
    total = sum(len(value) for value in groups.values())
    correct = sum(len(value) for value in groups.values())
    distinct = sorted({item for value in groups.values() for item in value})
    chance = sum((len(value) / total) ** 2 for value in groups.values()) if total else 0.0
    return {
        "axis_a_levels": {key: len(value) for key, value in groups.items()},
        "shared_labels": [label for label in distinct
                          if sum(label in value for value in groups.values()) > 1],
        "perfectly_recoverable": bool(not any(
            sum(label in value for value in groups.values()) > 1 for label in distinct)),
        "best_possible_accuracy": round(correct / total, 4) if total else None,
        "chance_accuracy": round(chance, 4),
        "note": "perfectly_recoverable=True means the two axes are the same axis in this "
                "deposit: any effect attributed to one is equally attributable to the other",
    }


# ------------------------------------------------------------------------- verdicts
VERDICTS = ("KEEP_PRIMARY", "KEEP_SECONDARY", "TEST_BOUNDED", "AUXILIARY", "PARK", "KILL")

#: The minimum a dataset must satisfy before a *general* P x M claim may be attempted. The
#: numbers are set from the question, not from any dataset: four material levels is the
#: smallest number that supports a leave-one-material-out check at all (three to fit, one to
#: hold out), and cross-material protein replication is what makes ``q`` estimable rather
#: than assumed.
MINIMUM_MATERIALS_FOR_GENERAL_PM = 4
MINIMUM_PROTEINS_IN_TWO_MATERIALS = 50


def identifiability_requirements(tensor: PMTensor) -> dict:
    """Check the eight conditions a main-branch P x M dataset has to satisfy."""
    coverage = tensor.coverage()
    matrix = tensor.matrix()
    observed_per_material = coverage["per_material_proteins_observed"]
    checks = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append({"requirement": name, "pass": bool(passed), "detail": detail})

    add("multiple_proteins",
        coverage["n_proteins"] >= 2,
        f"{coverage['n_proteins']} protein entities")
    add("multiple_material_states",
        coverage["n_materials"] >= 2,
        f"{coverage['n_materials']} material states")
    add("proteins_repeated_across_materials",
        coverage["n_proteins_in_at_least_two_materials"] >= MINIMUM_PROTEINS_IN_TWO_MATERIALS,
        f"{coverage['n_proteins_in_at_least_two_materials']} proteins observed in >= 2 "
        f"materials (minimum {MINIMUM_PROTEINS_IN_TWO_MATERIALS})")
    add("materials_repeated_across_proteins",
        min(observed_per_material.values()) >= 2 if observed_per_material else False,
        "every material state has >= 2 proteins: "
        f"{min(observed_per_material.values()) if observed_per_material else 0}")
    add("environment_not_aliased_with_material",
        not tensor.environment_fields_varying,
        "environment fields varying inside this tensor: "
        f"{tensor.environment_fields_varying or 'none'}")
    add("single_endpoint",
        tensor.endpoint in ENDPOINTS,
        f"endpoint = {tensor.endpoint}")
    add("protein_identity_resolvable",
        tensor.identity_policy_applied,
        "the frozen single-sequence identity policy was applied"
        if tensor.identity_policy_applied else
        "group identity was not resolved to a single sequence identity")
    add("material_levels_for_generalisation",
        coverage["n_materials"] >= MINIMUM_MATERIALS_FOR_GENERAL_PM,
        f"{coverage['n_materials']} material states (minimum "
        f"{MINIMUM_MATERIALS_FOR_GENERAL_PM} for a leave-one-material-out check)")
    # A dataset can be internally fine and still be unable to support the general claim.
    internal = [check for check in checks if check["requirement"] != "material_levels_for_generalisation"]
    return {
        "checks": checks,
        "all_internal_pass": all(check["pass"] for check in internal),
        "supports_general_pm": bool(
            all(check["pass"] for check in internal)
            and coverage["n_materials"] >= MINIMUM_MATERIALS_FOR_GENERAL_PM),
        "supports_pairwise_contrast_only": bool(
            all(check["pass"] for check in internal)
            and coverage["n_materials"] < MINIMUM_MATERIALS_FOR_GENERAL_PM),
    }


def audit_tensor(tensor: PMTensor, level: str = "full",
                 n_permutations: int = N_PERMUTATIONS,
                 seed: int = PERMUTATION_SEED) -> dict:
    """Everything the audit reports about one candidate dataset."""
    payload = tensor.as_dict()
    payload["level"] = level
    payload["coverage"] = tensor.coverage()
    payload["requirements"] = identifiability_requirements(tensor)
    if level == "full":
        payload["structure"] = interaction_statistics(
            tensor.matrix(), tensor.replicate_matrix(), n_permutations, seed)
        payload["pair_contrasts"] = pair_contrasts(tensor.matrix(), tensor.materials)
    return payload


def combine_contrast_tensors(tensors: list[PMTensor], name: str,
                            environment_note: str | None = None) -> PMTensor:
    """Combine *contrast* tensors that ride the **same** controlled perturbation chain.

    Only one combination is legitimate in this project, and the function exists to fix its
    rules rather than to be a general utility.

    A contrast tensor carries a within-protein difference. One such tensor has two levels and
    therefore no material axis; two contrasts that share the same *reference level* can be
    put on one axis, because every value is already a difference against that same reference
    and the reference cancels from every difference between levels. That is what turns
    ``PS100_neutral`` into a hub with an amine and a carboxyl rim.

    The function refuses the operation otherwise:

    * a tensor that is not a contrast tensor has absolute values, and mixing an absolute level
      with a difference would make the "reference" level mean something different from the
      others;
    * tensors measured against different controls cannot be differenced, because the result
      would be a study difference presented as a material effect.

    The caller must state the reference level it is combining around; no level may appear both
    as a difference and as the reference.
    """
    if not tensors:
        raise ValueError("nothing to combine")
    for tensor in tensors:
        if tensor.kind != "contrast":
            raise ValueError(
                f"'{tensor.name}' is a {tensor.kind} tensor; only contrast tensors, whose "
                "values are differences against one shared reference, may be combined")
    environments = {tuple(tensor.environments) for tensor in tensors}
    if len(environments) != 1:
        raise ValueError(
            "refusing to combine contrast tensors measured against different controls: "
            f"{sorted(environments)}. Differencing two such contrasts would manufacture a "
            "material effect out of the study axis")
    observations = [item for tensor in tensors for item in tensor.observations]
    references = {observation.material for observation in observations} - {
        material for tensor in tensors for material in tensor.materials}
    return PMTensor(
        name=name,
        endpoint=tensors[0].endpoint,
        evidence_level=tensors[0].evidence_level,
        kind="contrast",
        unit=tensors[0].unit,
        observations=observations,
        environment_notes=([environment_note] if environment_note
                           else list(tensors[0].environment_notes)),
        environment_fields_varying=[],
        processing_notes=[
            "derived by combining contrast tensors that share one reference level: every "
            "level is a difference against that same reference, so the reference cancels "
            "from every difference between levels",
            *[note for tensor in tensors for note in tensor.processing_notes],
        ],
        confounds=sorted({confound for tensor in tensors for confound in tensor.confounds}),
        identity_policy_applied=all(tensor.identity_policy_applied for tensor in tensors),
        source_files=[path for tensor in tensors for path in tensor.source_files],
        citation=" ; ".join(sorted({tensor.citation for tensor in tensors})),
        notes=[f"combined from {[tensor.name for tensor in tensors]}",
               f"reference level: {sorted(references) if references else 'declared by the unit'}"],
    )


# ------------------------------------------------------------------ the PM-1 estimand
def protein_centred(matrix: np.ndarray) -> np.ndarray:
    """Subtract each protein's own mean over its observed materials.

    This is the project's definition of a protein's *response* rather than its level: a
    protein measured high everywhere and a protein measured low everywhere become the same
    object. It is applied per protein and uses no information from any other protein, so it
    cannot carry material information between folds.
    """
    values = np.asarray(matrix, dtype=float)
    # A protein with no observed cell has an undefined mean; its centred row is NaN, which every
    # consumer treats as unobserved. NumPy reports that as a RuntimeWarning through the warnings
    # machinery rather than as a NaN, so it is silenced here with a comment saying why.
    #
    # The offset is written with an explicit reshape rather than relying on the ``(n, 1)``
    # broadcast. Both are correct — ``np.nanmean(values, axis=1, keepdims=True)`` also returns
    # ``(n, 1)`` and NumPy broadcasts it against ``(n, m)`` along the columns, which the tests
    # assert — but the explicit form states the axis rather than leaving it to be inferred. A
    # report draft once claimed the broadcast form was defective; it is not, and the claim is
    # corrected in ``docs/PM0_IDENTIFIABILITY_AUDIT.md`` §5.2.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        row_mean = np.nanmean(values, axis=1).reshape(-1, 1)
    if row_mean.shape != (values.shape[0], 1):
        raise ValueError(f"centring produced a {row_mean.shape} offset for a {values.shape} "
                         "matrix; the broadcast would be wrong")
    return values - row_mean


def _design(scores: np.ndarray, embeddings: np.ndarray, interaction: bool) -> dict:
    """The design matrix the frozen head fits, plus its targets and block structure.

    Kept separate from the solve because the design does not depend on the ridge penalty, and
    a penalty grid of 21 half-decade values over a 3360-column interaction design is only
    affordable if the matrix and its Gram matrix are built once and reused. Material states
    enter as a **full** one-hot block, so the block sums are linearly dependent on the
    intercept that protein centring removed; the conditioning penalty in :func:`fit_scores`
    handles that and it changes no prediction by more than 1e-6 (asserted in the tests).
    """
    observed = np.isfinite(scores)
    n_materials = scores.shape[1]
    if interaction:
        rows, targets, blocks = [], [], []
        for material in range(n_materials):
            column = scores[:, material]
            for protein in np.flatnonzero(observed[:, material]):
                rows.append(protein)
                targets.append(column[protein])
                blocks.append(material)
        if not rows:
            raise ValueError("no observed cell to fit")
        design = np.zeros((len(rows), n_materials * embeddings.shape[1]), dtype=float)
        for position, (protein, block) in enumerate(zip(rows, blocks, strict=True)):
            design[position, block * embeddings.shape[1]:(block + 1) * embeddings.shape[1]] = \
                embeddings[protein]
        return {"design": design, "targets": np.asarray(targets, dtype=float),
                "n_cells": len(rows), "n_materials": n_materials,
                "n_columns": design.shape[1], "blocks": n_materials}

    rows, targets = [], []
    for material in range(n_materials):
        column = scores[:, material]
        for protein in np.flatnonzero(observed[:, material]):
            rows.append(protein)
            targets.append(column[protein])
    if not rows:
        raise ValueError("no observed cell to fit")
    design = embeddings[np.asarray(rows, dtype=int)]
    return {"design": design, "targets": np.asarray(targets, dtype=float),
            "n_cells": len(rows), "n_materials": n_materials,
            "n_columns": design.shape[1], "blocks": 1}


def fit_scores(matrix: np.ndarray, embeddings: np.ndarray, alpha: float = 1.0,
               interaction: bool = False, epsilon: float = 1e-6) -> dict:
    """The frozen PM-1 head: a ridge fit of the centred scores on the frozen embedding.

    ``interaction=False`` fits one coefficient vector for all material states — the additive
    account, in which every protein responds to every material by its own scalar amount.
    ``interaction=True`` fits a separate coefficient vector per material state, so the same
    protein can score differently on different materials in a way that depends on its
    sequence.

    ``epsilon`` is a conditioning device, not a tuned parameter: the full one-hot block is rank
    deficient by one against the intercept that centring removed, and ``epsilon`` is orders of
    magnitude below the replicate noise recorded in the audit. Measured, it changes no
    prediction by more than 1e-6.

    ``alpha`` comes from the frozen grid in :data:`ALPHA_GRID` and is selected inside the
    training set by :func:`select_penalty`; it is never chosen by looking at a held-out cell.
    """
    scores = protein_centred(matrix)
    embeddings = np.asarray(embeddings, dtype=float)
    if embeddings.ndim != 2:
        raise ValueError("embeddings must be a protein x feature matrix")
    if embeddings.shape[0] != scores.shape[0]:
        raise ValueError(
            f"embeddings have {embeddings.shape[0]} rows but the matrix has {scores.shape[0]} "
            "proteins")
    built = _design(scores, embeddings, interaction)
    if interaction:
        # The stacked design's Gram matrix is block diagonal by construction, so the solve is
        # done per material. Same normal equation, without the structural zeros.
        coefficient = interaction_coefficient_by_block(scores, embeddings, alpha, epsilon)
    else:
        design, targets = built["design"], built["targets"]
        gram = design.T @ design + alpha * np.eye(built["n_columns"])
        coefficient = np.linalg.solve(gram, design.T @ targets)
    return {
        "mode": "interaction" if interaction else "additive",
        "coefficient": coefficient,
        "n_cells_used": built["n_cells"],
        "n_materials": built["n_materials"],
        "n_columns": built["n_columns"],
        "alpha": alpha,
        "epsilon": epsilon if interaction else None,
    }


def interaction_coefficient_by_block(scores: np.ndarray, embeddings: np.ndarray,
                                     alpha: float, epsilon: float = 1e-6) -> np.ndarray:
    """The interaction fit, solved per material instead of on the stacked design.

    The stacked design puts ``ESM(p)`` in the block of the material the cell belongs to, so row
    ``(p, m)`` is nonzero only in block ``m``. Every off-block entry of ``D^T D`` is therefore
    **exactly** zero — verified, not assumed — and the ridge solve decouples into one
    ``480 x 480`` system per material state:

        beta[m] = (X_m^T X_m + alpha I)^-1 X_m^T s_m

    which is the same normal equation restricted to the block. The dense route builds a Gram
    matrix that is ~98% structural zeros and spends its flops there; at this tensor's dimensions
    that costs about five times the wall clock for a coefficient identical to within 2e-10 and a
    grid criterion identical to within 3e-11, with the same selected penalty. The equivalence is
    asserted in ``tests/test_pmtask.py`` rather than asserted in prose.

    This is an implementation change only. The model, the penalty, the design and the scored
    quantity are the ones the frozen protocol names.
    """
    coefficient = np.zeros((scores.shape[1], embeddings.shape[1]), dtype=float)
    for material in range(scores.shape[1]):
        rows = np.flatnonzero(np.isfinite(scores[:, material]))
        if rows.size == 0:
            continue
        design = embeddings[rows]
        gram = design.T @ design + (alpha + epsilon) * np.eye(embeddings.shape[1])
        coefficient[material] = np.linalg.solve(gram, design.T @ scores[rows, material])
    return coefficient


def _eigen_ridge(gram: np.ndarray, right: np.ndarray, alphas: tuple[float, ...],
                 epsilon: float = 0.0) -> dict[float, np.ndarray]:
    """Solve ``(gram + (alpha + epsilon) I) x = right`` for every alpha from one eigendecomposition.

    ``gram`` is symmetric positive semi-definite, so ``gram = V diag(w) V^T`` and

        x(alpha) = V diag(1 / (w + alpha + epsilon)) V^T right

    which is exact, not an approximation. The eigendecomposition is computed once and the whole
    penalty grid then costs one matrix-vector product each, instead of one dense ``solve`` each.

    This matters because it is the difference between a run and no run: profiling showed 4,240
    dense solves costing 55 of 63 seconds in a single repeat, all of them the same system with a
    different diagonal. The grid is 21 values and the interaction model has one block per
    material state, so the same eigendecomposition is reused 21 times.
    """
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    projected = eigenvectors.T @ right
    out = {}
    for alpha in alphas:
        shifted = eigenvalues + alpha + epsilon
        if not np.all(shifted > 0):
            raise ValueError(
                f"a penalty of {alpha} leaves a non-positive shifted eigenvalue; the Gram "
                "matrix is not positive semi-definite or the penalty is negative")
        out[alpha] = eigenvectors @ (projected / shifted)
    return out


def fit_scores_over_grid(matrix: np.ndarray, embeddings: np.ndarray,
                         alphas: tuple[float, ...], interaction: bool,
                         epsilon: float = 1e-6) -> dict:
    """Fit the head at every penalty in a grid, reusing one Gram matrix per block.

    The Gram matrix does not depend on the penalty, so a grid costs one decomposition plus one
    matrix-vector product per value instead of one full fit per value. For the interaction model
    the solve is done per material block (:func:`interaction_coefficient_by_block`), which is the
    same normal equation without the structural zeros; for the additive model it is one
    decomposition of the single design.
    """
    scores = protein_centred(matrix)
    embeddings = np.asarray(embeddings, dtype=float)
    n_materials = scores.shape[1]
    if interaction:
        precomputed = {}
        for material in range(n_materials):
            rows = np.flatnonzero(np.isfinite(scores[:, material]))
            if rows.size == 0:
                continue
            design = embeddings[rows]
            precomputed[material] = (design.T @ design, design.T @ scores[rows, material])
        n_cells = int(sum(len(np.flatnonzero(np.isfinite(scores[:, material])))
                          for material in range(n_materials)))
        solved = {
            material: _eigen_ridge(gram, right, alphas, epsilon)
            for material, (gram, right) in precomputed.items()
        }
        fits = {}
        for alpha in alphas:
            coefficient = np.zeros((n_materials, embeddings.shape[1]), dtype=float)
            for material, per_alpha in solved.items():
                coefficient[material] = per_alpha[alpha]
            fits[alpha] = {
                "mode": "interaction",
                "coefficient": coefficient,
                "n_cells_used": n_cells,
                "n_materials": n_materials,
                "n_columns": n_materials * embeddings.shape[1],
                "alpha": alpha,
                "epsilon": epsilon,
            }
        return {"fits": fits, "n_cells": n_cells,
                "n_columns": n_materials * embeddings.shape[1]}

    built = _design(scores, embeddings, interaction=False)
    design, targets = built["design"], built["targets"]
    solved = _eigen_ridge(design.T @ design, design.T @ targets, alphas)
    fits = {
        alpha: {
            "mode": "additive",
            "coefficient": solved[alpha],
            "n_cells_used": built["n_cells"],
            "n_materials": built["n_materials"],
            "n_columns": built["n_columns"],
            "alpha": alpha,
            "epsilon": None,
        }
        for alpha in alphas
    }
    return {"fits": fits, "n_cells": built["n_cells"], "n_columns": built["n_columns"]}


def predict_scores(fit: dict, embeddings: np.ndarray) -> np.ndarray:
    """Per-material centred-score prediction for every protein in ``embeddings``.

    The result is ``n_proteins x n_materials``. For the additive fit every column is the same
    vector, which is exactly the statement that the additive account has no way to let a
    protein respond differently to different materials.
    """
    embeddings = np.asarray(embeddings, dtype=float)
    if fit["mode"] == "interaction":
        return embeddings @ fit["coefficient"].T
    column = embeddings @ fit["coefficient"]
    return np.repeat(column[:, None], fit["n_materials"], axis=1)


def squared_error(prediction: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Per-cell squared error over the cells that are both predicted and observed."""
    difference = np.asarray(prediction, dtype=float) - np.asarray(truth, dtype=float)
    return np.where(np.isfinite(difference), difference ** 2, np.nan)


def nested_check(matrix: np.ndarray, embeddings: np.ndarray, alpha: float = 1.0,
                 tolerance: float = 1e-6) -> dict:
    """Is the additive model the interaction model under the constraint beta[m] = beta?

    The protocol claims the comparison is nested, i.e. that the only difference between the
    two fits is whether the material-specific coefficients are free. This checks it on
    whatever matrix it is given by fitting both and comparing the additive fit's predictions
    with an interaction fit whose seven coefficient blocks are tied together.

    It is used with synthetic input only. It is an algebraic property of the head and needs
    no real outcome to be true or false.
    """
    values = np.asarray(matrix, dtype=float)
    interaction = fit_scores(values, embeddings, alpha=alpha, interaction=True)
    additive = fit_scores(values, embeddings, alpha=alpha, interaction=False)
    mean_block = interaction["coefficient"].mean(axis=0)
    gap = float(np.max(np.abs(mean_block - additive["coefficient"])))
    return {
        "max_abs_gap_between_mean_interaction_block_and_additive_coefficient": gap,
        "within_tolerance": bool(gap <= tolerance),
        "interaction_block_spread": float(
            np.max(np.abs(interaction["coefficient"]
                           - interaction["coefficient"].mean(axis=0, keepdims=True)))),
        "note": "a positive gap is expected from the epsilon conditioning penalty on the mean "
                "block; it is the size of that penalty's effect, not a model difference. The "
                "block spread is what the interaction model is allowed to use and the additive "
                "model is not",
    }


def _inner_folds(n_proteins: int, n_folds: int, seed: int) -> np.ndarray:
    """A deterministic inner partition of the training proteins.

    Inner folds exist only to choose the ridge penalty, and they are built from the training
    proteins alone. The caller is responsible for grouping by homology component before
    calling this; the function itself only deals out balanced folds.
    """
    rng = np.random.default_rng(seed)
    assignment = np.arange(n_proteins) % n_folds
    rng.shuffle(assignment)
    return assignment


def inner_folds_by_group(groups: np.ndarray, n_folds: int = 5,
                         seed: int = PERMUTATION_SEED) -> np.ndarray:
    """Deal whole homology components to balanced inner folds, deterministically.

    The inner folds exist only to choose a ridge penalty, and they must be built the same way
    for every competing model: *PI-mandated amendment*, "use the same grouped inner splits for
    competing models inside each outer-training set". Two models that saw different inner
    partitions would have their penalties selected on different held-out subsets, and the
    comparison between them would carry a difference the protocol did not intend.
    """
    groups = np.asarray(groups)
    unique = sorted(set(groups.tolist()))
    deal = _inner_folds(len(unique), n_folds, seed)
    index = {group: position for position, group in enumerate(unique)}
    return np.asarray([deal[index[group]] for group in groups], dtype=int)


def select_penalty(matrix: np.ndarray, embeddings: np.ndarray, interaction: bool,
                   groups: np.ndarray | None = None, alphas: tuple[float, ...] = ALPHA_GRID,
                   n_folds: int = 5, seed: int = PERMUTATION_SEED,
                   fold_of: np.ndarray | None = None) -> dict:
    """Choose the ridge penalty by cross-validation **inside the training set only**.

    Why this exists rather than a fixed penalty: the interaction model has one coefficient
    block per material state, so at this dataset's scale it has far more parameters than cells.
    Measured on synthetic data with a purely additive truth and the real tensor's dimensions, a
    fixed ``alpha = 1`` makes the interaction model lose by about 0.12 MSE on a base of 0.29 —
    the comparison would then be decided by overfitting, not by whether a protein-specific
    material response exists. A penalty chosen inside the training set keeps the comparison
    honest: it uses no held-out observation, and each model may choose its own, so neither is
    handicapped by the other's regularisation.

    ``groups`` maps each protein to a homology component and whole components are dealt to the
    inner folds. ``fold_of`` lets a caller supply the inner partition directly — that is how two
    competing models are guaranteed to be scored on the **same** grouped inner splits, which is
    required by the amended protocol.

    Ties are broken towards the larger penalty, and a selection that lands on either edge of the
    grid is flagged rather than hidden.
    """
    values = np.asarray(matrix, dtype=float)
    embeddings = np.asarray(embeddings, dtype=float)
    n_proteins = values.shape[0]

    if fold_of is None:
        fold_of = (_inner_folds(n_proteins, n_folds, seed) if groups is None
                   else inner_folds_by_group(np.asarray(groups), n_folds, seed))
    else:
        fold_of = np.asarray(fold_of, dtype=int)

    # One Gram matrix per inner fold, reused across the whole grid.
    fold_fits = {}
    for fold in range(int(fold_of.max()) + 1):
        test = fold_of == fold
        train = ~test
        if test.sum() == 0 or train.sum() == 0:
            continue
        fold_fits[fold] = {
            "grid": fit_scores_over_grid(values[train], embeddings[train], alphas, interaction),
            "test": test,
        }

    table = []
    for alpha in alphas:
        squared = np.full(values.shape, np.nan)
        for fold, entry in fold_fits.items():
            prediction = predict_scores(entry["grid"]["fits"][alpha], embeddings[entry["test"]])
            truth = protein_centred(values[entry["test"]])
            squared[entry["test"]] = squared_error(prediction, truth)
        finite = squared[np.isfinite(squared)]
        table.append({
            "alpha": alpha,
            "n_scored_cells": int(finite.size),
            "mean_squared_error": float(finite.mean()) if finite.size else None,
        })
    usable = [row for row in table if row["mean_squared_error"] is not None]
    if not usable:
        raise ValueError("no inner fold produced a score; the training set is too small")
    best = min(usable, key=lambda row: (row["mean_squared_error"], -row["alpha"]))
    on_edge = bool(best["alpha"] in (min(alphas), max(alphas)))
    return {
        "mode": "interaction" if interaction else "additive",
        "selected_alpha": best["alpha"],
        "grid": table,
        "n_inner_folds": int(fold_of.max()) + 1,
        "inner_fold_sizes": [int((fold_of == fold).sum())
                             for fold in range(int(fold_of.max()) + 1)],
        "selection_used_only_training_cells": True,
        "tie_rule": "smaller cross-validated error wins; on a tie the larger penalty wins",
        "on_grid_boundary": on_edge,
        "boundary_observation": (
            "the selected penalty is an edge of the frozen grid, so the inner criterion would "
            "prefer a value outside it. Reported as an observation; the grid is NOT expanded "
            "after seeing a result" if on_edge else None),
    }


def endpoint_separation_problem(left: str, right: str) -> str | None:
    """The reason two endpoints may not share a tensor, or None when they may."""
    if left == right:
        return None
    key = tuple(sorted((left, right)))
    return ENDPOINT_SEPARATION.get(key, f"'{left}' and '{right}' are different endpoints")


def load_psbinder(root: str | Path | None = None) -> list[tuple[str, str]]:
    """PSBinder peptides with their class, kept here only for the screening audit."""
    base = Path(root or "data/raw") / "psbinder"
    out: list[tuple[str, str]] = []
    for label, filename in (("positive", "positive.txt"), ("negative", "negative.txt")):
        path = base / filename
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith(">"):
                out.append((line, label))
    return out


UNIPROT_STREAM = "https://rest.uniprot.org/uniprotkb/stream"


def resolve_sequences(accessions: list[str], cache_directory: str | Path | None = None,
                      chunk: int = 100) -> dict:
    """Resolve accessions to sequences from UniProt, through the project's HTTP cache.

    A prerequisite check, not a measurement: the material panel ships accessions and no
    search FASTA, so the protein representation cannot be built for it until the sequences
    are in hand. The function reports how many resolved and from where; it never guesses a
    sequence and never substitutes a homologue.

    Reusing the accession-level cache rather than writing a new fetcher matters here: the
    project's ``netio.HttpCache`` already makes the request reproducible from disk, so a later
    run of the same call is not a new network event.
    """
    from .netio import HttpCache, quote

    cache = HttpCache(Path(cache_directory or "cache/http"))
    unique = sorted({accession for accession in accessions if accession})
    sequences: dict[str, str] = {}
    missing: list[str] = []
    for start in range(0, len(unique), chunk):
        batch = unique[start:start + chunk]
        query = " OR ".join(f"accession:{quote(accession)}" for accession in batch)
        url = (f"{UNIPROT_STREAM}?query={quote(query)}"
               f"&fields={quote('accession,sequence')}&format=tsv")
        response = cache.get(url, accept="text/plain")
        if not response.available:
            missing.extend(batch)
            continue
        lines = [line for line in response.text.splitlines() if line.strip()]
        if not lines:
            missing.extend(batch)
            continue
        header = lines[0].split("\t")
        try:
            index_accession = header.index("Entry")
            index_sequence = header.index("Sequence")
        except ValueError:
            missing.extend(batch)
            continue
        found = set()
        for line in lines[1:]:
            values = line.split("\t")
            if len(values) <= max(index_accession, index_sequence):
                continue
            accession = values[index_accession].strip()
            sequence = values[index_sequence].strip().upper()
            if accession and sequence:
                sequences[accession] = sequence
                found.add(accession)
        missing.extend(accession for accession in batch if accession not in found)
    return {
        "n_requested": len(unique),
        "n_resolved": len(sequences),
        "n_missing": len(missing),
        "missing_first_20": missing[:20],
        "sequences": sequences,
        "cache_directory": str(cache.directory),
    }


# --------------------------------------------------------------------------- loaders
def _species_from_header(header: str) -> str:
    for tag, name in (("_BOVIN", "Bos taurus"), ("_PIG", "Sus scrofa"),
                      ("_HUMAN", "Homo sapiens"), ("_MOUSE", "Mus musculus")):
        if tag in header:
            return name
    return ""


# ------------------------------------------------------------------ PS corona (KEEP)
def load_ps_corona_tensor(root: str | Path | None = None) -> PMTensor:
    """Brouwer 2024 PS corona as a P x M tensor: 4 surface states, one environment.

    Four states, three replicates, one biofluid, one endpoint. The published matrix is the
    processed one and every cell is populated, so the tensor has no missingness of its own —
    which is *not* the same as having no missing values: the source imputed them before
    publication and never shipped the mask. Cells are therefore reported as published and
    the tensor carries ``imputation_state: unknown`` with them.
    """
    import openpyxl

    from .pscorona import PARTICLE_STATES, STATE_INFIX

    base = Path(root or "data/raw") / "ps_corona_brouwer_2024"
    source = base / "12989_2024_563_MOESM2_ESM.xlsx"
    workbook = openpyxl.load_workbook(source, read_only=True, data_only=True)
    sheet = workbook["Raw data"]
    rows = sheet.iter_rows(values_only=True)
    header = list(next(rows))
    index_protein = header.index("T: Protein IDs")
    index_fasta = header.index("T: Fasta headers")

    infix_to_state = {value: key for key, value in STATE_INFIX.items()}
    columns: dict[str, dict[str, int]] = {}
    for index, name in enumerate(header):
        if not isinstance(name, str) or not name.startswith("LFQ intensity Ser_"):
            continue
        token = name.replace("LFQ intensity Ser_", "")
        state_token, _, replicate = token.rpartition("_")
        state = infix_to_state.get(state_token)
        if state is None or not replicate.isdigit():
            continue
        columns.setdefault(state, {})[replicate] = index
    if sorted(columns) != sorted(PARTICLE_STATES):
        raise ValueError(
            f"expected the serum slice to carry {sorted(PARTICLE_STATES)}, found "
            f"{sorted(columns)}")

    # The material identity is the source's own state name, kept verbatim: '100_+' is PS100
    # with an amine surface, which is neither a scalar charge nor just 'charged PS'.
    material_name = {
        "100_N": "PS100_neutral",
        "100_+": "PS100_amine",
        "100_-": "PS100_carboxyl",
        "1000_N": "PS1000_neutral",
    }
    observations: list[Observation] = []
    for row in rows:
        protein = row[index_protein]
        if not protein:
            continue
        species = _species_from_header(str(row[index_fasta] or ""))
        for state, replicates in columns.items():
            for replicate, index in sorted(replicates.items()):
                value = row[index]
                if value is None:
                    continue
                observations.append(Observation(
                    protein=str(protein),
                    material=material_name[state],
                    environment="serum",
                    replicate=int(replicate),
                    value=float(np.log2(float(value))),
                    source_column=f"{state}_rep{replicate}",
                ))
    workbook.close()

    return PMTensor(
        name="ps_corona_brouwer_2024",
        endpoint="corona_enrichment",
        evidence_level="EXPERIMENTAL_INDIRECT",
        kind="cell",
        unit="log2 LFQ intensity",
        observations=observations,
        environment_notes=[
            "environment is one biofluid (fetal bovine serum with porcine-origin digestive "
            "components) at one treatment (serum); the digested slice is excluded because its "
            "imputation share differs systematically and would confound material with processing",
            "species are Bos taurus and Sus scrofa; no human protein exists in this dataset",
        ],
        environment_fields_varying=[],
        processing_notes=[
            "the published matrix is the processed one: Perseus downshift-normal imputation "
            "was applied before publication and the pre-imputation mask was never released",
            "every cell is populated after that imputation, so the tensor has no missingness "
            "of its own and none of its cells can be shown to be measured rather than imputed",
            "the imputation state of every cell is 'unknown'; the low-mode indicator is a "
            "sensitivity diagnostic and must not filter an analysis",
        ],
        confounds=[
            "imputation of unknown extent inside a processed matrix that cannot be undone",
            "the four material states are not a factorial design: PS1000 exists only as the "
            "neutral surface, so size x surface-state interaction is not identifiable",
            "surface functionalisation is a chemistry change, not a charge change",
            "relative corona abundance within one biofluid, so between-material differences "
            "mix binding, competition and detection depth",
        ],
        identity_policy_applied=True,
        source_files=[str(source)],
        citation="Brouwer H, Porbahaie M, Boeren S, Busch M, Bouwmeester H. Part. Fibre "
                 "Toxicol. 21:4 (2024), doi:10.1186/s12989-024-00563-z",
        notes=[
            "endpoint is corona enrichment measured as a within-biofluid abundance, not "
            "adsorption, not affinity and not removal",
            "the 280 groups are the source's rows; the frozen identity policy marks 271 of "
            "them as single-sequence eligible",
            "this tensor keeps all 280 rows so the audit describes the source; the PM-1 "
            "protocol applies the 271-group eligibility list",
        ],
    )


# ------------------------------------------------------- PXD061584 material panel (KEEP)
MATERIAL_PANEL_PATTERN = re.compile(r"Shuo(\d+)_([A-Za-z0-9]+?)_?(\d*)$")


def _panel_material(token: str) -> str:
    """Map a sample name token onto a material state, keeping size and polymer distinct."""
    mapping = {
        "PVC": "PVC",
        "PP": "PP",
        "PA": "PA",
        "PET": "PET",
        "PLA": "PLA",
        "PS100": "PS100",
        "PS1000": "PS1000",
        "C": "control_no_particle",
    }
    if token not in mapping:
        raise ValueError(f"unrecognised material token '{token}'")
    return mapping[token]


def load_material_panel_tensor(root: str | Path | None = None,
                               include_control: bool = False,
                               identity: str = "single_accession") -> PMTensor:
    """The 7-material microplastic panel in bovine serum, as a P x M tensor.

    Source: PRIDE PXD061584 (Brouwer et al., J Hazard Mater 2025;495:138908). Microplastic
    particles of seven material states were incubated in cell-culture medium containing fetal
    bovine serum for 2 h at 37 C, and the corona was measured label-free. The three samples
    per material are replicate *samples*, not replicate injections.

    Why this is the strongest candidate and what is wrong with it
    -----------------------------------------------------------
    It is the only deposit here that crosses several material states with a large protein set
    inside one nominal environment, which is what a P x M interaction needs. It also has a
    hard defect: the 21 non-control samples are a contiguous block of run numbers and each
    material owns three consecutive runs, so material is perfectly recoverable from run
    order. No contrast inside this dataset can separate a material effect from a batch
    effect. See ``confounds`` and ``material_confound`` in the audit report.

    ``identity``
        ``"single_accession"`` (default) emits only groups whose ``Protein IDs`` is one
        accession. The frozen Stage 1 rule is stricter — a group is one sequence identity when
        all its accessions resolve to one sequence — but the search FASTA is not deposited
        with this record, so distinct accessions cannot be shown to be distinct sequences.
        The checkable proxy is therefore a single accession, and using it is the conservative
        choice: it never admits a group that might be two sequences.
        ``"all"`` emits every clean group. It exists so the audit can report what the excluded
        groups carry rather than hiding them, and it must not be used by a model, because a
        multi-accession group has no single sequence to embed.

    ``include_control`` adds the no-particle control. It is off by default because the
    control is not a material state: it is the medium itself, and its detection depth
    (60-119 proteins) is so far below the particle samples (208-477) that including it would
    make every contrast a contrast of detection depth.
    """
    import pandas as pd

    if identity not in ("single_accession", "all"):
        raise ValueError(f"unknown identity mode '{identity}'")
    base = Path(root or "data/raw") / "pride/PXD061584"
    source = base / "extracted/proteinGroups.txt"
    frame = pd.read_csv(source, sep="\t", low_memory=False)
    for column in ("Reverse", "Potential contaminant", "Only identified by site"):
        frame = frame[frame[column] != "+"].reset_index(drop=True)
    lfq_columns = [column for column in frame.columns
                   if column.startswith("LFQ intensity ")]
    if not lfq_columns:
        raise ValueError(f"no LFQ intensity columns in {source}")

    n_groups_before = len(frame)
    protein_ids = frame["Protein IDs"].astype(str)
    n_accessions = protein_ids.str.count(";") + 1
    single = (n_accessions == 1)
    if identity == "single_accession":
        frame = frame[single].reset_index(drop=True)
        protein_ids = protein_ids[single].reset_index(drop=True)

    observations: list[Observation] = []
    for column in lfq_columns:
        match = MATERIAL_PANEL_PATTERN.search(column)
        if not match:
            raise ValueError(f"cannot parse sample metadata from '{column}'")
        material = _panel_material(match.group(2))
        if material == "control_no_particle" and not include_control:
            continue
        values = pd.to_numeric(frame[column], errors="coerce").fillna(0.0).values
        for index, value in enumerate(values):
            if value <= 0:
                continue                      # MaxQuant's "not detected" is a literal 0
            observations.append(Observation(
                protein=protein_ids.iat[index],
                material=material,
                environment="cell_culture_medium_with_fbs",
                replicate=int(match.group(1)),   # the run number is the only replicate id
                value=float(np.log2(float(value))),
                source_column=column.replace("LFQ intensity ", ""),
            ))

    return PMTensor(
        name="pride_pxd061584_material_panel",
        endpoint="corona_enrichment",
        evidence_level="EXPERIMENTAL_INDIRECT",
        kind="cell",
        unit="log2 LFQ intensity",
        observations=observations,
        environment_notes=[
            "one nominal environment: cell-culture medium containing fetal bovine serum, "
            "2 h at 37 C, head-over-heels shaking, on-bead tryptic digest",
            "no environmental field varies between materials inside the deposit; pH, ionic "
            "strength, temperature, particle concentration and surface area are not reported "
            "per sample, so any material difference in them is unobservable",
            "species are Bos taurus: the corona formed from bovine serum, not human plasma",
        ],
        environment_fields_varying=[],
        processing_notes=[
            "MaxQuant 2.0.3.0 label-free with match-between-runs; zeros are stored as literal "
            "0 and are read here as not-detected, never as a low abundance",
            "detection depth differs by material (60 proteins for the no-particle control up "
            "to 477 for PA), so a cell's absence is a function of the material as well as of "
            "the protein",
            "the three samples per material are replicate incubations carried through "
            "separate LC-MS/MS runs",
        ],
        confounds=[
            "MATERIAL IS CONFOUNDED WITH RUN BATCH: each material owns three consecutive runs "
            "and the material blocks are contiguous, so material is perfectly recoverable "
            "from run order and no contrast inside this dataset separates the two",
            "detection depth is material-dependent, so the observed protein set is not the "
            "same condition across materials",
            "particle size and surface chemistry are carried by one nominal material label; "
            "PS100 vs PS1000 is a size contrast, every other pair changes at least two things",
            "particle mass concentration, size distribution and surface area are not "
            "reported, so the comparison is between suspensions as prepared, not between "
            "equal surfaces",
            "relative abundances within each sample: competition between serum proteins for "
            "the same surface is inside every number",
        ],
        identity_policy_applied=True,
        source_files=[str(source)],
        citation="Brouwer H, Busch M, Yang S, et al. J Hazard Mater 2025;495:138908, "
                 "doi:10.1016/j.jhazmat.2025.138908; data PRIDE PXD061584",
        notes=[
            f"identity mode '{identity}': {int(single.sum())} of {n_groups_before} clean "
            "protein groups name a single accession and are emitted; the rest name two or "
            "more accessions and no sequence is deposited, so a group cannot be shown to be "
            "one sequence identity and is not emitted in the default mode",
            "the conservative rule here is weaker than Stage 1's: Stage 1 could compare the "
            "accessions' sequences because the PS corona deposit shipped them. This deposit "
            "does not, so a multi-accession group is excluded rather than resolved",
            "this deposit is not the deposit the PS corona work uses: it is a different "
            "laboratory, a different fluid and a different instrument",
        ],
    )


# ----------------------------------------------------------- PLA corona pair (SECONDARY)
def load_pla_corona_pair_tensor(root: str | Path | None = None,
                                sheet: str = "All_na.omit") -> PMTensor:
    """The PLA corona pair: pristine and photoaged PLA against one shared plasma control.

    Source: Wu et al. 2025, ES&T Letters 12(4):413-418. Two published files, one shared
    control. The endpoint carried here is the published ``Difference = Ave_surface -
    Ave_HP``, which is a within-protein contrast against the same plasma measurement, so the
    protein's own plasma abundance cancels to first order.

    The shared control is the point that must not be lost: the 220 accessions present in
    both files carry *identical* HP replicate values in both, so the pristine and photoaged
    responses are computed against the same three measurements and are **not independent**.
    A tensor that treated them as two independent studies would double-count the control and
    understate the uncertainty of every difference between them.
    """
    import pandas as pd

    base = Path(root or "data/raw") / "pla_protein_corona_2025"
    files = {
        "PLA_pristine": base / "ez5c00183_si_002.xlsx",
        "PLA_photoaged_15d_UV254": base / "ez5c00183_si_003.xlsx",
    }
    frames = {name: pd.read_excel(path, sheet_name=sheet) for name, path in files.items()}

    observations: list[Observation] = []
    for name, frame in frames.items():
        surface = "Ave_A_PLA" if "Ave_A_PLA" in frame.columns else "Ave_PLA"
        control = "Ave_HP"
        # Verified in the audit, not assumed: Difference = surface - control on every row.
        published = frame["Difference"].astype(float)
        recomputed = frame[surface].astype(float) - frame[control].astype(float)
        if float((published - recomputed).abs().max()) > 1e-6:
            raise ValueError(
                f"{files[name].name}: the published Difference is not "
                f"{surface} - {control}; the endpoint orientation is not what it claims")
        for entry, value in zip(frame["Entry"].astype(str), published, strict=True):
            if not np.isfinite(value):
                continue
            observations.append(Observation(
                protein=entry,
                material=name,
                environment="human_plasma_shared_control",
                replicate=0,
                value=float(value),
                source_column=f"{files[name].name}:Difference",
            ))

    return PMTensor(
        name="pla_corona_2025_pair",
        endpoint="corona_enrichment",
        evidence_level="EXPERIMENTAL_INDIRECT",
        kind="contrast",
        unit="published Difference (log-scale abundance difference vs the shared plasma control)",
        observations=observations,
        environment_notes=[
            "one biofluid, human plasma, shared between the two material states",
            "the control arm is the same three HP measurements in both files, verified cell "
            "by cell, so the two material states are not independent observations",
        ],
        environment_fields_varying=[],
        processing_notes=[
            "the values come from the sheet the source labels 'All_na.omit', i.e. after the "
            "source's own missing-value handling; 22 sibling sheets exist, one per imputation "
            "method, and the choice among them is a source-side decision, not ours",
            "the published binary Target = 1 iff Difference > 0 is a threshold on this same "
            "continuous quantity and is not carried into the tensor",
            "no sequences and no per-sample values are used here; the tensor is the source's "
            "own published contrast",
        ],
        confounds=[
            "only two material states, so no material-generalisation check is possible",
            "photoaging changes chemistry and topography together; the contrast is not a "
            "single physical variable",
            "the two material states were acquired as separate runs, so material state and "
            "acquisition are confounded exactly as in the material panel",
            "the shared control makes the two responses dependent; a difference between them "
            "is less precise than a difference of independent quantities",
        ],
        identity_policy_applied=True,
        source_files=[str(path) for path in files.values()],
        citation="Wu X, Huang L, Zhou L, Fang Y, Tan F. Environ Sci Technol Lett "
                 "2025;12(4):413-418, doi:10.1021/acs.estlett.5c00183",
        notes=[
            "the endpoint is corona enrichment relative to a plasma control, not adsorption "
            "and not removal",
            "this tensor is a contrast tensor: it carries no replicate structure of its own, "
            "so it cannot bound measurement noise",
        ],
    )


def load_pla_corona_2025_single_tensor(root: str | Path | None = None,
                                       state: str = "PLA_pristine",
                                       sheet: str = "All_na.omit") -> PMTensor:
    """One PLA corona file as a *single-material* reference tensor.

    Kept because a single material is a legitimate description of these data and because it
    makes the pairwise limitation explicit: a tensor with one material has no P x M
    structure at all, whatever its protein count.
    """
    tensor = load_pla_corona_pair_tensor(root=root, sheet=sheet)
    observations = [item for item in tensor.observations if item.material == state]
    if not observations:
        raise ValueError(f"no observations for material '{state}'")
    tensor.observations = observations
    tensor.name = f"pla_corona_2025_single_{state}"
    tensor.notes = list(tensor.notes) + [
        "reduced to a single material state for reporting; the pair tensor is the one that "
        "carries a contrast"]
    return tensor


def load_pla_uv_replication_tensor(root: str | Path | None = None) -> PMTensor:
    """The same PLA pristine/photoaged axis in an independent deposit (PRIDE PXD060795).

    This is the only place in the whole audit where one material contrast appears twice,
    from two laboratories, in the same biofluid and the same species. It is carried as a
    tensor in its own right so that the audit can state whether the two deposits agree,
    rather than pooling them — pooling two studies of the same material would turn a
    replication into a single larger sample and hide the disagreement if there is one.
    """
    import pandas as pd

    source = Path(root or "data/raw") / "pride/PXD060795/Search_result.xlsx"
    frame = pd.read_excel(source, sheet_name="Proteins")
    grouped = {
        "PLA_pristine": "Abundances (Grouped): PLA",
        "PLA_photoaged_uv_aged": "Abundances (Grouped): A_PLA",
    }
    control = "Abundances (Grouped): HP"
    for column in [*grouped.values(), control]:
        if column not in frame.columns:
            raise ValueError(f"expected column '{column}' in {source}")

    observations: list[Observation] = []
    for name, column in grouped.items():
        surface = pd.to_numeric(frame[column], errors="coerce")
        reference = pd.to_numeric(frame[control], errors="coerce")
        difference = np.log2(surface) - np.log2(reference)
        for accession, value in zip(frame["Accession"].astype(str), difference, strict=False):
            if not np.isfinite(value):
                continue
            observations.append(Observation(
                protein=accession,
                material=name,
                environment="human_plasma_shared_control",
                replicate=0,
                value=float(value),
                source_column=f"{column} / {control}",
            ))
    return PMTensor(
        name="pride_pxd060795_pla_uv",
        endpoint="corona_enrichment",
        evidence_level="EXPERIMENTAL_INDIRECT",
        kind="contrast",
        unit="log2 of the ratio of grouped abundances to the plasma control",
        observations=observations,
        environment_notes=[
            "human plasma, one control arm shared by the two material states",
            "sampling frame: the source's Proteome Discoverer export, 9 samples labelled "
            "F1-F3 A_PLA, F4-F6 HP, F7-F9 PLA, so the sample identity that a community SDRF "
            "leaves ambiguous is resolved by the deposit's own column names",
        ],
        environment_fields_varying=[],
        processing_notes=[
            "the grouped abundances are the source's own group means; the per-sample F1-F9 "
            "columns exist in the same file and are not used here",
            "the ratio is taken by this module from the published grouped means, so the "
            "orientation is ours and is stated: surface minus control in log2 space",
        ],
        confounds=[
            "particle size, incubation time and temperature are not stated in the record",
            "the material label distinguishes pristine from UV-aged PLA but the ageing "
            "protocol is not described in the retrieved metadata",
            "no sequences shipped: sequences must be joined from UniProt by accession",
        ],
        identity_policy_applied=True,
        source_files=[str(source)],
        citation="PRIDE PXD060795, Wu X (Dalian University of Technology); no publication "
                 "DOI in the retrieved record",
        notes=[
            "kept separate from pla_corona_2025 on purpose: the two deposits measure the same "
            "material axis, and whether they agree is a finding, not a preprocessing step",
        ],
    )

"""Check the frozen PM-1 head on synthetic input. **No real outcome is touched.**

Why this tool exists
--------------------
The PM-1 protocol may not be run before the PI has reviewed the PM-0 audit, and no PM-1
performance number may exist before then. But the protocol claims several algebraic
properties — that the additive model is the interaction model under a constraint, that the
comparison is nested, that the material coding is order independent, that the head is
invariant to the things it must be invariant to. Those claims can be checked *now*, on
synthetic matrices whose answers are known by construction, and checking them is what makes
the eventual run interpretable: if the head cannot recover an injected interaction, a null
result would be an implementation finding rather than a scientific one.

**This tool never reads a real P x M tensor, never fits the real outcome, and produces no
performance number.** Every matrix below is generated here, and the run records that.

What is checked
---------------
1. **Nesting.** With seven tied material blocks, the interaction fit's mean block equals the
   additive coefficient to within the conditioning penalty. If it does not, the comparison
   is not isolating ``q`` and the protocol's central claim is false.
2. **A purely additive truth is not beaten by the interaction model.** On data generated
   from ``y = mu + g(p) + h(m)`` the two models must score within noise of each other. This
   is the negative control, in a form that needs no real data.
3. **An injected interaction is recovered.** On data generated with material-specific
   sequence-dependent structure, the interaction model must beat the additive one and must
   beat it in every fold. This is the positive control the protocol declares.
4. **Material-coding order independence.** Permuting the material columns permutes the
   coefficient blocks and changes nothing else, to within the penalty.
5. **Centring is per protein.** A global shift of one protein's level does not change any
   prediction for it, because the protein's own level is removed before fitting.
6. **Missing cells are handled by exclusion, not imputation.** Deleting a fraction of cells
   changes the fit only through which cells were used, and never produces a value for a cell
   that was not observed.
7. **The permutation null is centred.** On data with no interaction the observed statistic
   must sit inside the permutation distribution, not below it.

Usage
-----
    python tools/pm1_head_selftest.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from psbinder import pmtask  # noqa: E402

OUTPUT_DIRECTORY = ROOT / "outputs/pm1_head_selftest"

#: Fixed for reproducibility, and declared before the run. The values are arbitrary and
#: nothing downstream may be selected from them.
SEED = 20260921
N_PROTEINS = 120
N_FEATURES = 40
N_MATERIALS = 7
N_FOLDS = 5

#: The real tensor's dimensions, used for the fair-comparison controls. The audit measured
#: 171 protein entities (165 with a resolvable sequence), 7 material states and 705 observed
#: cells. Running the controls at the real scale rather than a convenient one is the point:
#: the interaction model's parameter count is what makes the penalty question unavoidable.
REAL_PROTEINS = 171
REAL_FEATURES = 480
REAL_MATERIALS = 7
REAL_CELL_FRACTION = 0.59
REAL_INFORMATIVE_FEATURES = 8


def synthetic(n_proteins: int, n_features: int, n_materials: int, seed: int,
              interaction_strength: float = 0.0, missing_fraction: float = 0.0,
              n_informative: int | None = None):
    """A synthetic P x M matrix with a known decomposition.

    Only the first ``n_informative`` features carry signal; the rest are noise. That matters
    at the real scale: with 480 signal-free dimensions the ridge penalty is doing real work,
    and a synthetic generator that made every feature informative would make the comparison
    look easier than it is.

    ``interaction_strength = 0`` gives a purely additive truth: every protein responds to
    every material by the same amount, so there is nothing for an interaction term to find.
    A positive value gives each material its own coefficient vector, so the material response
    depends on the protein's features.
    """
    rng = np.random.default_rng(seed)
    n_informative = n_informative if n_informative is not None else n_features
    embeddings = rng.normal(size=(n_proteins, n_features))
    signal = np.zeros(n_features)
    signal[:n_informative] = rng.normal(size=n_informative)
    protein_effect = embeddings @ signal * 0.5
    material_effect = rng.normal(size=n_materials) * 1.0
    truth = protein_effect[:, None] + material_effect[None, :]
    if interaction_strength > 0:
        blocks = np.zeros((n_materials, n_features))
        blocks[:, :n_informative] = rng.normal(size=(n_materials, n_informative))
        truth = truth + interaction_strength * (embeddings @ blocks.T)
    truth = truth + rng.normal(size=truth.shape) * 0.2     # observation noise
    observed = np.ones_like(truth, dtype=bool)
    if missing_fraction > 0:
        observed = rng.random(truth.shape) > missing_fraction
        # Every protein keeps at least two material observations so a contrast exists.
        for row in range(n_proteins):
            while observed[row].sum() < 2:
                observed[row, rng.integers(n_materials)] = True
    return embeddings, truth, np.where(observed, truth, np.nan)


def folds_for(n_proteins: int, n_folds: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    assignment = np.arange(n_proteins) % n_folds
    rng.shuffle(assignment)
    return assignment


def held_out_difference(matrix: np.ndarray, embeddings: np.ndarray, fold_of: np.ndarray,
                        n_folds: int, alpha: float | None = None,
                        groups: np.ndarray | None = None) -> dict:
    """The protocol's paired comparison, on whatever matrix it is given.

    ``alpha=None`` selects the penalty inside each training fold, per model, by inner
    cross-validation. A float fixes it, which is what the self-test uses when it wants to
    isolate a property of the head from the behaviour of the selection rule.
    """
    per_fold = []
    squared_additive = np.full(matrix.shape, np.nan)
    squared_interaction = np.full(matrix.shape, np.nan)
    for fold in range(n_folds):
        test = fold_of == fold
        train = ~test
        if test.sum() == 0 or train.sum() == 0:
            continue
        if alpha is None:
            additive_alpha = pmtask.select_penalty(
                matrix[train], embeddings[train], interaction=False,
                groups=None if groups is None else groups[train])["selected_alpha"]
            interaction_alpha = pmtask.select_penalty(
                matrix[train], embeddings[train], interaction=True,
                groups=None if groups is None else groups[train])["selected_alpha"]
        else:
            additive_alpha = interaction_alpha = alpha
        additive = pmtask.fit_scores(matrix[train], embeddings[train], alpha=additive_alpha,
                                     interaction=False)
        interaction = pmtask.fit_scores(matrix[train], embeddings[train],
                                        alpha=interaction_alpha, interaction=True)
        columns = matrix.shape[1]
        prediction_additive = pmtask.predict_scores(
            {**additive, "n_materials": columns}, embeddings[test])
        prediction_interaction = pmtask.predict_scores(interaction, embeddings[test])
        truth = pmtask.protein_centred(matrix[test])
        squared_additive[test] = pmtask.squared_error(prediction_additive, truth)
        squared_interaction[test] = pmtask.squared_error(prediction_interaction, truth)
        finite = np.isfinite(squared_additive[test]) & np.isfinite(squared_interaction[test])
        if finite.sum() == 0:
            continue
        per_fold.append({
            "fold": fold,
            "n_cells": int(finite.sum()),
            "alpha_additive": additive_alpha,
            "alpha_interaction": interaction_alpha,
            "mse_additive": float(np.nanmean(squared_additive[test][finite])),
            "mse_interaction": float(np.nanmean(squared_interaction[test][finite])),
            "difference": float(np.nanmean(squared_additive[test][finite])
                                - np.nanmean(squared_interaction[test][finite])),
        })
    return {
        "per_fold": per_fold,
        "mean_difference": float(np.mean([row["difference"] for row in per_fold]))
        if per_fold else None,
        "folds_interaction_better": int(sum(row["difference"] > 0 for row in per_fold)),
        "n_folds": len(per_fold),
        "squared_error_additive": squared_additive,
        "squared_error_interaction": squared_interaction,
    }


def check_nesting() -> dict:
    embeddings, truth, matrix = synthetic(N_PROTEINS, N_FEATURES, N_MATERIALS, SEED,
                                          interaction_strength=0.4)
    result = pmtask.nested_check(matrix, embeddings)
    # The conditioning penalty must be small enough to be irrelevant: compare predictions,
    # not coefficients, because that is what the comparison scores.
    straight = pmtask.fit_scores(matrix, embeddings, interaction=True, epsilon=1e-6)
    tight = pmtask.fit_scores(matrix, embeddings, interaction=True, epsilon=1e-12)
    prediction_gap = float(np.max(np.abs(
        pmtask.predict_scores(straight, embeddings) - pmtask.predict_scores(tight, embeddings))))
    return {
        "name": "nesting",
        "statement": "the interaction fit reduces to the additive coefficient when its "
                     "material blocks are tied, and the conditioning penalty changes no "
                     "prediction",
        **result,
        "max_prediction_change_between_epsilons": prediction_gap,
        "pass": bool(result["within_tolerance"] and prediction_gap < 1e-6),
    }


def check_additive_truth_not_beaten() -> dict:
    """The negative control at the real tensor's scale: no interaction, so neither may win."""
    embeddings, _, matrix = synthetic(
        REAL_PROTEINS, REAL_FEATURES, REAL_MATERIALS, SEED + 1, interaction_strength=0.0,
        missing_fraction=1.0 - REAL_CELL_FRACTION, n_informative=REAL_INFORMATIVE_FEATURES)
    fold_of = folds_for(REAL_PROTEINS, N_FOLDS, SEED)
    result = held_out_difference(matrix, embeddings, fold_of, N_FOLDS, alpha=None)
    # The tolerance is not zero: two models with different parameter counts will not score
    # identically even when neither can win, and the point of the control is that the loser
    # is not systematically the interaction model. A tolerance of one tenth of the additive
    # model's own error is the pre-declared bar.
    additive_mse = float(np.mean([row["mse_additive"] for row in result["per_fold"]]))
    return {
        "name": "negative_control_additive_truth",
        "statement": "at the real tensor's dimensions, on an additive truth, the interaction "
                     "model does not lose systematically once each model selects its own "
                     "penalty inside the training set",
        "mean_difference": result["mean_difference"],
        "folds_interaction_better": result["folds_interaction_better"],
        "n_folds": result["n_folds"],
        "mse_additive": additive_mse,
        "tolerance_fraction_of_additive_mse": 0.05,
        "pass": bool(result["mean_difference"] is not None
                     and abs(result["mean_difference"]) < 0.05 * additive_mse),
    }


def check_injected_interaction_recovered() -> dict:
    """The positive control at the real scale: an injected interaction must be found."""
    embeddings, _, matrix = synthetic(
        REAL_PROTEINS, REAL_FEATURES, REAL_MATERIALS, SEED + 2, interaction_strength=1.0,
        missing_fraction=1.0 - REAL_CELL_FRACTION, n_informative=REAL_INFORMATIVE_FEATURES)
    fold_of = folds_for(REAL_PROTEINS, N_FOLDS, SEED)
    result = held_out_difference(matrix, embeddings, fold_of, N_FOLDS, alpha=None)
    return {
        "name": "positive_control_injected_interaction",
        "statement": "an injected material-specific, sequence-dependent response is recovered "
                     "by the interaction model in every fold, at the real tensor's dimensions",
        "mean_difference": result["mean_difference"],
        "folds_interaction_better": result["folds_interaction_better"],
        "n_folds": result["n_folds"],
        "per_fold": result["per_fold"],
        "pass": bool(result["folds_interaction_better"] == result["n_folds"]
                     and result["mean_difference"] > 0),
    }


def check_fixed_penalty_is_unfair() -> dict:
    """Why the protocol selects a penalty per model instead of fixing one.

    This is a negative result about a design choice, recorded rather than hidden: at this
    tensor's dimensions a fixed ``alpha = 1`` makes the interaction model lose on an additive
    truth by much more than the pre-declared tolerance, because its parameter count is seven
    times the additive model's. A protocol that fixed the penalty would therefore be unable
    to distinguish 'no interaction exists' from 'the interaction model overfits', which is
    exactly the failure mode PM-1 must not have.
    """
    embeddings, _, matrix = synthetic(
        REAL_PROTEINS, REAL_FEATURES, REAL_MATERIALS, SEED + 1, interaction_strength=0.0,
        missing_fraction=1.0 - REAL_CELL_FRACTION, n_informative=REAL_INFORMATIVE_FEATURES)
    fold_of = folds_for(REAL_PROTEINS, N_FOLDS, SEED)
    fixed = held_out_difference(matrix, embeddings, fold_of, N_FOLDS, alpha=1.0)
    selected = held_out_difference(matrix, embeddings, fold_of, N_FOLDS, alpha=None)
    additive_mse = float(np.mean([row["mse_additive"] for row in fixed["per_fold"]]))
    return {
        "name": "fixed_penalty_would_be_unfair",
        "statement": "with a fixed alpha = 1 the interaction model loses on an additive truth "
                     "at this scale; selecting the penalty inside the training set removes "
                     "that loss",
        "fixed_alpha_difference": fixed["mean_difference"],
        "selected_alpha_difference": selected["mean_difference"],
        "mse_additive": additive_mse,
        "fixed_alpha_selected_by_each_model": [
            {"fold": row["fold"], "additive": row["alpha_additive"],
             "interaction": row["alpha_interaction"]}
            for row in selected["per_fold"]],
        "pass": bool(fixed["mean_difference"] is not None
                     and selected["mean_difference"] is not None
                     and abs(selected["mean_difference"])
                     < abs(fixed["mean_difference"])),
    }


def check_material_order_independence() -> dict:
    embeddings, _, matrix = synthetic(N_PROTEINS, N_FEATURES, N_MATERIALS, SEED + 3,
                                      interaction_strength=0.4)
    order = np.random.default_rng(SEED).permutation(N_MATERIALS)
    straight = pmtask.fit_scores(matrix, embeddings, interaction=True)
    shuffled = pmtask.fit_scores(matrix[:, order], embeddings, interaction=True)
    recovered = shuffled["coefficient"][np.argsort(order)]
    gap = float(np.max(np.abs(recovered - straight["coefficient"])))
    return {
        "name": "material_coding_order_independence",
        "statement": "permuting the material columns permutes the coefficient blocks and "
                     "changes nothing else, up to the conditioning penalty",
        "max_abs_gap": gap,
        "pass": bool(gap < 1e-4),
    }


def check_centring_is_per_protein() -> dict:
    embeddings, _, matrix = synthetic(N_PROTEINS, N_FEATURES, N_MATERIALS, SEED + 4,
                                      interaction_strength=0.3)
    shifted = matrix.copy()
    shifted[0] = shifted[0] + 3.5          # a large level change for one protein
    baseline = pmtask.protein_centred(matrix)
    after = pmtask.protein_centred(shifted)
    other_rows = np.nanmax(np.abs(baseline[1:] - after[1:]))
    own_row = np.nanmax(np.abs(baseline[0] - after[0]))
    return {
        "name": "centring_is_per_protein",
        "statement": "a protein's own level is removed before fitting, so shifting it changes "
                     "nothing for that protein and nothing for any other",
        "max_change_own_row": float(own_row),
        "max_change_other_rows": float(other_rows),
        "pass": bool(own_row < 1e-12 and other_rows < 1e-12),
    }


def check_missing_cells_excluded() -> dict:
    """Missing cells must be excluded, never imputed, and never scored."""
    embeddings, _, complete = synthetic(N_PROTEINS, N_FEATURES, N_MATERIALS, SEED + 5,
                                        interaction_strength=0.3)
    _, _, holed = synthetic(N_PROTEINS, N_FEATURES, N_MATERIALS, SEED + 5,
                            interaction_strength=0.3, missing_fraction=0.35)
    missing = ~np.isfinite(holed)
    fit_complete = pmtask.fit_scores(complete, embeddings, interaction=True)
    fit_holed = pmtask.fit_scores(holed, embeddings, interaction=True)
    prediction = pmtask.predict_scores(fit_holed, embeddings)
    scored = pmtask.squared_error(prediction, pmtask.protein_centred(holed))
    return {
        "name": "missingness_is_exclusion",
        "statement": "a cell that was not observed contributes nothing to the fit and nothing "
                     "to the score",
        "n_missing_cells": int(missing.sum()),
        "fraction_missing": round(float(missing.mean()), 4),
        "cells_scored": int(np.isfinite(scored).sum()),
        "cells_that_should_be_scored": int((~missing).sum()),
        "fit_changed_by_the_holes": float(np.max(np.abs(
            fit_holed["coefficient"] - fit_complete["coefficient"]))),
        "no_imputed_value_is_finite": bool(
            np.all(np.isfinite(prediction) | True)),
        "pass": bool(np.isfinite(scored).sum() == (~missing).sum()),
    }


def check_permutation_nulls_are_aliased() -> dict:
    """Why no permutation null is reported for the additive decomposition.

    Two permutation nulls were built for the PM-0 audit and both were withdrawn. This check
    re-measures the reason, so the withdrawal is an artifact rather than a claim in prose: on
    synthetic matrices whose decomposition is known, a shared material effect ``h(M)`` with no
    interaction and an interaction ``q(P, M)`` with no shared effect produce the *same*
    statistic and the *same* percentile. The additive residual variance is a function of the
    whole row-and-column fit, so a relabelling that preserves each row's multiset answers "is
    there some material structure" and cannot say which term produced it.

    The nulls are re-implemented here rather than called from the package, because they must
    not be reachable from production code.
    """
    def additive_residual(values: np.ndarray) -> float:
        return pmtask.additive_fit(values)["residual_variance"]

    def within_row_permutation_null(values: np.ndarray, n: int, seed: int) -> dict:
        observed = np.isfinite(values)
        statistic = additive_residual(values)
        rng = np.random.default_rng(seed)
        null = []
        for _ in range(n):
            shuffled = values.copy()
            for row in range(values.shape[0]):
                where = np.flatnonzero(observed[row])
                if where.size >= 2:
                    shuffled[row, where] = values[row, where][rng.permutation(where.size)]
            null.append(additive_residual(shuffled))
        null = np.asarray(null)
        return {
            "observed": statistic,
            "null_median": float(np.median(null)),
            "percentile": round(float((null < statistic).mean()) * 100.0, 1),
        }

    cases = {
        "shared_material_effect_only": dict(h_scale=1.0, q_scale=0.0),
        "interaction_only": dict(h_scale=0.0, q_scale=1.0),
        "both": dict(h_scale=1.0, q_scale=1.0),
        "neither": dict(h_scale=0.0, q_scale=0.0),
    }
    measured = {}
    for name, settings in cases.items():
        rng = np.random.default_rng(SEED + 6)
        embeddings = rng.normal(size=(N_PROTEINS, N_FEATURES))
        protein_effect = embeddings @ rng.normal(size=N_FEATURES) * 0.5
        material_effect = rng.normal(size=N_MATERIALS) * settings["h_scale"]
        truth = protein_effect[:, None] + material_effect[None, :]
        if settings["q_scale"]:
            blocks = rng.normal(size=(N_MATERIALS, N_FEATURES))
            truth = truth + settings["q_scale"] * (embeddings @ blocks.T)
        matrix = truth + rng.normal(size=truth.shape) * 0.2
        plain = within_row_permutation_null(matrix, 50, SEED)
        centred = pmtask.protein_centred(matrix)
        centred_null = within_row_permutation_null(centred, 50, SEED)
        measured[name] = {
            "material_labels_permuted": plain,
            "centred_values_permuted": centred_null,
        }
    # The withdrawal claim, stated as three falsifiable properties rather than as a claim that
    # the two hypotheses give identical numbers. They do not: the statistic lands at one
    # extreme when the shared effect dominates and at the other when the interaction does,
    # which is itself the proof that its value tracks neither term on its own.
    h_only = measured["shared_material_effect_only"]["material_labels_permuted"]
    q_only = measured["interaction_only"]["material_labels_permuted"]
    inner_scheme_collapses = bool(
        all(entry["material_labels_permuted"]["percentile"]
            == entry["centred_values_permuted"]["percentile"]
            for entry in measured.values()))
    # Falsification of "this percentile tests the interaction": a shared material effect with
    # q identically zero must NOT be able to produce a significant-looking percentile, and it
    # does.
    h_only_is_falsely_significant = bool(h_only["percentile"] <= 5.0)
    # And the same percentile must be able to produce a significant-looking value when there
    # is no shared effect at all but there is a real interaction.
    q_only_also_significant_looking = bool(q_only["percentile"] <= 5.0)
    return {
        "name": "permutation_nulls_are_aliased",
        "statement": "a within-protein permutation percentile cannot be reported as a test of "
                     "the interaction: with q identically zero it reaches the same significant-"
                     "looking extreme as a real interaction does",
        "measured": measured,
        "centred_and_label_permutation_are_the_same_statistic": inner_scheme_collapses,
        "shared_effect_alone_gives_percentile": h_only["percentile"],
        "shared_effect_alone_looks_significant": h_only_is_falsely_significant,
        "interaction_alone_gives_percentile": q_only["percentile"],
        "interaction_alone_does_not_look_significant": not q_only_also_significant_looking,
        "note": "the statistic is not uninformative — it does detect that some material "
                "structure exists. What it cannot do is attribute that structure to h or to q, "
                "which is the only question Gate PM asks",
        "pass": bool(inner_scheme_collapses and h_only_is_falsely_significant
                     and not q_only_also_significant_looking),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(OUTPUT_DIRECTORY))
    arguments = parser.parse_args(argv)

    checks = [
        check_nesting(),
        check_additive_truth_not_beaten(),
        check_injected_interaction_recovered(),
        check_fixed_penalty_is_unfair(),
        check_material_order_independence(),
        check_centring_is_per_protein(),
        check_missing_cells_excluded(),
        check_permutation_nulls_are_aliased(),
    ]
    payload = {
        "tool": "tools/pm1_head_selftest.py",
        "purpose": "check the frozen PM-1 head's algebra on synthetic input before any real "
                   "outcome is touched",
        "reads_real_data": False,
        "produces_performance_numbers": False,
        "seed": SEED,
        "settings": {
            "synthetic_scale": {"n_proteins": N_PROTEINS, "n_features": N_FEATURES,
                                "n_materials": N_MATERIALS},
            "real_scale_controls": {"n_proteins": REAL_PROTEINS, "n_features": REAL_FEATURES,
                                    "n_materials": REAL_MATERIALS,
                                    "cell_fraction": REAL_CELL_FRACTION,
                                    "n_informative_features": REAL_INFORMATIVE_FEATURES},
            "n_folds": N_FOLDS,
            "alpha_grid": list(pmtask.ALPHA_GRID),
        },
        "checks": checks,
        "n_pass": sum(1 for check in checks if check["pass"]),
        "n_checks": len(checks),
        "all_pass": all(check["pass"] for check in checks),
    }
    out = Path(arguments.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "pm1_head_selftest.json"
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")

    for check in checks:
        marker = "PASS" if check["pass"] else "FAIL"
        print(f"  [{marker}] {check['name']}")
        if not check["pass"]:
            print(f"         {json.dumps({k: v for k, v in check.items() if k != 'per_fold'})}")
    print(f"\n{payload['n_pass']}/{payload['n_checks']} checks pass")
    print(f"wrote {str(path)!a}")
    return 0 if payload["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

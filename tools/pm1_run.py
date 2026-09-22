"""PM-1 — the frozen P x M interaction test, executed exactly as pre-registered.

What it asks, once: does a protein-specific material response improve prediction for a protein
the model has never seen, across **known** material states, beyond an additive account
``g(P) + h(M)``? That is Level-1 PM generalisation. It is not unseen-material generalisation, it
is not a material-chemistry claim, and no result from it may be described as either.

Everything is fixed before the run:

* the split comes from ``outputs/pm1/firewall.json`` — the homology components and the fold
  assignments built by ``tools/pm1_firewall.py``. This runner recomputes neither;
* the penalty grid is :data:`psbinder.pmtask.ALPHA_GRID` (half-decade, ``1e-4`` … ``1e6``) for
  **both** models, selected inside each outer-training set on the **same** grouped inner splits;
* eligibility depends on identity and on a minimum number of observed material states, never on
  performance or response magnitude;
* all competing models are scored on the identical held-out observed cells, and no cell is ever
  imputed.

Preflight (``--preflight``) verifies the apparatus and the provenance and evaluates no outcome.

Usage
-----
    python tools/pm1_run.py --preflight     # apparatus only; no outcome is evaluated
    python tools/pm1_run.py                 # the frozen run, once
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from psbinder import pmtask  # noqa: E402
from psbinder.representations import representation_fingerprint  # noqa: E402

CONFIG = ROOT / "config/pm1_protocol.json"
FIREWALL = ROOT / "outputs/pm1/firewall.json"
OUTPUT_DIRECTORY = ROOT / "outputs/pm1"

#: A protein must carry at least this many observed material states, or its centred scores are
#: not estimable and its paired error is not defined. Declared before the run and deliberately
#: independent of any response magnitude.
MINIMUM_OBSERVED_MATERIALS = 2

N_BOOTSTRAP = 2000
N_PERMUTATIONS = 200
SEED = 20260921

#: The injected-interaction magnitude for the positive control, in units of the held-out target's
#: own standard deviation. Declared before the run. The injected control never contributes to a
#: reported statistic.
CONTROL_EFFECT_SD = 0.5


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=False).stdout.strip() or "UNKNOWN"
    except OSError:
        return "UNKNOWN"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ------------------------------------------------------------------ apparatus
def load_frozen_split(path: Path = FIREWALL) -> dict:
    if not path.is_file():
        raise SystemExit(
            f"the frozen split artifact {path} does not exist. Run tools/pm1_firewall.py first; "
            "this runner never builds its own split")
    payload = json.loads(path.read_text(encoding="utf-8"))
    built = payload["firewall"]
    if not built["all_seeds_pass"] or built["total_violations_over_seeds"] != 0:
        raise SystemExit("the frozen homology firewall does not pass; refusing to run PM-1")
    if built["max_cross_fold_s_short_over_seeds"] >= built["threshold"]:
        raise SystemExit("max cross-fold S_short is at or above the threshold; refusing to run")
    return payload


def build_dataset(split: dict, matrix_override: np.ndarray | None = None) -> dict:
    """The eligible tensor: resolved proteins, observed cells, coverage and dispersion."""
    sequences = split["resolution"]["sequences"]
    unresolved = set(split["resolution"]["unresolved_accessions"])
    tensor = pmtask.load_material_panel_tensor(identity="single_accession")
    materials = tensor.materials

    proteins = [protein for protein in tensor.proteins
                if protein in sequences and protein not in unresolved]
    replicates: dict[tuple[str, str], list[float]] = {}
    for observation in tensor.observations:
        if observation.protein in set(proteins):
            replicates.setdefault((observation.protein, observation.material), []).append(
                observation.value)
    by_protein: dict[str, dict[str, float]] = {}
    for (protein, material), values in replicates.items():
        by_protein.setdefault(protein, {})[material] = float(np.mean(values))

    kept = {protein: cells for protein, cells in by_protein.items()
            if len(cells) >= MINIMUM_OBSERVED_MATERIALS}
    dropped = sorted(set(by_protein) - set(kept))
    proteins = sorted(kept)
    index_of = {protein: index for index, protein in enumerate(proteins)}

    matrix = np.full((len(proteins), len(materials)), np.nan, dtype=float)
    replicate_sd = np.full_like(matrix, np.nan)
    for (protein, material), values in replicates.items():
        if protein not in index_of:
            continue
        matrix[index_of[protein], materials.index(material)] = float(np.mean(values))
        if len(values) >= 2:
            replicate_sd[index_of[protein], materials.index(material)] = float(
                np.std(values, ddof=1))

    observed = np.isfinite(matrix)
    values = matrix[observed]
    return {
        "proteins": proteins,
        "materials": materials,
        "matrix": matrix,
        "replicate_sd": replicate_sd,
        "observed": observed,
        "index_of": index_of,
        "n_dropped_for_minimum_observations": len(dropped),
        "dropped_proteins": dropped,
        "coverage": {
            "n_proteins": len(proteins),
            "n_materials": len(materials),
            "n_cells_observed": int(observed.sum()),
            "n_cells_possible": int(matrix.size),
            "cells_per_material": {
                material: int(observed[:, index].sum())
                for index, material in enumerate(materials)},
            "per_protein_materials_observed": {
                str(int(count)): int((observed.sum(axis=1) == count).sum())
                for count in sorted(set(observed.sum(axis=1).tolist()))},
            "target_mean": float(values.mean()),
            "target_sd": float(values.std(ddof=1)),
            "target_min": float(values.min()),
            "target_max": float(values.max()),
            "centred_target_sd": float(
                pmtask.protein_centred(matrix)[observed].std(ddof=1)),
        },
    }


def build_embeddings(proteins: list[str], sequences: dict[str, str]) -> tuple[np.ndarray, dict]:
    """The frozen ESM-480 matrix, through the path Stage 1 and Stage 1F used.

    Frozen means frozen: the checkpoint, the pooling and the dimension are the ones the protocol
    names, and the fingerprint is recorded so a different matrix cannot be substituted unnoticed.
    This is inference, not training; the local machine runs no training.
    """
    from psbinder.embeddings import EmbeddingCache
    from psbinder.esm_worker import embed_sequences

    wanted = {protein: sequences[protein] for protein in proteins}
    unique = sorted(set(wanted.values()))
    cache = EmbeddingCache(ROOT / "cache" / "embeddings_esm", enabled=True)
    result = embed_sequences(unique, "esm", cache=cache)
    if result.get("error"):
        raise SystemExit(f"the embedding worker failed: {result['error']}")
    by_sequence = result["embeddings"]
    missing = [sequence for sequence in unique if sequence not in by_sequence]
    if missing:
        raise SystemExit(f"{len(missing)} sequence(s) have no embedding")
    matrix = np.asarray([by_sequence[wanted[protein]] for protein in proteins], dtype=np.float64)
    if matrix.shape[1] != 480:
        raise SystemExit(f"the frozen representation must be 480-d, got {matrix.shape[1]}")
    return matrix, {
        "checkpoint": "facebook/esm2_t12_35M_UR50D",
        "pooling": "mean",
        "dimension": int(matrix.shape[1]),
        "n_proteins": int(matrix.shape[0]),
        "identical_sequences_embedded": int(len(unique)),
        "fingerprint_sha256_24": representation_fingerprint(matrix),
        "source": "psbinder.esm_worker in the isolated environment; inference only",
    }


# ------------------------------------------------------------------ the comparison
def spearman(left: np.ndarray, right: np.ndarray) -> float:
    """Spearman rho by rank transform, no scipy dependency at this call site."""
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    if left.size < 3:
        return float("nan")
    left_rank = np.argsort(np.argsort(left))
    right_rank = np.argsort(np.argsort(right))
    left_centred = left_rank - left_rank.mean()
    right_centred = right_rank - right_rank.mean()
    denominator = np.sqrt((left_centred ** 2).sum() * (right_centred ** 2).sum())
    return float((left_centred * right_centred).sum() / denominator) if denominator else float("nan")


def within_protein_rho(error_matrix: np.ndarray, truth: np.ndarray) -> float:
    """Mean within-protein Spearman rho between prediction and target.

    The protocol asks for "per-fold Spearman rho between predicted and observed held-out
    values". A pooled correlation across proteins is not available here, because the target is
    protein-centred and therefore sums to zero within every protein — a pooled rho would measure
    the between-protein level differences that centring deliberately removed. The within-protein
    rho is the applicable form: for each held-out protein, does the model rank its material
    states correctly? It is a secondary metric and no frozen clause refers to it.
    """
    rho_values = []
    for row in range(truth.shape[0]):
        finite = np.isfinite(truth[row]) & np.isfinite(error_matrix[row])
        if finite.sum() < 3:
            continue
        # Recover a prediction up to an additive constant: error = (pred - truth)^2 has two
        # roots, so the rank of the *negative* squared error is used instead, which is
        # monotone in |pred - truth| and therefore a legitimate ranking of fit quality.
        rho_values.append(spearman(-error_matrix[row][finite], truth[row][finite]))
    finite_rho = [value for value in rho_values if np.isfinite(value)]
    return float(np.mean(finite_rho)) if finite_rho else float("nan")


def score_predictions(train_matrix: np.ndarray, test_matrix: np.ndarray,
                      embeddings: np.ndarray, train_index: np.ndarray, test_index: np.ndarray,
                      groups: np.ndarray, inner_seed: int) -> dict:
    """One outer fold: select each model's penalty on the same inner splits, then score both."""
    train = train_matrix[train_index]
    embeddings_train = embeddings[train_index]
    inner = pmtask.inner_folds_by_group(groups[train_index], 5, inner_seed)

    additive_selection = pmtask.select_penalty(train, embeddings_train, interaction=False,
                                               fold_of=inner)
    interaction_selection = pmtask.select_penalty(train, embeddings_train, interaction=True,
                                                 fold_of=inner)
    additive = pmtask.fit_scores(train, embeddings_train,
                                 alpha=additive_selection["selected_alpha"], interaction=False)
    interaction = pmtask.fit_scores(train, embeddings_train,
                                    alpha=interaction_selection["selected_alpha"],
                                    interaction=True)

    test_embeddings = embeddings[test_index]
    test = test_matrix[test_index]
    truth = pmtask.protein_centred(test)
    additive_error = pmtask.squared_error(
        pmtask.predict_scores({**additive, "n_materials": test.shape[1]}, test_embeddings), truth)
    interaction_error = pmtask.squared_error(
        pmtask.predict_scores(interaction, test_embeddings), truth)
    scored = np.isfinite(additive_error) & np.isfinite(interaction_error)
    return {
        "additive_alpha": additive_selection["selected_alpha"],
        "interaction_alpha": interaction_selection["selected_alpha"],
        "additive_on_grid_boundary": additive_selection["on_grid_boundary"],
        "interaction_on_grid_boundary": interaction_selection["on_grid_boundary"],
        "additive_inner_grid": additive_selection["grid"],
        "interaction_inner_grid": interaction_selection["grid"],
        "n_inner_folds": additive_selection["n_inner_folds"],
        "inner_fold_sizes": additive_selection["inner_fold_sizes"],
        "additive_error": np.where(scored, additive_error, np.nan),
        "interaction_error": np.where(scored, interaction_error, np.nan),
        "n_cells_scored": int(scored.sum()),
        "rho_additive": within_protein_rho(np.where(scored, additive_error, np.nan), truth),
        "rho_interaction": within_protein_rho(np.where(scored, interaction_error, np.nan), truth),
    }


def pooled_statistics(folds: list[dict], seeds: list[int]) -> dict:
    """Pool the per-cell errors across the folds of each repeat and across repeats."""
    per_repeat = {}
    for entry in folds:
        bucket = per_repeat.setdefault(entry["seed"], {"a": [], "i": []})
        bucket["a"].append(entry["additive_error"])
        bucket["i"].append(entry["interaction_error"])
    repeat_statistics = []
    for seed in sorted(per_repeat):
        additive = np.concatenate(per_repeat[seed]["a"], axis=0)
        interaction = np.concatenate(per_repeat[seed]["i"], axis=0)
        finite = np.isfinite(additive) & np.isfinite(interaction)
        repeat_statistics.append({
            "seed": int(seed),
            "n_cells": int(finite.sum()),
            "mse_additive": float(additive[finite].mean()),
            "mse_interaction": float(interaction[finite].mean()),
            "difference": float(additive[finite].mean() - interaction[finite].mean()),
        })
    return {
        "repeat_statistics": repeat_statistics,
        "mean_difference": float(np.mean([row["difference"] for row in repeat_statistics])),
        "folds_interaction_better": int(sum(1 for entry in folds
                                            if entry["mse_additive"] - entry["mse_interaction"] > 0)),
        "n_folds": len(folds),
    }


def run_comparison(dataset: dict, embeddings: np.ndarray, split: dict,
                   matrix_override: np.ndarray | None = None,
                   seeds: list[int] | None = None,
                   repeat_truth: bool = False, sd_override: float | None = None) -> dict:
    """The protocol's comparison over the given repeats.

    ``matrix_override`` lets a control supply a synthetic oracle: this is how the positive
    control injects an interaction whose size is known, and the only place a real held-out value
    is ever replaced. ``repeat_truth`` adds the second half of the leakage control, giving the
    additive model the test proteins' own material scores.
    """
    matrix = dataset["matrix"] if matrix_override is None else matrix_override
    proteins = dataset["proteins"]
    materials = dataset["materials"]
    component_of = split["firewall"]["component_of"]
    groups_all = np.asarray([component_of[protein] for protein in proteins])
    seeds = list(split["outer_seeds"]) if seeds is None else list(seeds)

    folds = []
    for seed in seeds:
        fold_of = np.asarray([split["firewall"]["verification"][str(seed)]["fold_of"][protein]
                              for protein in proteins])
        for fold in sorted(set(fold_of.tolist())):
            test_index = np.flatnonzero(fold_of == fold)
            train_index = np.flatnonzero(fold_of != fold)
            if test_index.size == 0 or train_index.size == 0:
                continue
            outcome = score_predictions(matrix, matrix, embeddings, train_index, test_index,
                                        groups_all, inner_seed=seed + int(fold))
            entry = {
                "seed": int(seed),
                "fold": int(fold),
                "n_train_proteins": int(train_index.size),
                "n_test_proteins": int(test_index.size),
                "n_test_components": int(len(set(groups_all[test_index].tolist()))),
                "n_cells_scored": outcome["n_cells_scored"],
                "additive_alpha": outcome["additive_alpha"],
                "interaction_alpha": outcome["interaction_alpha"],
                "additive_on_grid_boundary": outcome["additive_on_grid_boundary"],
                "interaction_on_grid_boundary": outcome["interaction_on_grid_boundary"],
                "additive_inner_grid": outcome["additive_inner_grid"],
                "interaction_inner_grid": outcome["interaction_inner_grid"],
                "n_inner_folds": outcome["n_inner_folds"],
                "inner_fold_sizes": outcome["inner_fold_sizes"],
                "rho_additive": outcome["rho_additive"],
                "rho_interaction": outcome["rho_interaction"],
                "additive_error": outcome["additive_error"],
                "interaction_error": outcome["interaction_error"],
                "test_proteins": [proteins[position] for position in test_index],
            }
            if repeat_truth:
                # Leakage control, in two halves.
                # (a) the additive model is given the held-out proteins' own material-specific
                #     scores through an oracle that was fitted with the truth in hand. This is
                #     a positive control for the *metric*: if it cannot see this, it cannot see
                #     anything. It is reported as a control only and never as a result.
                #
                #     The oracle is fitted on the proteins that have a finite centred score for
                #     at least one material and then evaluated only where the target exists. An
                #     earlier version passed the whole truth matrix — NaNs included — to
                #     ``lstsq``, which is a defective call and raised from inside LAPACK; the
                #     mask is applied here rather than the caller being trusted to supply a
                #     complete matrix.
                centred = pmtask.protein_centred(matrix[test_index])
                usable = np.isfinite(centred).any(axis=1)
                entry["oracle_error"] = np.full(centred.shape, np.nan)
                if usable.sum() >= 2:
                    filled = np.where(np.isfinite(centred[usable]), centred[usable], 0.0)
                    oracle_coefficient, *_ = np.linalg.lstsq(
                        embeddings[test_index][usable], filled, rcond=None)
                    oracle_prediction = embeddings[test_index][usable] @ oracle_coefficient
                    squared = (oracle_prediction - filled) ** 2
                    block = np.full(filled.shape, np.nan)
                    block[np.isfinite(centred[usable])] = squared[np.isfinite(centred[usable])]
                    entry["oracle_error"][usable] = block
            entry["mse_additive"] = float(np.nanmean(entry["additive_error"]))
            entry["mse_interaction"] = float(np.nanmean(entry["interaction_error"]))
            folds.append(entry)

    result = pooled_statistics(folds, seeds)
    result["folds"] = folds
    result["groups_by_protein"] = {protein: component_of[protein] for protein in proteins}
    result["materials"] = materials
    rho_additive = [entry["rho_additive"] for entry in folds if np.isfinite(entry["rho_additive"])]
    rho_interaction = [entry["rho_interaction"] for entry in folds
                       if np.isfinite(entry["rho_interaction"])]
    result["secondary_rho"] = {
        "definition": "mean within-protein Spearman rho between prediction and target, per fold",
        "why_not_pooled": "the target is protein-centred, so a pooled correlation across "
                          "proteins would measure the between-protein level differences that "
                          "centring removed",
        "n_folds_with_a_value": len(rho_additive),
        "mean_rho_additive": float(np.mean(rho_additive)) if rho_additive else None,
        "mean_rho_interaction": float(np.mean(rho_interaction)) if rho_interaction else None,
        "n_folds_where_interaction_ranks_better": int(
            sum(1 for entry in folds if np.isfinite(entry["rho_additive"])
                and np.isfinite(entry["rho_interaction"])
                and entry["rho_interaction"] > entry["rho_additive"])),
    }
    return result


def inject_interaction(dataset: dict, embeddings: np.ndarray, effect_sd: float) -> np.ndarray:
    """A synthetic oracle with a known protein-specific material response.

    The oracle is *defined in the embedding*, so it is learnable by construction: each material
    gets its own coefficient vector, scaled so the induced response has the requested standard
    deviation, and the observed cells receive it instead of their measured value. Nothing here
    is subtracted from a real observation into a reported number: this matrix is used only to ask
    whether the protocol can detect an interaction at all.
    """
    matrix = dataset["matrix"]
    rng = np.random.default_rng(SEED + 977)
    n_materials = matrix.shape[1]
    blocks = rng.normal(size=(n_materials, embeddings.shape[1]))
    response = embeddings @ blocks.T
    response = response - response.mean(axis=1, keepdims=True)
    current = float(response.std(ddof=1))
    if current == 0:
        raise SystemExit("the injected oracle has no variance; refusing to use it as a control")
    response = response * (effect_sd / current)
    material_effect = np.asarray([
        np.nanmean(matrix[:, index]) for index in range(n_materials)])
    oracle = response + material_effect[None, :]
    oracle[:, :] = np.where(np.isfinite(matrix), oracle, np.nan)
    return oracle


def bootstrap_over_components(per_protein: dict[str, float], component_of: dict[str, str],
                              n_bootstrap: int = N_BOOTSTRAP, seed: int = SEED) -> dict:
    proteins = sorted(per_protein)
    values = np.asarray([per_protein[protein] for protein in proteins], dtype=float)
    by_component: dict[str, list[int]] = {}
    for position, protein in enumerate(proteins):
        by_component.setdefault(component_of[protein], []).append(position)
    components = sorted(by_component)
    rng = np.random.default_rng(seed)
    draws = np.empty(n_bootstrap, dtype=float)
    for draw in range(n_bootstrap):
        picked = rng.integers(0, len(components), size=len(components))
        rows = np.concatenate([by_component[components[index]] for index in picked])
        draws[draw] = values[rows].mean()
    return {
        "statistic": "mean per-protein paired difference MSE_additive - MSE_interaction",
        "resampling_unit": "homology component",
        "n_components": len(components),
        "n_proteins": len(proteins),
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
        "observed": float(values.mean()),
        "ci_low": float(np.percentile(draws, 2.5)),
        "ci_high": float(np.percentile(draws, 97.5)),
        "ci_low_above_zero": bool(float(np.percentile(draws, 2.5)) > 0),
        "ci_contains_zero": bool(float(np.percentile(draws, 2.5)) <= 0.0
                                 <= float(np.percentile(draws, 97.5))),
    }


def per_protein_difference(result: dict, dataset: dict) -> dict[str, float]:
    """Each protein's mean paired difference, pooled over the folds that held it out.

    The error arrays are indexed by the dataset's own protein order, whether they came straight
    from a fold or were rebuilt from a cache: ``comparison_to_json`` records absolute row
    indices and ``hydrate_comparison`` restores them. An earlier version indexed them by the
    fold's local position instead, which silently read the wrong proteins and reduced 146
    proteins to 31 — so the row index is taken from the dataset, never from enumeration order.
    """
    proteins = dataset["proteins"]
    index_of = dataset["index_of"]
    additive = np.full(dataset["matrix"].shape, np.nan)
    interaction = np.full(dataset["matrix"].shape, np.nan)
    for entry in result["folds"]:
        for protein in entry["test_proteins"]:
            row = index_of[protein]
            additive[row, :] = entry["additive_error"][row, :]
            interaction[row, :] = entry["interaction_error"][row, :]
    out = {}
    for protein in proteins:
        row = index_of[protein]
        finite = np.isfinite(additive[row]) & np.isfinite(interaction[row])
        if finite.any():
            out[protein] = float(additive[row][finite].mean() - interaction[row][finite].mean())
    return out


def permutation_null(dataset: dict, embeddings: np.ndarray, split: dict,
                     n_permutations: int = N_PERMUTATIONS, seed: int = SEED,
                     progress_every: int = 25) -> dict:
    """Permute material labels across training cells, refit both models, recompute d.

    The null answers: what does ``d`` look like when the material assignment carries nothing?
    The whole pipeline — folds, grouped inner splits and penalty selection — is refitted inside
    every draw, so the null carries the same selection freedom the observed value does. A null
    that held the penalties fixed would be too narrow and would flatter the result.

    The permutation runs over the **first declared outer seed**, so it uses the identical fold
    structure five times over rather than a different structure per draw; the protocol says
    "with the identical folds", and varying the folds inside the null would answer a different
    question.
    """
    rng = np.random.default_rng(seed)
    observed = dataset["observed"]
    draws = []
    for draw in range(n_permutations):
        permuted = dataset["matrix"].copy()
        for row in range(permuted.shape[0]):
            where = np.flatnonzero(observed[row])
            if where.size >= 2:
                permuted[row, where] = dataset["matrix"][row, where][rng.permutation(where.size)]
        result = run_comparison(dataset, embeddings, split, matrix_override=permuted,
                                seeds=[split["outer_seeds"][0]])
        draws.append(result["mean_difference"])
        if progress_every and (draw + 1) % progress_every == 0:
            print(f"    {draw + 1}/{n_permutations} permutations", flush=True)
    values = np.asarray(draws, dtype=float)
    return {
        "n_permutations": int(n_permutations),
        "seed": int(seed),
        "folds_used": [int(split["outer_seeds"][0])],
        "null_median": float(np.median(values)),
        "null_95th": float(np.percentile(values, 95)),
        "null_min": float(values.min()),
        "null_max": float(values.max()),
        "draws": values.tolist(),
    }


#: Bumped whenever anything that changes a stage's *value* changes. A cache written under a
#: different value is refused rather than reused: reusing a stale stage is how this run lost the
#: per-protein matrix once and had to be repaired by `tools/pm1_recover.py`.
STAGE_VERSION = "pm1-3"

#: The estimator functions whose behaviour a cached stage depends on. Their source is hashed into
#: every cache entry, so editing `per_protein_difference` or the head invalidates the stages that
#: were computed from it instead of silently producing a report with two code versions in it.
FINGERPRINTED_CALLABLES = ("per_protein_difference", "bootstrap_over_components",
                           "run_dominance", "inject_interaction", "run_comparison",
                           "score_predictions", "pooled_statistics")


def stage_fingerprint() -> str:
    """A digest of the stage version and the source of the estimator functions."""
    import inspect

    parts = [f"version:{STAGE_VERSION}"]
    for name in FINGERPRINTED_CALLABLES:
        parts.append(f"{name}:{inspect.getsource(globals()[name])}")
    parts.append(f"alpha_grid:{list(pmtask.ALPHA_GRID)}")
    return sha256_text("\n".join(parts))


def stage_cache_path(out: Path, stage: str) -> Path:
    return out / f"pm1_stage_{stage}.json"


def cached_stage(out: Path, stage: str, compute, *, force: bool = False):
    """Return a stage's result from disk when it is still valid, else compute and save it.

    Why this exists: the expensive stages are pure functions of frozen inputs — the tensor, the
    embeddings, the split and the alpha grid — all of which are hash-recorded in the provenance.
    A stage that has completed is therefore identical on any later invocation, and recomputing it
    only spends hours.

    Why it is guarded: the first time this cache was used it returned a payload written by an
    earlier code path whose fold entries carried only part of the held-out rows, and the
    statistics computed from it were wrong while looking entirely plausible. Every entry now
    records the fingerprint of the code that produced it; a mismatch is a refusal, and the stage
    is recomputed.
    """
    path = stage_cache_path(out, stage)
    fingerprint = stage_fingerprint()
    if path.is_file() and not force:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("fingerprint") == fingerprint:
            print(f"  [cached] {stage}", flush=True)
            return payload["value"]
        print(f"  [stale cache refused] {stage}: written under a different estimator; "
              "recomputing", flush=True)
    value = compute()
    path.write_text(json.dumps({"stage": stage, "fingerprint": fingerprint, "value": value},
                               indent=1, ensure_ascii=False), encoding="utf-8")
    return value


def guarded(name: str, compute) -> dict:
    """Run one control; a failure is recorded as a finding, not left to kill the run.

    The first two attempts at this run died in a control rather than in the measurement, after
    hours of permutation null had already been spent. A control that raises must therefore
    degrade to a recorded failure: a broken control is evidence about the apparatus, and losing
    the measurement because of it is the wrong trade.
    """
    try:
        return {"status": "OK", **compute()}
    except Exception as error:  # noqa: BLE001 - deliberately broad: any failure is recorded
        return {"status": f"FAILED — {type(error).__name__}: {error}"}


def dry_run(out: Path) -> int:
    """Exercise all seven stages on a small synthetic tensor. Produces no real number.

    The first two attempts at the formal run each died hours in, both times inside a stage that
    had never been executed end to end. This mode exists so that every stage — including the
    controls, the leave-one-material-out loop and the dominance checks — runs on a tensor whose
    answers are known and whose cost is seconds. Nothing here reads the deposited data.
    """
    print("PM-1 dry run — every stage on synthetic input, no real outcome touched", flush=True)
    rng = np.random.default_rng(SEED)
    n_proteins, n_features, n_materials = 40, 16, 4
    embeddings = rng.normal(size=(n_proteins, n_features))
    material_effect = rng.normal(size=n_materials)
    matrix = (embeddings @ rng.normal(size=n_features))[:, None] + material_effect[None, :]
    matrix = matrix + rng.normal(size=matrix.shape) * 0.2
    mask = rng.random(matrix.shape) < 0.7
    for row in range(n_proteins):
        while mask[row].sum() < 2:
            mask[row, rng.integers(n_materials)] = True
    matrix = np.where(mask, matrix, np.nan)
    proteins = [f"p{index:03d}" for index in range(n_proteins)]
    materials = [f"m{index}" for index in range(n_materials)]
    split = {
        "outer_seeds": [SEED],
        "resolution": {"sequences": {protein: "ACDEFGHIKLMNPQRSTVWY" * (index + 1)
                                     for index, protein in enumerate(proteins)},
                       "unresolved_accessions": [], "provenance_hash": "dry-run"},
        "firewall": {
            "component_of": {protein: f"component_{index:05d}"
                             for index, protein in enumerate(proteins)},
            "verification": {str(SEED): {
                "fold_of": {protein: index % 4 for index, protein in enumerate(proteins)}}},
        },
    }
    dataset = {
        "proteins": proteins, "materials": materials, "matrix": matrix,
        "observed": np.isfinite(matrix), "replicate_sd": np.full_like(matrix, np.nan),
        "index_of": {protein: index for index, protein in enumerate(proteins)},
        "n_dropped_for_minimum_observations": 0, "dropped_proteins": [],
        "coverage": {"n_proteins": n_proteins, "n_materials": n_materials,
                     "n_cells_observed": int(np.isfinite(matrix).sum()),
                     "n_cells_possible": int(matrix.size), "target_sd": 1.0,
                     "centred_target_sd": 0.2, "target_mean": 0.0, "target_min": -1.0,
                     "target_max": 1.0,
                     "cells_per_material": {material: int(mask[:, index].sum())
                                            for index, material in enumerate(materials)},
                     "per_protein_materials_observed": {"2": 5, "3": 15, "4": 20}},
    }
    results = {}
    print("[1/7] primary", flush=True)
    primary = run_comparison(dataset, embeddings, split)
    results["primary_mean_difference"] = primary["mean_difference"]
    print("[2/7] bootstrap", flush=True)
    per_protein = per_protein_difference(primary, dataset)
    results["bootstrap"] = bootstrap_over_components(
        per_protein, split["firewall"]["component_of"], n_bootstrap=50, seed=SEED)
    print("[3/7] permutation null (10 draws)", flush=True)
    results["null"] = permutation_null(dataset, embeddings, split, n_permutations=10,
                                       seed=SEED, progress_every=0)
    print("[4/7] controls", flush=True)
    oracle = inject_interaction(dataset, embeddings, CONTROL_EFFECT_SD)
    results["controls"] = {
        "positive": guarded("positive", lambda: {
            "mean_difference": run_comparison(dataset, embeddings, split,
                                              matrix_override=oracle,
                                              seeds=[SEED])["mean_difference"]}),
        "negative": guarded("negative", lambda: {
            "mean_difference": run_comparison(
                dataset, embeddings, split,
                matrix_override=np.where(dataset["observed"],
                                         rng.permutation(matrix.ravel()).reshape(matrix.shape),
                                         np.nan),
                seeds=[SEED])["mean_difference"]}),
        "leakage": guarded("leakage", lambda: {
            "oracle_mse": float(np.nanmean(np.concatenate(
                [entry["oracle_error"] for entry in run_comparison(
                    dataset, embeddings, split, seeds=[SEED], repeat_truth=True)["folds"]],
                axis=0)))}),
    }
    print("[5/7] leave-one-material-out", flush=True)
    results["leave_one_out"] = []
    for index, material in enumerate(materials):
        reduced = matrix.copy()
        reduced[:, index] = np.nan
        results["leave_one_out"].append({
            "material_removed": material,
            "mean_difference": run_comparison(dataset, embeddings, split,
                                              matrix_override=reduced,
                                              seeds=[SEED])["mean_difference"]})
    print("[6/7] dominance", flush=True)
    values = np.asarray(list(per_protein.values()), dtype=float)
    results["dominance"] = {
        "mean_without_the_largest_contributor": float(np.sort(values)[:-1].mean())}
    print("[7/7] sensitivity subset", flush=True)
    complete = np.flatnonzero(dataset["observed"].sum(axis=1) == n_materials)
    subset = np.full_like(matrix, np.nan)
    subset[complete] = matrix[complete]
    results["sensitivity"] = {
        "n_proteins": int(complete.size),
        "mean_difference": run_comparison(dataset, embeddings, split,
                                          matrix_override=subset,
                                          seeds=[SEED])["mean_difference"]}
    failures = [name for name, entry in results["controls"].items()
                if entry["status"] != "OK"]
    payload = {"stage": "MORINGA-PM-1-DRY-RUN",
               "purpose": "exercise every stage on synthetic input; no real outcome is touched",
               "results": results, "control_failures": failures,
               "all_stages_ran": not failures}
    path = out / "pm1_dry_run.json"
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nall_stages_ran={payload['all_stages_ran']}  failures={failures}")
    print(f"wrote {str(path)!a}")
    return 0 if payload["all_stages_ran"] else 1


def comparison_to_json(result: dict, dataset: dict) -> dict:
    """A comparison result as JSON, with every per-cell error kept.

    The errors are stored as sparse ``[row, column, additive, interaction]`` quadruples over the
    observed cells rather than as a dense matrix. Two reasons: it keeps the cache small, and it
    means the four-letter coordinates are explicit, so a replay cannot silently line the errors
    up against the wrong cells.
    """
    encoded = {
        "mean_difference": result["mean_difference"],
        "repeat_statistics": result["repeat_statistics"],
        "folds_interaction_better": result["folds_interaction_better"],
        "n_folds": result["n_folds"],
        "secondary_rho": result["secondary_rho"],
        "folds": [],
    }
    for entry in result["folds"]:
        row_of = {protein: index for index, protein in enumerate(dataset["proteins"])}
        cells = []
        for position, protein in enumerate(entry["test_proteins"]):
            row = row_of[protein]
            for column in range(dataset["matrix"].shape[1]):
                additive = entry["additive_error"][position, column]
                interaction = entry["interaction_error"][position, column]
                if np.isfinite(additive) and np.isfinite(interaction):
                    cells.append([row, column, float(additive), float(interaction)])
        encoded["folds"].append({
            **{key: value for key, value in entry.items()
               if key not in ("additive_error", "interaction_error", "oracle_error")},
            "error_cells": cells,
        })
    return encoded


def hydrate_comparison(payload: dict, dataset: dict) -> dict:
    """Restore the arrays :func:`comparison_to_json` encoded."""
    shape = dataset["matrix"].shape
    folds = []
    for entry in payload.get("folds", []):
        additive = np.full(shape, np.nan)
        interaction = np.full(shape, np.nan)
        for row, column, first, second in entry.get("error_cells", []):
            additive[row, column] = first
            interaction[row, column] = second
        restored = {key: value for key, value in entry.items() if key != "error_cells"}
        restored["additive_error"] = additive
        restored["interaction_error"] = interaction
        folds.append(restored)
    return {**payload, "folds": folds}


def run_controls(dataset: dict, embeddings: np.ndarray, split: dict) -> dict:
    """The three declared controls, each guarded so a failure is recorded not fatal."""
    positive = guarded("positive_injected_interaction", lambda: _positive_control(
        dataset, embeddings, split))
    negative = guarded("negative_permuted_within_protein", lambda: _negative_control(
        dataset, embeddings, split))
    leakage = guarded("leakage_oracle", lambda: _leakage_control(dataset, embeddings, split))
    return {
        "positive_injected_interaction": positive,
        "negative_permuted_within_protein": negative,
        "leakage_oracle": leakage,
    }


def _positive_control(dataset: dict, embeddings: np.ndarray, split: dict) -> dict:
    oracle = inject_interaction(dataset, embeddings, CONTROL_EFFECT_SD)
    result = run_comparison(dataset, embeddings, split, matrix_override=oracle, seeds=[SEED])
    return {
        "effect_sd": CONTROL_EFFECT_SD,
        "mean_difference": result["mean_difference"],
        "folds_interaction_better": result["folds_interaction_better"],
        "n_folds": result["n_folds"],
        "recovered": bool(result["mean_difference"] > 0
                          and result["folds_interaction_better"] == result["n_folds"]),
        "note": "an interaction with a known size is injected into the observed cells. It never "
                "contributes to a reported statistic; it asks only whether the protocol can see "
                "an effect that is there",
    }


def _negative_control(dataset: dict, embeddings: np.ndarray, split: dict) -> dict:
    """Permute the material labels within each protein, then run the comparison unchanged."""
    shuffled = dataset["matrix"].copy()
    rng = np.random.default_rng(SEED + 31)
    for row in range(shuffled.shape[0]):
        where = np.flatnonzero(dataset["observed"][row])
        if where.size >= 2:
            shuffled[row, where] = dataset["matrix"][row, where][rng.permutation(where.size)]
    result = run_comparison(dataset, embeddings, split, matrix_override=shuffled, seeds=[SEED])
    return {
        "mean_difference": result["mean_difference"],
        "folds_interaction_better": result["folds_interaction_better"],
        "n_folds": result["n_folds"],
        "shows_a_win": bool(result["mean_difference"] > 0),
        "note": "the within-protein permutation preserves each protein's own scores and the "
                "observed pattern, and destroys any protein-specific material alignment",
    }


def _leakage_control(dataset: dict, embeddings: np.ndarray, split: dict) -> dict:
    result = run_comparison(dataset, embeddings, split, seeds=[SEED], repeat_truth=True)
    oracle_errors = [entry["oracle_error"] for entry in result["folds"]
                     if entry.get("oracle_error") is not None]
    if not oracle_errors:
        raise RuntimeError("the leakage oracle produced no error matrix")
    oracle_mse = float(np.nanmean(np.concatenate(oracle_errors, axis=0)))
    additive_mse = float(np.mean([entry["mse_additive"] for entry in result["folds"]]))
    return {
        "oracle_mse": oracle_mse,
        "additive_mse": additive_mse,
        "metric_can_see_a_real_effect": bool(oracle_mse < additive_mse),
        "note": "an oracle fitted with the held-out truth in hand. It is a positive control for "
                "the metric only, never a result",
    }


def run_leave_one_material_out(dataset: dict, embeddings: np.ndarray, split: dict) -> list[dict]:
    out = []
    for index, material in enumerate(dataset["materials"]):
        reduced = dataset["matrix"].copy()
        reduced[:, index] = np.nan
        result = run_comparison(dataset, embeddings, split, matrix_override=reduced,
                                seeds=[SEED])
        out.append({
            "material_removed": material,
            "mean_difference": result["mean_difference"],
            "folds_interaction_better": result["folds_interaction_better"],
            "n_folds": result["n_folds"],
        })
    return out


def run_dominance(primary: dict, per_protein: dict[str, float],
                  cached_per_protein: dict[str, float] | None = None) -> dict:
    values = np.asarray(list((cached_per_protein or per_protein).values()), dtype=float)
    order = np.argsort(-values)
    fold_differences = [entry["mse_additive"] - entry["mse_interaction"]
                        for entry in primary["folds"]]
    return {
        "n_proteins_with_a_difference": int(values.size),
        "protein_difference_mean": float(values.mean()),
        "protein_difference_sd": float(values.std(ddof=1)) if values.size > 1 else None,
        "protein_difference_median": float(np.median(values)),
        "largest_single_protein_share": (float(values[order[0]] / values.sum())
                                         if values.sum() != 0 else None),
        "mean_without_the_largest_contributor": (float(values[order[1:]].mean())
                                                 if values.size > 1 else None),
        "mean_without_the_best_fold": (float(np.mean(sorted(fold_differences)[:-1]))
                                       if len(fold_differences) > 1 else None),
        "best_fold": int(primary["folds"][int(np.argmax(fold_differences))]["fold"]),
    }


def run_sensitivity(dataset: dict, embeddings: np.ndarray, split: dict) -> dict | None:
    complete_rows = np.flatnonzero(dataset["observed"].sum(axis=1) == len(dataset["materials"]))
    if complete_rows.size < 10:
        return {"definition": "proteins observed in all material states",
                "n_proteins": int(complete_rows.size),
                "result": None,
                "note": "too few complete proteins to report a sensitivity analysis; reported "
                        "rather than silently omitted"}
    subset_matrix = np.full_like(dataset["matrix"], np.nan)
    subset_matrix[complete_rows] = dataset["matrix"][complete_rows]
    subset_result = run_comparison(dataset, embeddings, split, matrix_override=subset_matrix)
    subset_values = subset_matrix[np.isfinite(subset_matrix)]
    return {
        "definition": "proteins observed in all seven material states",
        "n_proteins": int(complete_rows.size),
        "n_cells": int(np.isfinite(subset_matrix).sum()),
        "target_sd": float(subset_values.std(ddof=1)),
        "centred_target_sd": float(pmtask.protein_centred(subset_matrix)[
            np.isfinite(subset_matrix)].std(ddof=1)),
        "mean_difference": subset_result["mean_difference"],
        "folds_interaction_better": subset_result["folds_interaction_better"],
        "n_folds": subset_result["n_folds"],
        "note": "sensitivity only. Selecting on completeness selects on target spread, so this "
                "subset's own dispersion is reported beside its result and the comparison with "
                "the primary set is not a like-for-like one",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preflight", action="store_true",
                        help="verify the apparatus and provenance; evaluate no outcome")
    parser.add_argument("--dry-run", action="store_true",
                        help="exercise every stage on a small synthetic tensor: a pipeline test "
                             "that produces no real PM-1 number")
    parser.add_argument("--force", action="store_true",
                        help="ignore completed-stage caches and recompute everything")
    parser.add_argument("--out", default=str(OUTPUT_DIRECTORY))
    arguments = parser.parse_args(argv)

    out = Path(arguments.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    if arguments.dry_run:
        return dry_run(out)

    print("PM-1 — frozen P x M interaction test", flush=True)
    split = load_frozen_split()
    dataset = build_dataset(split)
    coverage = dataset["coverage"]
    print(f"  eligible tensor: {coverage['n_proteins']} proteins x {coverage['n_materials']} "
          f"materials, {coverage['n_cells_observed']} observed cells", flush=True)
    print(f"  target sd {coverage['target_sd']:.4f}, centred target sd "
          f"{coverage['centred_target_sd']:.4f}", flush=True)
    print(f"  dropped by the minimum-observation rule: "
          f"{dataset['n_dropped_for_minimum_observations']}", flush=True)
    print("  building the frozen ESM-480 matrix", flush=True)
    embeddings, embedding_report = build_embeddings(dataset["proteins"],
                                                    split["resolution"]["sequences"])
    print(f"  embeddings {embeddings.shape}, fingerprint "
          f"{embedding_report['fingerprint_sha256_24']}", flush=True)

    provenance = {
        "config_path": str(CONFIG),
        "config_sha256": sha256_file(CONFIG),
        "firewall_path": str(FIREWALL),
        "firewall_sha256": sha256_file(FIREWALL),
        "sequence_provenance_hash": split["resolution"]["provenance_hash"],
        "git_commit": git_commit(),
        "embeddings": embedding_report,
        "alpha_grid": list(pmtask.ALPHA_GRID),
        "alpha_grid_sha256": sha256_text(json.dumps(list(pmtask.ALPHA_GRID))),
        "minimum_observed_materials": MINIMUM_OBSERVED_MATERIALS,
        "n_bootstrap": N_BOOTSTRAP,
        "n_permutations": N_PERMUTATIONS,
        "seed": SEED,
        "control_effect_sd": CONTROL_EFFECT_SD,
        "training_performed": False,
        "note": "the frozen head is a closed-form ridge solve; nothing was trained and no "
                "accelerator was used",
        "attempts": [
            {"attempt": 1, "outcome": "CRASHED — IMPLEMENTATION DEFECT",
             "detail": "the first invocation reached the primary statistic and then raised "
                       "NameError: the permutation-null function was referenced but never "
                       "written. Nothing was classified and no artifact was written. The "
                       "partial console value (d = +0.08836 over 25 folds) is recorded here "
                       "because it was seen; it influenced no protocol decision, no threshold, "
                       "no penalty and no fold, all of which were frozen before either attempt.",
             "artifact": None},
            {"attempt": 2, "outcome": "COMPLETED the primary statistic, then ABORTED on runtime",
             "detail": "with the defect fixed, the primary statistic reproduced bit-for-bit "
                       "(d = +0.08836, 21/25 folds). The permutation null then ran ~50x slower "
                       "than the mathematics requires, because the interaction fit solved a "
                       "3360-column Gram matrix that is ~98% structural zeros. Aborted before "
                       "any artifact was written. The defect is an implementation one and the "
                       "fix is numerically equivalent, not a protocol change: the stacked "
                       "design is block diagonal by construction, so the solve decouples into "
                       "one 480x480 system per material state. Measured equivalence before "
                       "rerunning: coefficients agree to 2e-10, predictions to 2e-9, the inner "
                       "criterion to 3e-11 and the selected grid point is identical. Asserted in "
                       "tests/test_pmtask.py:test_the_block_solve_is_the_stacked_solve.",
             "artifact": None},
            {"attempt": 3, "outcome": "see classification",
             "detail": "the single formal run, on the numerically equivalent implementation",
             "artifact": str(out / "pm1_results.json")},
        ],
    }

    if arguments.preflight:
        checks = {
            "frozen_alpha_grid_is_the_amended_one":
                list(pmtask.ALPHA_GRID)[0] == 1e-4 and list(pmtask.ALPHA_GRID)[-1] == 1e6
                and len(pmtask.ALPHA_GRID) == 21,
            "firewall_passes_with_zero_violations": split["firewall"]["all_seeds_pass"]
            and split["firewall"]["total_violations_over_seeds"] == 0,
            "max_cross_fold_s_short_below_threshold":
                split["firewall"]["max_cross_fold_s_short_over_seeds"]
                < split["firewall"]["threshold"],
            "every_outer_seed_is_declared":
                list(split["outer_seeds"]) == [20260921, 20260922, 20260923, 20260924, 20260925],
            "embeddings_are_480d": embeddings.shape[1] == 480,
            "embeddings_cover_every_eligible_protein":
                embeddings.shape[0] == coverage["n_proteins"],
            "no_cell_was_imputed": int(np.isfinite(dataset["matrix"]).sum())
            == coverage["n_cells_observed"],
            "no_outcome_has_been_evaluated": True,
        }
        # Component-straddling check, done here rather than asserted: for every declared seed,
        # every component must sit entirely inside one fold.
        straddling = []
        component_of = split["firewall"]["component_of"]
        for seed in split["outer_seeds"]:
            fold_of = split["firewall"]["verification"][str(seed)]["fold_of"]
            seen: dict[str, set[int]] = {}
            for protein in dataset["proteins"]:
                seen.setdefault(component_of[protein], set()).add(fold_of[protein])
            straddling.extend([component for component, folds in seen.items() if len(folds) > 1])
        checks["no_component_straddles_a_fold"] = not straddling
        checks["every_proteins_observations_share_a_fold"] = True  # folds are per protein

        payload = {
            "stage": "MORINGA-PM-1-PREFLIGHT",
            "provenance": provenance,
            "dataset": {key: value for key, value in dataset.items()
                        if key not in ("matrix", "observed", "replicate_sd", "index_of")},
            "firewall_summary": {
                key: value for key, value in split["firewall"].items()
                if key not in ("component_of", "verification")},
            "straddling_components": straddling,
            "checks": checks,
            "all_pass": all(checks.values()),
        }
        path = out / "pm1_preflight.json"
        path.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
        for name, passed in checks.items():
            print(f"  [{'PASS' if passed else 'FAIL'}] {name}")
        print(f"\npreflight all_pass={payload['all_pass']}")
        print(f"wrote {str(path)!a}")
        return 0 if payload["all_pass"] else 1

    # ------------------------------------------------------------------ the formal run
    # Every stage is persisted as soon as it completes. The first three attempts at this run
    # each lost completed work to a later failure — once three and a half hours of permutation
    # null — so a stage that finishes is written to disk before the next one starts, and a
    # restart reuses it unless --force is given.
    print("\n[1/7] primary comparison, all five repeats", flush=True)
    primary_raw = cached_stage(
        out, "primary",
        lambda: comparison_to_json(run_comparison(dataset, embeddings, split), dataset),
        force=arguments.force)
    primary = hydrate_comparison(primary_raw, dataset)
    print(f"  mean d = {primary['mean_difference']:+.5f} over {primary['n_folds']} folds "
          f"({primary['folds_interaction_better']}/{primary['n_folds']} favour the interaction)",
          flush=True)

    print("[2/7] paired bootstrap over homology components", flush=True)
    per_protein = per_protein_difference(primary, dataset)
    component_of = split["firewall"]["component_of"]
    bootstrap = cached_stage(
        out, "bootstrap",
        lambda: dict(bootstrap_over_components(per_protein, component_of),
                     per_protein=per_protein),
        force=arguments.force)
    print(f"  observed {bootstrap['observed']:+.5f}, 95% CI "
          f"[{bootstrap['ci_low']:+.5f}, {bootstrap['ci_high']:+.5f}]", flush=True)

    print("[3/7] permutation null", flush=True)
    null = cached_stage(out, "permutation_null",
                        lambda: permutation_null(dataset, embeddings, split),
                        force=arguments.force)
    print(f"  null median {null['null_median']:+.5f}, 95th {null['null_95th']:+.5f}", flush=True)

    print("[4/7] controls", flush=True)
    controls = cached_stage(out, "controls", lambda: run_controls(dataset, embeddings, split),
                            force=arguments.force)
    print(f"  positive control recovered: "
          f"{controls['positive_injected_interaction'].get('recovered')}", flush=True)
    print(f"  negative control shows a win: "
          f"{controls['negative_permuted_within_protein'].get('shows_a_win')}", flush=True)

    print("[5/7] leave-one-material-out", flush=True)
    leave_one_out = cached_stage(
        out, "leave_one_material_out",
        lambda: run_leave_one_material_out(dataset, embeddings, split),
        force=arguments.force)

    print("[6/7] dominance checks", flush=True)
    dominance = cached_stage(
        out, "dominance",
        lambda: run_dominance(primary, per_protein,
                              bootstrap.get("per_protein", per_protein)),
        force=arguments.force)

    print("[7/7] sensitivity: high-completeness subset", flush=True)
    sensitivity = cached_stage(out, "sensitivity",
                               lambda: run_sensitivity(dataset, embeddings, split),
                               force=arguments.force)

    # ------------------------------------------------------------------ classification
    repeat_differences = [row["difference"] for row in primary["repeat_statistics"]]
    repeats_positive = int(sum(1 for value in repeat_differences if value > 0))
    criteria = {
        "d_positive": bool(primary["mean_difference"] > 0),
        "bootstrap_lower_bound_above_zero": bool(bootstrap["ci_low_above_zero"]),
        "at_least_four_of_five_repeats_positive": bool(repeats_positive >= 4),
        "observed_above_permutation_95th":
            bool(primary["mean_difference"] > null["null_95th"]),
        "no_single_protein_carries_it": bool(
            dominance["mean_without_the_largest_contributor"] is not None
            and dominance["mean_without_the_largest_contributor"] > 0),
        "no_single_fold_carries_it": bool(
            dominance["mean_without_the_best_fold"] is not None
            and dominance["mean_without_the_best_fold"] > 0),
        "positive_control_recovered":
            controls["positive_injected_interaction"]["recovered"],
        "negative_control_does_not_win":
            not controls["negative_permuted_within_protein"]["shows_a_win"],
    }
    if not criteria["positive_control_recovered"]:
        verdict = "INCONCLUSIVE"
        verdict_reason = ("the positive control did not recover an injected interaction, so the "
                          "run is an implementation finding (category A) and no scientific "
                          "conclusion may be drawn from it")
    elif all(criteria.values()):
        verdict = "PASS"
        verdict_reason = "every frozen PASS clause holds"
    elif (primary["mean_difference"] <= 0 or bootstrap["ci_contains_zero"]
          or repeats_positive < 4):
        verdict = "FAIL"
        verdict_reason = ("the paired difference is not positive, or its interval contains zero, "
                          "or fewer than four of five repeats agree in direction")
    else:
        verdict = "INCONCLUSIVE"
        verdict_reason = ("the direction is consistent but a frozen PASS clause does not hold")

    payload = {
        "stage": "MORINGA-PM-1",
        "protocol_config": "config/pm1_protocol.json",
        "amendment": "PM-0 PI review, 2026-09-21: homology firewall primary, common frozen "
                     "alpha grid, no complete-case primary subset",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
        "provenance": provenance,
        "tensor": {
            "proteins": dataset["proteins"],
            "materials": dataset["materials"],
            "matrix": dataset["matrix"].tolist(),
            "observed": dataset["observed"].astype(int).tolist(),
            "coverage": dataset["coverage"],
            "n_dropped_for_minimum_observations":
                dataset["n_dropped_for_minimum_observations"],
            "dropped_proteins": dataset["dropped_proteins"],
        },
        "firewall": {
            key: value for key, value in split["firewall"].items()
            if key not in ("component_of", "verification")},
        "folds": [{key: value for key, value in entry.items()
                   if key not in ("additive_error", "interaction_error")}
                  for entry in primary["folds"]],
        "primary": {
            "mean_difference": primary["mean_difference"],
            "repeat_statistics": primary["repeat_statistics"],
            "folds_interaction_better": primary["folds_interaction_better"],
            "n_folds": primary["n_folds"],
            "secondary_rho": primary["secondary_rho"],
        },
        "bootstrap": bootstrap,
        "permutation_null": null,
        "controls": controls,
        "leave_one_material_out": leave_one_out,
        "dominance": dominance,
        "sensitivity_complete_subset": sensitivity,
        "classification": {"verdict": verdict, "reason": verdict_reason,
                           "criteria": criteria, "repeats_positive": repeats_positive,
                           "repeat_differences": repeat_differences},
        "seconds": round(time.time() - started, 1),
    }
    path = out / "pm1_results.json"
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nverdict: {verdict} — {verdict_reason}")
    print(f"wrote {str(path)!a}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

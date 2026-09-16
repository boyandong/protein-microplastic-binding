"""Can sequence predict the BAD 2.0 protein effect?

This is the question the previous two runs could not answer, because their target was a
within-series percentile that turns out to track protein concentration rather than the
protein. The target here is the protein effect on log10(adsorbed amount) with concentration
and study absorbed, which is reproducible (see ``psbinder.proteineffects``).

Evaluation is leave-one-protein-out. Each protein's effect is predicted by a model trained
only on the other proteins' effects, so no adsorption record of the held-out protein is ever
seen. That makes the prediction *extrapolation across the protein axis*: the model is not
asked "what is this protein's measured level" but "what level do proteins like this tend to
sit at".

The protein axis is 18 wide, so the honest expectation is a weak result. Reporting it is
still worth doing: a near-zero figure here is the measured statement that the current
representation does not carry cross-protein adsorption level on this dataset.

    python tools/protein_effect_prediction.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from psbinder.datasets import build_registry  # noqa: E402
from psbinder.embeddings import EmbeddingCache  # noqa: E402
from psbinder.esm_worker import embed_sequences  # noqa: E402
from psbinder.features import global_features  # noqa: E402
from psbinder.inputs import load_config  # noqa: E402
from psbinder.mechanism import build_sequence_prediction  # noqa: E402
from psbinder.pipeline import constants_from_config  # noqa: E402
from psbinder.proteineffects import MIN_STUDIES_FOR_EFFECT, fit_protein_effects  # noqa: E402


def spearman(first, second) -> float:
    a = np.asarray(first, dtype=float)
    b = np.asarray(second, dtype=float)
    if a.size < 3:
        return float("nan")
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    aa, bb = ra - ra.mean(), rb - rb.mean()
    denominator = float(np.sqrt((aa * aa).sum() * (bb * bb).sum()))
    return float((aa * bb).sum() / denominator) if denominator else float("nan")


def leave_one_out(features: np.ndarray, targets: np.ndarray, alpha: float) -> np.ndarray:
    """Predict each row from a ridge fitted on all the others."""
    from sklearn.linear_model import Ridge

    predictions = np.full(targets.shape[0], np.nan)
    for index in range(targets.shape[0]):
        mask = np.arange(targets.shape[0]) != index
        model = Ridge(alpha=alpha)
        model.fit(features[mask], targets[mask])
        predictions[index] = model.predict(features[index: index + 1])[0]
    return predictions


def report(name: str, predictions: np.ndarray, targets: np.ndarray) -> dict:
    valid = np.isfinite(predictions)
    if valid.sum() < 3:
        print(f"  {name:<28} not evaluable ({int(valid.sum())} finite predictions)")
        return {"n": int(valid.sum()), "rho": None, "mae": None}
    actual = targets[valid]
    predicted = predictions[valid]
    rho = spearman(predicted, actual)
    mae = float(np.abs(predicted - actual).mean())
    # A constant predictor is the honest baseline on a target this narrow.
    constant_mae = float(np.abs(actual - actual.mean()).mean())
    skill = 1.0 - mae / constant_mae if constant_mae > 0 else float("nan")
    print(f"  {name:<28} n={valid.sum():<3d} rho={rho:+.3f}  MAE={mae:.3f}  "
          f"constant-baseline MAE={constant_mae:.3f}  skill={skill:+.3f}")
    return {"n": int(valid.sum()), "rho": rho, "mae": mae,
            "constant_mae": constant_mae, "skill": skill}


def main() -> int:
    constants = constants_from_config(load_config(ROOT / "config" / "ps_v2.json"))
    registry, _ = build_registry(pepbd_limit_per_polymer=None)
    bad = [sample for sample in registry.samples if sample.dataset == "bad2"]

    fit = fit_protein_effects(bad)
    print(f"records used: {fit.n_records}")
    print(f"R^2 protein-only {fit.r_squared['protein_only']:.3f} | "
          f"protein+study {fit.r_squared['protein_and_study']:.3f}")
    for note in fit.notes:
        print(f"  note: {note}")

    # One representative sequence per protein. All records of a protein share the
    # canonical sequence, so any record will do.
    sequence_of: dict[str, str] = {}
    for sample in bad:
        accession = sample.group_keys.get("accession", "")
        if accession and sample.sequence and accession not in sequence_of:
            sequence_of[accession] = sample.sequence

    # Only a protein whose level is separable from its study offsets can be a target.
    # A protein measured in one study has no identifiable level, so predicting its fitted
    # number from a sequence would be predicting a study's calibration.
    identified = fit.identifiable()
    print(f"\nproteins with an identified level: {len(identified)} of {len(fit.effects)}")
    for accession, item in sorted(identified.items(), key=lambda x: -x[1].n_studies):
        print(f"  {accession:<9} effect {item.effect:+.3f}  "
              f"(n={item.n_records}, studies={item.n_studies}"
              f"{', shrunk' if item.shrunk else ''})")

    proteins = [p for p in sorted(identified) if p in sequence_of]
    print(f"\nproteins with both an identified level and a sequence: {len(proteins)}")
    if len(proteins) < 8:
        print("  FEWER THAN EIGHT. Leave-one-protein-out on this many points cannot separate a")
        print("  real effect from noise, and a 480-dimensional embedding cannot be fitted on it")
        print("  at all. The figures below are reported for completeness, not as evidence.")

    targets = np.asarray([identified[p].effect for p in proteins], dtype=float)
    print(f"target spread: sd {targets.std():.3f}, range "
          f"{targets.min():+.3f} to {targets.max():+.3f}")

    print("\nembedding:")
    sequences = sorted({sequence_of[p] for p in proteins})
    cache = EmbeddingCache(ROOT / "cache" / "embeddings_esm", enabled=True)
    started = time.time()
    embedded = embed_sequences(sequences, "esm", cache=cache)
    print(f"  ok={embedded['ok']} n={len(embedded.get('embeddings') or {})} "
          f"computed={embedded.get('n_computed')} cached={embedded.get('n_from_cache')} "
          f"in {time.time() - started:.1f}s")
    if not embedded["ok"]:
        print(f"  failed: {embedded['error']}")
        return 1
    vectors = embedded["embeddings"]

    # --- feature sets -----------------------------------------------------
    esm = np.asarray([vectors[sequence_of[p]] for p in proteins], dtype=float)
    names = sorted(global_features("ACDEFGHIKLMNPQRSTVWY", 7.0))
    shallow = np.asarray([
        [global_features(sequence_of[p], 7.0)[key] for key in names] for p in proteins
    ], dtype=float)

    def prior_index(protein: str) -> float:
        prediction = build_sequence_prediction(
            sequence_of[protein], 7.0, constants, structure_available=False,
            endpoint="direct_adsorption",
        )
        for contribution in prediction.contributions:
            if contribution.name == "sequence_propensity_index":
                return float(contribution.index if contribution.index is not None
                             else contribution.value)
        return float("nan")

    prior = np.asarray([prior_index(p) for p in proteins], dtype=float)

    print("\nleave-one-protein-out predictions of the protein effect:")
    results = {}
    results["mechanistic prior (1 feature)"] = report(
        "mechanistic prior (1 feature)", prior, targets)
    results["shallow composition"] = report(
        "shallow composition", leave_one_out(shallow, targets, alpha=1.0), targets)
    results["ESM-2 480d ridge a=1"] = report(
        "ESM-2 480d ridge a=1", leave_one_out(esm, targets, alpha=1.0), targets)
    results["ESM-2 480d ridge a=10"] = report(
        "ESM-2 480d ridge a=10", leave_one_out(esm, targets, alpha=10.0), targets)
    results["ESM-2 480d ridge a=100"] = report(
        "ESM-2 480d ridge a=100", leave_one_out(esm, targets, alpha=100.0), targets)

    print("\ninterpretation:")
    print("  Every expert here is evaluated against a constant predictor, because on a target")
    print("  this narrow a constant is a real competitor. Negative skill means the expert is")
    print("  worse than predicting the mean, which is a failure, not a null result.")
    print(f"  With n={len(proteins)} identified proteins and {esm.shape[1]} embedding dimensions,")
    print("  only a very large effect would be detectable, so treat a weak result as")
    print("  'not shown', not as 'shown false'.")
    print("  A NEGATIVE rho that grows more negative as regularisation increases is the")
    print("  signature of the model latching onto the largest between-protein contrast in the")
    print("  training set rather than a physical signal.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

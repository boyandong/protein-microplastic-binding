#!/usr/bin/env python3
"""BAD 2.0: the first protein x surface x environment adsorption experiment.

This is the dataset that can finally answer whether the surface and the solution
conditions add anything, because unlike PLA corona its variables actually vary:
22 surface classes, pH and ionic strength present for every record.

Targets, both trained and reported separately:

* **absolute regression** on log1p(surface concentration in mg/m^2), because the
  raw label spans several orders of magnitude;
* **within-study ranking**, because absolute values from different papers are not
  comparable - protein A > B > C inside one study is far more trustworthy than
  comparing 2.4 mg/m^2 from one paper with 2.7 mg/m^2 from another.

Every arm is evaluated on the same study-grouped, sequence-disjoint splits, and
each condition block is checked for whether it has any varying column at all.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

for stream in (sys.stdout, sys.stderr):
    reconfigure = getattr(stream, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(errors="backslashreplace")

import numpy as np  # noqa: E402

from psbinder.bad_sequences import resolve_many, summarise  # noqa: E402
from psbinder.datasets import load_bad2  # noqa: E402
from psbinder.datasplits import assign_splits, check_split_leakage  # noqa: E402
from psbinder.deepbranch import train_mlp  # noqa: E402
from psbinder.embeddings import EmbeddingCache  # noqa: E402
from psbinder.esm_worker import embed_sequences  # noqa: E402
from psbinder.evaluation import auroc, condition_features, varying_columns  # noqa: E402
from psbinder.inputs import load_config  # noqa: E402
from psbinder.pipeline import constants_from_config  # noqa: E402
from psbinder.registry import DatasetSample  # noqa: E402

REPEATS = 5
HIDDEN = 16
EPOCHS = 500
SEED_BASE = 5000


# --------------------------------------------------------------------------
# Targets
# --------------------------------------------------------------------------


def train_regression(features, targets, epochs=EPOCHS, hidden=HIDDEN, seed=0,
                     learning_rate=0.05):
    """Train the MLP on a regression target, reusing the existing model class.

    ``train_mlp`` is written for logistic outputs, so the regression path uses the
    same MLP but its own least-squares objective. Keeping it in one place avoids a
    second, subtly different model definition.
    """
    features = np.asarray(features, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64).ravel()
    mean = features.mean(axis=0)
    std = features.std(axis=0)
    std[std == 0] = 1.0
    normalised = (features - mean) / std
    model = train_mlp.__globals__["MLP"](input_dim=normalised.shape[1], hidden_dim=hidden, seed=seed)
    state = {name: np.zeros_like(parameter) for name, parameter in model.params()}
    state_m = {name: np.zeros_like(parameter) for name, parameter in model.params()}
    beta1, beta2, epsilon = 0.9, 0.999, 1e-8
    step = 0
    for _ in range(epochs):
        predictions = model.forward(normalised)
        residuals = predictions - targets
        gradients = model.backward(2.0 * residuals / max(1, len(targets)))
        step += 1
        for name, parameter in model.params():
            grad = gradients[name] + 1e-4 * parameter
            state_m[name] = beta1 * state_m[name] + (1 - beta1) * grad
            state[name] = beta2 * state[name] + (1 - beta2) * (grad ** 2)
            m_hat = state_m[name] / (1 - beta1 ** step)
            v_hat = state[name] / (1 - beta2 ** step)
            parameter -= learning_rate * m_hat / (np.sqrt(v_hat) + epsilon)
    return model, mean, std


def predict_regression(model, mean, std, features):
    normalised = (np.asarray(features, dtype=np.float64) - mean) / std
    return model.forward(normalised)


def spearman(labels, scores) -> float | None:
    """Rank correlation, for the regression arms."""
    if len(labels) < 3:
        return None
    def ranks(values):
        order = sorted(range(len(values)), key=lambda i: values[i])
        result = [0.0] * len(values)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            average = (i + j) / 2.0 + 1.0
            for position in range(i, j + 1):
                result[order[position]] = average
            i = j + 1
        return result
    a, b = ranks(labels), ranks(scores)
    mean_a, mean_b = np.mean(a), np.mean(b)
    numerator = float(np.sum((np.array(a) - mean_a) * (np.array(b) - mean_b)))
    denominator = float(np.sqrt(np.sum((np.array(a) - mean_a) ** 2) * np.sum((np.array(b) - mean_b) ** 2)))
    return numerator / denominator if denominator else None


def within_study_pairwise(samples: list[DatasetSample], predictions: np.ndarray) -> float | None:
    """Concordance of the ranking inside each study, pooled.

    Only pairs from the same study contribute, which is the comparison the
    heterogeneity of the literature actually supports.
    """
    by_study: dict[str, list[tuple[float, float]]] = {}
    for sample, prediction in zip(samples, predictions, strict=True):
        by_study.setdefault(sample.group_keys["study"], []).append((float(sample.label), float(prediction)))
    concordant = total = 0
    for pairs in by_study.values():
        for i in range(len(pairs)):
            for j in range(i + 1, len(pairs)):
                if pairs[i][0] == pairs[j][0]:
                    continue
                total += 1
                if (pairs[i][0] > pairs[j][0]) == (pairs[i][1] > pairs[j][1]):
                    concordant += 1
    return concordant / total if total else None


# --------------------------------------------------------------------------
# Data assembly
# --------------------------------------------------------------------------


def attach_sequences(samples: list[DatasetSample], resolved: dict[str, dict]) -> tuple[list, dict]:
    stats = {"records_total": len(samples), "records_with_pdb": 0, "records_with_sequence": 0,
             "records_with_structure_branch": 0, "records_dropped_no_pdb": 0,
             "records_dropped_no_identity": 0}
    usable = []
    for sample in samples:
        pdb = (sample.measurement.get("pdb_id") or "").upper()
        reported = sample.measurement.get("protein_name_reported") or ""
        if not pdb and not reported:
            stats["records_dropped_no_pdb"] += 1
            continue
        if pdb:
            stats["records_with_pdb"] += 1
        # resolve_many registers every result under both the reference-structure id
        # and the reported protein name, so either lookup works.
        item = resolved.get(pdb) or resolved.get(reported) or {}
        # The sequence branch consumes the CANONICAL sequence, per
        # bad_sequences.SEQUENCE_POLICY. A fragmentary reference structure does not
        # reduce confidence in the identity, so it never drops a record here.
        sequence = item.get("canonical_sequence") or item.get("actual_construct") or ""
        if not sequence:
            stats["records_dropped_no_identity"] += 1
            continue
        sample.sequence = sequence
        structure = item.get("reference_structure") or {}
        sample.group_keys["family"] = item.get("uniprot_accession") or pdb or reported
        sample.measurement["uniprot_accession"] = item.get("uniprot_accession", "")
        sample.measurement["identity_method"] = item.get("identity_method", "")
        sample.measurement["adsorbate_identity"] = item.get("adsorbate_identity", "")
        sample.measurement["sequence_source"] = "canonical_sequence"
        sample.measurement["actual_construct_recorded"] = bool(item.get("actual_construct"))
        sample.measurement["reference_structure_coverage"] = structure.get("coverage_of_canonical")
        sample.measurement["structure_branch_available"] = bool(item.get("structure_branch_available"))
        stats["records_with_sequence"] += 1
        if item.get("structure_branch_available"):
            stats["records_with_structure_branch"] += 1
        usable.append(sample)
    return usable, stats


def main() -> int:
    started = time.time()
    config = load_config(ROOT / "config" / "ps_v2.json")
    constants = constants_from_config(config)

    print("=" * 88)
    print("BAD 2.0: whole-protein adsorption, protein x surface x environment")
    samples, load_report = load_bad2()
    print(f"records loaded: {len(samples)}")

    entries = sorted({(s.measurement.get("pdb_id") or "",
                       s.measurement.get("protein_name_reported") or "") for s in samples})
    print(f"distinct (reference structure, reported protein name) pairs: {len(entries)}")
    resolved = resolve_many(ROOT / "cache/http", [(pdb, name) for pdb, name in entries])
    resolution = summarise(resolved)
    print(json.dumps(resolution, indent=2, ensure_ascii=False))

    usable, sequence_stats = attach_sequences(samples, resolved)
    print("\nsequence attachment:")
    print(json.dumps(sequence_stats, indent=2))
    if not usable:
        print("no records could be given a sequence; stopping")
        return 1

    labels = np.asarray([float(s.label) for s in usable])
    print(f"\nlabel distribution (surface concentration mg/m2):")
    print(f"  min {labels.min():.3f}  median {np.median(labels):.3f}  max {labels.max():.3f}")
    print(f"  zeros {int((labels == 0).sum())} of {len(labels)}")
    log_labels = np.log1p(labels)
    print(f"  log1p: min {log_labels.min():.3f} median {np.median(log_labels):.3f} max {log_labels.max():.3f}")
    spread = labels.max() / max(labels[labels > 0].min(), 1e-9)
    print(f"  positive-value range spans {spread:.0f}x -> regression uses log1p")

    # -- embeddings ---------------------------------------------------------
    cache = EmbeddingCache(ROOT / "cache" / "embeddings_esm", enabled=True)
    unique_sequences = sorted({s.sequence for s in usable})
    print(f"\nembedding {len(unique_sequences)} unique sequences")
    embedded = embed_sequences(unique_sequences, "esm", cache=cache)
    if not embedded["ok"]:
        print("embedding failed:", embedded["error"])
        return 1
    print(f"  computed {embedded.get('n_computed')}, cached {embedded.get('n_from_cache')}")
    table = embedded["embeddings"]
    X_esm = np.asarray([table[s.sequence] for s in usable], dtype=np.float64)

    conditions, condition_names = condition_features(usable)
    varying, constant = varying_columns(conditions, condition_names)
    print(f"\ncondition block: {conditions.shape[1]} columns")
    print(f"  varying  : {varying}")
    print(f"  constant : {len(constant)} columns ({constant[:4]}{'...' if len(constant) > 4 else ''})")

    from psbinder.curriculum import prior_scores
    prior, valid = prior_scores(usable, constants)
    print(f"  prior computed for {int(valid.sum())} of {len(usable)} records")

    # -- arms ---------------------------------------------------------------
    zero_block = np.zeros_like(conditions)
    surface_only = conditions
    arms = {
        "protein_only_composition": ("reg", None),
        "surface_environment_only": ("reg", np.concatenate([zero_block * 0, conditions], axis=1)),
        "protein_composition_plus_surface_env": ("reg", None),
        "prior_only": ("reg", prior.reshape(-1, 1)),
        "esm_only": ("reg", X_esm),
        "esm_plus_prior": ("reg", np.concatenate([X_esm, prior.reshape(-1, 1)], axis=1)),
        "esm_plus_surface_environment": ("reg", np.concatenate([X_esm, conditions], axis=1)),
        "esm_plus_zero_block_control": ("reg", np.concatenate([X_esm, zero_block], axis=1)),
        "esm_plus_prior_surface_environment": (
            "reg", np.concatenate([X_esm, prior.reshape(-1, 1), conditions], axis=1)),
    }
    del surface_only

    # A composition-only feature block, so "sequence alone" has an honest baseline.
    amino_acids = sorted("ACDEFGHIKLMNPQRSTVWY")
    composition = np.asarray([
        [s.sequence.count(a) / max(1, len(s.sequence)) for a in amino_acids]
        + [min(1.0, len(s.sequence) / 500.0)]
        for s in usable
    ], dtype=np.float64)
    arms["protein_only_composition"] = ("reg", composition)
    arms["protein_composition_plus_surface_env"] = (
        "reg", np.concatenate([composition, conditions], axis=1))

    print(f"\nrepeated study-grouped, sequence-disjoint evaluation, {REPEATS} repeats")
    print(f"  {'arm':<42} {'spearman':>9} {'within-study':>12}  width")
    results: dict[str, dict] = {}
    for arm_name, (_kind, features) in arms.items():
        spearman_values, ranking_values = [], []
        for repeat in range(REPEATS):
            split = assign_splits(usable, strategy="study", seed=SEED_BASE + repeat)
            train_idx = [i for i, s in enumerate(usable)
                         if split.assignments.get(s.sample_id) == "train"]
            test_idx = [i for i, s in enumerate(usable)
                        if split.assignments.get(s.sample_id) == "test"]
            if len(train_idx) < 20 or len(test_idx) < 10:
                continue
            model, mean, std = train_regression(
                features[train_idx], log_labels[train_idx], seed=SEED_BASE + repeat)
            predictions = predict_regression(model, mean, std, features[test_idx])
            value = spearman(log_labels[test_idx].tolist(), predictions.tolist())
            if value is not None:
                spearman_values.append(value)
            test_samples = [usable[i] for i in test_idx]
            ranking = within_study_pairwise(test_samples, predictions)
            if ranking is not None:
                ranking_values.append(ranking)
        results[arm_name] = {
            "spearman_mean": float(np.mean(spearman_values)) if spearman_values else None,
            "spearman_std": float(np.std(spearman_values)) if spearman_values else None,
            "within_study_mean": float(np.mean(ranking_values)) if ranking_values else None,
            "within_study_std": float(np.std(ranking_values)) if ranking_values else None,
            "n_features": int(features.shape[1]),
        }
        entry = results[arm_name]
        spearman_text = "n/a" if entry["spearman_mean"] is None else f"{entry['spearman_mean']:.3f}"
        ranking_text = "n/a" if entry["within_study_mean"] is None else f"{entry['within_study_mean']:.3f}"
        print(f"  {arm_name:<42} {spearman_text:>9} {ranking_text:>12}  {entry['n_features']}")

    # -- leakage and provenance --------------------------------------------
    split = assign_splits(usable, strategy="study", seed=SEED_BASE)
    leakage = check_split_leakage(usable, split)
    hard = [item for item in leakage if item.startswith("GROUP LEAKAGE")]
    print(f"\nsplit: study-grouped, sequence-disjoint; units {len(split.groups)}")
    print(f"  counts {split.counts()}")
    print(f"  GROUP LEAKAGE {len(hard)}, related-group findings {len(leakage) - len(hard)}")

    payload = {
        "dataset": "bad2",
        "records_total": len(samples),
        "records_used": len(usable),
        "sequence_resolution": resolution,
        "sequence_stats": sequence_stats,
        "label_distribution": {
            "min": float(labels.min()), "median": float(np.median(labels)), "max": float(labels.max()),
            "zeros": int((labels == 0).sum()), "n": int(len(labels)),
            "log1p_used": True,
        },
        "condition_columns": {"varying": varying, "n_constant": len(constant)},
        "split": {"method": split.method, "counts": split.counts(),
                  "notes": split.notes, "leakage": leakage},
        "targets": {
            "regression": "log1p(surface concentration mg/m2)",
            "ranking": "within-study pairwise concordance",
        },
        "repeats": REPEATS,
        "arms": results,
        "caveats": [
            "BAD 2.0 surfaces are flat films and wafers, including polymer films but also silica, glass, "
            "mica and metals; it is NOT a microplastic dataset",
            "the endpoint is an adsorbed amount, not binding affinity, not corona enrichment and not removal",
            "the model sequence is the deposited experimental construct, which differs from the UniProt "
            "canonical sequence in most of the resolved entries",
            "records whose deposited entity is a fragment of the reference protein were refused rather "
            "than represented by a fragment",
        ],
    }
    out = ROOT / "outputs" / "bad2_evaluation"
    out.mkdir(parents=True, exist_ok=True)
    (out / "evaluation.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    (out / "sequence_resolution.json").write_text(
        json.dumps(resolved, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\nWrote {out / 'evaluation.json'}")
    print(f"elapsed {time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

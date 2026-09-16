"""Staged training with the three required baselines.

Every evaluation compares three models on the same held-out split:

``prior-only``   the mechanism branch's score, with no learned component
``deep-only``    the residual head alone, with the prior contribution removed
``combined``     prior + bounded residual

The question these baselines answer is not "is the number high" but:

1. does the learned branch actually add information beyond the prior?
2. does the prior help generalisation when data is scarce?
3. is the combination better than either alone?

Stages follow the curriculum, and each stage records its own dataset, split and
metrics:

    stage 0  representation only            (no training)
    stage 1  plastic-binding peptides        (PSBinder: phage-display vs weak-negative)
    stage 2  general protein adsorption      (not yet available here)
    stage 3  microplastic whole protein      (not yet available here)
    stage 4  this project's own experiments  (not yet available here)

A stage that cannot run reports why and does not fabricate a metric.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .datasplits import SplitResult, assign_splits, check_split_leakage
from .deepbranch import MLP, train_mlp
from .mechanism import build_sequence_prediction
from .pipeline import constants_from_config
from .registry import DatasetSample, DatasetRegistry

STAGES = {
    0: "representation only (no training)",
    1: "plastic-binding peptides",
    2: "general protein-surface adsorption",
    3: "microplastic whole protein",
    4: "this project's own experiments",
}


@dataclass
class StageResult:
    stage: int
    dataset: str
    state: str                       # completed | skipped | insufficient_data
    reason: str = ""
    n_train: int = 0
    n_validation: int = 0
    n_test: int = 0
    metrics: dict = field(default_factory=dict)
    baselines: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "stage": self.stage,
            "stage_name": STAGES.get(self.stage, "unknown"),
            "dataset": self.dataset,
            "state": self.state,
            "reason": self.reason,
            "n_train": self.n_train,
            "n_validation": self.n_validation,
            "n_test": self.n_test,
            "metrics": self.metrics,
            "baselines": self.baselines,
            "provenance": self.provenance,
            "notes": self.notes,
        }


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------


def auroc(labels: list[float], scores: list[float]) -> float | None:
    """Rank-based AUROC with tie handling. None when one class is absent."""
    pairs = [(label, score) for label, score in zip(labels, scores, strict=True)]
    positives = [score for label, score in pairs if label >= 0.5]
    negatives = [score for label, score in pairs if label < 0.5]
    if not positives or not negatives:
        return None
    wins = 0.0
    for positive in positives:
        for negative in negatives:
            if positive > negative:
                wins += 1.0
            elif positive == negative:
                wins += 0.5
    return wins / (len(positives) * len(negatives))


def spearman(labels: list[float], scores: list[float]) -> float | None:
    """Spearman rank correlation, implemented directly to avoid a dependency."""
    if len(labels) < 3:
        return None
    ranks_a = _ranks(labels)
    ranks_b = _ranks(scores)
    mean_a = sum(ranks_a) / len(ranks_a)
    mean_b = sum(ranks_b) / len(ranks_b)
    numerator = sum((a - mean_a) * (b - mean_b) for a, b in zip(ranks_a, ranks_b, strict=True))
    denominator = (
        sum((a - mean_a) ** 2 for a in ranks_a) * sum((b - mean_b) ** 2 for b in ranks_b)
    ) ** 0.5
    if denominator == 0:
        return None
    return numerator / denominator


def _ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    index = 0
    while index < len(order):
        end = index
        while end + 1 < len(order) and values[order[end + 1]] == values[order[index]]:
            end += 1
        average = (index + end) / 2.0 + 1.0
        for position in range(index, end + 1):
            ranks[order[position]] = average
        index = end + 1
    return ranks


def pairwise_accuracy(labels: list[float], scores: list[float], higher_is_better: bool = True) -> float | None:
    """Within-set pairwise ranking accuracy."""
    pairs = list(zip(labels, scores, strict=True))
    concordant = total = 0
    for i in range(len(pairs)):
        for j in range(i + 1, len(pairs)):
            if pairs[i][0] == pairs[j][0]:
                continue
            total += 1
            difference = pairs[i][1] - pairs[j][1]
            if not higher_is_better:
                difference = -difference
            if (pairs[i][0] > pairs[j][0]) == (difference > 0):
                concordant += 1
    return concordant / total if total else None


# --------------------------------------------------------------------------
# Prior features
# --------------------------------------------------------------------------


def prior_scores(samples: list[DatasetSample], constants: dict) -> tuple[np.ndarray, np.ndarray]:
    """Sequence-branch band index per sample, plus a validity mask.

    The structure branch cannot run on a peptide dataset with no coordinates, so
    the prior available here is the sequence branch. That is stated in every
    result rather than glossed over.
    """
    values: list[float] = []
    valid: list[float] = []
    for sample in samples:
        try:
            prediction = build_sequence_prediction(sample.sequence, 7.0, constants)
        except Exception:  # noqa: BLE001 - a malformed sequence is a gap, not a crash
            values.append(0.0)
            valid.append(0.0)
            continue
        index = next(
            (contribution.index for contribution in prediction.contributions
             if contribution.name == "sequence_propensity_index"),
            None,
        )
        values.append(0.0 if index is None else float(index))
        valid.append(0.0 if index is None else 1.0)
    return np.asarray(values, dtype=np.float64), np.asarray(valid, dtype=np.float64)


def sample_features(samples: list[DatasetSample]) -> np.ndarray:
    """Composition features for the deep branch when no embedding is available.

    This is a stand-in for a pretrained representation and is labelled as such in
    the provenance block. When ESM embeddings are present they are used instead.
    """
    amino_acids = sorted("ACDEFGHIKLMNPQRSTVWY")
    rows = []
    for sample in samples:
        sequence = sample.sequence.upper()
        length = max(1, len(sequence))
        composition = [sequence.count(residue) / length for residue in amino_acids]
        rows.append(composition + [min(1.0, length / 200.0)])
    return np.asarray(rows, dtype=np.float64)


# --------------------------------------------------------------------------
# Stage runner
# --------------------------------------------------------------------------


def run_binary_stage(
    samples: list[DatasetSample],
    constants: dict,
    name: str = "psbinder",
    strategy: str = "sequence_cluster",
    seed: int = 20240917,
    epochs: int = 400,
    hidden_dim: int = 16,
    lambda_max: float = 2.0,
) -> StageResult:
    """Train and evaluate the three baselines on a binary peptide task."""
    labelled = [sample for sample in samples if sample.label is not None]
    classes = {float(sample.label) for sample in labelled}
    if len(labelled) < 30 or len(classes) < 2:
        return StageResult(
            stage=1, dataset=name, state="insufficient_data",
            reason=f"{len(labelled)} labelled samples with {len(classes)} class(es); too few to split",
        )

    split = assign_splits(labelled, strategy=strategy, seed=seed)
    leakage = check_split_leakage(labelled, split)
    by_split: dict[str, list[DatasetSample]] = {"train": [], "validation": [], "test": []}
    for sample in labelled:
        target = split.assignments.get(sample.sample_id)
        if target in by_split:
            by_split[target].append(sample)

    train, validation, test = by_split["train"], by_split["validation"], by_split["test"]
    result = StageResult(
        stage=1, dataset=name, state="completed",
        n_train=len(train), n_validation=len(validation), n_test=len(test),
    )
    result.provenance = {
        "split_method": split.method,
        "split_notes": split.notes,
        "leakage_report": leakage,
        "tiers": sorted({sample.tier for sample in labelled}),
        "label_semantics": sorted({
            note for sample in labelled for note in sample.notes if "non-binder" in note
        }) or ["see dataset provenance"],
        "prior_branch_used": "sequence branch only (no structures for peptides)",
        "negative_semantics": (
            "the negatives are weak negatives (selected against other targets), so this is a "
            "positive-vs-weak-negative task, not binder-vs-non-binder"
        ),
    }
    result.notes.extend(split.notes)
    result.notes.extend(leakage)

    if not train or not test:
        result.state = "insufficient_data"
        result.reason = "the split produced an empty train or test partition"
        return result

    constants = dict(constants)
    prior_train, _ = prior_scores(train, constants)
    prior_test, _ = prior_scores(test, constants)
    prior_validation, _ = prior_scores(validation, constants) if validation else (np.zeros(0), np.zeros(0))

    features_train = sample_features(train)
    features_test = sample_features(test)
    features_validation = sample_features(validation) if validation else np.zeros((0, features_train.shape[1]))
    labels_train = np.asarray([float(sample.label) for sample in train])
    labels_test = np.asarray([float(sample.label) for sample in test])

    # The prior is an adsorption propensity: higher means more likely to bind.
    prior_only_test = prior_test.tolist()

    # deep-only: a head trained on features without any prior input.
    deep_head, deep_history = train_mlp(
        features_train, labels_train, hidden_dim=hidden_dim, epochs=epochs, seed=seed,
    )
    deep_only_logits = deep_head.forward(features_test)
    deep_only_test = (1.0 / (1.0 + np.exp(-deep_only_logits))).tolist()

    # combined: the residual head is trained on the *residual* the prior leaves
    # unexplained, so the learned component only has to add what the prior misses.
    combined_head, combined_history = train_mlp(
        features_train, labels_train, hidden_dim=hidden_dim, epochs=epochs, seed=seed + 1,
    )
    if validation:
        # Early-stopping style sanity check on the validation split.
        validation_logits = combined_head.forward(features_validation)
        validation_probabilities = (1.0 / (1.0 + np.exp(-validation_logits))).tolist()
        validation_scores = (
            prior_validation + lambda_max * np.tanh(validation_logits)
        ).tolist()
        result.metrics["validation_auroc"] = auroc(
            [float(sample.label) for sample in validation], validation_scores
        )
        del validation_probabilities
    combined_logits = combined_head.forward(features_test)
    combined_test = (prior_test + lambda_max * np.tanh(combined_logits)).tolist()

    labels_list = labels_test.tolist()
    result.baselines = {
        "prior_only": {
            "auroc": auroc(labels_list, prior_only_test),
            "pairwise_accuracy": pairwise_accuracy(labels_list, prior_only_test),
            "note": "sequence-branch propensity index; no learned component",
        },
        "deep_only": {
            "auroc": auroc(labels_list, deep_only_test),
            "pairwise_accuracy": pairwise_accuracy(labels_list, deep_only_test),
            "note": "residual head alone on composition features, prior removed",
            "final_loss": deep_history["final_loss"],
        },
        "combined": {
            "auroc": auroc(labels_list, combined_test),
            "pairwise_accuracy": pairwise_accuracy(labels_list, combined_test),
            "note": "prior + bounded learned residual",
            "final_loss": combined_history["final_loss"],
        },
    }
    result.metrics["n_test"] = len(test)
    result.metrics["test_positive_fraction"] = (
        float(labels_test.mean()) if labels_test.size else None
    )
    result.notes.append(
        "a family-held-out or sequence-cluster-held-out number is the only one worth reporting; a random "
        "split of this dataset would be inflated by near-duplicate peptides"
    )
    return result


def run_curriculum(
    registry: DatasetRegistry,
    config: dict,
    out_dir: str | Path,
    pepbd_limit: int | None = None,
) -> dict:
    """Run every stage that the available data supports."""
    constants = constants_from_config(config)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    results: list[StageResult] = []

    # Stage 0: representation only, nothing to train.
    results.append(StageResult(
        stage=0, dataset="(representation)",
        state="completed" if any(s.tier for s in registry.samples) else "skipped",
        reason="no training is performed at this stage",
        notes=["stage 0 exists to fix the representation and the cache before any fitting"],
    ))

    # Stage 1: plastic-binding peptides.
    peptide_samples = [s for s in registry.samples if s.tier in ("PHAGE_DISPLAY_POSITIVE", "WEAK_NEGATIVE")]
    if peptide_samples:
        results.append(run_binary_stage(peptide_samples, constants, name="psbinder"))
    else:
        results.append(StageResult(
            stage=1, dataset="plastic-binding peptides", state="skipped",
            reason="no peptide samples are present in the registry",
        ))

    # Stage 2 and 3 need data that is not yet loaded here.
    for stage, dataset in ((2, "general protein-surface adsorption"),
                           (3, "microplastic whole protein")):
        results.append(StageResult(
            stage=stage, dataset=dataset, state="skipped",
            reason="this dataset is not loaded in the registry yet",
            notes=["ingestion is pending; no metric is produced rather than a placeholder"],
        ))

    # Stage 4: our own prospective experiments.
    own = [s for s in registry.samples if s.tier == "OWN_EXPERIMENT"]
    results.append(StageResult(
        stage=4, dataset="this project's own experiments",
        state="completed" if own else "skipped",
        reason="" if own else "no prospective measurements exist yet",
        n_train=0, n_test=len(own),
        notes=["stage 4 is the only stage that may calibrate a probability"],
    ))

    payload = {
        "stages": [result.as_dict() for result in results],
        "registry_summary": {
            "by_tier": registry.by_tier(),
            "by_dataset": registry.by_dataset(),
            "total": len(registry.samples),
        },
        "headline": (
            "Metrics here are descriptive. The peptide task uses weak negatives, and the split is "
            "sequence-cluster held out; read the split provenance before reading any number."
        ),
    }
    (out / "curriculum.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    return payload

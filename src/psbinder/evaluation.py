"""Grouped evaluation of the deep branch against the prior, across datasets.

Answers the questions the project actually needs answered, rather than producing a
single impressive number:

1. does the learned branch add information beyond the prior?
2. does the prior help when data is scarce?
3. does the combination beat either alone?
4. do the plastic state and the environment add anything at all?

Discipline enforced here:

* every metric is computed on a **grouped held-out split** (protein family or
  study), repeated over several partitions, and reported as mean +/- spread;
* the split provenance and label semantics are printed next to every number;
* controls are included: shuffled embeddings and a shuffled prior, so a gain can
  be distinguished from noise;
* condition ablations are run explicitly, because "pH probably matters" is a
  claim that needs a held-out improvement behind it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .curriculum import auroc, prior_scores, sample_features
from .datasplits import assign_splits, check_split_leakage
from .deepbranch import train_mlp
from .pipeline import constants_from_config
from .registry import DatasetSample


@dataclass
class Arm:
    """One feature configuration, so the ablation is explicit."""

    name: str
    use_prior: bool = False
    use_embedding: bool = False
    use_polymer: bool = False
    use_environment: bool = False
    use_structure: bool = False
    use_zero_block: bool = False       # same width as the context block, all zeros
    description: str = ""


def varying_columns(features: np.ndarray, names: list[str]) -> tuple[list[str], list[str]]:
    """Split feature columns into those that vary across samples and those that do not.

    A column that is constant across every sample cannot carry information. It can
    still change a model's optimisation trajectory by widening the input, which is
    why an ablation that adds constant columns needs a same-width zero-block
    control before any improvement may be called an information gain.
    """
    varying, constant = [], []
    for index in range(features.shape[1]):
        name = names[index] if index < len(names) else f"col{index}"
        if len(np.unique(features[:, index])) > 1:
            varying.append(name)
        else:
            constant.append(name)
    return varying, constant


@dataclass
class ArmResult:
    arm: str
    description: str
    auroc_mean: float | None = None
    auroc_std: float | None = None
    auroc_values: list[float] = field(default_factory=list)
    n_features: int = 0
    n_test_mean: float = 0.0

    def as_dict(self) -> dict:
        return {
            "arm": self.arm,
            "description": self.description,
            "auroc_mean": self.auroc_mean,
            "auroc_std": self.auroc_std,
            "auroc_values": [round(v, 4) for v in self.auroc_values],
            "n_features": self.n_features,
            "n_test_mean": self.n_test_mean,
        }


def condition_features(samples: list[DatasetSample]) -> tuple[np.ndarray, list[str]]:
    """Polymer, surface-state and environment descriptors with missingness flags.

    The surface state is included because "pristine versus photoaged plastic" is a
    material property that genuinely varies in the PLA dataset, while pH and ionic
    strength do not (they are not stated in that source). Leaving the state out
    would make the context block entirely constant, which is what happened in the
    first version of this evaluation.
    """
    polymers = sorted({s.polymer for s in samples})
    names = [f"polymer_{p}" for p in polymers]
    states = sorted({str(s.conditions.get("surface_state") or "") for s in samples})
    states = [state for state in states if state]
    names.extend(f"surface_state_{state}" for state in states)
    rows = []
    for sample in samples:
        row = [1.0 if sample.polymer == p else 0.0 for p in polymers]
        state = str(sample.conditions.get("surface_state") or "")
        row.extend(1.0 if state == candidate else 0.0 for candidate in states)
        conditions = sample.conditions
        for key, scale in (("ph", 7.0), ("ionic_strength_m", 0.1),
                           ("temperature_c", 25.0), ("protein_concentration_mg_ml", 1.0),
                           ("incubation_time_h", 24.0)):
            value = conditions.get(key)
            row.append(0.0 if value is None else float(value) / scale)
            row.append(1.0 if value is None else 0.0)
            if not any(name.startswith(key) for name in names):
                names.append(key)
                names.append(f"{key}__missing")
        rows.append(row)
    return np.asarray(rows, dtype=np.float64), names


def _assemble(
    samples: list[DatasetSample],
    arm: Arm,
    prior: np.ndarray,
    embedding: np.ndarray | None,
    conditions: np.ndarray,
    structure: np.ndarray | None,
) -> np.ndarray:
    blocks = []
    if arm.use_embedding:
        if embedding is None:
            raise ValueError(f"arm '{arm.name}' needs embeddings but none were supplied")
        blocks.append(embedding)
    if arm.use_zero_block:
        # Same width as the context block, all zeros. This is the control that
        # separates "the model had more input columns" from "the additional
        # columns carried information".
        blocks.append(np.zeros_like(conditions))
    elif arm.use_polymer or arm.use_environment:
        blocks.append(conditions)
    if arm.use_structure:
        if structure is None:
            raise ValueError(f"arm '{arm.name}' needs structure features but none were supplied")
        blocks.append(structure)
    if not blocks:
        blocks.append(np.zeros((len(samples), 1)))
    return np.concatenate(blocks, axis=1)


def evaluate_arms(
    samples: list[DatasetSample],
    arms: list[Arm],
    embeddings_by_sequence: dict[str, list[float]] | None,
    constants: dict,
    strategy: str = "family",
    repeats: int = 5,
    epochs: int = 400,
    hidden_dim: int = 16,
    lambda_max: float = 2.0,
    seed_base: int = 1000,
    shuffle_prior: bool = False,
    shuffle_embedding: bool = False,
) -> tuple[list[ArmResult], dict]:
    """Repeated grouped evaluation. Returns (arm results, provenance)."""
    labelled = [s for s in samples if s.label is not None]
    labels = np.asarray([float(s.label) for s in labelled])
    prior, _ = prior_scores(labelled, constants)
    conditions, condition_names = condition_features(labelled)

    embedding = None
    if embeddings_by_sequence is not None:
        rows = []
        for sample in labelled:
            vector = embeddings_by_sequence.get(sample.sequence)
            rows.append(vector if vector is not None else [0.0] * 1)
        width = max(len(r) for r in rows)
        embedding = np.asarray(
            [r + [0.0] * (width - len(r)) for r in rows], dtype=np.float64
        )

    rng = np.random.default_rng(seed_base)
    if shuffle_prior:
        prior = prior[rng.permutation(len(prior))]
    if shuffle_embedding and embedding is not None:
        embedding = embedding[rng.permutation(len(embedding))]

    results: list[ArmResult] = []
    for arm in arms:
        features = _assemble(labelled, arm, prior, embedding, conditions, None)
        arm_result = ArmResult(arm=arm.name, description=arm.description,
                               n_features=int(features.shape[1]))
        for repeat in range(repeats):
            split = assign_splits(labelled, strategy=strategy, seed=seed_base + repeat)
            train_idx = [i for i, s in enumerate(labelled)
                         if split.assignments.get(s.sample_id) == "train"]
            test_idx = [i for i, s in enumerate(labelled)
                        if split.assignments.get(s.sample_id) == "test"]
            if len(train_idx) < 10 or len(test_idx) < 5:
                continue
            head, _history = train_mlp(
                features[train_idx], labels[train_idx],
                hidden_dim=hidden_dim, epochs=epochs, seed=seed_base + repeat,
            )
            logits = head.forward(features[test_idx])
            if arm.use_prior:
                scores = prior[test_idx] + lambda_max * np.tanh(logits)
            else:
                scores = 1.0 / (1.0 + np.exp(-logits))
            value = auroc(labels[test_idx].tolist(), scores.tolist())
            if value is not None:
                arm_result.auroc_values.append(value)
            arm_result.n_test_mean = len(test_idx)
        if arm_result.auroc_values:
            arm_result.auroc_mean = float(np.mean(arm_result.auroc_values))
            arm_result.auroc_std = float(np.std(arm_result.auroc_values))
        results.append(arm_result)

    # A prior-only arm is not trained, so it is computed directly per split.
    if any(arm.use_prior and not arm.use_embedding and arm.name == "prior_only" for arm in arms):
        pass

    provenance = {
        "split_strategy": strategy,
        "repeats": repeats,
        "grouping_unit": "protein family or study, never split",
        "condition_feature_names": condition_names,
        "shuffled_prior_control": shuffle_prior,
        "shuffled_embedding_control": shuffle_embedding,
        "n_samples": len(labelled),
        "label_balance": {
            "positive": int(labels.sum()),
            "negative": int((1 - labels).sum()),
        },
    }
    return results, provenance


def prior_only_arm(samples: list[DatasetSample], constants: dict,
                   strategy: str = "family", repeats: int = 5,
                   seed_base: int = 1000) -> ArmResult:
    """The prior with no training at all, evaluated on the same splits."""
    labelled = [s for s in samples if s.label is not None]
    labels = np.asarray([float(s.label) for s in labelled])
    prior, _ = prior_scores(labelled, constants)
    result = ArmResult(arm="prior_only", description="mechanism prior, no training",
                       n_features=1)
    for repeat in range(repeats):
        split = assign_splits(labelled, strategy=strategy, seed=seed_base + repeat)
        test_idx = [i for i, s in enumerate(labelled)
                    if split.assignments.get(s.sample_id) == "test"]
        if len(test_idx) < 5:
            continue
        value = auroc(labels[test_idx].tolist(), prior[test_idx].tolist())
        if value is not None:
            result.auroc_values.append(value)
        result.n_test_mean = len(test_idx)
    if result.auroc_values:
        result.auroc_mean = float(np.mean(result.auroc_values))
        result.auroc_std = float(np.std(result.auroc_values))
    return result


def leakage_for(samples: list[DatasetSample], strategy: str) -> list[str]:
    split = assign_splits(samples, strategy=strategy, seed=1000)
    return check_split_leakage(samples, split)


def write_report(path: str | Path, payload: dict) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                      encoding="utf-8")
    return target

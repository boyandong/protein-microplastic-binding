"""Learned branch and prior + residual fusion.

Fusion form
-----------
    residual_logit = lambda_max * tanh( head([protein_embedding, plastic_context]) )
    final_logit    = prior_logit + residual_logit
    final_prob     = sigmoid(final_logit)

Why an additive residual instead of concatenating prior features into one MLP:

* the prior stays independently readable, so "known mechanism" and "learned
  correction" can be reported side by side;
* the size of the learned correction is bounded by ``lambda_max``, which is what
  keeps a small dataset from producing a wildly overconfident head;
* if the trained head explains nothing, its residual goes to zero and the system
  degrades gracefully to the prior rather than to noise;
* it matches the project's purpose: the residual is exactly "what our current
  mechanism cannot explain", which is the signal worth looking at.

This is a deliberately small model. With no calibrated adsorption dataset
available, the honest deliverable is the *architecture* plus a declared
``insufficient data`` state, not a number that looks like accuracy.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .embeddings import context_vector
from .geometry import clamp
from .layers import rating_from_index
from .models import Environment, ExposureAnalysis, PlasticSurface

MODEL_STATE_NOT_TRAINED = "not_trained"
MODEL_STATE_TRAINED = "trained"
MODEL_STATE_INSUFFICIENT_DATA = "insufficient_data"


def sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1.0 + exponential)


def logit(probability: float) -> float:
    probability = min(max(probability, 1e-6), 1 - 1e-6)
    return math.log(probability / (1 - probability))


# --------------------------------------------------------------------------
# A small numpy MLP
# --------------------------------------------------------------------------


@dataclass
class MLP:
    """Two-layer MLP with tanh activations and manual backpropagation.

    Implemented in numpy on purpose: the reference runtime has no PyTorch, and a
    small transparent model is preferable to an opaque one for a branch whose job
    is to expose an unexplained residual.
    """

    input_dim: int
    hidden_dim: int = 32
    seed: int = 0

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        scale = 1.0 / math.sqrt(max(1, self.input_dim))
        self.w1 = rng.normal(0.0, scale, size=(self.input_dim, self.hidden_dim))
        self.b1 = np.zeros(self.hidden_dim)
        self.w2 = rng.normal(0.0, 1.0 / math.sqrt(self.hidden_dim), size=(self.hidden_dim, 1))
        self.b2 = np.zeros(1)
        self._cache: dict[str, np.ndarray] = {}

    def params(self) -> list[tuple[str, np.ndarray]]:
        return [("w1", self.w1), ("b1", self.b1), ("w2", self.w2), ("b2", self.b2)]

    def forward(self, features: np.ndarray) -> np.ndarray:
        hidden = np.tanh(features @ self.w1 + self.b1)
        output = (hidden @ self.w2 + self.b2).ravel()
        self._cache = {"features": features, "hidden": hidden}
        return output

    def backward(self, grad_output: np.ndarray) -> dict[str, np.ndarray]:
        features = self._cache["features"]
        hidden = self._cache["hidden"]
        grad_output = grad_output.reshape(-1, 1)
        grad_w2 = hidden.T @ grad_output
        grad_b2 = grad_output.sum(axis=0)
        grad_hidden = (grad_output @ self.w2.T) * (1.0 - hidden ** 2)
        grad_w1 = features.T @ grad_hidden
        grad_b1 = grad_hidden.sum(axis=0)
        return {"w1": grad_w1, "b1": grad_b1, "w2": grad_w2, "b2": grad_b2}

    def to_dict(self) -> dict:
        return {
            "input_dim": int(self.input_dim),
            "hidden_dim": int(self.hidden_dim),
            "w1": self.w1.tolist(),
            "b1": self.b1.tolist(),
            "w2": self.w2.tolist(),
            "b2": self.b2.tolist(),
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "MLP":
        model = cls(input_dim=int(payload["input_dim"]), hidden_dim=int(payload["hidden_dim"]))
        model.w1 = np.asarray(payload["w1"], dtype=np.float64)
        model.b1 = np.asarray(payload["b1"], dtype=np.float64)
        model.w2 = np.asarray(payload["w2"], dtype=np.float64)
        model.b2 = np.asarray(payload["b2"], dtype=np.float64)
        return model


def train_mlp(
    features: np.ndarray,
    targets: np.ndarray,
    hidden_dim: int = 32,
    epochs: int = 600,
    learning_rate: float = 0.05,
    weight_decay: float = 1e-4,
    seed: int = 0,
    sample_weights: np.ndarray | None = None,
) -> tuple[MLP, dict]:
    """Train the residual head on binary targets. Returns (model, history)."""
    features = np.asarray(features, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64).ravel()
    if features.ndim != 2 or features.shape[0] != targets.shape[0] or features.shape[0] == 0:
        raise ValueError("features and targets must be non-empty and aligned")
    weights = np.ones_like(targets) if sample_weights is None else np.asarray(sample_weights, dtype=np.float64)
    model = MLP(input_dim=features.shape[1], hidden_dim=hidden_dim, seed=seed)
    state = {name: np.zeros_like(parameter) for name, parameter in model.params()}
    state_m = {name: np.zeros_like(parameter) for name, parameter in model.params()}
    beta1, beta2, epsilon = 0.9, 0.999, 1e-8
    history: list[float] = []
    step = 0
    for _epoch in range(epochs):
        logits = model.forward(features)
        probabilities = 1.0 / (1.0 + np.exp(-logits))
        # weighted binary cross-entropy, normalised by the weight mass
        weight_mass = float(weights.sum())
        loss = -float(
            (weights * (targets * np.log(probabilities + 1e-12)
                        + (1 - targets) * np.log(1 - probabilities + 1e-12))).sum() / weight_mass
        )
        history.append(loss)
        grad_logits = (probabilities - targets) * weights / weight_mass
        grads = model.backward(grad_logits)
        step += 1
        for name, parameter in model.params():
            grad = grads[name] + weight_decay * parameter
            state_m[name] = beta1 * state_m[name] + (1 - beta1) * grad
            state[name] = beta2 * state[name] + (1 - beta2) * (grad ** 2)
            m_hat = state_m[name] / (1 - beta1 ** step)
            v_hat = state[name] / (1 - beta2 ** step)
            parameter -= learning_rate * m_hat / (np.sqrt(v_hat) + epsilon)
    return model, {
        "epochs": epochs,
        "final_loss": history[-1] if history else None,
        "initial_loss": history[0] if history else None,
        "n_samples": int(features.shape[0]),
    }


# --------------------------------------------------------------------------
# Learned branch state
# --------------------------------------------------------------------------


@dataclass
class DeepModel:
    """A trained (or deliberately untrained) learned branch."""

    state: str = MODEL_STATE_NOT_TRAINED
    backend: str = "structural"
    embedding_dim: int = 256
    hidden_dim: int = 32
    lambda_max: float = 2.0
    head: MLP | None = None
    feature_mean: np.ndarray | None = None
    feature_std: np.ndarray | None = None
    training: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def ready(self) -> bool:
        return self.state == MODEL_STATE_TRAINED and self.head is not None

    def to_dict(self) -> dict:
        return {
            "state": self.state,
            "backend": self.backend,
            "embedding_dim": self.embedding_dim,
            "hidden_dim": self.hidden_dim,
            "lambda_max": self.lambda_max,
            "head": self.head.to_dict() if self.head else None,
            "feature_mean": None if self.feature_mean is None else self.feature_mean.tolist(),
            "feature_std": None if self.feature_std is None else self.feature_std.tolist(),
            "training": self.training,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "DeepModel":
        model = cls(
            state=payload.get("state", MODEL_STATE_NOT_TRAINED),
            backend=payload.get("backend", "structural"),
            embedding_dim=int(payload.get("embedding_dim", 256)),
            hidden_dim=int(payload.get("hidden_dim", 32)),
            lambda_max=float(payload.get("lambda_max", 2.0)),
            training=dict(payload.get("training", {})),
            notes=list(payload.get("notes", [])),
        )
        if payload.get("head"):
            model.head = MLP.from_dict(payload["head"])
        if payload.get("feature_mean"):
            model.feature_mean = np.asarray(payload["feature_mean"], dtype=np.float64)
        if payload.get("feature_std"):
            model.feature_std = np.asarray(payload["feature_std"], dtype=np.float64)
        return model

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> "DeepModel":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass
class LearnedResult:
    """What the learned branch contributed, stated in the same units as the prior."""

    state: str
    residual_logit: float = 0.0
    lambda_max: float = 2.0
    backend: str = "structural"
    capability: dict = field(default_factory=dict)
    embedding_info: dict = field(default_factory=dict)
    context_names: list[str] = field(default_factory=list)
    context_missing: list[str] = field(default_factory=list)
    uncertainty_logit: float | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def contributed(self) -> bool:
        return self.state == MODEL_STATE_TRAINED

    def as_dict(self) -> dict:
        return {
            "state": self.state,
            "residual_logit": self.residual_logit,
            "lambda_max": self.lambda_max,
            "backend": self.backend,
            "capability": self.capability,
            "embedding_info": self.embedding_info,
            "context_names": self.context_names,
            "context_missing": self.context_missing,
            "uncertainty_logit": self.uncertainty_logit,
            "notes": self.notes,
        }


def feature_vector(
    embedding: np.ndarray,
    surface: PlasticSurface,
    environment: Environment,
    constants: dict[str, float],
) -> tuple[np.ndarray, list[str], list[str]]:
    context, names, missing = context_vector(surface, environment, constants)
    return np.concatenate([embedding, context]), names, missing


def evaluate_learned_branch(
    model: DeepModel,
    embedding: np.ndarray | None,
    surface: PlasticSurface,
    environment: Environment,
    constants: dict[str, float],
    capability: dict | None = None,
    embedding_info: dict | None = None,
) -> LearnedResult:
    """Run the learned branch, or say clearly that it did not run."""
    capability = capability or {"name": f"embedding:{model.backend}", "state": "unavailable",
                                "reason": "no capability record supplied"}
    if embedding is None:
        return LearnedResult(
            state="unavailable",
            lambda_max=model.lambda_max,
            backend=model.backend,
            capability=capability,
            embedding_info=embedding_info or {},
            notes=["no protein representation was produced, so the learned branch contributed nothing"],
        )
    features, context_names, context_missing = feature_vector(embedding, surface, environment, constants)
    if not model.ready:
        reason = {
            MODEL_STATE_NOT_TRAINED: (
                "no trained residual head is loaded: the learned branch is declared but contributes exactly "
                "zero, and the fused prediction falls back to the prior branch"
            ),
            MODEL_STATE_INSUFFICIENT_DATA: (
                "the learned branch is implemented but deliberately untrained because there is no calibrated "
                "adsorption dataset; it contributes exactly zero and the system reports the prior alone"
            ),
        }.get(model.state, "the learned branch is not available")
        return LearnedResult(
            state=model.state,
            lambda_max=model.lambda_max,
            backend=model.backend,
            capability=capability,
            embedding_info=embedding_info or {},
            context_names=context_names,
            context_missing=context_missing,
            notes=[reason],
        )

    # A trained head must have been fitted on exactly this feature layout. A
    # mismatch is a real error and must never be broadcast silently.
    if features.shape[0] != model.head.input_dim:
        return LearnedResult(
            state="unavailable",
            lambda_max=model.lambda_max,
            backend=model.backend,
            capability=capability,
            embedding_info=embedding_info or {},
            context_names=context_names,
            context_missing=context_missing,
            notes=[
                f"the trained head expects {model.head.input_dim} features but the current representation "
                f"produces {features.shape[0]} (embedding {embedding.shape[0]} + context {len(context_names)}); "
                "the learned branch contributed nothing rather than broadcasting a mismatch"
            ],
        )

    normalised = features.astype(np.float64)
    if model.feature_mean is not None and model.feature_std is not None:
        normalised = (normalised - model.feature_mean) / np.where(model.feature_std > 0, model.feature_std, 1.0)
    raw = float(model.head.forward(normalised.reshape(1, -1))[0])
    residual = model.lambda_max * math.tanh(raw / max(model.lambda_max, 1e-9))
    uncertainty = abs(model.lambda_max - abs(residual)) / max(model.lambda_max, 1e-9)
    return LearnedResult(
        state=MODEL_STATE_TRAINED,
        residual_logit=residual,
        lambda_max=model.lambda_max,
        backend=model.backend,
        capability=capability,
        embedding_info=embedding_info or {},
        context_names=context_names,
        context_missing=context_missing,
        uncertainty_logit=uncertainty,
        notes=[
            f"bounded learned correction: |residual| <= lambda_max = {model.lambda_max:.2f} logit units",
            f"trained on {model.training.get('n_samples', 'unknown')} samples; "
            f"training provenance: {model.training.get('splits', 'not recorded')}",
        ],
    )


def fuse(prior_logit: float, learned: LearnedResult) -> tuple[float, float]:
    """Add the bounded learned residual to the prior logit.

    The second return value is a **model score**, not a probability. It is a
    monotone transform of an uncalibrated energy expression whose coefficients are
    declared `assumed` or `literature`. It must be reported as
    ``uncalibrated_propensity`` and may only be called a probability after a
    calibrator has been fitted on held-out experimental data
    (see :mod:`psbinder.calibration`).
    """
    final_logit = prior_logit + (learned.residual_logit if learned.contributed else 0.0)
    return final_logit, sigmoid(final_logit)


def score_rating(score: float | None) -> str:
    """Rating band for an uncalibrated model score.

    The caller is responsible for labelling this `uncalibrated`; the rating is an
    ordinal description of the score, not a statistical claim.
    """
    return rating_from_index(None if score is None else clamp(score))


def describe_fusion(prior_score: float | None, learned: LearnedResult,
                    model_score: float | None,
                    calibrated_probability: float | None = None,
                    calibration_state: str = "unavailable") -> dict:
    """The disclosure block the report is required to print."""
    return {
        "mechanistic_expected": prior_score,
        "mechanistic_note": "uncalibrated propensity from the prior branch, not a probability",
        "learned_correction_logit": learned.residual_logit if learned.contributed else 0.0,
        "learned_branch_state": learned.state,
        "model_score": model_score,
        "model_score_label": "uncalibrated_propensity",
        "calibrated_probability": calibrated_probability,
        "calibration_state": calibration_state,
        "note": (
            "the learned correction is added to the prior in logit space and is bounded; when the learned "
            "branch is untrained it is exactly zero and the model score equals the prior score. The model "
            "score is NOT a probability and must not be reported as one until a calibrator has been fitted "
            "on held-out experimental data."
        ),
    }

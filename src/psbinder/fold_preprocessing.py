"""Train-fold-only preprocessing and the frozen Stage 1F probe.

The Stage 1F comparison asks whether one representation carries information another
does not. For that to be a fair question, every representation must pass through the
*identical* probe:

    representation -> StandardScaler(fit on the training fold only) -> ridge(alpha = 1.0)

Two things can go wrong and both are handled here rather than left to a caller:

1. **Scaling leakage.** Computing the mean and standard deviation over the whole
   matrix, including the held-out fold, leaks that fold's feature distribution into
   the model. :class:`FoldScaler` can only be constructed from a training matrix and
   records which rows it was built from.

2. **A constant feature.** A column with zero variance in the training fold has no
   defined z-score. The rule is frozen here, before any result exists: the column is
   **dropped**, identically from the training and the held-out matrix. Dropping is not
   an arbitrary choice — for this head it is provably equivalent to the alternative of
   leaving the column as a constant zero, because a centred zero column contributes
   only ``alpha`` to its own diagonal of the normal equations and nothing to the
   right-hand side, so its weight solves to exactly zero. ``tests`` asserts that
   equivalence numerically, so the rule cannot change any number the probe produces.

The ridge head is the one the Stage 1 protocol froze: closed form, unpenalised
intercept, alpha fixed at 1.0, no tuning. :func:`scaled_ridge_fit_predict` with an
identity scaler reproduces it exactly, and a test pins that against the Stage 1
runner's own implementation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: The probe's ridge penalty. Fixed by the mandate; never selected from data.
PROBE_ALPHA = 1.0


class ScalingError(ValueError):
    """The scaler or the probe was used in a way that would leak or be undefined."""


@dataclass(frozen=True)
class FoldScaler:
    """Per-feature centring and scaling, fitted on one training fold only.

    ``mean`` and ``scale`` have one entry per *retained* feature. Features whose
    training-fold standard deviation is exactly zero are listed in ``dropped`` and
    removed from the output, so the returned matrices have
    ``n_features_in - len(dropped)`` columns.
    """

    mean: np.ndarray
    scale: np.ndarray
    dropped: tuple[int, ...]
    n_features_in: int
    n_train_rows: int

    @classmethod
    def fit(cls, train_x: np.ndarray) -> "FoldScaler":
        """Fit from a training matrix. Nothing else is accepted."""
        train_x = np.asarray(train_x, dtype=np.float64)
        if train_x.ndim != 2:
            raise ScalingError(f"training matrix must be 2-D, got shape {train_x.shape}")
        if train_x.shape[0] == 0:
            raise ScalingError("cannot fit a scaler on zero training rows")
        mean = train_x.mean(axis=0)
        # Population standard deviation, the same convention sklearn's StandardScaler
        # uses, so the two agree feature for feature.
        scale = train_x.std(axis=0, ddof=0)
        dropped = tuple(int(j) for j in np.flatnonzero(scale == 0.0))
        keep = np.ones(train_x.shape[1], dtype=bool)
        keep[list(dropped)] = False
        return cls(
            mean=mean[keep],
            scale=scale[keep],
            dropped=dropped,
            n_features_in=int(train_x.shape[1]),
            n_train_rows=int(train_x.shape[0]),
        )

    @property
    def n_features_out(self) -> int:
        return int(self.mean.size)

    def transform(self, matrix: np.ndarray) -> np.ndarray:
        """Apply the training statistics. Works on train, test or any later matrix."""
        matrix = np.asarray(matrix, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[1] != self.n_features_in:
            raise ScalingError(
                f"expected a matrix with {self.n_features_in} columns, got {matrix.shape}")
        keep = np.ones(self.n_features_in, dtype=bool)
        keep[list(self.dropped)] = False
        return (matrix[:, keep] - self.mean) / self.scale

    def as_dict(self) -> dict:
        return {
            "n_features_in": self.n_features_in,
            "n_features_out": self.n_features_out,
            "n_train_rows": self.n_train_rows,
            "n_dropped_constant_features": len(self.dropped),
            "dropped_feature_indices": list(self.dropped),
        }


def scaled_ridge_fit_predict(matrix: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray,
                             targets: np.ndarray, alpha: float = PROBE_ALPHA) -> tuple[np.ndarray, FoldScaler]:
    """The frozen probe: train-fold scaling, then closed-form ridge.

    Returns ``(predictions_on_test, scaler)``. The scaler is returned so a caller can
    record exactly which features were dropped in which fold.
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    scaler = FoldScaler.fit(matrix[train_idx])
    train_x = scaler.transform(matrix[train_idx])
    test_x = scaler.transform(matrix[test_idx])
    train_y = targets[train_idx]

    mean_x = train_x.mean(axis=0)
    mean_y = float(train_y.mean())
    centred = train_x - mean_x
    gram = centred.T @ centred + alpha * np.eye(centred.shape[1])
    weights = np.linalg.solve(gram, centred.T @ (train_y - mean_y))
    return (test_x - mean_x) @ weights + mean_y, scaler


def ridge_fit_predict_unscaled(matrix: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray,
                               targets: np.ndarray, alpha: float = PROBE_ALPHA) -> np.ndarray:
    """The Stage 1 head on its own: closed form, unpenalised intercept.

    Kept here so the scaled probe can be checked against it. With a scaler whose mean
    is zero and scale is one the two are the same computation, and a test asserts it.
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    train_x, train_y = matrix[train_idx], targets[train_idx]
    mean_x = train_x.mean(axis=0)
    mean_y = float(train_y.mean())
    centred = train_x - mean_x
    gram = centred.T @ centred + alpha * np.eye(centred.shape[1])
    weights = np.linalg.solve(gram, centred.T @ (train_y - mean_y))
    return (matrix[test_idx] - mean_x) @ weights + mean_y


def fit_predict_by_fold(matrix: np.ndarray, targets: np.ndarray, fold_index: np.ndarray,
                        folds: int, alpha: float = PROBE_ALPHA) -> list[dict]:
    """Run the probe once per fold and return one payload per fold.

    Each payload carries the held-out targets and predictions *in matrix order*, which
    is what the paired component bootstrap needs to keep the two representations
    aligned protein by protein.
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    fold_index = np.asarray(fold_index, dtype=int)

    payloads: list[dict] = []
    for fold in range(folds):
        test_idx = np.flatnonzero(fold_index == fold)
        train_idx = np.flatnonzero(fold_index != fold)
        if test_idx.size == 0:
            continue
        predictions, scaler = scaled_ridge_fit_predict(
            matrix, train_idx, test_idx, targets, alpha=alpha)
        payloads.append({
            "fold": int(fold),
            "train_idx": train_idx,
            "test_idx": test_idx,
            "n_train": int(train_idx.size),
            "n_test": int(test_idx.size),
            "predictions": predictions,
            "targets": targets[test_idx],
            "scaler": scaler,
        })
    return payloads

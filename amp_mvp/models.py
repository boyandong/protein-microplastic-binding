"""Baseline FiLM (InteractionHead) and physics-informed comparison models for AMP MVP."""
from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
import xgboost as xgb


class InteractionHead(nn.Module):
    """Mirror of repo's frozen ESM-material FiLM architecture generalized to N tasks/conditions."""

    def __init__(
        self,
        input_dim: int = 480,
        n_conditions: int = 4,
        state_dim: int = 32,
        condition_dim: int = 16,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.projection = nn.Linear(input_dim, state_dim)
        self.condition_emb = nn.Embedding(n_conditions, condition_dim)
        self.condition = nn.Linear(condition_dim, state_dim * 2)
        self.readout = nn.Sequential(
            nn.Linear(state_dim + condition_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )
        self.task_trained = False

    def forward(self, features: torch.Tensor, cond_idx: torch.Tensor) -> torch.Tensor:
        protein = self.projection(features)
        cond_state = self.condition_emb(cond_idx)
        gamma, beta = self.condition(cond_state).chunk(2, dim=-1)
        interaction = torch.tanh(protein * (1.0 + torch.tanh(gamma)) + beta)
        return self.readout(torch.cat([interaction, cond_state], dim=-1)).squeeze(-1)

    @torch.no_grad()
    def predict(self, features: torch.Tensor, cond_idx: torch.Tensor) -> torch.Tensor:
        if not self.task_trained:
            raise RuntimeError("No fitted task weights")
        self.eval()
        return self(features, cond_idx)


def impute_and_scale(
    X_train: np.ndarray, X_eval: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit median imputation + standardization strictly on X_train."""
    med = np.nanmedian(X_train, axis=0)
    med = np.where(np.isfinite(med), med, 0.0).astype(np.float32)

    X_tr = np.where(np.isfinite(X_train), X_train, med).astype(np.float32)
    X_ev = np.where(np.isfinite(X_eval), X_eval, med).astype(np.float32)

    mean = X_tr.mean(axis=0)
    std = X_tr.std(axis=0)
    std = np.where(std > 1e-6, std, 1.0).astype(np.float32)
    return (X_tr - mean) / std, (X_ev - mean) / std, mean, std


@dataclass
class MultiTaskPred:
    mean: np.ndarray  # (n_eval, n_tasks)
    std: np.ndarray   # (n_eval, n_tasks)


def _make_internal_val_mask(n_rows: int, val_frac: float = 0.15, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mask = np.zeros(n_rows, dtype=bool)
    n_val = max(1, int(round(n_rows * val_frac)))
    mask[rng.choice(n_rows, size=n_val, replace=False)] = True
    return mask


def fit_predict_film_ensemble(
    X_train_raw: np.ndarray,
    y_train_mat: np.ndarray,
    X_eval_raw: np.ndarray,
    internal_val_row_mask: np.ndarray | None = None,
    seeds: tuple[int, ...] = (0, 1, 2),
    state_dim: int = 32,
    condition_dim: int = 16,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    batch_size: int = 128,
    max_epochs: int = 80,
    patience: int = 12,
) -> MultiTaskPred:
    """Train InteractionHead FiLM model jointly across all observed (sample, condition) pairs."""
    n_train, n_tasks = y_train_mat.shape
    if internal_val_row_mask is None:
        internal_val_row_mask = _make_internal_val_mask(n_train, val_frac=0.15, seed=42)

    tr_rows = ~internal_val_row_mask
    va_rows = internal_val_row_mask

    # Impute & scale X strictly on tr_rows
    X_tr_norm, X_ev_norm, mean_x, std_x = impute_and_scale(X_train_raw[tr_rows], X_eval_raw)
    med_x = np.nanmedian(X_train_raw[tr_rows], axis=0)
    med_x = np.where(np.isfinite(med_x), med_x, 0.0).astype(np.float32)
    X_va_norm = (np.where(np.isfinite(X_train_raw[va_rows]), X_train_raw[va_rows], med_x) - mean_x) / std_x

    # Per-condition target standardization fit strictly on tr_rows
    y_tr_sub = y_train_mat[tr_rows]
    y_va_sub = y_train_mat[va_rows]
    y_mean = np.zeros(n_tasks, dtype=np.float32)
    y_std = np.ones(n_tasks, dtype=np.float32)
    for t in range(n_tasks):
        obs = y_tr_sub[:, t]
        valid = np.isfinite(obs)
        if not valid.any():
            continue
        y_mean[t] = float(np.mean(obs[valid]))
        s = float(np.std(obs[valid]))
        y_std[t] = s if s > 1e-6 else 1.0

    # Flatten observed (sample, condition) pairs
    def flatten_pairs(X_arr: np.ndarray, y_mat: np.ndarray):
        xs, cs, ys = [], [], []
        for t in range(n_tasks):
            valid = np.isfinite(y_mat[:, t])
            if valid.any():
                xs.append(X_arr[valid])
                cs.append(np.full(int(valid.sum()), t, dtype=np.int64))
                ys.append(((y_mat[valid, t] - y_mean[t]) / y_std[t]).astype(np.float32))
        return (
            torch.tensor(np.vstack(xs), dtype=torch.float32),
            torch.tensor(np.concatenate(cs), dtype=torch.long),
            torch.tensor(np.concatenate(ys), dtype=torch.float32),
        )

    tr_x, tr_c, tr_y = flatten_pairs(X_tr_norm, y_tr_sub)
    va_x, va_c, va_y = flatten_pairs(X_va_norm, y_va_sub)
    ev_x = torch.tensor(X_ev_norm, dtype=torch.float32)

    torch.set_num_threads(4)
    seed_preds = []
    huber = nn.HuberLoss(reduction="none")

    for seed in seeds:
        torch.manual_seed(seed)
        model = InteractionHead(
            input_dim=X_tr_norm.shape[1],
            n_conditions=n_tasks,
            state_dim=state_dim,
            condition_dim=condition_dim,
        )
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        best_val = float("inf")
        best_state = None
        stale = 0

        for _ in range(max_epochs):
            model.train()
            perm = torch.randperm(len(tr_x))
            for off in range(0, len(perm), batch_size):
                idx = perm[off : off + batch_size]
                loss = huber(model(tr_x[idx], tr_c[idx]), tr_y[idx]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

            model.eval()
            with torch.inference_mode():
                vloss = huber(model(va_x, va_c), va_y)
                # Equal-task average validation Huber loss (same spirit as repo)
                per_task = [vloss[va_c == t].mean() for t in range(n_tasks) if (va_c == t).any()]
                score = float(torch.stack(per_task).mean())
            if score < best_val - 1e-4:
                best_val = score
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break

        assert best_state is not None
        model.load_state_dict(best_state)
        model.task_trained = True

        preds_t = np.full((len(X_eval_raw), n_tasks), np.nan, dtype=np.float32)
        for t in range(n_tasks):
            if not np.isfinite(y_tr_sub[:, t]).any():
                continue
            c_eval = torch.full((len(X_eval_raw),), t, dtype=torch.long)
            out_norm = []
            for off in range(0, len(X_eval_raw), 1024):
                out_norm.append(model.predict(ev_x[off : off + 1024], c_eval[off : off + 1024]).numpy())
            preds_t[:, t] = np.concatenate(out_norm) * y_std[t] + y_mean[t]
        seed_preds.append(preds_t)

    stacked = np.stack(seed_preds, axis=0)
    return MultiTaskPred(mean=stacked.mean(axis=0), std=stacked.std(axis=0))


def fit_predict_condition_median(y_train_mat: np.ndarray, n_eval: int) -> MultiTaskPred:
    n_tasks = y_train_mat.shape[1]
    medians = np.array(
        [np.nanmedian(y_train_mat[:, t]) if np.isfinite(y_train_mat[:, t]).any() else np.nan for t in range(n_tasks)],
        dtype=np.float32,
    )
    mean = np.tile(medians[None, :], (n_eval, 1))
    return MultiTaskPred(mean=mean, std=np.zeros_like(mean))


def fit_predict_ridge(
    X_train_raw: np.ndarray,
    y_train_mat: np.ndarray,
    X_eval_raw: np.ndarray,
) -> MultiTaskPred:
    n_tasks = y_train_mat.shape[1]
    preds = np.full((len(X_eval_raw), n_tasks), np.nan, dtype=np.float32)
    alphas = np.logspace(-2, 4, 13)

    for t in range(n_tasks):
        valid = np.isfinite(y_train_mat[:, t])
        if valid.sum() < 5:
            continue
        X_tr, X_ev, _, _ = impute_and_scale(X_train_raw[valid], X_eval_raw)
        reg = RidgeCV(alphas=alphas)
        reg.fit(X_tr, y_train_mat[valid, t])
        preds[:, t] = reg.predict(X_ev).astype(np.float32)
    return MultiTaskPred(mean=preds, std=np.zeros_like(preds))


def fit_predict_xgb_ensemble(
    X_train_raw: np.ndarray,
    y_train_mat: np.ndarray,
    X_eval_raw: np.ndarray,
    seeds: tuple[int, ...] = (0, 1, 2),
    n_estimators: int = 400,
    max_depth: int = 5,
    learning_rate: float = 0.04,
) -> MultiTaskPred:
    """Fit per-task XGBoost ensembles with early stopping on internal validation fold."""
    n_tasks = y_train_mat.shape[1]
    preds_all = np.full((len(seeds), len(X_eval_raw), n_tasks), np.nan, dtype=np.float32)

    for t in range(n_tasks):
        valid = np.isfinite(y_train_mat[:, t])
        if valid.sum() < 10:
            continue
        X_task = X_train_raw[valid]
        y_task = y_train_mat[valid, t]

        val_mask = _make_internal_val_mask(len(y_task), val_frac=0.15, seed=100 + t)
        X_tr, y_tr = X_task[~val_mask], y_task[~val_mask]
        X_va, y_va = X_task[val_mask], y_task[val_mask]

        for s_idx, seed in enumerate(seeds):
            model = xgb.XGBRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=learning_rate,
                subsample=0.8,
                colsample_bytree=0.6,
                reg_lambda=3.0,
                reg_alpha=0.5,
                min_child_weight=5,
                random_state=seed,
                n_jobs=4,
                early_stopping_rounds=30,
                eval_metric="rmse",
            )
            model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
            preds_all[s_idx, :, t] = model.predict(X_eval_raw).astype(np.float32)

    return MultiTaskPred(mean=preds_all.mean(axis=0), std=preds_all.std(axis=0))


def fit_predict_hybrid_film(
    X_phys_train: np.ndarray,
    X_esm_train: np.ndarray,
    y_train_mat: np.ndarray,
    X_phys_eval: np.ndarray,
    X_esm_eval: np.ndarray,
    esm_pca_dim: int = 48,
    seeds: tuple[int, ...] = (0, 1, 2),
) -> MultiTaskPred:
    """Fuse physics/SMILES features with PCA-compressed ESM-2 inside the exact FiLM InteractionHead."""
    X_esm_tr_norm, X_esm_ev_norm, _, _ = impute_and_scale(X_esm_train, X_esm_eval)
    n_comp = min(esm_pca_dim, X_esm_tr_norm.shape[0] - 1, X_esm_tr_norm.shape[1])
    pca = PCA(n_components=n_comp, random_state=42)
    Z_tr = pca.fit_transform(X_esm_tr_norm).astype(np.float32)
    Z_ev = pca.transform(X_esm_ev_norm).astype(np.float32)

    X_comb_tr = np.hstack([X_phys_train, Z_tr])
    X_comb_ev = np.hstack([X_phys_eval, Z_ev])
    return fit_predict_film_ensemble(X_comb_tr, y_train_mat, X_comb_ev, seeds=seeds)


def fit_predict_hybrid_xgb(
    X_phys_train: np.ndarray,
    X_esm_train: np.ndarray,
    y_train_mat: np.ndarray,
    X_phys_eval: np.ndarray,
    X_esm_eval: np.ndarray,
    esm_pca_dim: int = 48,
    seeds: tuple[int, ...] = (0, 1, 2),
) -> MultiTaskPred:
    """Fuse explicit physics/SMILES features with regularized PCA-compressed ESM-2 features."""
    X_esm_tr_norm, X_esm_ev_norm, _, _ = impute_and_scale(X_esm_train, X_esm_eval)
    n_comp = min(esm_pca_dim, X_esm_tr_norm.shape[0] - 1, X_esm_tr_norm.shape[1])
    pca = PCA(n_components=n_comp, random_state=42)
    Z_tr = pca.fit_transform(X_esm_tr_norm).astype(np.float32)
    Z_ev = pca.transform(X_esm_ev_norm).astype(np.float32)

    X_comb_tr = np.hstack([X_phys_train, Z_tr])
    X_comb_ev = np.hstack([X_phys_eval, Z_ev])
    return fit_predict_xgb_ensemble(X_comb_tr, y_train_mat, X_comb_ev, seeds=seeds)


def compute_ood_distance(X_train_phys: np.ndarray, X_eval_phys: np.ndarray) -> np.ndarray:
    """Standardized Euclidean distance to nearest training neighbor (5-NN mean) in physics space."""
    X_tr, X_ev, _, _ = impute_and_scale(X_train_phys, X_eval_phys)
    # Use core first 53 biophysical features to keep distance meaningful and fast
    d_cols = min(53, X_tr.shape[1])
    A = X_tr[:, :d_cols]
    B = X_ev[:, :d_cols]
    # Chunked L2 distance to avoid huge memory matrices
    dists = np.zeros(len(B), dtype=np.float32)
    a2 = (A ** 2).sum(axis=1)
    for off in range(0, len(B), 512):
        sub = B[off : off + 512]
        b2 = (sub ** 2).sum(axis=1, keepdims=True)
        sq = np.maximum(0.0, b2 + a2[None, :] - 2.0 * (sub @ A.T))
        # Mean of 5 nearest neighbors
        k = min(5, A.shape[0])
        nearest = np.partition(sq, k - 1, axis=1)[:, :k]
        dists[off : off + 512] = np.sqrt(nearest).mean(axis=1) / math.sqrt(d_cols)
    return dists

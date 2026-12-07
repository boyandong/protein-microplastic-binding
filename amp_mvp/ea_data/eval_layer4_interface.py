"""Local Layer-4 interface validation with frozen P v1:
Compares:
  1. CorePhys86_EA_XGB (1st-floor physics baseline via 5-fold peptide-grouped OOF + full test ensemble)
  2. PWorld_zP48_EA_XGB (reference baseline from ea_with_zp_eval.json, loaded if present)
  3. L4_ResPos_Only_CrossAttn (pure frozen P v1 H_res + N/C-term + z_P256 via Condition->Residue Cross-Attention, NO CorePhys86)
  4. L4_Stacked_zP256_XGB (1st-floor CorePhys86 + 2nd-floor residual XGB on full 256-d z_P, NO PCA)
  5. L4_Stacked_CorePhys86_Plus_ResCrossAttn (1st-floor CorePhys86 + 2nd-floor Condition->Residue Cross-Attention residual)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
import xgboost as xgb

EA_DIR = Path(__file__).resolve().parent
AMP_MVP_DIR = EA_DIR.parent
PROC_DIR = EA_DIR / "processed"
OUT_DIR = EA_DIR / "results"
P_PRETRAIN_DIR = AMP_MVP_DIR / "p_pretrain"

sys.path.insert(0, str(EA_DIR))
sys.path.insert(0, str(P_PRETRAIN_DIR))

from eval_ea_v1 import encode_measurement_features, fit_predict_xgb, reg_metrics  # noqa: E402
from eval_ea_with_zp import _row_to_building_blocks  # noqa: E402
from model_residue_graph import PeptidePretrainModel, PeptideWorldEncoder  # noqa: E402
import qmap._pwiden_engine as pe  # noqa: E402


@torch.no_grad()
def build_or_load_tok_h_bank(df_pep: pd.DataFrame, z_bank: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract & cache length-sorted tok_h (N, 100, 256) fp16 from frozen P v1 encoder."""
    tok_path = PROC_DIR / "ea_tok_h_fp16.npy"
    len_path = PROC_DIR / "ea_tok_h_lens.npy"
    if tok_path.exists() and len_path.exists():
        arr = np.load(tok_path)
        lens = np.load(len_path)
        if len(arr) == len(df_pep) and len(lens) == len(df_pep):
            print(f"Loaded cached ea_tok_h_fp16.npy shape={arr.shape}", flush=True)
            return torch.from_numpy(arr), torch.from_numpy(lens.astype(np.int64))

    t0 = time.monotonic()
    torch.set_num_threads(8)
    ckpt = torch.load(P_PRETRAIN_DIR / "checkpoints" / "p_encoder_best.pt", map_location="cpu", weights_only=False)
    encoder = PeptideWorldEncoder(vocab_size=28, d_mod=5, d_chem=12, d_model=256, n_layers=6, n_heads=8, z_dim=256, max_len=100, dropout=0.1)
    model = PeptidePretrainModel(encoder, vocab_size=28, d_chem=12, n_free_phys=16)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    n = len(df_pep)
    seq_lens = np.array([max(1, min(99, len(str(s)))) for s in df_pep["sequence"]], dtype=np.int32)
    order = np.argsort(seq_lens)

    tok_arr = np.zeros((n, 100, 256), dtype=np.float16)
    z_re = np.zeros((n, 256), dtype=np.float32)

    bs = 64
    for off in range(0, n, bs):
        idxs = order[off : off + bs]
        tens = [_row_to_building_blocks(df_pep.iloc[i]) for i in idxs]
        b = {k: torch.from_numpy(np.stack([t[k] for t in tens])) for k in tens[0]}
        Lm = int(b["pad_mask"].sum(dim=1).max().item())
        b_crop = {
            k: (v[:, :Lm, :Lm] if (v.ndim == 3 and v.shape[1] == v.shape[2] == 100) else v[:, :Lm])
            for k, v in b.items()
        }
        zp, th = model.encoder.encode_tokens(
            b_crop["monomer_ids"],
            b_crop["mod_flags"],
            b_crop["monomer_chem"],
            b_crop["pad_mask"],
            b_crop["dist_bucket"],
            b_crop["bond_type"],
            b_crop["chiral_pair"],
        )
        tok_arr[idxs, :Lm, :] = th.numpy().astype(np.float16)
        z_re[idxs] = zp.numpy().astype(np.float32)
        if (off // bs + 1) % 70 == 0 or (off + len(idxs)) == n:
            print(f"  Extracted tok_h {off + len(idxs)}/{n} ({time.monotonic() - t0:.1f}s)", flush=True)

    # Verify parity with cached z_bank on both DBAASP and external peptides
    ext_m = df_pep["qmap_dbaasp_id"].to_numpy() < 0
    for label, sub in [("DBAASP", np.where(~ext_m)[0][:64]), ("External", np.where(ext_m)[0][:64])]:
        sims = [
            float(np.dot(z_re[i], z_bank[i]) / max(np.linalg.norm(z_re[i]) * np.linalg.norm(z_bank[i]), 1e-8))
            for i in sub
        ]
        print(f"  tok_h parity check [{label}] cos mean={np.mean(sims):.5f}, min={np.min(sims):.5f}", flush=True)

    np.save(tok_path, tok_arr)
    np.save(len_path, seq_lens)
    print(f"Saved {tok_path.name} shape={tok_arr.shape} in {time.monotonic() - t0:.1f}s", flush=True)
    return torch.from_numpy(tok_arr), torch.from_numpy(seq_lens.astype(np.int64))


def load_or_compute_firewalls(df_pep: pd.DataFrame, df_meas: pd.DataFrame) -> tuple[set[str], set[str]]:
    """Cache Split-0 and DBAASP->APEXDB BLOSUM45 >= 0.60 firewalls so reruns skip redundant scans."""
    fw_path = PROC_DIR / "ea_firewall_cache.npz"
    if fw_path.exists():
        fw = np.load(fw_path, allow_pickle=False)
        if int(fw["n_pep"][0]) == len(df_pep):
            blk_split0 = set(str(x) for x in fw["blocked_split0"])
            blk_db_apex = set(str(x) for x in fw["blocked_db_apex"])
            print(f"Loaded cached firewalls: split0={len(blk_split0)}, db_apex={len(blk_db_apex)}", flush=True)
            return blk_split0, blk_db_apex

    t0 = time.monotonic()
    te_seqs = [str(s) for s in df_pep.loc[df_pep["qmap_split0_role"] == "split0_test", "seq_upper"].unique()]
    ext_mask_pep = df_pep["qmap_split0_role"].isin(["external", "seq_overlap_split0_test"]).to_numpy()
    ext_seqs = df_pep.loc[ext_mask_pep, "seq_upper"].astype(str).tolist()
    blocked_ext = np.asarray(
        pe.compute_binary_mask(ext_seqs, te_seqs, threshold=0.6, matrix="blosum45", gap_open=5, gap_extension=1, use_cache=False, show_progress=False),
        dtype=bool,
    )
    blk_split0 = set(str(k) for k in df_pep.loc[ext_mask_pep, "peptide_key"].to_numpy()[blocked_ext])

    am = df_meas[(df_meas["task_family"] == "antimicrobial") & np.isfinite(df_meas["y_log10_uM"])]
    ap_uniq = am.loc[am["source_db"] == "apexdb", "seq_upper"].unique().tolist()
    db_seqs = am.loc[am["source_db"] == "dbaasp_v3", "seq_upper"].unique().tolist()
    blk_db = np.asarray(
        pe.compute_binary_mask(db_seqs, ap_uniq, threshold=0.6, matrix="blosum45", gap_open=5, gap_extension=1, use_cache=False, show_progress=False),
        dtype=bool,
    )
    blk_db_apex = {str(db_seqs[i]) for i, f in enumerate(blk_db) if f}

    np.savez_compressed(
        fw_path,
        n_pep=np.array([len(df_pep)], dtype=np.int64),
        blocked_split0=np.array(sorted(blk_split0)),
        blocked_db_apex=np.array(sorted(blk_db_apex)),
    )
    print(f"Computed & cached firewalls in {time.monotonic() - t0:.1f}s: split0={len(blk_split0)}, db_apex={len(blk_db_apex)}", flush=True)
    return blk_split0, blk_db_apex


def oof_xgb_first_floor(
    X_P86_tr: np.ndarray,
    X_STEA_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: np.ndarray,
    X_P86_te: np.ndarray,
    X_STEA_te: np.ndarray,
    n_splits: int = 5,
    seeds_fold: tuple[int, ...] = (0, 1),
) -> tuple[np.ndarray, np.ndarray]:
    """Compute leak-free GroupKFold OOF CorePhys86+STEA XGB predictions for train & ensemble for test."""
    X_tr = np.hstack([X_P86_tr, X_STEA_tr])
    X_te = np.hstack([X_P86_te, X_STEA_te])
    n_uniq = int(len(np.unique(groups_tr)))
    k = min(n_splits, max(2, n_uniq))
    gkf = GroupKFold(n_splits=k)

    oof = np.zeros(len(y_tr), dtype=np.float32)
    te_preds = []
    for f_idx, (tr_i, va_i) in enumerate(gkf.split(X_tr, y_tr, groups=groups_tr)):
        # Predict both validation fold and test inside one XGB fit per seed to halve runtime
        X_comb = np.vstack([X_tr[va_i], X_te])
        p_comb = fit_predict_xgb(X_tr[tr_i], y_tr[tr_i], X_comb, groups_tr=groups_tr[tr_i], seeds=seeds_fold)
        oof[va_i] = p_comb[: len(va_i)]
        te_preds.append(p_comb[len(va_i) :])
    return oof, np.mean(te_preds, axis=0).astype(np.float32)


def fit_residual_xgb_zp256(
    Z_tr: np.ndarray,
    X_P86_tr: np.ndarray,
    X_STEA_tr: np.ndarray,
    oof_phys_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: np.ndarray,
    Z_te: np.ndarray,
    X_P86_te: np.ndarray,
    X_STEA_te: np.ndarray,
    pred_phys_te: np.ndarray,
    seeds: tuple[int, ...] = (0, 1),
) -> tuple[np.ndarray, float]:
    """2nd-floor residual XGB using uncompressed 256-d z_P + CorePhys86 + STEA + 1st-floor score."""
    X_r_tr = np.hstack([Z_tr, X_P86_tr, X_STEA_tr, oof_phys_tr[:, None]]).astype(np.float32)
    X_r_te = np.hstack([Z_te, X_P86_te, X_STEA_te, pred_phys_te[:, None]]).astype(np.float32)
    res_tr = (y_tr - oof_phys_tr).astype(np.float32)

    rng = np.random.default_rng(42)
    uniq = np.unique(groups_tr)
    val_g = set(rng.choice(uniq, size=max(1, int(0.15 * len(uniq))), replace=False))
    val_m = np.array([g in val_g for g in groups_tr], dtype=bool)
    if val_m.sum() < 20 or (~val_m).sum() < 50:
        val_m = rng.random(len(y_tr)) < 0.15

    d_va_list, d_te_list = [], []
    for s in seeds:
        reg = xgb.XGBRegressor(
            n_estimators=450,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.45,
            reg_lambda=30.0,
            reg_alpha=2.0,
            min_child_weight=25,
            random_state=s,
            n_jobs=8,
            early_stopping_rounds=30,
            eval_metric="rmse",
        )
        reg.fit(X_r_tr[~val_m], res_tr[~val_m], eval_set=[(X_r_tr[val_m], res_tr[val_m])], verbose=False)
        d_va_list.append(reg.predict(X_r_tr[val_m]))
        d_te_list.append(reg.predict(X_r_te))

    d_va = np.mean(d_va_list, axis=0)
    d_te = np.mean(d_te_list, axis=0)

    # Validation-selected shrinkage factor (never touches test)
    best_alpha, best_mse = 0.0, float("inf")
    yv = y_tr[val_m]
    pv = oof_phys_tr[val_m]
    for a in (0.0, 0.25, 0.5, 0.75, 1.0):
        mse = float(np.mean((yv - (pv + a * d_va)) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_alpha = a
    return (pred_phys_te + best_alpha * d_te).astype(np.float32), best_alpha


class ResCrossAttnNet(nn.Module):
    """Condition-to-Residue Multi-Head Cross-Attention + explicit N/C-term + uncompressed z_P (+ optional CorePhys)."""

    def __init__(self, d_cond: int, d_phys: int = 0, d_attn: int = 64, n_heads: int = 4, dropout: float = 0.15) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_attn // n_heads
        self.d_phys = d_phys

        self.res_proj = nn.Sequential(nn.Linear(256, d_attn), nn.LayerNorm(d_attn))
        self.cond_net = nn.Sequential(
            nn.Linear(d_cond, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(96, d_attn),
        )
        self.zp_proj = nn.Sequential(nn.Linear(256, 48), nn.LayerNorm(48), nn.GELU())
        self.term_proj = nn.Sequential(nn.Linear(512, 32), nn.LayerNorm(32), nn.GELU())

        in_head = d_attn + d_attn + 48 + 32
        if d_phys > 0:
            self.phys_proj = nn.Sequential(nn.Linear(d_phys, 48), nn.LayerNorm(48), nn.GELU())
            in_head += 48

        self.head = nn.Sequential(
            nn.LayerNorm(in_head),
            nn.Linear(in_head, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        h_seq: torch.Tensor,      # (B, Lm, 256)
        seq_len: torch.Tensor,    # (B,) valid residue count 1..99
        z_p: torch.Tensor,        # (B, 256)
        cond: torch.Tensor,       # (B, d_cond)
        phys: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, Lm, _ = h_seq.shape
        pos = torch.arange(Lm, device=h_seq.device).unsqueeze(0)  # (1, Lm)
        # Valid residue tokens are 1 .. seq_len (excluding CLS=0 and PAD)
        valid_res = (pos >= 1) & (pos <= seq_len.unsqueeze(1))

        kv = self.res_proj(h_seq).view(B, Lm, self.n_heads, self.d_head).transpose(1, 2)  # (B, H, Lm, Dh)
        q_c = self.cond_net(cond)  # (B, d_attn)
        q = q_c.view(B, self.n_heads, 1, self.d_head)

        scores = torch.matmul(q, kv.transpose(-2, -1)).squeeze(2) / (self.d_head ** 0.5)  # (B, H, Lm)
        scores = scores.masked_fill(~valid_res.unsqueeze(1), -1e4)
        attn = F.softmax(scores, dim=-1)  # (B, H, Lm)
        ctx = torch.matmul(attn.unsqueeze(2), kv).squeeze(2).reshape(B, -1)  # (B, d_attn)

        b_arange = torch.arange(B, device=h_seq.device)
        c_idx = torch.clamp(seq_len, min=1, max=Lm - 1)
        h_nterm = h_seq[:, 1, :]
        h_cterm = h_seq[b_arange, c_idx, :]

        feats = [
            ctx,
            q_c,
            self.zp_proj(z_p),
            self.term_proj(torch.cat([h_nterm, h_cterm], dim=-1)),
        ]
        if self.d_phys > 0 and phys is not None:
            feats.append(self.phys_proj(phys))

        out = self.head(torch.cat(feats, dim=-1)).squeeze(-1)
        return out, attn


def _prep_tabular(X_tr: np.ndarray, X_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Warning-free NaN median imputation + explicit missing indicators + standardization."""
    has_fin = np.isfinite(X_tr).any(axis=0)
    med = np.zeros(X_tr.shape[1], dtype=np.float32)
    if has_fin.any():
        med[has_fin] = np.nanmedian(X_tr[:, has_fin], axis=0).astype(np.float32)
    miss_cols = np.where((~np.isfinite(X_tr)).any(axis=0) & has_fin)[0]

    def _fill(X: np.ndarray) -> np.ndarray:
        Xf = np.where(np.isfinite(X), X, med).astype(np.float32)
        if len(miss_cols):
            m_ind = (~np.isfinite(X[:, miss_cols])).astype(np.float32)
            return np.hstack([Xf, m_ind])
        return Xf

    Xtr_p = _fill(X_tr)
    Xte_p = _fill(X_te)
    mean = Xtr_p.mean(axis=0)
    std = np.where(Xtr_p.std(axis=0) > 1e-6, Xtr_p.std(axis=0), 1.0).astype(np.float32)
    return ((Xtr_p - mean) / std).astype(np.float32), ((Xte_p - mean) / std).astype(np.float32)


def fit_predict_res_crossattn(
    H_fp16: torch.Tensor,
    seq_lens: torch.Tensor,
    pidx_tr: np.ndarray,
    Z_tr: np.ndarray,
    cond_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: np.ndarray,
    pidx_te: np.ndarray,
    Z_te: np.ndarray,
    cond_te: np.ndarray,
    X_phys_tr: np.ndarray | None = None,
    X_phys_te: np.ndarray | None = None,
    oof_phys_tr: np.ndarray | None = None,
    pred_phys_te: np.ndarray | None = None,
    epochs: int = 16,
    seeds: tuple[int, ...] = (0, 1),
    return_attn_summary: bool = False,
) -> dict:
    """Train condition-to-residue Cross-Attention either standalone or as 2nd-floor residual over CorePhys86."""
    torch.set_num_threads(8)
    is_residual = (oof_phys_tr is not None) and (pred_phys_te is not None)

    rng = np.random.default_rng(42)
    uniq = np.unique(groups_tr)
    val_g = set(rng.choice(uniq, size=max(1, int(0.15 * len(uniq))), replace=False))
    val_m = np.array([g in val_g for g in groups_tr], dtype=bool)
    if val_m.sum() < 20 or (~val_m).sum() < 50:
        val_m = rng.random(len(y_tr)) < 0.15

    # Include oof_phys as 1 conditioning col when in residual mode
    cond_tr_full = np.hstack([cond_tr, oof_phys_tr[:, None]]) if is_residual else cond_tr
    cond_te_full = np.hstack([cond_te, pred_phys_te[:, None]]) if is_residual else cond_te
    c_tr_s, c_te_s = _prep_tabular(cond_tr_full[~val_m], cond_te_full)
    # Apply same transform cleanly to full cond_tr_full (recomputing _prep on train_sub properly)
    c_tr_all_s, c_va_s = _prep_tabular(cond_tr_full[~val_m], cond_tr_full[val_m])

    d_phys = 0
    if X_phys_tr is not None and X_phys_te is not None:
        p_tr_s, p_te_s = _prep_tabular(X_phys_tr[~val_m], X_phys_te)
        _, p_va_s = _prep_tabular(X_phys_tr[~val_m], X_phys_tr[val_m])
        d_phys = p_tr_s.shape[1]
    else:
        p_tr_s = p_va_s = p_te_s = None

    # Standardize z_P by train split only
    zm = Z_tr[~val_m].mean(axis=0)
    zs = np.where(Z_tr[~val_m].std(axis=0) > 1e-6, Z_tr[~val_m].std(axis=0), 1.0).astype(np.float32)
    z_tr_s = torch.from_numpy(((Z_tr[~val_m] - zm) / zs).astype(np.float32))
    z_va_s = torch.from_numpy(((Z_tr[val_m] - zm) / zs).astype(np.float32))
    z_te_s = torch.from_numpy(((Z_te - zm) / zs).astype(np.float32))

    tgt_raw = (y_tr - oof_phys_tr) if is_residual else y_tr
    y_tr_sub = torch.from_numpy(tgt_raw[~val_m].astype(np.float32))
    y_va_sub = torch.from_numpy(tgt_raw[val_m].astype(np.float32))
    ym = float(y_tr_sub.mean())
    ys = max(float(y_tr_sub.std()), 1e-3)

    pi_tr = torch.from_numpy(pidx_tr[~val_m].astype(np.int64))
    pi_va = torch.from_numpy(pidx_tr[val_m].astype(np.int64))
    pi_te = torch.from_numpy(pidx_te.astype(np.int64))

    c_tr_t = torch.from_numpy(c_tr_all_s)
    c_va_t = torch.from_numpy(c_va_s)
    c_te_t = torch.from_numpy(c_te_s)
    p_tr_t = torch.from_numpy(p_tr_s) if p_tr_s is not None else None
    p_va_t = torch.from_numpy(p_va_s) if p_va_s is not None else None
    p_te_t = torch.from_numpy(p_te_s) if p_te_s is not None else None

    bs = 1024 if len(y_tr_sub) > 30000 else 256
    val_preds, test_preds = [], []
    attn_stats = {"nterm_mass": [], "cterm_mass": [], "max_pos_mass": []}

    def _eval_tensor(net: nn.Module, pi: torch.Tensor, z: torch.Tensor, c: torch.Tensor, p: torch.Tensor | None, collect_attn: bool = False) -> tuple[np.ndarray, dict]:
        net.eval()
        # Sort by sequence length so each eval chunk minimizes zero padding, then restore original order
        eval_lens = seq_lens[pi].numpy()
        ord_idx = torch.from_numpy(np.argsort(eval_lens).astype(np.int64))
        inv_ord = torch.empty_like(ord_idx)
        inv_ord[ord_idx] = torch.arange(len(ord_idx))
        outs = []
        n_m, c_m, mx_m = [], [], []
        with torch.no_grad():
            for off in range(0, len(pi), 1024):
                sel = ord_idx[off : off + 1024]
                bi = pi[sel]
                slens = seq_lens[bi]
                Lm = min(H_fp16.shape[1], int(slens.max().item()) + 1)
                h_seq = H_fp16[bi, :Lm, :].float()
                out, attn = net(h_seq, slens, z[sel], c[sel], p[sel] if p is not None else None)
                outs.append((out * ys + ym).cpu())
                if collect_attn and len(n_m) < 8:
                    am = attn.mean(dim=1)  # (B, Lm)
                    b_ar = torch.arange(len(bi))
                    c_i = torch.clamp(slens, min=1, max=Lm - 1)
                    n_m.append(float(am[:, 1].mean()))
                    c_m.append(float(am[b_ar, c_i].mean()))
                    mx_m.append(float(am.max(dim=1).values.mean()))
        st = {
            "nterm": float(np.mean(n_m)) if n_m else 0.0,
            "cterm": float(np.mean(c_m)) if c_m else 0.0,
            "max_pos": float(np.mean(mx_m)) if mx_m else 0.0,
        }
        all_out = torch.cat(outs, dim=0)[inv_ord].numpy().astype(np.float32)
        return all_out, st

    tr_lens_np = seq_lens[pi_tr].numpy().astype(np.float32)
    for s in seeds:
        torch.manual_seed(s)
        rng_ep = np.random.default_rng(1000 + s)
        net = ResCrossAttnNet(d_cond=c_tr_t.shape[1], d_phys=d_phys)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=3e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        best_v = float("inf")
        best_st = None

        for _ in range(epochs):
            net.train()
            # Length-bucketed stochastic minibatches keep Lm small (~22 vs 100) for ~3.5x CPU speedup
            noisy_l = tr_lens_np + rng_ep.uniform(-4.0, 4.0, size=len(tr_lens_np)).astype(np.float32)
            order = np.argsort(noisy_l)
            batches = [order[off : off + bs] for off in range(0, len(order), bs)]
            rng_ep.shuffle(batches)
            for b_np in batches:
                idx = torch.from_numpy(b_np.astype(np.int64))
                bi = pi_tr[idx]
                slens = seq_lens[bi]
                Lm = min(H_fp16.shape[1], int(slens.max().item()) + 1)
                h_seq = H_fp16[bi, :Lm, :].float()
                pred, _ = net(h_seq, slens, z_tr_s[idx], c_tr_t[idx], p_tr_t[idx] if p_tr_t is not None else None)
                loss = F.smooth_l1_loss(pred, (y_tr_sub[idx] - ym) / ys, beta=0.5)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            sched.step()

            pv, _ = _eval_tensor(net, pi_va, z_va_s, c_va_t, p_va_t)
            vloss = float(np.mean((pv - y_va_sub.numpy()) ** 2))
            if vloss < best_v:
                best_v = vloss
                best_st = {k: v.clone() for k, v in net.state_dict().items()}

        if best_st is not None:
            net.load_state_dict(best_st)
        pv_fin, _ = _eval_tensor(net, pi_va, z_va_s, c_va_t, p_va_t)
        pt_fin, st_attn = _eval_tensor(net, pi_te, z_te_s, c_te_t, p_te_t, collect_attn=return_attn_summary)
        val_preds.append(pv_fin)
        test_preds.append(pt_fin)
        if return_attn_summary:
            attn_stats["nterm_mass"].append(st_attn["nterm"])
            attn_stats["cterm_mass"].append(st_attn["cterm"])
            attn_stats["max_pos_mass"].append(st_attn["max_pos"])

    val_ens = np.mean(val_preds, axis=0)
    test_ens = np.mean(test_preds, axis=0)

    out_dict: dict = {}
    if is_residual:
        yv_raw = y_tr[val_m]
        pv_raw = oof_phys_tr[val_m]
        best_alpha, best_mse = 0.0, float("inf")
        for a in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
            mse = float(np.mean((yv_raw - (pv_raw + a * val_ens)) ** 2))
            if mse < best_mse:
                best_mse = mse
                best_alpha = a
        out_dict["pred"] = (pred_phys_te + best_alpha * test_ens).astype(np.float32)
        out_dict["pred_unshrunk"] = (pred_phys_te + test_ens).astype(np.float32)
        out_dict["val_alpha"] = best_alpha
    else:
        out_dict["pred"] = test_ens.astype(np.float32)

    if return_attn_summary:
        out_dict["attn_summary"] = {
            "nterm_mass_mean": round(float(np.mean(attn_stats["nterm_mass"])), 4),
            "cterm_mass_mean": round(float(np.mean(attn_stats["cterm_mass"])), 4),
            "max_pos_mass_mean": round(float(np.mean(attn_stats["max_pos_mass"])), 4),
        }
    return out_dict


def eval_mod_pairs_with_subtypes(am_te: pd.DataFrame, df_pep: pd.DataFrame, arms: dict[str, np.ndarray]) -> dict:
    """Evaluate matched-E/A modification pairs overall AND broken down by exact edit type."""
    pep_map = df_pep.set_index("peptide_key").to_dict("index")
    pairs = []
    for (_, _, _, _), g in am_te.groupby(["seq_upper", "target_name_norm", "medium_norm", "endpoint_norm"]):
        if g["peptide_key"].nunique() < 2:
            continue
        idxs = g.index.to_numpy()
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                ia, ib = idxs[a], idxs[b]
                ka, kb = am_te.loc[ia, "peptide_key"], am_te.loc[ib, "peptide_key"]
                if ka == kb:
                    continue
                dy = float(am_te.loc[ib, "y_log10_uM"] - am_te.loc[ia, "y_log10_uM"])
                if abs(dy) < 0.30:
                    continue
                pa, pb = pep_map[ka], pep_map[kb]
                diffs = []
                if str(pa["nterm_mod"]) != str(pb["nterm_mod"]):
                    diffs.append("nterm")
                if str(pa["cterm_mod"]) != str(pb["cterm_mod"]):
                    diffs.append("cterm")
                if str(pa["sequence"]) != str(pb["sequence"]):
                    diffs.append("chirality")
                if int(pa["n_dsb_bonds"]) != int(pb["n_dsb_bonds"]) or int(pa["n_amd_bonds"]) != int(pb["n_amd_bonds"]) or bool(pa["is_cyclic"]) != bool(pb["is_cyclic"]):
                    diffs.append("bond_cyc")
                cat = "+".join(diffs) if diffs else "other"
                pairs.append((ia, ib, dy, cat))

    ia_a = np.array([p[0] for p in pairs])
    ib_a = np.array([p[1] for p in pairs])
    dy_a = np.array([p[2] for p in pairs])
    cat_a = np.array([p[3] for p in pairs])

    res: dict = {"n_total": len(pairs), "overall": {}, "by_subtype": {}}
    for arm_name, pred in arms.items():
        dp = pred[ib_a] - pred[ia_a]
        tie_m = np.abs(dp) < 1e-4
        corr = int(np.sum((~tie_m) & ((dp * dy_a) > 0)))
        ties = int(np.sum(tie_m))
        wrong = int(len(pairs) - corr - ties)
        res["overall"][arm_name] = {
            "correct": corr, "ties": ties, "wrong": wrong,
            "acc_ties_half": round((corr + 0.5 * ties) / max(1, len(pairs)), 4),
            "acc_excl_ties": round(corr / max(1, corr + wrong), 4),
        }

    # Subtypes with >= 30 pairs
    for sub in sorted(set(cat_a)):
        m = cat_a == sub
        if int(m.sum()) < 30:
            continue
        sub_d = {"n": int(m.sum()), "arms": {}}
        for arm_name, pred in arms.items():
            dp = pred[ib_a[m]] - pred[ia_a[m]]
            tie_m = np.abs(dp) < 1e-4
            corr = int(np.sum((~tie_m) & ((dp * dy_a[m]) > 0)))
            ties = int(np.sum(tie_m))
            wrong = int(int(m.sum()) - corr - ties)
            sub_d["arms"][arm_name] = {
                "correct": corr, "ties": ties, "wrong": wrong,
                "acc_ties_half": round((corr + 0.5 * ties) / int(m.sum()), 4),
                "acc_excl_ties": round(corr / max(1, corr + wrong), 4),
            }
        res["by_subtype"][sub] = sub_d
    return res


def run_benchmark_block(
    name: str,
    tr_df: pd.DataFrame,
    te_df: pd.DataFrame,
    y_col: str,
    P_bank: np.ndarray,
    Z_bank: np.ndarray,
    H_fp16: torch.Tensor,
    seq_lens: torch.Tensor,
    pkey_to_idx: dict[str, int],
    conc_col: str | None = None,
    drop_lysis_thresh: bool = False,
    n_folds: int = 5,
    seeds_xgb: tuple[int, ...] = (0, 1),
    seeds_nn: tuple[int, ...] = (0, 1),
    epochs_nn: int = 16,
    collect_attn: bool = False,
) -> tuple[dict[str, np.ndarray], dict]:
    """Run all Layer-4 arms consistently for a given train/test measurement split."""
    t_b = time.monotonic()
    b_tr = encode_measurement_features(tr_df, P_bank, pkey_to_idx)
    b_te = encode_measurement_features(te_df, P_bank, pkey_to_idx)
    a_tr = b_tr["A_obs"][:, 1:] if drop_lysis_thresh else b_tr["A_obs"]
    a_te = b_te["A_obs"][:, 1:] if drop_lysis_thresh else b_te["A_obs"]
    stea_tr = np.hstack([b_tr["S"], b_tr["T"], b_tr["E"], a_tr])
    stea_te = np.hstack([b_te["S"], b_te["T"], b_te["E"], a_te])
    if conc_col is not None:
        c_tr = np.log10(tr_df[conc_col].to_numpy(dtype=np.float32))[:, None]
        c_te = np.log10(te_df[conc_col].to_numpy(dtype=np.float32))[:, None]
        stea_tr = np.hstack([stea_tr, c_tr])
        stea_te = np.hstack([stea_te, c_te])

    pidx_tr = np.array([pkey_to_idx[k] for k in tr_df["peptide_key"]], dtype=np.int64)
    pidx_te = np.array([pkey_to_idx[k] for k in te_df["peptide_key"]], dtype=np.int64)
    Z_tr, Z_te = Z_bank[pidx_tr], Z_bank[pidx_te]
    y_tr = tr_df[y_col].to_numpy(dtype=np.float32)
    g_tr = tr_df["peptide_key"].to_numpy()

    oof_phys, pred_phys = oof_xgb_first_floor(
        b_tr["P"], stea_tr, y_tr, g_tr, b_te["P"], stea_te, n_splits=n_folds, seeds_fold=seeds_xgb
    )
    print(f"  [{name}] 1st-floor OOF CorePhys86 XGB done ({time.monotonic() - t_b:.1f}s)", flush=True)

    pred_zp_xgb, alpha_xgb = fit_residual_xgb_zp256(
        Z_tr, b_tr["P"], stea_tr, oof_phys, y_tr, g_tr, Z_te, b_te["P"], stea_te, pred_phys, seeds=seeds_xgb
    )
    print(f"  [{name}] L4_Stacked_zP256_XGB done (alpha={alpha_xgb}, {time.monotonic() - t_b:.1f}s)", flush=True)

    res_pure_nn = fit_predict_res_crossattn(
        H_fp16, seq_lens, pidx_tr, Z_tr, stea_tr, y_tr, g_tr,
        pidx_te, Z_te, stea_te, epochs=epochs_nn, seeds=seeds_nn, return_attn_summary=collect_attn,
    )
    print(f"  [{name}] L4_ResPos_Only_CrossAttn done ({time.monotonic() - t_b:.1f}s)", flush=True)

    res_stk_nn = fit_predict_res_crossattn(
        H_fp16, seq_lens, pidx_tr, Z_tr, stea_tr, y_tr, g_tr,
        pidx_te, Z_te, stea_te, X_phys_tr=b_tr["P"], X_phys_te=b_te["P"],
        oof_phys_tr=oof_phys, pred_phys_te=pred_phys,
        epochs=epochs_nn, seeds=seeds_nn, return_attn_summary=collect_attn,
    )
    print(f"  [{name}] L4_Stacked_CorePhys86_Plus_ResCrossAttn done (alpha={res_stk_nn['val_alpha']}, {time.monotonic() - t_b:.1f}s)", flush=True)

    preds = {
        "CorePhys86_EA_XGB_5fold": pred_phys,
        "L4_ResPos_Only_CrossAttn": res_pure_nn["pred"],
        "L4_Stacked_zP256_XGB": pred_zp_xgb,
        "L4_Stacked_CorePhys86_Plus_ResCrossAttn": res_stk_nn["pred"],
        "L4_Stacked_CorePhys86_Plus_ResCrossAttn_a1": res_stk_nn["pred_unshrunk"],
    }
    meta = {
        "val_alpha_zp256_xgb": alpha_xgb,
        "val_alpha_crossattn": res_stk_nn["val_alpha"],
    }
    if collect_attn:
        meta["attn_summary_pure"] = res_pure_nn.get("attn_summary")
        meta["attn_summary_stacked"] = res_stk_nn.get("attn_summary")
    return preds, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--p-version", choices=["v1", "v2"], default="v1")
    args = ap.parse_args()

    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / ("ea_layer4_eval.json" if args.p_version == "v1" else "ea_layer4_p_v2_eval.json")

    df_pep = pd.read_parquet(PROC_DIR / "ea_peptides.parquet").reset_index(drop=True)
    df_meas = pd.read_parquet(PROC_DIR / "ea_measurements.parquet").copy()
    P_bank = np.load(PROC_DIR / "ea_p_phys86.npz")["P_bank"].astype(np.float32)
    pkey_to_idx = {str(k): i for i, k in enumerate(df_pep["peptide_key"])}

    blk_split0, blk_db_apex = load_or_compute_firewalls(df_pep, df_meas)
    if args.p_version == "v1":
        Z_bank = np.load(PROC_DIR / "ea_z_p.npz")["Z_p"].astype(np.float32)
        H_fp16, seq_lens = build_or_load_tok_h_bank(df_pep, Z_bank)
    else:
        Z_bank = np.load(PROC_DIR / "ea_z_p_v2.npz")["Z_p"].astype(np.float32)
        H_fp16 = torch.from_numpy(np.load(PROC_DIR / "ea_tok_h_v2_fp16.npy"))
        # For P v2, graph includes CAP_N (pos 1) + res_lens residues + CAP_C -> last non-CLS index is res_len + 2
        seq_lens = torch.from_numpy(np.load(PROC_DIR / "ea_tok_h_v2_res_lens.npy").astype(np.int64) + 2)
        print(f"Loaded P v2 banks: Z_bank={Z_bank.shape}, H_fp16={tuple(H_fp16.shape)}", flush=True)
    df_meas["is_ext_blocked"] = df_meas["peptide_key"].isin(blk_split0)

    results: dict = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    results["elapsed_prep_s"] = round(time.monotonic() - t0, 1)

    # =========================================================================
    # EXP 1: HEMOLYSIS & CYTOTOXICITY
    # =========================================================================
    if "exp1_hemolysis" not in results:
        hm = df_meas[df_meas["task_family"].isin(["hemolysis", "cytotoxicity"]) & np.isfinite(df_meas["y_log10_uM"])].copy()
        hm_tr = hm[(hm["qmap_split0_role"] == "split0_train") | ((hm["qmap_split0_role"] == "external") & (~hm["is_ext_blocked"]))].reset_index(drop=True)
        hm_te = hm[hm["qmap_split0_role"] == "split0_test"].reset_index(drop=True)
        y_hm_te = hm_te["y_log10_uM"].to_numpy(dtype=np.float32)
        preds_hm, meta_hm = run_benchmark_block(
            "Exp1_Hemolysis", hm_tr, hm_te, "y_log10_uM", P_bank, Z_bank, H_fp16, seq_lens, pkey_to_idx,
            seeds_xgb=(0, 1, 2), seeds_nn=(0, 1, 2), epochs_nn=22,
        )
        pure_m = hm_te["endpoint_norm"].isin(["HC50", "LC50", "IC50", "EC50", "HD50", "HC10", "MHC"]).to_numpy()
        rbc_m = (hm_te["target_domain"] == "erythrocyte").to_numpy()
        results["exp1_hemolysis"] = {
            "n_train": int(len(hm_tr)), "n_test": int(len(hm_te)), "meta": meta_hm,
            "all_test": {k: reg_metrics(y_hm_te, p) for k, p in preds_hm.items()},
            "pure_threshold_endpoints": {k: reg_metrics(y_hm_te[pure_m], p[pure_m]) for k, p in preds_hm.items()},
            "rbc_only": {k: reg_metrics(y_hm_te[rbc_m], p[rbc_m]) for k, p in preds_hm.items()},
        }
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    else:
        print("Skipping cached exp1_hemolysis", flush=True)

    # =========================================================================
    # EXP 2: % HEMOLYSIS AT DOSE C
    # =========================================================================
    if "exp2_hemolysis_pct" not in results:
        hpct = df_meas[(df_meas["task_family"] == "hemolysis_pct_at_conc") & np.isfinite(df_meas["conc_uM"]) & np.isfinite(df_meas["y_pct_hemolysis"])].copy()
        hpct = hpct[(hpct["y_pct_hemolysis"] >= 0.0) & (hpct["y_pct_hemolysis"] <= 105.0)].reset_index(drop=True)
        hp_tr = hpct[(hpct["qmap_split0_role"] != "seq_overlap_split0_test") & (~hpct["is_ext_blocked"])].reset_index(drop=True)
        hp_te = hpct[(hpct["qmap_split0_role"] == "seq_overlap_split0_test") | (hpct["is_ext_blocked"])].reset_index(drop=True)
        y_hp_te = hp_te["y_pct_hemolysis"].to_numpy(dtype=np.float32)
        preds_hp, meta_hp = run_benchmark_block(
            "Exp2_HemoPct", hp_tr, hp_te, "y_pct_hemolysis", P_bank, Z_bank, H_fp16, seq_lens, pkey_to_idx,
            conc_col="conc_uM", drop_lysis_thresh=True, seeds_xgb=(0, 1, 2), seeds_nn=(0, 1, 2), epochs_nn=22,
        )
        results["exp2_hemolysis_pct"] = {
            "n_train": int(len(hp_tr)), "n_test": int(len(hp_te)), "meta": meta_hp,
            **{k: reg_metrics(y_hp_te, p) for k, p in preds_hp.items()},
        }
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    else:
        print("Skipping cached exp2_hemolysis_pct", flush=True)

    # =========================================================================
    # EXP 3: ANTIMICROBIAL SPLIT-0 + MOD PAIRS + FEW-SHOT + CROSS-LAB APEXDB
    # =========================================================================
    am = df_meas[(df_meas["task_family"] == "antimicrobial") & np.isfinite(df_meas["y_log10_uM"])].copy()
    am_tr = am[(am["qmap_split0_role"] == "split0_train") | ((am["qmap_split0_role"] == "external") & (~am["is_ext_blocked"]))].reset_index(drop=True)
    am_te = am[am["qmap_split0_role"] == "split0_test"].reset_index(drop=True)
    y_am_te = am_te["y_log10_uM"].to_numpy(dtype=np.float32)
    am_exact = (am_te["y_censor"] == "=").to_numpy()

    exp3 = results.setdefault("exp3_antimicrobial", {"n_train": int(len(am_tr)), "n_test": int(len(am_te))})

    if "matched_ea_modification_pairs" not in exp3:
        preds_am, meta_am = run_benchmark_block(
            "Exp3_Split0", am_tr, am_te, "y_log10_uM", P_bank, Z_bank, H_fp16, seq_lens, pkey_to_idx,
            seeds_xgb=(0, 1), seeds_nn=(0, 1), epochs_nn=16, collect_attn=True,
        )
        mod_res = eval_mod_pairs_with_subtypes(am_te, df_pep, preds_am)
        exp3["meta"] = meta_am
        exp3["all_test"] = {k: reg_metrics(y_am_te, p) for k, p in preds_am.items()}
        exp3["exact_uncensored"] = {k: reg_metrics(y_am_te[am_exact], p[am_exact]) for k, p in preds_am.items()}
        exp3["matched_ea_modification_pairs"] = mod_res
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    if "few_shot_with_ea" not in exp3:
        g_am_tr = am_tr["peptide_key"].to_numpy()
        uniq_tr_peps = np.unique(g_am_tr)
        rng_fs = np.random.default_rng(100)
        few_shot_res = {}
        for n_peps in [250, 600]:
            chosen_p = set(rng_fs.choice(uniq_tr_peps, size=min(n_peps, len(uniq_tr_peps)), replace=False))
            sub_tr = am_tr[am_tr["peptide_key"].isin(chosen_p)].reset_index(drop=True)
            preds_fs, meta_fs = run_benchmark_block(
                f"FewShot_{n_peps}", sub_tr, am_te, "y_log10_uM", P_bank, Z_bank, H_fp16, seq_lens, pkey_to_idx,
                seeds_xgb=(0, 1, 2), seeds_nn=(0, 1, 2), epochs_nn=22,
            )
            few_shot_res[f"{n_peps}_peptides_n_rows_{len(sub_tr)}"] = {
                "meta": meta_fs,
                **{k: reg_metrics(y_am_te, p) for k, p in preds_fs.items()},
            }
        exp3["few_shot_with_ea"] = few_shot_res
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    if "cross_lab_dbaasp_to_apexdb" not in exp3:
        db_clean = am[(am["source_db"] == "dbaasp_v3") & (~am["seq_upper"].isin(blk_db_apex))].reset_index(drop=True)
        ap_te = am[am["source_db"] == "apexdb"].copy()
        ap_te["medium_norm"] = "MHB"
        ap_te = ap_te.reset_index(drop=True)
        preds_ap, meta_ap = run_benchmark_block(
            "CrossLab_DBAASP_APEXDB", db_clean, ap_te, "y_log10_uM", P_bank, Z_bank, H_fp16, seq_lens, pkey_to_idx,
            seeds_xgb=(0, 1), seeds_nn=(0, 1), epochs_nn=16,
        )
        y_ap = ap_te["y_log10_uM"].to_numpy(dtype=np.float32)
        ap_is_active = (ap_te["y_censor"] != "inactive").to_numpy()
        ap_pkeys = ap_te["peptide_key"].to_numpy()
        uniq_ap_peps = np.unique(ap_pkeys)
        cal_peps = set(np.random.default_rng(7).choice(uniq_ap_peps, size=min(100, len(uniq_ap_peps) // 4), replace=False))
        cal_m = np.array([k in cal_peps for k in ap_pkeys], dtype=bool)
        hold_m = ~cal_m
        apex_res = {"n_train_dbaasp": int(len(db_clean)), "n_test_apex": int(len(ap_te)), "meta": meta_ap, "arms": {}}
        for k, pred in preds_ap.items():
            b_off = float(np.median(y_ap[cal_m & ap_is_active] - pred[cal_m & ap_is_active]))
            apex_res["arms"][k] = {
                "active_vs_inactive_auc": float(roc_auc_score(ap_is_active, -pred)),
                "calibrated_100pep_unseen_active": reg_metrics(y_ap[hold_m & ap_is_active], pred[hold_m & ap_is_active] + b_off),
                "b_assay_offset": round(b_off, 4),
            }
        exp3["cross_lab_dbaasp_to_apexdb"] = apex_res

    results["elapsed_s"] = round(time.monotonic() - t0, 1)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSAVED {out_path} in {results['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

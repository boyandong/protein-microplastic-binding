"""Multi-task training for PeptideWorldEncoderV2 (terminal cap MLM, per-residue 3D amphipathic
supervision, disentangled subspaces, matched-variant contrastive delta loss, uncertainty bio heads).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from model_residue_graph_v2 import PeptidePretrainModelV2, PeptideWorldEncoderV2
from schema_and_chem_v2 import FREE_PHYS_V2_DIM, VOCAB_V2

MASK_ID = VOCAB_V2["<MASK>"]
DELTA_COLS = np.array([1, 3, 4, 5, 17, 28], dtype=np.int64)  # net_q74, MolLogP, TPSA, MolWt, max_muH_100, d_core_disrupt


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def safe_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    if int(m.sum()) < 5 or np.std(y_true[m]) < 1e-12 or np.std(y_pred[m]) < 1e-12:
        return float("nan")
    val = float(spearmanr(y_true[m], y_pred[m]).statistic)
    return float("nan") if not math.isfinite(val) else val


def safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    if int(m.sum()) < 5:
        return float("nan")
    yt, yp = y_true[m], y_pred[m]
    denom = float(np.sum((yt - yt.mean()) ** 2))
    return 0.0 if denom < 1e-12 else float(1.0 - np.sum((yt - yp) ** 2) / denom)


def compute_train_stats(data: dict[str, np.ndarray], train_idx: np.ndarray) -> dict[str, np.ndarray | float]:
    fp = data["free_phys"][train_idx]
    fpm = data["free_phys_mask"][train_idx]
    phys_mean = np.zeros(FREE_PHYS_V2_DIM, dtype=np.float32)
    phys_std = np.ones(FREE_PHYS_V2_DIM, dtype=np.float32)
    for j in range(FREE_PHYS_V2_DIM):
        vals = fp[fpm[:, j], j]
        if len(vals) > 10:
            phys_mean[j] = float(np.mean(vals))
            phys_std[j] = max(float(np.std(vals)), 1e-3)

    chem_vals = data["monomer_chem"][train_idx, 1:, :]
    chem_mask = data["pad_mask"][train_idx, 1:]
    valid_chem = chem_vals[chem_mask]
    chem_mean = valid_chem.mean(axis=0).astype(np.float32)
    chem_std = np.maximum(valid_chem.std(axis=0), 1e-3).astype(np.float32)

    rp_vals = data["res_phys"][train_idx, 1:, :][chem_mask]
    res_phys_mean = rp_vals.mean(axis=0).astype(np.float32)
    res_phys_std = np.maximum(rp_vals.std(axis=0), 1e-3).astype(np.float32)

    stats: dict[str, np.ndarray | float] = {
        "phys_mean": phys_mean,
        "phys_std": phys_std,
        "chem_mean": chem_mean,
        "chem_std": chem_std,
        "res_phys_mean": res_phys_mean,
        "res_phys_std": res_phys_std,
        "delta_std": np.maximum(phys_std[DELTA_COLS] * 0.35, 1e-2).astype(np.float32),
    }
    for key in ("perm", "dg", "trypsin", "chymo"):
        arr = data[key][train_idx]
        fin = arr[np.isfinite(arr)]
        stats[f"{key}_mean"] = float(np.mean(fin)) if len(fin) > 10 else 0.0
        stats[f"{key}_std"] = max(float(np.std(fin)), 1e-3) if len(fin) > 10 else 1.0
    return stats


def make_batch(data: dict[str, np.ndarray], indices: np.ndarray, device: torch.device) -> dict[str, torch.Tensor]:
    # Dynamic batch sequence crop up to actual batch max length (speeds up training ~2-3x!)
    p_mask = data["pad_mask"][indices]
    Lm = int(p_mask.sum(axis=1).max())
    return {
        "monomer_ids": torch.from_numpy(data["monomer_ids"][indices, :Lm]).to(device, non_blocking=True).long(),
        "mod_flags": torch.from_numpy(data["mod_flags"][indices, :Lm]).to(device, non_blocking=True),
        "monomer_chem": torch.from_numpy(data["monomer_chem"][indices, :Lm]).to(device, non_blocking=True),
        "pad_mask": torch.from_numpy(p_mask[:, :Lm]).to(device, non_blocking=True),
        "dist_bucket": torch.from_numpy(data["dist_bucket"][indices, :Lm, :Lm]).to(device, non_blocking=True).long(),
        "bond_type": torch.from_numpy(data["bond_type"][indices, :Lm, :Lm]).to(device, non_blocking=True).long(),
        "chiral_pair": torch.from_numpy(data["chiral_pair"][indices, :Lm, :Lm]).to(device, non_blocking=True).long(),
        "cap_ids": torch.from_numpy(data["cap_ids"][indices]).to(device, non_blocking=True).long(),
        "free_phys": torch.from_numpy(data["free_phys"][indices]).to(device, non_blocking=True),
        "free_phys_mask": torch.from_numpy(data["free_phys_mask"][indices]).to(device, non_blocking=True),
        "res_phys": torch.from_numpy(data["res_phys"][indices, :Lm]).to(device, non_blocking=True),
        "perm": torch.from_numpy(data["perm"][indices]).to(device, non_blocking=True),
        "dg": torch.from_numpy(data["dg"][indices]).to(device, non_blocking=True),
        "trypsin": torch.from_numpy(data["trypsin"][indices]).to(device, non_blocking=True),
        "chymo": torch.from_numpy(data["chymo"][indices]).to(device, non_blocking=True),
    }


def apply_mask_corruption_v2(
    batch: dict[str, torch.Tensor],
    mask_prob: float = 0.15,
    cap_mask_prob: float = 0.25,
    edge_hide_prob: float = 0.35,
    generator: torch.Generator | None = None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Corrupt residues AND terminal caps separately for fine-grained self-supervision."""
    B, L = batch["monomer_ids"].shape
    device = batch["monomer_ids"].device
    pad_mask = batch["pad_mask"]
    lengths = pad_mask.long().sum(dim=1)
    c_pos = torch.clamp(lengths - 1, min=1, max=L - 1)
    b_ar = torch.arange(B, device=device)

    # Interior residue tokens: valid, != CLS(0), != N-cap(1), != C-cap(c_pos)
    res_valid = pad_mask.clone()
    res_valid[:, 0] = False
    res_valid[:, 1] = False
    res_valid[b_ar, c_pos] = False

    rand_u = torch.rand((B, L), device=device, generator=generator)
    tok_mask = res_valid & (rand_u < mask_prob)
    no_mask = (~tok_mask.any(dim=1)) & res_valid.any(dim=1)
    if no_mask.any():
        idx2 = torch.where(res_valid[:, 2], 2, 1)
        tok_mask[no_mask, idx2[no_mask]] = True

    m_ids = batch["monomer_ids"].clone()
    m_mod = batch["mod_flags"].clone()
    m_chem = batch["monomer_chem"].clone()
    m_bond = batch["bond_type"].clone()
    m_chir = batch["chiral_pair"].clone()

    sub_u = torch.rand((B, L), device=device, generator=generator)
    replace_mask = tok_mask & (sub_u < 0.80)
    replace_rand = tok_mask & (sub_u >= 0.80) & (sub_u < 0.90)
    rand_aa = torch.randint(2, 25, (B, L), device=device, generator=generator)
    m_ids = torch.where(replace_mask, torch.full_like(m_ids, MASK_ID), m_ids)
    m_ids = torch.where(replace_rand, rand_aa, m_ids)

    m_chem = m_chem.masked_fill(tok_mask.unsqueeze(-1), 0.0)
    m_mod[:, :, 0:2] = m_mod[:, :, 0:2].masked_fill(tok_mask.unsqueeze(-1), 0.0)
    pair_tok_mask = tok_mask.unsqueeze(2) | tok_mask.unsqueeze(1)
    m_chir = m_chir.masked_fill(pair_tok_mask, 0)

    # Terminal cap masking (never leak cap chem into cap class prediction!)
    ncap_mask = torch.rand((B,), device=device, generator=generator) < cap_mask_prob
    ccap_mask = torch.rand((B,), device=device, generator=generator) < cap_mask_prob
    if ncap_mask.any():
        m_ids[ncap_mask, 1] = MASK_ID
        m_chem[ncap_mask, 1] = 0.0
        m_mod[ncap_mask, 1, 4] = 0.0
    if ccap_mask.any():
        c_idx = c_pos[ccap_mask]
        b_c = b_ar[ccap_mask]
        m_ids[b_c, c_idx] = MASK_ID
        m_chem[b_c, c_idx] = 0.0

    edge_eval_mol = torch.rand((B,), device=device, generator=generator) < edge_hide_prob
    if edge_eval_mol.any():
        # Hide internal crosslinks (pos >= 2 and < c_pos) while preserving terminal bond structure
        internal_mask = res_valid.unsqueeze(2) & res_valid.unsqueeze(1)
        hide_mat = edge_eval_mol.view(B, 1, 1) & internal_mask
        m_bond = torch.where(hide_mat, torch.zeros_like(m_bond), m_bond)
        m_mod[edge_eval_mol, 2:, 4] = 0.0

    corrupted = {
        "monomer_ids": m_ids,
        "mod_flags": m_mod,
        "monomer_chem": m_chem,
        "pad_mask": pad_mask,
        "dist_bucket": batch["dist_bucket"],
        "bond_type": m_bond,
        "chiral_pair": m_chir,
    }
    return corrupted, tok_mask, ncap_mask, ccap_mask, edge_eval_mol


def compute_losses_v2(
    model: PeptidePretrainModelV2,
    batch: dict[str, torch.Tensor],
    t_stats: dict[str, torch.Tensor],
    pair_batch: tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]] | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    out_clean = model(batch)
    zero = out_clean["z_p"].sum() * 0.0

    target_phys = (batch["free_phys"] - t_stats["phys_mean"]) / t_stats["phys_std"]
    pmask = batch["free_phys_mask"]

    m2d = pmask[:, :13]
    loss_phys2d = F.smooth_l1_loss(out_clean["pred_phys2d"][m2d], target_phys[:, :13][m2d], beta=0.5) if m2d.any() else zero
    m3d = pmask[:, 13:16]
    loss_phys3d = F.smooth_l1_loss(out_clean["pred_phys3d"][m3d], target_phys[:, 13:16][m3d], beta=0.5) if m3d.any() else zero
    mamph = pmask[:, 16:32]
    loss_amph = F.smooth_l1_loss(out_clean["pred_amph"][mamph], target_phys[:, 16:32][mamph], beta=0.5) if mamph.any() else zero

    # Per-residue 4-d structural targets over valid non-CLS nodes
    node_mask = batch["pad_mask"].clone()
    node_mask[:, 0] = False
    if node_mask.any():
        tgt_rp = (batch["res_phys"] - t_stats["res_phys_mean"]) / t_stats["res_phys_std"]
        pred_rp = out_clean["pred_res_phys"]
        loss_res_phys = F.smooth_l1_loss(pred_rp[node_mask], tgt_rp[node_mask], beta=0.5)
    else:
        loss_res_phys = zero

    # Uncertainty-weighted biological task losses
    bio_specs = [
        ("pred_perm", "perm", 0),
        ("pred_dg", "dg", 1),
        ("pred_trypsin", "trypsin", 2),
        ("pred_chymo", "chymo", 3),
    ]
    bio_losses: dict[str, float] = {}
    loss_bio_total = zero
    log_vars = torch.clamp(model.bio_log_vars, -2.5, 2.5)
    for pred_k, tgt_k, lv_i in bio_specs:
        fin = torch.isfinite(batch[tgt_k])
        if fin.any():
            tgt = (batch[tgt_k][fin] - t_stats[f"{tgt_k}_mean"]) / t_stats[f"{tgt_k}_std"]
            raw_l = F.smooth_l1_loss(out_clean[pred_k][fin], tgt, beta=0.5)
            prec = torch.exp(-log_vars[lv_i])
            loss_bio_total = loss_bio_total + 0.5 * prec * raw_l + 0.5 * log_vars[lv_i]
            bio_losses[tgt_k] = float(raw_l.detach().item())
        else:
            bio_losses[tgt_k] = 0.0

    # Masked pass
    corrupted, tok_mask, ncap_mask, ccap_mask, edge_eval_mol = apply_mask_corruption_v2(batch, generator=generator)
    out_mask = model(corrupted)

    if tok_mask.any():
        loss_aa = F.cross_entropy(out_mask["logits_aa"][tok_mask], batch["monomer_ids"][tok_mask])
        tgt_d = batch["mod_flags"][:, :, 0][tok_mask]
        tgt_nme = batch["mod_flags"][:, :, 1][tok_mask]
        pw_mod = torch.tensor(8.0, device=tgt_d.device)
        loss_d = F.binary_cross_entropy_with_logits(out_mask["logits_d"][tok_mask], tgt_d, pos_weight=pw_mod)
        loss_nme = F.binary_cross_entropy_with_logits(out_mask["logits_nme"][tok_mask], tgt_nme, pos_weight=pw_mod)
        tgt_chem = (batch["monomer_chem"][tok_mask] - t_stats["chem_mean"]) / t_stats["chem_std"]
        pred_chem = (out_mask["pred_chem"][tok_mask] - t_stats["chem_mean"]) / t_stats["chem_std"]
        loss_chem = F.smooth_l1_loss(pred_chem, tgt_chem, beta=0.5)
    else:
        loss_aa = loss_d = loss_nme = loss_chem = zero

    loss_ncap = F.cross_entropy(out_mask["logits_ncap"][ncap_mask], batch["cap_ids"][ncap_mask, 0]) if ncap_mask.any() else zero
    loss_ccap = F.cross_entropy(out_mask["logits_ccap"][ccap_mask], batch["cap_ids"][ccap_mask, 1]) if ccap_mask.any() else zero

    # Crosslink edge prediction inside residue range
    if edge_eval_mol.any():
        B, L, _ = batch["bond_type"].shape
        em = edge_eval_mol.view(B, 1, 1)
        lengths = batch["pad_mask"].long().sum(dim=1)
        c_pos = torch.clamp(lengths - 1, min=1, max=L - 1)
        res_v = batch["pad_mask"].clone()
        res_v[:, :2] = False
        res_v[torch.arange(B, device=res_v.device), c_pos] = False
        idx = torch.arange(L, device=res_v.device)
        non_adj = (idx.view(1, 1, L) - idx.view(1, L, 1)) >= 2
        pair_valid = em & res_v.unsqueeze(2) & res_v.unsqueeze(1) & non_adj
        if pair_valid.any():
            logits_e = 0.5 * (out_mask["logits_edge"] + out_mask["logits_edge"].transpose(1, 2))
            tgt_e = (batch["bond_type"] > 0).float()
            loss_edge = F.binary_cross_entropy_with_logits(
                logits_e[pair_valid], tgt_e[pair_valid], pos_weight=torch.tensor(12.0, device=logits_e.device),
            )
        else:
            loss_edge = zero
    else:
        loss_edge = zero

    # Paired matched-variant contrastive delta loss (forces caps & chiral edits to stay directionally sharp!)
    if pair_batch is not None:
        ba, bb = pair_batch
        oa = model(ba)
        ob = model(bb)
        pred_delta = model.predict_pair_delta(oa, ob)
        raw_da = ba["free_phys"][:, DELTA_COLS]
        raw_db = bb["free_phys"][:, DELTA_COLS]
        valid_d = torch.isfinite(raw_da) & torch.isfinite(raw_db)
        if valid_d.any():
            tgt_delta = (torch.where(valid_d, raw_db - raw_da, torch.zeros_like(raw_da))) / t_stats["delta_std"]
            loss_delta = F.smooth_l1_loss(pred_delta[valid_d], tgt_delta[valid_d], beta=0.5)
        else:
            loss_delta = zero
    else:
        loss_delta = zero

    total = (
        0.5 * loss_aa
        + 0.4 * loss_d
        + 0.4 * loss_nme
        + 0.4 * loss_chem
        + 0.25 * (loss_ncap + loss_ccap)
        + 0.5 * loss_edge
        + 1.6 * loss_phys2d
        + 1.5 * loss_amph
        + 1.1 * loss_phys3d
        + 1.2 * loss_res_phys
        + 1.5 * loss_delta
        + loss_bio_total
    )

    metrics = {
        "total": float(total.detach().item()),
        "aa": float(loss_aa.detach().item()),
        "d": float(loss_d.detach().item()),
        "cap": float((loss_ncap + loss_ccap).detach().item()),
        "chem": float(loss_chem.detach().item()),
        "edge": float(loss_edge.detach().item()),
        "phys2d": float(loss_phys2d.detach().item()),
        "amph": float(loss_amph.detach().item()),
        "phys3d": float(loss_phys3d.detach().item()),
        "res_phys": float(loss_res_phys.detach().item()),
        "delta": float(loss_delta.detach().item()),
        **bio_losses,
    }
    return total, metrics


@torch.no_grad()
def evaluate_val_v2(
    model: PeptidePretrainModelV2,
    data: dict[str, np.ndarray],
    val_idx: np.ndarray,
    t_stats: dict[str, torch.Tensor],
    stats_np: dict[str, np.ndarray | float],
    device: torch.device,
    batch_size: int = 128,
) -> dict[str, float]:
    model.eval()
    g = torch.Generator(device=device)
    g.manual_seed(12345)

    p2d_l, t2d_l, m2d_l = [], [], []
    pa_l, ta_l, ma_l = [], [], []
    p3d_l, t3d_l, m3d_l = [], [], []
    p_rp_l, t_rp_l = [], []
    bio_preds: dict[str, list[np.ndarray]] = {"perm": [], "dg": [], "trypsin": [], "chymo": []}
    aa_c = aa_n = d_c = d_n = cap_c = cap_n = 0
    loss_acc = 0.0
    n_b = 0

    for start in range(0, len(val_idx), batch_size):
        bidx = val_idx[start : start + batch_size]
        batch = make_batch(data, bidx, device)
        use_amp = device.type == "cuda"
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            loss, _ = compute_losses_v2(model, batch, t_stats, pair_batch=None, generator=g)
            out_clean = model(batch)
            corrupted, tok_mask, ncap_mask, ccap_mask, _ = apply_mask_corruption_v2(batch, generator=g)
            out_mask = model(corrupted)
        loss_acc += float(loss.item())
        n_b += 1

        if tok_mask.any():
            aa_c += int((out_mask["logits_aa"][tok_mask].argmax(dim=-1) == batch["monomer_ids"][tok_mask]).sum().item())
            aa_n += int(tok_mask.sum().item())
            d_c += int(((out_mask["logits_d"][tok_mask] > 0).float() == batch["mod_flags"][:, :, 0][tok_mask]).sum().item())
            d_n += int(tok_mask.sum().item())
        if ncap_mask.any():
            cap_c += int((out_mask["logits_ncap"][ncap_mask].argmax(dim=-1) == batch["cap_ids"][ncap_mask, 0]).sum().item())
            cap_n += int(ncap_mask.sum().item())
        if ccap_mask.any():
            cap_c += int((out_mask["logits_ccap"][ccap_mask].argmax(dim=-1) == batch["cap_ids"][ccap_mask, 1]).sum().item())
            cap_n += int(ccap_mask.sum().item())

        p2d = (out_clean["pred_phys2d"].float() * t_stats["phys_std"][:13] + t_stats["phys_mean"][:13]).cpu().numpy()
        p3d = (out_clean["pred_phys3d"].float() * t_stats["phys_std"][13:16] + t_stats["phys_mean"][13:16]).cpu().numpy()
        pamp = (out_clean["pred_amph"].float() * t_stats["phys_std"][16:32] + t_stats["phys_mean"][16:32]).cpu().numpy()
        p2d_l.append(p2d); t2d_l.append(data["free_phys"][bidx, :13]); m2d_l.append(data["free_phys_mask"][bidx, :13])
        p3d_l.append(p3d); t3d_l.append(data["free_phys"][bidx, 13:16]); m3d_l.append(data["free_phys_mask"][bidx, 13:16])
        pa_l.append(pamp); ta_l.append(data["free_phys"][bidx, 16:32]); ma_l.append(data["free_phys_mask"][bidx, 16:32])

        nm = batch["pad_mask"].clone(); nm[:, 0] = False
        if nm.any():
            rp_pred = (out_clean["pred_res_phys"].float() * t_stats["res_phys_std"] + t_stats["res_phys_mean"])[nm].cpu().numpy()
            rp_tgt = batch["res_phys"][nm].cpu().numpy()
            p_rp_l.append(rp_pred); t_rp_l.append(rp_tgt)

        for k in bio_preds:
            bio_preds[k].append((out_clean[f"pred_{k}"].float().cpu().numpy()) * stats_np[f"{k}_std"] + stats_np[f"{k}_mean"])

    def _mean_r2(ps: list, ts: list, ms: list, n_cols: int) -> float:
        p, t, m = np.concatenate(ps, axis=0), np.concatenate(ts, axis=0), np.concatenate(ms, axis=0)
        r2s = [safe_r2(t[m[:, j], j], p[m[:, j], j]) for j in range(n_cols) if m[:, j].sum() >= 10]
        return float(np.nanmean(r2s)) if r2s else float("nan")

    rp_p = np.concatenate(p_rp_l, axis=0) if p_rp_l else np.zeros((0, 4))
    rp_t = np.concatenate(t_rp_l, axis=0) if t_rp_l else np.zeros((0, 4))
    rp_r2 = float(np.nanmean([safe_r2(rp_t[:, j], rp_p[:, j]) for j in range(4)])) if len(rp_p) >= 10 else float("nan")

    return {
        "val_loss": loss_acc / max(n_b, 1),
        "val_aa_acc": aa_c / max(aa_n, 1),
        "val_d_acc": d_c / max(d_n, 1),
        "val_cap_acc": cap_c / max(cap_n, 1),
        "val_phys2d_r2": _mean_r2(p2d_l, t2d_l, m2d_l, 13),
        "val_amph_r2": _mean_r2(pa_l, ta_l, ma_l, 16),
        "val_phys3d_r2": _mean_r2(p3d_l, t3d_l, m3d_l, 3),
        "val_res_phys_r2": rp_r2,
        "val_perm_rho": safe_spearman(data["perm"][val_idx], np.concatenate(bio_preds["perm"])),
        "val_dg_rho": safe_spearman(data["dg"][val_idx], np.concatenate(bio_preds["dg"])),
        "val_trypsin_rho": safe_spearman(data["trypsin"][val_idx], np.concatenate(bio_preds["trypsin"])),
        "val_chymo_rho": safe_spearman(data["chymo"][val_idx], np.concatenate(bio_preds["chymo"])),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="/root/autodl-tmp/amp_p/cache/unified_p_v2_corpus.npz")
    ap.add_argument("--ckpt-dir", default="/root/autodl-tmp/amp_p_v2/checkpoints")
    ap.add_argument("--results-dir", default="/root/autodl-tmp/amp_p_v2/results")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--steps-per-epoch", type=int, default=450)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--pair-batch-size", type=int, default=32)
    ap.add_argument("--n-layers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training PeptideWorldEncoderV2 on {device} (epochs={args.epochs}, steps={args.steps_per_epoch}, bs={args.batch_size}, pairs={args.pair_batch_size})", flush=True)

    t0 = time.monotonic()
    npz = np.load(args.corpus, allow_pickle=False)
    data = {k: npz[k] for k in npz.files}
    npz.close()

    train_idx = np.where(data["is_pretrain_train"])[0]
    val_idx = np.where(data["is_pretrain_val"])[0]
    pair_a, pair_b = data["pair_a_idx"], data["pair_b_idx"]

    base_weights = {"cycpept": 0.22, "megascale": 0.20, "dbaasp_v2": 0.22, "dramp": 0.16, "hemolytik2": 0.10, "uniprot": 0.10}
    src_pools: dict[str, np.ndarray] = {}
    for s in base_weights:
        idx = train_idx[data["sources"][train_idx] == s]
        if len(idx) > 0:
            src_pools[s] = idx
            print(f"  Train pool [{s}]: {len(idx)} records", flush=True)
    active_sources = list(src_pools.keys())
    raw_probs = np.array([base_weights[s] for s in active_sources], dtype=np.float64)
    raw_probs /= raw_probs.sum()

    stats_np = compute_train_stats(data, train_idx)
    t_stats = {k: torch.as_tensor(v, dtype=torch.float32, device=device) for k, v in stats_np.items()}

    encoder = PeptideWorldEncoderV2(
        vocab_size=len(VOCAB_V2), d_mod=6, d_chem=48, d_model=256,
        n_layers=args.n_layers, n_heads=8, z_dim=256, max_len=104, dropout=0.1,
    )
    model = PeptidePretrainModelV2(encoder, vocab_size=len(VOCAB_V2), d_chem=48, n_cap_classes=12).to(device)
    print(f"ModelV2 params: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02)
    total_steps = args.epochs * args.steps_per_epoch
    warmup_steps = min(450, max(20, total_steps // 10))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    ckpt_dir, res_dir = Path(args.ckpt_dir), Path(args.results_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    counts_per_src = np.round(raw_probs * args.batch_size).astype(int)
    counts_per_src[-1] += args.batch_size - int(counts_per_src.sum())

    history: list[dict] = []
    best_val_loss = float("inf")
    best_epoch = -1
    use_amp = device.type == "cuda"

    for ep in range(1, args.epochs + 1):
        t_ep = time.monotonic()
        model.train()
        ep_loss_acc: dict[str, float] = {}

        for _ in range(args.steps_per_epoch):
            bidx = np.concatenate([rng.choice(src_pools[s], size=int(c), replace=True) for s, c in zip(active_sources, counts_per_src) if c > 0])
            rng.shuffle(bidx)
            batch = make_batch(data, bidx, device)

            p_batch = None
            if len(pair_a) > 0 and args.pair_batch_size > 0:
                psel = rng.choice(len(pair_a), size=min(args.pair_batch_size, len(pair_a)), replace=True)
                p_batch = (make_batch(data, pair_a[psel], device), make_batch(data, pair_b[psel], device))

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss, mdict = compute_losses_v2(model, batch, t_stats, pair_batch=p_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            for k, v in mdict.items():
                ep_loss_acc[k] = ep_loss_acc.get(k, 0.0) + v / args.steps_per_epoch

        val_m = evaluate_val_v2(model, data, val_idx, t_stats, stats_np, device)
        row = {
            "epoch": ep,
            "lr": float(sched.get_last_lr()[0]),
            "elapsed_s": round(time.monotonic() - t_ep, 2),
            "train": {k: round(v, 4) for k, v in ep_loss_acc.items()},
            "val": {k: (round(v, 4) if math.isfinite(v) else None) for k, v in val_m.items()},
        }
        history.append(row)

        is_best = val_m["val_loss"] < best_val_loss
        if is_best:
            best_val_loss = val_m["val_loss"]
            best_epoch = ep
            torch.save(
                {"epoch": ep, "encoder_state": model.encoder.state_dict(), "model_state": model.state_dict(), "stats_np": stats_np, "val_metrics": val_m, "args": vars(args)},
                ckpt_dir / "p_v2_encoder_best.pt",
            )

        print(
            f"[Ep {ep:02d}/{args.epochs:02d}] {row['elapsed_s']:.1f}s "
            f"tr={ep_loss_acc['total']:.3f} delta={ep_loss_acc['delta']:.3f} | "
            f"val={val_m['val_loss']:.3f}{'*' if is_best else ''} "
            f"aa={val_m['val_aa_acc']:.3f} cap={val_m['val_cap_acc']:.3f} "
            f"2dR2={val_m['val_phys2d_r2']:.3f} amphR2={val_m['val_amph_r2']:.3f} "
            f"rpR2={val_m['val_res_phys_r2']:.3f} chymRho={val_m['val_chymo_rho'] if math.isfinite(val_m['val_chymo_rho']) else float('nan'):.3f}",
            flush=True,
        )

    torch.save(
        {"epoch": args.epochs, "encoder_state": model.encoder.state_dict(), "model_state": model.state_dict(), "stats_np": stats_np, "val_metrics": history[-1]["val"], "args": vars(args)},
        ckpt_dir / "p_v2_encoder_last.pt",
    )
    summary = {
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 5),
        "best_val_metrics": history[best_epoch - 1]["val"] if best_epoch >= 1 else {},
        "last_val_metrics": history[-1]["val"] if history else {},
        "total_time_s": round(time.monotonic() - t0, 1),
        "history": history,
    }
    (res_dir / "pretrain_v2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"PRETRAIN_V2_DONE best_epoch={best_epoch} best_val_loss={best_val_loss:.4f} total_s={summary['total_time_s']}", flush=True)


if __name__ == "__main__":
    main()

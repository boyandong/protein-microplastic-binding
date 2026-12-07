"""Multi-task pretraining for PeptideWorldEncoder (monomer blocks + chem mods + edges + 2D/3D physics + folding/permeability/protease)."""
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

from model_residue_graph import PeptidePretrainModel, PeptideWorldEncoder
from schema_and_chem import VOCAB

MASK_ID = VOCAB["<MASK>"]


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def safe_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    if int(m.sum()) < 5:
        return float("nan")
    if np.std(y_true[m]) < 1e-12 or np.std(y_pred[m]) < 1e-12:
        return 0.0
    val = float(spearmanr(y_true[m], y_pred[m]).statistic)
    return 0.0 if not math.isfinite(val) else val


def safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    if int(m.sum()) < 5:
        return float("nan")
    yt = y_true[m]
    yp = y_pred[m]
    denom = float(np.sum((yt - yt.mean()) ** 2))
    if denom < 1e-12:
        return 0.0
    return float(1.0 - np.sum((yt - yp) ** 2) / denom)


def compute_train_stats(data: dict[str, np.ndarray], train_idx: np.ndarray) -> dict[str, np.ndarray | float]:
    fp = data["free_phys"][train_idx]
    fpm = data["free_phys_mask"][train_idx]
    phys_mean = np.zeros(fp.shape[1], dtype=np.float32)
    phys_std = np.ones(fp.shape[1], dtype=np.float32)
    for j in range(fp.shape[1]):
        vals = fp[fpm[:, j], j]
        if len(vals) > 10:
            phys_mean[j] = float(np.mean(vals))
            phys_std[j] = max(float(np.std(vals)), 1e-3)

    # Monomer chem stats across valid residue tokens (pos >= 1) in train split
    chem_vals = data["monomer_chem"][train_idx, 1:, :]
    chem_mask = data["pad_mask"][train_idx, 1:]
    valid_chem = chem_vals[chem_mask]
    chem_mean = valid_chem.mean(axis=0).astype(np.float32)
    chem_std = np.maximum(valid_chem.std(axis=0), 1e-3).astype(np.float32)

    stats: dict[str, np.ndarray | float] = {
        "phys_mean": phys_mean,
        "phys_std": phys_std,
        "chem_mean": chem_mean,
        "chem_std": chem_std,
    }
    for key in ("perm", "dg", "trypsin", "chymo"):
        arr = data[key][train_idx]
        fin = arr[np.isfinite(arr)]
        stats[f"{key}_mean"] = float(np.mean(fin)) if len(fin) > 10 else 0.0
        stats[f"{key}_std"] = max(float(np.std(fin)), 1e-3) if len(fin) > 10 else 1.0
    return stats


def make_batch(
    data: dict[str, np.ndarray],
    indices: np.ndarray,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    return {
        "monomer_ids": torch.from_numpy(data["monomer_ids"][indices]).to(device, non_blocking=True).long(),
        "mod_flags": torch.from_numpy(data["mod_flags"][indices]).to(device, non_blocking=True),
        "monomer_chem": torch.from_numpy(data["monomer_chem"][indices]).to(device, non_blocking=True),
        "pad_mask": torch.from_numpy(data["pad_mask"][indices]).to(device, non_blocking=True),
        "dist_bucket": torch.from_numpy(data["dist_bucket"][indices]).to(device, non_blocking=True).long(),
        "bond_type": torch.from_numpy(data["bond_type"][indices]).to(device, non_blocking=True).long(),
        "chiral_pair": torch.from_numpy(data["chiral_pair"][indices]).to(device, non_blocking=True).long(),
        "free_phys": torch.from_numpy(data["free_phys"][indices]).to(device, non_blocking=True),
        "free_phys_mask": torch.from_numpy(data["free_phys_mask"][indices]).to(device, non_blocking=True),
        "perm": torch.from_numpy(data["perm"][indices]).to(device, non_blocking=True),
        "dg": torch.from_numpy(data["dg"][indices]).to(device, non_blocking=True),
        "trypsin": torch.from_numpy(data["trypsin"][indices]).to(device, non_blocking=True),
        "chymo": torch.from_numpy(data["chymo"][indices]).to(device, non_blocking=True),
    }


def apply_mask_corruption(
    batch: dict[str, torch.Tensor],
    mask_prob: float = 0.15,
    edge_hide_prob: float = 0.35,
    generator: torch.Generator | None = None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Create corrupted view for MLM + chirality/N-Me + hidden-crosslink prediction without target leakage."""
    B, L = batch["monomer_ids"].shape
    device = batch["monomer_ids"].device

    # Only residue tokens j >= 1 can be masked (never CLS=0 or PAD)
    res_valid = batch["pad_mask"].clone()
    res_valid[:, 0] = False

    rand_u = torch.rand((B, L), device=device, generator=generator)
    tok_mask = res_valid & (rand_u < mask_prob)

    # Ensure at least one residue masked per molecule when possible
    no_mask = (~tok_mask.any(dim=1)) & res_valid.any(dim=1)
    if no_mask.any():
        tok_mask[no_mask, 1] = True

    m_ids = batch["monomer_ids"].clone()
    m_mod = batch["mod_flags"].clone()
    m_chem = batch["monomer_chem"].clone()
    m_bond = batch["bond_type"].clone()
    m_chir = batch["chiral_pair"].clone()

    # 80% <MASK>, 10% random AA token (2..24), 10% keep original ID (always hide mod & chem on masked sites)
    sub_u = torch.rand((B, L), device=device, generator=generator)
    replace_mask = tok_mask & (sub_u < 0.80)
    replace_rand = tok_mask & (sub_u >= 0.80) & (sub_u < 0.90)
    rand_aa = torch.randint(2, 25, (B, L), device=device, generator=generator)
    m_ids = torch.where(replace_mask, torch.full_like(m_ids, MASK_ID), m_ids)
    m_ids = torch.where(replace_rand, rand_aa, m_ids)

    # Zero out sidechain chem, D/NMe flags, and chiral pair features at masked tokens so heads cannot cheat
    m_chem = m_chem.masked_fill(tok_mask.unsqueeze(-1), 0.0)
    m_mod[:, :, 0:2] = m_mod[:, :, 0:2].masked_fill(tok_mask.unsqueeze(-1), 0.0)
    pair_tok_mask = tok_mask.unsqueeze(2) | tok_mask.unsqueeze(1)
    m_chir = m_chir.masked_fill(pair_tok_mask, 0)

    # Hide crosslinks on selected molecules for edge prediction task
    edge_eval_mol = torch.rand((B,), device=device, generator=generator) < edge_hide_prob
    if edge_eval_mol.any():
        m_bond[edge_eval_mol] = 0
        m_mod[edge_eval_mol, :, 4] = 0.0

    corrupted = {
        "monomer_ids": m_ids,
        "mod_flags": m_mod,
        "monomer_chem": m_chem,
        "pad_mask": batch["pad_mask"],
        "dist_bucket": batch["dist_bucket"],
        "bond_type": m_bond,
        "chiral_pair": m_chir,
    }
    return corrupted, tok_mask, edge_eval_mol


def compute_losses(
    model: PeptidePretrainModel,
    batch: dict[str, torch.Tensor],
    t_stats: dict[str, torch.Tensor],
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    # 1. Clean pass for exact global properties (z_P aligned cleanly with downstream inference)
    out_clean = model(batch)

    pred_phys = out_clean["pred_phys"]
    target_phys = (batch["free_phys"] - t_stats["phys_mean"]) / t_stats["phys_std"]
    pmask = batch["free_phys_mask"]

    m2d = pmask[:, :13]
    loss_phys2d = F.smooth_l1_loss(pred_phys[:, :13][m2d], target_phys[:, :13][m2d], beta=0.5) if m2d.any() else pred_phys.sum() * 0.0
    m3d = pmask[:, 13:16]
    loss_phys3d = F.smooth_l1_loss(pred_phys[:, 13:16][m3d], target_phys[:, 13:16][m3d], beta=0.5) if m3d.any() else pred_phys.sum() * 0.0

    def scalar_loss(pred: torch.Tensor, target_raw: torch.Tensor, key: str) -> torch.Tensor:
        fin = torch.isfinite(target_raw)
        if not fin.any():
            return pred.sum() * 0.0
        tgt = (target_raw[fin] - t_stats[f"{key}_mean"]) / t_stats[f"{key}_std"]
        return F.smooth_l1_loss(pred[fin], tgt, beta=0.5)

    loss_perm = scalar_loss(out_clean["pred_perm"], batch["perm"], "perm")
    loss_dg = scalar_loss(out_clean["pred_dg"], batch["dg"], "dg")
    loss_tryp = scalar_loss(out_clean["pred_trypsin"], batch["trypsin"], "trypsin")
    loss_chym = scalar_loss(out_clean["pred_chymo"], batch["chymo"], "chymo")

    # 2. Masked + bond-hidden pass for monomer/mod/chem/edge self-supervision
    corrupted, tok_mask, edge_eval_mol = apply_mask_corruption(batch, generator=generator)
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
        zero = out_clean["z_p"].sum() * 0.0
        loss_aa = loss_d = loss_nme = loss_chem = zero

    # Crosslink edge prediction (only on bond-hidden samples, non-adjacent valid residues i < j)
    if edge_eval_mol.any():
        B, L, _ = batch["bond_type"].shape
        em = edge_eval_mol.view(B, 1, 1)
        res_v = batch["pad_mask"].clone()
        res_v[:, 0] = False
        idx = torch.arange(L, device=res_v.device)
        non_adj = (idx.view(1, 1, L) - idx.view(1, L, 1)) >= 2
        pair_valid = em & res_v.unsqueeze(2) & res_v.unsqueeze(1) & non_adj
        if pair_valid.any():
            logits_e = 0.5 * (out_mask["logits_edge"] + out_mask["logits_edge"].transpose(1, 2))
            tgt_e = (batch["bond_type"] > 0).float()
            loss_edge = F.binary_cross_entropy_with_logits(
                logits_e[pair_valid],
                tgt_e[pair_valid],
                pos_weight=torch.tensor(12.0, device=logits_e.device),
            )
        else:
            loss_edge = out_clean["z_p"].sum() * 0.0
    else:
        loss_edge = out_clean["z_p"].sum() * 0.0

    total = (
        0.6 * loss_aa
        + 0.4 * loss_d
        + 0.4 * loss_nme
        + 0.5 * loss_chem
        + 0.5 * loss_edge
        + 1.5 * loss_phys2d
        + 1.2 * loss_phys3d
        + 1.2 * loss_perm
        + 1.0 * loss_dg
        + 0.6 * loss_tryp
        + 0.6 * loss_chym
    )

    metrics = {
        "total": float(total.detach().item()),
        "aa": float(loss_aa.detach().item()),
        "d": float(loss_d.detach().item()),
        "nme": float(loss_nme.detach().item()),
        "chem": float(loss_chem.detach().item()),
        "edge": float(loss_edge.detach().item()),
        "phys2d": float(loss_phys2d.detach().item()),
        "phys3d": float(loss_phys3d.detach().item()),
        "perm": float(loss_perm.detach().item()),
        "dg": float(loss_dg.detach().item()),
        "trypsin": float(loss_tryp.detach().item()),
        "chymo": float(loss_chym.detach().item()),
    }
    return total, metrics


@torch.no_grad()
def evaluate_val(
    model: PeptidePretrainModel,
    data: dict[str, np.ndarray],
    val_idx: np.ndarray,
    t_stats: dict[str, torch.Tensor],
    stats_np: dict[str, np.ndarray | float],
    device: torch.device,
    batch_size: int = 256,
) -> dict[str, float]:
    model.eval()
    g = torch.Generator(device=device)
    g.manual_seed(12345)

    pred_phys_list, tgt_phys_list, mask_phys_list = [], [], []
    pred_perm_list, pred_dg_list, pred_tryp_list, pred_chym_list = [], [], [], []
    aa_correct = 0
    aa_total = 0
    d_correct = 0
    d_total = 0
    loss_acc = 0.0
    n_batches = 0

    for start in range(0, len(val_idx), batch_size):
        bidx = val_idx[start : start + batch_size]
        batch = make_batch(data, bidx, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = compute_losses(model, batch, t_stats, generator=g)
            out_clean = model(batch)
            corrupted, tok_mask, _ = apply_mask_corruption(batch, generator=g)
            out_mask = model(corrupted)

        loss_acc += float(loss.item())
        n_batches += 1

        if tok_mask.any():
            pred_aa = out_mask["logits_aa"][tok_mask].argmax(dim=-1)
            aa_correct += int((pred_aa == batch["monomer_ids"][tok_mask]).sum().item())
            aa_total += int(tok_mask.sum().item())
            pred_d = (out_mask["logits_d"][tok_mask] > 0).float()
            d_correct += int((pred_d == batch["mod_flags"][:, :, 0][tok_mask]).sum().item())
            d_total += int(tok_mask.sum().item())

        pred_phys_list.append((out_clean["pred_phys"].float() * t_stats["phys_std"] + t_stats["phys_mean"]).cpu().numpy())
        tgt_phys_list.append(data["free_phys"][bidx])
        mask_phys_list.append(data["free_phys_mask"][bidx])
        pred_perm_list.append((out_clean["pred_perm"].float().cpu().numpy()) * stats_np["perm_std"] + stats_np["perm_mean"])
        pred_dg_list.append((out_clean["pred_dg"].float().cpu().numpy()) * stats_np["dg_std"] + stats_np["dg_mean"])
        pred_tryp_list.append((out_clean["pred_trypsin"].float().cpu().numpy()) * stats_np["trypsin_std"] + stats_np["trypsin_mean"])
        pred_chym_list.append((out_clean["pred_chymo"].float().cpu().numpy()) * stats_np["chymo_std"] + stats_np["chymo_mean"])

    p_phys = np.concatenate(pred_phys_list, axis=0)
    t_phys = np.concatenate(tgt_phys_list, axis=0)
    m_phys = np.concatenate(mask_phys_list, axis=0)

    r2_2d = [safe_r2(t_phys[m_phys[:, j], j], p_phys[m_phys[:, j], j]) for j in range(13) if m_phys[:, j].sum() >= 10]
    r2_3d = [safe_r2(t_phys[m_phys[:, j], j], p_phys[m_phys[:, j], j]) for j in range(13, 16) if m_phys[:, j].sum() >= 10]

    p_perm = np.concatenate(pred_perm_list)
    p_dg = np.concatenate(pred_dg_list)
    p_tryp = np.concatenate(pred_tryp_list)
    p_chym = np.concatenate(pred_chym_list)

    return {
        "val_loss": loss_acc / max(n_batches, 1),
        "val_aa_acc": aa_correct / max(aa_total, 1),
        "val_d_acc": d_correct / max(d_total, 1),
        "val_phys2d_r2": float(np.nanmean(r2_2d)) if r2_2d else float("nan"),
        "val_phys3d_r2": float(np.nanmean(r2_3d)) if r2_3d else float("nan"),
        "val_perm_rho": safe_spearman(data["perm"][val_idx], p_perm),
        "val_dg_rho": safe_spearman(data["dg"][val_idx], p_dg),
        "val_trypsin_rho": safe_spearman(data["trypsin"][val_idx], p_tryp),
        "val_chymo_rho": safe_spearman(data["chymo"][val_idx], p_chym),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="/root/autodl-tmp/amp_p/cache/unified_p_corpus.npz")
    ap.add_argument("--ckpt-dir", default="/root/autodl-tmp/amp_p/checkpoints")
    ap.add_argument("--results-dir", default="/root/autodl-tmp/amp_p/results")
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--steps-per-epoch", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training PeptideWorldEncoder on {device} (epochs={args.epochs}, steps={args.steps_per_epoch}, bs={args.batch_size})", flush=True)

    t0 = time.monotonic()
    npz = np.load(args.corpus, allow_pickle=False)
    data = {k: npz[k] for k in npz.files}
    print(f"Loaded corpus arrays ({len(data['sources'])} records) in {time.monotonic() - t0:.1f}s", flush=True)

    train_mask = data["is_pretrain_train"]
    val_mask = data["is_pretrain_val"]
    train_idx = np.where(train_mask)[0]
    val_idx = np.where(val_mask)[0]

    # Partition train indices by source for balanced multi-world batch sampling
    src_weights = {"cycpept": 0.28, "uniprot": 0.22, "megascale": 0.25, "dbaasp": 0.25}
    src_pools: dict[str, np.ndarray] = {}
    for s in src_weights:
        idx = train_idx[data["sources"][train_idx] == s]
        src_pools[s] = idx
        print(f"  Train pool [{s}]: {len(idx)} records", flush=True)
    active_sources = [s for s, idx in src_pools.items() if len(idx) > 0]
    raw_probs = np.array([src_weights[s] for s in active_sources], dtype=np.float64)
    raw_probs /= raw_probs.sum()

    stats_np = compute_train_stats(data, train_idx)
    t_stats: dict[str, torch.Tensor] = {}
    for k, v in stats_np.items():
        t_stats[k] = torch.as_tensor(v, dtype=torch.float32, device=device)

    encoder = PeptideWorldEncoder(
        vocab_size=28,
        d_mod=5,
        d_chem=12,
        d_model=256,
        n_layers=6,
        n_heads=8,
        z_dim=256,
        max_len=100,
        dropout=0.1,
    )
    model = PeptidePretrainModel(encoder, vocab_size=28, d_chem=12, n_free_phys=16).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params:,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02)
    total_steps = args.epochs * args.steps_per_epoch
    warmup_steps = min(400, max(50, total_steps // 10))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    res_dir = Path(args.results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    counts_per_src = np.round(raw_probs * args.batch_size).astype(int)
    counts_per_src[-1] += args.batch_size - int(counts_per_src.sum())

    history: list[dict] = []
    best_val_loss = float("inf")
    best_epoch = -1

    for ep in range(1, args.epochs + 1):
        t_ep = time.monotonic()
        model.train()
        ep_loss_acc: dict[str, float] = {}

        for _ in range(args.steps_per_epoch):
            bidx_parts = [
                rng.choice(src_pools[s], size=int(cnt), replace=True)
                for s, cnt in zip(active_sources, counts_per_src)
                if cnt > 0
            ]
            bidx = np.concatenate(bidx_parts)
            rng.shuffle(bidx)

            batch = make_batch(data, bidx, device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, mdict = compute_losses(model, batch, t_stats)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            for k, v in mdict.items():
                ep_loss_acc[k] = ep_loss_acc.get(k, 0.0) + v / args.steps_per_epoch

        val_metrics = evaluate_val(model, data, val_idx, t_stats, stats_np, device)
        row = {
            "epoch": ep,
            "lr": float(sched.get_last_lr()[0]),
            "elapsed_s": round(time.monotonic() - t_ep, 2),
            "train": {k: round(v, 4) for k, v in ep_loss_acc.items()},
            "val": {k: (round(v, 4) if math.isfinite(v) else None) for k, v in val_metrics.items()},
        }
        history.append(row)

        is_best = val_metrics["val_loss"] < best_val_loss
        if is_best:
            best_val_loss = val_metrics["val_loss"]
            best_epoch = ep
            torch.save(
                {
                    "epoch": ep,
                    "encoder_state": model.encoder.state_dict(),
                    "model_state": model.state_dict(),
                    "stats_np": stats_np,
                    "val_metrics": val_metrics,
                    "args": vars(args),
                },
                ckpt_dir / "p_encoder_best.pt",
            )

        print(
            f"[Ep {ep:02d}/{args.epochs:02d}] {row['elapsed_s']:.1f}s "
            f"tr_loss={ep_loss_acc['total']:.3f} | "
            f"val_loss={val_metrics['val_loss']:.3f}{'*' if is_best else ''} "
            f"aa_acc={val_metrics['val_aa_acc']:.3f} d_acc={val_metrics['val_d_acc']:.3f} "
            f"2dR2={val_metrics['val_phys2d_r2']:.3f} 3dR2={val_metrics['val_phys3d_r2']:.3f} "
            f"permRho={val_metrics['val_perm_rho']:.3f} dGRho={val_metrics['val_dg_rho']:.3f} "
            f"trypRho={val_metrics['val_trypsin_rho']:.3f}",
            flush=True,
        )

    torch.save(
        {
            "epoch": args.epochs,
            "encoder_state": model.encoder.state_dict(),
            "model_state": model.state_dict(),
            "stats_np": stats_np,
            "val_metrics": history[-1]["val"] if history else {},
            "args": vars(args),
        },
        ckpt_dir / "p_encoder_last.pt",
    )

    summary = {
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 5),
        "best_val_metrics": history[best_epoch - 1]["val"] if best_epoch >= 1 else {},
        "last_val_metrics": history[-1]["val"] if history else {},
        "total_time_s": round(time.monotonic() - t0, 1),
        "history": history,
    }
    (res_dir / "pretrain_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"PRETRAIN_DONE best_epoch={best_epoch} best_val_loss={best_val_loss:.4f} total_s={summary['total_time_s']}", flush=True)


if __name__ == "__main__":
    main()

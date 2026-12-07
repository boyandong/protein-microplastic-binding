"""Evaluate frozen PeptideWorldEncoder (z_P) downstream on CycPepMPDB official test & QMAP Split 0."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

from evaluate_mvp import (  # noqa: E402
    TASKS,
    evaluate_modification_pairs,
    evaluate_paired_multi_objective,
    regression_metrics,
)
from model_residue_graph import PeptidePretrainModel, PeptideWorldEncoder  # noqa: E402
from models import (  # noqa: E402
    compute_ood_distance,
    fit_predict_film_ensemble,
    fit_predict_hybrid_film,
    fit_predict_hybrid_xgb,
    fit_predict_ridge,
    fit_predict_xgb_ensemble,
)
from qmap import DBAASPDataset  # noqa: E402
from schema_and_chem import CANONICAL_AA, encode_building_blocks  # noqa: E402

AA20_SET = set(CANONICAL_AA)


@torch.no_grad()
def extract_z_and_perm(
    model: PeptidePretrainModel,
    stats_np: dict,
    arrays: dict[str, np.ndarray],
    indices: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    z_out = np.zeros((len(indices), model.encoder.z_dim), dtype=np.float32)
    perm_out = np.zeros(len(indices), dtype=np.float32)

    for off in range(0, len(indices), batch_size):
        bidx = indices[off : off + batch_size]
        batch = {
            "monomer_ids": torch.from_numpy(arrays["monomer_ids"][bidx].astype(np.int64)).to(device),
            "mod_flags": torch.from_numpy(arrays["mod_flags"][bidx]).to(device),
            "monomer_chem": torch.from_numpy(arrays["monomer_chem"][bidx]).to(device),
            "pad_mask": torch.from_numpy(arrays["pad_mask"][bidx]).to(device),
            "dist_bucket": torch.from_numpy(arrays["dist_bucket"][bidx].astype(np.int64)).to(device),
            "bond_type": torch.from_numpy(arrays["bond_type"][bidx].astype(np.int64)).to(device),
            "chiral_pair": torch.from_numpy(arrays["chiral_pair"][bidx].astype(np.int64)).to(device),
        }
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(batch)
        z_out[off : off + len(bidx)] = out["z_p"].float().cpu().numpy()
        perm_raw = out["pred_perm"].float().cpu().numpy() * stats_np["perm_std"] + stats_np["perm_mean"]
        perm_out[off : off + len(bidx)] = perm_raw

    return z_out, perm_out


def scalar_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    yt, yp = y_true[m], y_pred[m]
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    return {
        "n": int(len(yt)),
        "rmse": float(np.sqrt(np.mean((yt - yp) ** 2))),
        "mae": float(np.mean(np.abs(yt - yp))),
        "r2": float(1.0 - ss_res / max(ss_tot, 1e-12)),
        "spearman": float(spearmanr(yt, yp).statistic),
        "pearson": float(pearsonr(yt, yp).statistic),
    }


def eval_cycpept_official(
    data: dict[str, np.ndarray],
    model: PeptidePretrainModel,
    stats_np: dict,
    device: torch.device,
) -> dict:
    tr_idx = np.flatnonzero(data["is_pretrain_train"] & (data["sources"] == "cycpept") & np.isfinite(data["perm"]))
    te_idx = np.flatnonzero(data["cyc_official_test"] & np.isfinite(data["perm"]))

    z_tr, _ = extract_z_and_perm(model, stats_np, data, tr_idx, device)
    z_te, perm_head_te = extract_z_and_perm(model, stats_np, data, te_idx, device)

    y_tr = data["perm"][tr_idx]
    y_te = data["perm"][te_idx]

    # FreePhys16 baseline (imputed by train mean, standardized on tr_idx)
    fp_tr_raw = data["free_phys"][tr_idx].copy()
    fp_te_raw = data["free_phys"][te_idx].copy()
    fm_tr = data["free_phys_mask"][tr_idx]
    fm_te = data["free_phys_mask"][te_idx]
    for j in range(fp_tr_raw.shape[1]):
        col_m = float(np.mean(fp_tr_raw[fm_tr[:, j], j])) if fm_tr[:, j].any() else 0.0
        fp_tr_raw[~fm_tr[:, j], j] = col_m
        fp_te_raw[~fm_te[:, j], j] = col_m

    results = {
        "n_train": int(len(tr_idx)),
        "n_test": int(len(te_idx)),
        "P-World-ZeroShotHead": scalar_metrics(y_te, perm_head_te),
    }

    def run_ridge(Xtr: np.ndarray, Xte: np.ndarray) -> np.ndarray:
        sc = StandardScaler()
        reg = RidgeCV(alphas=np.logspace(-2, 4, 15))
        reg.fit(sc.fit_transform(Xtr), y_tr)
        return reg.predict(sc.transform(Xte)).astype(np.float32)

    def run_xgb(Xtr: np.ndarray, Xte: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(42)
        val_m = np.zeros(len(Xtr), dtype=bool)
        val_m[rng.choice(len(Xtr), size=max(10, int(0.15 * len(Xtr))), replace=False)] = True
        preds = []
        for s in (0, 1, 2):
            reg = xgb.XGBRegressor(
                n_estimators=500,
                max_depth=5,
                learning_rate=0.04,
                subsample=0.8,
                colsample_bytree=0.7,
                reg_lambda=3.0,
                random_state=s,
                n_jobs=8,
                early_stopping_rounds=30,
                eval_metric="rmse",
            )
            reg.fit(Xtr[~val_m], y_tr[~val_m], eval_set=[(Xtr[val_m], y_tr[val_m])], verbose=False)
            preds.append(reg.predict(Xte))
        return np.mean(preds, axis=0).astype(np.float32)

    results["FreePhys16-Ridge"] = scalar_metrics(y_te, run_ridge(fp_tr_raw, fp_te_raw))
    results["FreePhys16-XGB"] = scalar_metrics(y_te, run_xgb(fp_tr_raw, fp_te_raw))
    results["P-World-Ridge"] = scalar_metrics(y_te, run_ridge(z_tr, z_te))
    results["P-World-XGB"] = scalar_metrics(y_te, run_xgb(z_tr, z_te))
    results["Hybrid-P-World-FreePhys16-XGB"] = scalar_metrics(
        y_te, run_xgb(np.hstack([z_tr, fp_tr_raw]), np.hstack([z_te, fp_te_raw]))
    )
    return results


@torch.no_grad()
def encode_dbaasp_aligned(
    model: PeptidePretrainModel,
    data: dict[str, np.ndarray],
    qmap_ids: np.ndarray,
    samples_by_id: dict[int, object],
    device: torch.device,
) -> np.ndarray:
    """Return Z_p aligned 1-to-1 with qmap_amp_features['ids'] (re-encoding truncated len>99 if any)."""
    z_all = np.zeros((len(qmap_ids), model.encoder.z_dim), dtype=np.float32)
    corpus_dbaasp_map = {int(pid): idx for idx, pid in enumerate(data["dbaasp_ids"]) if int(pid) >= 0}

    direct_q_pos, direct_c_idx = [], []
    missing_q_pos, missing_tensors = [], []
    for q_i, pid in enumerate(qmap_ids):
        pid_int = int(pid)
        if pid_int in corpus_dbaasp_map:
            direct_q_pos.append(q_i)
            direct_c_idx.append(corpus_dbaasp_map[pid_int])
        else:
            s = samples_by_id[pid_int]
            n_act = s.nterminal == "ACT"
            c_amd = s.cterminal == "AMD"
            res = []
            for ic, ch in enumerate(s.sequence[:99]):
                aa = ch.upper()
                if aa not in (AA20_SET | {"O", "B"}):
                    aa = "X"
                res.append({
                    "aa": aa,
                    "is_d": ch.islower(),
                    "is_nme": False,
                    "monomer_smiles": None,
                    "nterm_act": (ic == 0 and n_act),
                    "cterm_amd": (ic == len(s.sequence[:99]) - 1 and c_amd),
                })
            bonds = [(int(b.src), int(b.dst), str(b.bond_type)) for b in (s.bonds or []) if b.src <= 99 and b.dst <= 99]
            missing_q_pos.append(q_i)
            missing_tensors.append(encode_building_blocks(res, bonds, max_len=100))

    model.eval()
    bs = 256
    for off in range(0, len(direct_c_idx), bs):
        cidx = np.array(direct_c_idx[off : off + bs], dtype=np.int64)
        qpos = direct_q_pos[off : off + bs]
        batch = {
            "monomer_ids": torch.from_numpy(data["monomer_ids"][cidx].astype(np.int64)).to(device),
            "mod_flags": torch.from_numpy(data["mod_flags"][cidx]).to(device),
            "monomer_chem": torch.from_numpy(data["monomer_chem"][cidx]).to(device),
            "pad_mask": torch.from_numpy(data["pad_mask"][cidx]).to(device),
            "dist_bucket": torch.from_numpy(data["dist_bucket"][cidx].astype(np.int64)).to(device),
            "bond_type": torch.from_numpy(data["bond_type"][cidx].astype(np.int64)).to(device),
            "chiral_pair": torch.from_numpy(data["chiral_pair"][cidx].astype(np.int64)).to(device),
        }
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z_b = model(batch)["z_p"].float().cpu().numpy()
        z_all[qpos] = z_b

    if missing_tensors:
        for off in range(0, len(missing_tensors), bs):
            sub = missing_tensors[off : off + bs]
            qpos = missing_q_pos[off : off + bs]
            batch = {
                k: torch.from_numpy(np.stack([t[k] for t in sub])).to(device)
                for k in ["monomer_ids", "mod_flags", "monomer_chem", "pad_mask", "dist_bucket", "bond_type", "chiral_pair"]
            }
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z_b = model(batch)["z_p"].float().cpu().numpy()
            z_all[qpos] = z_b

    print(f"Encoded QMAP Z_p aligned: direct={len(direct_q_pos)}, truncated_len>99={len(missing_q_pos)}", flush=True)
    return z_all


def eval_qmap_split0(
    qmap_npz: dict[str, np.ndarray],
    samples_by_id: dict[int, object],
    Z_p: np.ndarray,
) -> dict:
    tr_mask = qmap_npz["train_mask_0"]
    tr_idx = np.flatnonzero(tr_mask)
    te_idx = qmap_npz["test_idx_0"]

    X_seq = qmap_npz["X_seq_phys"]
    X_rd = qmap_npz["X_rdkit"]
    X_esm = qmap_npz["X_esm35m"]
    X_core = np.hstack([X_seq, X_rd[:, :19]])
    X_phys = np.hstack([X_seq, X_rd])
    y = qmap_npz["y_log10"]
    y_tr = y[tr_idx]
    y_te = y[te_idx]
    canon_te = qmap_npz["is_canonical_linear_unmod"][te_idx]

    # Same seed & architecture fits for existing baselines + new P-World arms
    arms: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    t0 = time.monotonic()
    p_esm_film = fit_predict_film_ensemble(X_esm[tr_idx], y_tr, X_esm[te_idx], seeds=(0, 1, 2))
    arms["ESM2-FiLM"] = (p_esm_film.mean, p_esm_film.std)

    p_core_xgb = fit_predict_xgb_ensemble(X_core[tr_idx], y_tr, X_core[te_idx], seeds=(0, 1, 2))
    arms["CorePhys92-XGB"] = (p_core_xgb.mean, p_core_xgb.std)

    p_hyb_esm_xgb = fit_predict_hybrid_xgb(X_phys[tr_idx], X_esm[tr_idx], y_tr, X_phys[te_idx], X_esm[te_idx], seeds=(0, 1, 2))
    arms["Hybrid-PhysChem-ESM-XGB"] = (p_hyb_esm_xgb.mean, p_hyb_esm_xgb.std)
    print(f"Reference Split-0 arms ready in {time.monotonic() - t0:.1f}s", flush=True)

    t0 = time.monotonic()
    p_pw_ridge = fit_predict_ridge(Z_p[tr_idx], y_tr, Z_p[te_idx])
    arms["P-World-Ridge"] = (p_pw_ridge.mean, p_pw_ridge.std)

    p_pw_film = fit_predict_film_ensemble(Z_p[tr_idx], y_tr, Z_p[te_idx], seeds=(0, 1, 2))
    arms["P-World-FiLM"] = (p_pw_film.mean, p_pw_film.std)

    p_pw_xgb = fit_predict_xgb_ensemble(Z_p[tr_idx], y_tr, Z_p[te_idx], seeds=(0, 1, 2))
    arms["P-World-XGB"] = (p_pw_xgb.mean, p_pw_xgb.std)

    p_hyb_pw_film = fit_predict_hybrid_film(X_core[tr_idx], Z_p[tr_idx], y_tr, X_core[te_idx], Z_p[te_idx], seeds=(0, 1, 2))
    arms["Hybrid-P-World-CorePhys92-FiLM"] = (p_hyb_pw_film.mean, p_hyb_pw_film.std)

    p_hyb_pw_xgb = fit_predict_hybrid_xgb(X_core[tr_idx], Z_p[tr_idx], y_tr, X_core[te_idx], Z_p[te_idx], seeds=(0, 1, 2))
    arms["Hybrid-P-World-CorePhys92-XGB"] = (p_hyb_pw_xgb.mean, p_hyb_pw_xgb.std)
    print(f"P-World Split-0 arms done in {time.monotonic() - t0:.1f}s", flush=True)

    res = {
        "n_train": int(len(tr_idx)),
        "n_test": int(len(te_idx)),
        "n_canon_test": int(canon_te.sum()),
        "full_pool": {},
        "canonical_unmodified_linear": {},
    }
    for arm_name, (pm, _) in arms.items():
        res["full_pool"][arm_name] = {t: regression_metrics(pm[:, ti], y_te[:, ti]) for ti, t in enumerate(TASKS)}
        res["canonical_unmodified_linear"][arm_name] = {
            t: regression_metrics(pm[canon_te, ti], y_te[canon_te, ti]) for ti, t in enumerate(TASKS)
        }

    res["mod_pairs"] = evaluate_modification_pairs(samples_by_id, qmap_npz["ids"][te_idx], y_te, arms)
    ood_dist = compute_ood_distance(X_phys[tr_idx], X_phys[te_idx])
    res["paired_top20"] = evaluate_paired_multi_objective(y_te, arms, ood_dist, top_k=20)
    res["paired_top30"] = evaluate_paired_multi_objective(y_te, arms, ood_dist, top_k=30)

    # Few-shot scarcity benchmark (N=200, 500, 1000 on EC and hc50)
    rng = np.random.default_rng(1000)
    few_shot = {}
    for n_sub in [200, 500, 1000]:
        sub_res = {}
        for t_idx, t_name in [(0, "Escherichia coli"), (3, "hc50")]:
            valid_rows = np.flatnonzero(np.isfinite(y_tr[:, t_idx]))
            chosen = rng.choice(valid_rows, size=min(n_sub, len(valid_rows)), replace=False)
            y_sub = np.full((len(chosen), 4), np.nan, dtype=np.float32)
            y_sub[:, t_idx] = y_tr[chosen, t_idx]

            f_esm = fit_predict_film_ensemble(X_esm[tr_idx[chosen]], y_sub, X_esm[te_idx], seeds=(0, 1, 2))
            f_core = fit_predict_xgb_ensemble(X_core[tr_idx[chosen]], y_sub, X_core[te_idx], seeds=(0, 1, 2))
            f_pw_ridge = fit_predict_ridge(Z_p[tr_idx[chosen]], y_sub, Z_p[te_idx])
            f_pw_film = fit_predict_film_ensemble(Z_p[tr_idx[chosen]], y_sub, Z_p[te_idx], seeds=(0, 1, 2))
            f_pw_xgb = fit_predict_xgb_ensemble(Z_p[tr_idx[chosen]], y_sub, Z_p[te_idx], seeds=(0, 1, 2))
            f_hyb_pw = fit_predict_hybrid_xgb(X_core[tr_idx[chosen]], Z_p[tr_idx[chosen]], y_sub, X_core[te_idx], Z_p[te_idx], seeds=(0, 1, 2))
            sub_res[t_name] = {
                "ESM2-FiLM": regression_metrics(f_esm.mean[:, t_idx], y_te[:, t_idx]),
                "CorePhys92-XGB": regression_metrics(f_core.mean[:, t_idx], y_te[:, t_idx]),
                "P-World-Ridge": regression_metrics(f_pw_ridge.mean[:, t_idx], y_te[:, t_idx]),
                "P-World-FiLM": regression_metrics(f_pw_film.mean[:, t_idx], y_te[:, t_idx]),
                "P-World-XGB": regression_metrics(f_pw_xgb.mean[:, t_idx], y_te[:, t_idx]),
                "Hybrid-P-World-CorePhys92-XGB": regression_metrics(f_hyb_pw.mean[:, t_idx], y_te[:, t_idx]),
            }
        few_shot[str(n_sub)] = sub_res
    res["few_shot"] = few_shot

    # Check embedding sensitivity across identical uppercase modification pairs in Split 0 test
    from collections import defaultdict
    by_seq = defaultdict(list)
    for pos, pid in enumerate(qmap_npz["ids"][te_idx]):
        by_seq[samples_by_id[int(pid)].sequence.upper()].append(te_idx[pos])
    pair_cos_dists_p, pair_cos_dists_esm = [], []
    for lst in by_seq.values():
        if len(lst) < 2:
            continue
        for i in range(len(lst)):
            for j in range(i + 1, len(lst)):
                a, b = lst[i], lst[j]
                if samples_by_id[int(qmap_npz["ids"][a])].sequence == samples_by_id[int(qmap_npz["ids"][b])].sequence and (
                    samples_by_id[int(qmap_npz["ids"][a])].nterminal == samples_by_id[int(qmap_npz["ids"][b])].nterminal
                    and samples_by_id[int(qmap_npz["ids"][a])].cterminal == samples_by_id[int(qmap_npz["ids"][b])].cterminal
                    and samples_by_id[int(qmap_npz["ids"][a])].bonds == samples_by_id[int(qmap_npz["ids"][b])].bonds
                ):
                    continue
                za, zb = Z_p[a], Z_p[b]
                cp = float(1.0 - np.dot(za, zb) / (max(np.linalg.norm(za) * np.linalg.norm(zb), 1e-8)))
                ea, eb = X_esm[a], X_esm[b]
                ce = float(1.0 - np.dot(ea, eb) / (max(np.linalg.norm(ea) * np.linalg.norm(eb), 1e-8)))
                pair_cos_dists_p.append(cp)
                pair_cos_dists_esm.append(ce)
    res["mod_pair_embedding_sensitivity"] = {
        "n_distinct_mod_pairs": len(pair_cos_dists_p),
        "z_p_mean_cosine_distance": float(np.mean(pair_cos_dists_p)) if pair_cos_dists_p else 0.0,
        "z_p_nonzero_diff_frac": float(np.mean(np.array(pair_cos_dists_p) > 1e-5)) if pair_cos_dists_p else 0.0,
        "esm2_mean_cosine_distance": float(np.mean(pair_cos_dists_esm)) if pair_cos_dists_esm else 0.0,
    }
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/root/autodl-tmp/amp_p/checkpoints/p_encoder_best.pt")
    ap.add_argument("--corpus", default="/root/autodl-tmp/amp_p/cache/unified_p_corpus.npz")
    ap.add_argument("--qmap-npz", default="/root/autodl-tmp/amp_p/cache/qmap_amp_features.npz")
    ap.add_argument("--dbaasp-json", default="/root/autodl-tmp/amp_p/data/raw/qmap/dbaasp.json")
    ap.add_argument("--out", default="/root/autodl-tmp/amp_p/results/downstream_eval.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    encoder = PeptideWorldEncoder(vocab_size=28, d_mod=5, d_chem=12, d_model=256, n_layers=6, n_heads=8, z_dim=256, max_len=100, dropout=0.1)
    model = PeptidePretrainModel(encoder, vocab_size=28, d_chem=12, n_free_phys=16)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    stats_np = ckpt["stats_np"]
    print(f"Loaded checkpoint epoch={ckpt['epoch']} on {device}", flush=True)

    npz = np.load(args.corpus, allow_pickle=False)
    data = {k: npz[k] for k in npz.files}

    cyc_res = eval_cycpept_official(data, model, stats_np, device)
    print("CycPepMPDB official test:", json.dumps(cyc_res, indent=2), flush=True)

    qmap_raw = np.load(args.qmap_npz, allow_pickle=False)
    qmap_npz = {k: qmap_raw[k] for k in qmap_raw.files}
    dbaasp_path = Path(args.dbaasp_json)
    if dbaasp_path.exists():
        ds = DBAASPDataset(data=json.loads(dbaasp_path.read_text(encoding="utf-8")))
    else:
        ds = DBAASPDataset()
    samples_by_id = {int(s.id): s for s in ds}
    Z_p = encode_dbaasp_aligned(model, data, qmap_npz["ids"], samples_by_id, device)
    np.savez_compressed("/root/autodl-tmp/amp_p/cache/dbaasp_z_p.npz", ids=qmap_npz["ids"], Z_p=Z_p)

    qmap_res = eval_qmap_split0(qmap_npz, samples_by_id, Z_p)

    out_payload = {
        "checkpoint_epoch": int(ckpt["epoch"]),
        "checkpoint_val_metrics": ckpt.get("val_metrics", {}),
        "cycpept_official_test": cyc_res,
        "qmap_split0": qmap_res,
    }
    Path(args.out).write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"Saved downstream results to {args.out}", flush=True)

    print("\n=== QMAP SPLIT 0 FULL POOL SUMMARY ===")
    for t in TASKS:
        print(f"\n-- {t} --")
        for arm in qmap_res["full_pool"]:
            m = qmap_res["full_pool"][arm][t]
            print(f"{arm:30s} | Sp={m['spearman']:+.4f} | R2={m['r2']:+.4f} | MAE={m['mae']:.4f}")

    print("\n=== QMAP SPLIT 0 MOD-PAIRS ===")
    for t in ["Escherichia coli", "hc50"]:
        mp = qmap_res["mod_pairs"][t]
        print(f"-- {t} (n_pairs={mp['n_pairs']}) --")
        for arm, m in mp["arms"].items():
            print(f"{arm:30s} | acc(ties=0.5)={m['directional_acc_ties_half']:.3f} | corr={m['correct']} ties={m['ties']} wrong={m['wrong']}")


if __name__ == "__main__":
    main()

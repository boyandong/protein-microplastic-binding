"""Run full homology-isolated AMP MVP benchmarks comparing ESM2-FiLM vs. Physics+SMILES & Multi-Objective Pareto."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, pearsonr, spearmanr

MVP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(MVP_DIR))

from models import (  # noqa: E402
    compute_ood_distance,
    fit_predict_condition_median,
    fit_predict_film_ensemble,
    fit_predict_hybrid_film,
    fit_predict_hybrid_xgb,
    fit_predict_ridge,
    fit_predict_xgb_ensemble,
)
from qmap import DBAASPDataset  # noqa: E402

TASKS = ["Escherichia coli", "Staphylococcus aureus", "Pseudomonas aeruginosa", "hc50"]


def regression_metrics(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    valid = np.isfinite(target) & np.isfinite(pred)
    p = pred[valid]
    y = target[valid]
    if len(y) < 10:
        return {"n": int(len(y)), "rmse": float("nan"), "mae": float("nan"), "r2": float("nan"), "spearman": float("nan"), "pearson": float("nan")}
    mse = float(np.mean((y - p) ** 2))
    mae = float(np.mean(np.abs(y - p)))
    rmse = float(np.sqrt(mse))
    ss_res = float(np.sum((y - p) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else float("nan")
    sp = float(spearmanr(y, p).statistic)
    pe = float(pearsonr(y, p).statistic)
    kt = float(kendalltau(y, p).statistic)
    return {
        "n": int(len(y)),
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "spearman": sp,
        "pearson": pe,
        "kendall": kt,
    }


def pareto_layers(minimize_x: np.ndarray, maximize_y: np.ndarray) -> np.ndarray:
    """Assign 0-indexed Pareto front layer (0 = non-dominated front)."""
    n = len(minimize_x)
    remaining = np.ones(n, dtype=bool)
    ranks = np.full(n, n, dtype=int)
    layer = 0
    while remaining.any():
        idx = np.flatnonzero(remaining)
        x = minimize_x[idx]
        y = maximize_y[idx]
        front = []
        for k in range(len(idx)):
            dominated = np.any((x <= x[k]) & (y >= y[k]) & ((x < x[k]) | (y > y[k])))
            if not dominated:
                front.append(idx[k])
        ranks[front] = layer
        remaining[front] = False
        layer += 1
    return ranks


def evaluate_paired_multi_objective(
    y_true: np.ndarray,
    preds_by_arm: dict[str, tuple[np.ndarray, np.ndarray]],
    ood_dist: np.ndarray,
    top_k: int = 20,
) -> dict:
    """Evaluate real-world Top-K Active+Safe hit rate on held-out peptides with BOTH E. coli MIC and HC50."""
    ec_true = y_true[:, 0]  # log10(MIC_EC uM)
    hc_true = y_true[:, 3]  # log10(HC50 uM)
    paired_mask = np.isfinite(ec_true) & np.isfinite(hc_true)
    idx = np.flatnonzero(paired_mask)
    if len(idx) < top_k:
        return {"n_paired": int(len(idx))}

    ec_sub = ec_true[idx]
    hc_sub = hc_true[idx]
    ood_sub = ood_dist[idx]

    # Ground-truth active & safe definitions:
    # Active <= 10 uM (log10 <= 1.0) AND Safe >= 100 uM (log10 >= 2.0) => SI >= 10
    hit_10_100 = (ec_sub <= 1.0) & (hc_sub >= 2.0)
    # Stricter active <= 8 uM (log10 <= 0.903) AND Safe >= 128 uM (log10 >= 2.107)
    hit_8_128 = (ec_sub <= np.log10(8.0)) & (hc_sub >= np.log10(128.0))
    # Severe hemolytic false positive: HC50 < 50 uM (log10 < 1.699)
    toxic_fail = hc_sub < np.log10(50.0)
    true_si_log = hc_sub - ec_sub

    out = {
        "n_paired": int(len(idx)),
        "pool_base_rate_10_100": float(hit_10_100.mean()),
        "pool_base_rate_8_128": float(hit_8_128.mean()),
        "pool_toxic_rate_lt50": float(toxic_fail.mean()),
        "strategies": {},
    }

    def summarize(sel: np.ndarray) -> dict[str, float]:
        return {
            "k": int(len(sel)),
            "hits_10_100": int(hit_10_100[sel].sum()),
            "hit_rate_10_100": float(hit_10_100[sel].mean()),
            "hits_8_128": int(hit_8_128[sel].sum()),
            "hit_rate_8_128": float(hit_8_128[sel].mean()),
            "toxic_fails_lt50": int(toxic_fail[sel].sum()),
            "toxic_rate_lt50": float(toxic_fail[sel].mean()),
            "median_true_SI": float(10.0 ** np.median(true_si_log[sel])),
            "median_true_EC_uM": float(10.0 ** np.median(ec_sub[sel])),
            "median_true_HC50_uM": float(10.0 ** np.median(hc_sub[sel])),
        }

    for arm_name, (p_mean, p_std) in preds_by_arm.items():
        ec_p = p_mean[idx, 0]
        hc_p = p_mean[idx, 3]
        hc_s = p_std[idx, 3]

        # Strategy 1: Naive potency-only ranking (lowest predicted MIC)
        order_mic = np.argsort(ec_p)[:top_k]
        out["strategies"][f"{arm_name}__potency_only"] = summarize(order_mic)

        # Strategy 2: Naive selectivity ranking (max predicted HC50 - MIC)
        order_si = np.argsort(-(hc_p - ec_p))[:top_k]
        out["strategies"][f"{arm_name}__naive_SI"] = summarize(order_si)

        # Strategy 3: Uncertainty-gated + Hard safety floor + Pareto frontier
        # Reject top 15% OOD tail in physics space, require conservative safety lower bound (pred - 0.5*std)
        ood_thresh = np.quantile(ood_sub, 0.85)
        in_domain = ood_sub <= ood_thresh
        hc_lcb = hc_p - 0.5 * hc_s
        safe_gate = in_domain & (hc_lcb >= np.log10(80.0))
        if safe_gate.sum() < top_k:
            # Relax gracefully to top safest in-domain pool if hard gate leaves < top_k
            cand_pool = np.flatnonzero(in_domain)
            cand_pool = cand_pool[np.argsort(-hc_lcb[cand_pool])[: max(top_k, int(0.4 * len(cand_pool)))]]
        else:
            cand_pool = np.flatnonzero(safe_gate)

        layers = pareto_layers(ec_p[cand_pool], hc_lcb[cand_pool])
        si_lcb = hc_lcb[cand_pool] - ec_p[cand_pool]
        # Primary sort: Pareto front layer ascending, tiebreak by conservative SI descending
        order_pareto = cand_pool[np.lexsort((-si_lcb, layers))[:top_k]]
        out["strategies"][f"{arm_name}__pareto_ood_safe"] = summarize(order_pareto)

    return out


def evaluate_modification_pairs(
    samples_by_id: dict[int, object],
    ids_te: np.ndarray,
    y_te: np.ndarray,
    arms: dict[str, tuple[np.ndarray, np.ndarray]],
    min_abs_delta_log10: float = 0.30,
) -> dict:
    """Evaluate pairs in the test split sharing identical uppercase sequence but different chemical mods."""
    from collections import defaultdict

    by_seq = defaultdict(list)
    for idx_pos, pid in enumerate(ids_te):
        s = samples_by_id[int(pid)]
        by_seq[s.sequence.upper()].append(idx_pos)

    out = {}
    for t_idx, t_name in [(0, "Escherichia coli"), (3, "hc50")]:
        pairs = []
        for pos_list in by_seq.values():
            if len(pos_list) < 2:
                continue
            for a_i in range(len(pos_list)):
                for b_i in range(a_i + 1, len(pos_list)):
                    ia, ib = pos_list[a_i], pos_list[b_i]
                    ya, yb = y_te[ia, t_idx], y_te[ib, t_idx]
                    if np.isfinite(ya) and np.isfinite(yb) and abs(yb - ya) >= min_abs_delta_log10:
                        pairs.append((ia, ib, float(yb - ya)))

        task_res = {"n_pairs": len(pairs), "arms": {}}
        if pairs:
            ia_arr = np.array([p[0] for p in pairs])
            ib_arr = np.array([p[1] for p in pairs])
            dy = np.array([p[2] for p in pairs])
            for arm_name, (p_mean, _) in arms.items():
                dp = p_mean[ib_arr, t_idx] - p_mean[ia_arr, t_idx]
                tie_mask = np.abs(dp) < 1e-6
                ties = int(np.sum(tie_mask))
                correct = int(np.sum((~tie_mask) & ((dp * dy) > 0.0)))
                wrong = int(len(pairs) - ties - correct)
                task_res["arms"][arm_name] = {
                    "correct": correct,
                    "ties": ties,
                    "wrong": wrong,
                    "directional_acc_excl_ties": float(correct / max(1, correct + wrong)),
                    "directional_acc_ties_half": float((correct + 0.5 * ties) / len(pairs)),
                }
        out[t_name] = task_res
    return out


def run_split(data: dict, split: int) -> dict:
    tmask = data[f"train_mask_{split}"]
    tidx = data[f"test_idx_{split}"]

    X_seq = data["X_seq_phys"]
    X_rd = data["X_rdkit"]
    X_esm = data["X_esm35m"]
    y = data["y_log10"]
    is_canon_unmod = data["is_canonical_linear_unmod"]

    # Composition-only baseline columns: length, log_length (0:2) + 20 AA fractions (last 20 cols of X_seq)
    X_comp = np.hstack([X_seq[:, :2], X_seq[:, -20:]])
    # 92 scalar continuous biophysical + RDKit descriptors (excluding 128 sparse Morgan FP bits)
    X_core_phys = np.hstack([X_seq, X_rd[:, :19]])
    X_phys = np.hstack([X_seq, X_rd])

    tr_idx = np.flatnonzero(tmask)
    y_tr = y[tr_idx]
    y_te = y[tidx]
    canon_te = is_canon_unmod[tidx]

    print(f"\n=== Split {split}: train_pool={len(tr_idx)}, test={len(tidx)}, canon_unmod_test={int(canon_te.sum())} ===", flush=True)

    arms: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    t0 = time.monotonic()
    p_med = fit_predict_condition_median(y_tr, len(tidx))
    arms["ConditionMedian"] = (p_med.mean, p_med.std)

    p_comp = fit_predict_ridge(X_comp[tr_idx], y_tr, X_comp[tidx])
    arms["CompositionRidge"] = (p_comp.mean, p_comp.std)
    print(f"Floor baselines done ({time.monotonic() - t0:.1f}s)", flush=True)

    t0 = time.monotonic()
    p_esm_ridge = fit_predict_ridge(X_esm[tr_idx], y_tr, X_esm[tidx])
    arms["ESM2-Ridge"] = (p_esm_ridge.mean, p_esm_ridge.std)

    p_esm_film = fit_predict_film_ensemble(X_esm[tr_idx], y_tr, X_esm[tidx], seeds=(0, 1, 2))
    arms["ESM2-FiLM"] = (p_esm_film.mean, p_esm_film.std)
    print(f"ESM2 baselines (Ridge + Repo FiLM) done ({time.monotonic() - t0:.1f}s)", flush=True)

    t0 = time.monotonic()
    p_phys_film = fit_predict_film_ensemble(X_phys[tr_idx], y_tr, X_phys[tidx], seeds=(0, 1, 2))
    arms["PhysChem-FiLM"] = (p_phys_film.mean, p_phys_film.std)

    p_core_xgb = fit_predict_xgb_ensemble(X_core_phys[tr_idx], y_tr, X_core_phys[tidx], seeds=(0, 1, 2))
    arms["CorePhys92-XGB"] = (p_core_xgb.mean, p_core_xgb.std)

    p_phys_xgb = fit_predict_xgb_ensemble(X_phys[tr_idx], y_tr, X_phys[tidx], seeds=(0, 1, 2))
    arms["PhysChem-XGB"] = (p_phys_xgb.mean, p_phys_xgb.std)
    print(f"PhysChem models (FiLM + XGB) done ({time.monotonic() - t0:.1f}s)", flush=True)

    t0 = time.monotonic()
    p_hyb_film = fit_predict_hybrid_film(X_phys[tr_idx], X_esm[tr_idx], y_tr, X_phys[tidx], X_esm[tidx], seeds=(0, 1, 2))
    arms["Hybrid-PhysChem-ESM-FiLM"] = (p_hyb_film.mean, p_hyb_film.std)

    p_hyb_xgb = fit_predict_hybrid_xgb(X_phys[tr_idx], X_esm[tr_idx], y_tr, X_phys[tidx], X_esm[tidx], seeds=(0, 1, 2))
    arms["Hybrid-PhysChem-ESM-XGB"] = (p_hyb_xgb.mean, p_hyb_xgb.std)
    print(f"Hybrid PhysChem+ESM (FiLM + XGB) done ({time.monotonic() - t0:.1f}s)", flush=True)

    # Evaluate Full Realistic Pool & Canonical Linear Unmodified Subset
    split_res = {"full_pool": {}, "canonical_unmodified_linear": {}, "paired_top20": {}, "few_shot": {}, "mod_pairs": {}}
    for arm_name, (p_mean, _) in arms.items():
        split_res["full_pool"][arm_name] = {
            t_name: regression_metrics(p_mean[:, t_i], y_te[:, t_i]) for t_i, t_name in enumerate(TASKS)
        }
        split_res["canonical_unmodified_linear"][arm_name] = {
            t_name: regression_metrics(p_mean[canon_te, t_i], y_te[canon_te, t_i]) for t_i, t_name in enumerate(TASKS)
        }

    # Modification-pair sensitivity audit: same uppercase AA string, different cap/D-aa/bond, |delta_true| >= 0.3 (~2x)
    split_res["mod_pairs"] = evaluate_modification_pairs(data["_samples_by_id"], data["ids"][tidx], y_te, arms)

    # OOD distance in physics space and multi-objective evaluation
    ood_dist = compute_ood_distance(X_phys[tr_idx], X_phys[tidx])
    split_res["paired_top20"] = evaluate_paired_multi_objective(y_te, arms, ood_dist, top_k=20)
    split_res["paired_top30"] = evaluate_paired_multi_objective(y_te, arms, ood_dist, top_k=30)

    # Small-sample stress test on HC50 (task 3) and E. coli (task 0): N = 200, 500, 1000
    rng = np.random.default_rng(1000 + split)
    for n_sub in [200, 500, 1000]:
        sub_res = {}
        for t_idx, t_name in [(0, "Escherichia coli"), (3, "hc50")]:
            valid_rows = np.flatnonzero(np.isfinite(y_tr[:, t_idx]))
            chosen = rng.choice(valid_rows, size=min(n_sub, len(valid_rows)), replace=False)
            y_sub = np.full((len(chosen), 4), np.nan, dtype=np.float32)
            y_sub[:, t_idx] = y_tr[chosen, t_idx]
            # Also evaluate single-task FiLM vs PhysChem-XGB vs Hybrid-XGB on scarce data!
            # Keep single-task vector target for FiLM on this single condition
            f_esm = fit_predict_film_ensemble(X_esm[tr_idx[chosen]], y_sub, X_esm[tidx], seeds=(0, 1, 2))
            f_core = fit_predict_xgb_ensemble(X_core_phys[tr_idx[chosen]], y_sub, X_core_phys[tidx], seeds=(0, 1, 2))
            f_phys = fit_predict_xgb_ensemble(X_phys[tr_idx[chosen]], y_sub, X_phys[tidx], seeds=(0, 1, 2))
            f_hyb = fit_predict_hybrid_xgb(
                X_phys[tr_idx[chosen]], X_esm[tr_idx[chosen]], y_sub, X_phys[tidx], X_esm[tidx], seeds=(0, 1, 2)
            )
            sub_res[t_name] = {
                "ESM2-FiLM": regression_metrics(f_esm.mean[:, t_idx], y_te[:, t_idx]),
                "CorePhys92-XGB": regression_metrics(f_core.mean[:, t_idx], y_te[:, t_idx]),
                "PhysChem-XGB": regression_metrics(f_phys.mean[:, t_idx], y_te[:, t_idx]),
                "Hybrid-PhysChem-ESM-XGB": regression_metrics(f_hyb.mean[:, t_idx], y_te[:, t_idx]),
            }
        split_res["few_shot"][str(n_sub)] = sub_res

    return split_res


def aggregate_splits(split_results: list[dict]) -> dict:
    arms = list(split_results[0]["full_pool"].keys())
    summary = {
        "full_pool_mean": {},
        "canonical_unmodified_mean": {},
        "paired_top20_mean": {},
        "paired_top30_mean": {},
        "few_shot_mean": {},
        "mod_pairs_mean": {},
    }

    for pool_key, out_key in [("full_pool", "full_pool_mean"), ("canonical_unmodified_linear", "canonical_unmodified_mean")]:
        for arm in arms:
            summary[out_key][arm] = {}
            for t in TASKS:
                vals = [sr[pool_key][arm][t] for sr in split_results]
                summary[out_key][arm][t] = {
                    m: float(np.nanmean([v[m] for v in vals])) for m in ["n", "rmse", "mae", "r2", "spearman", "pearson"]
                }

    for key_in, key_out in [("paired_top20", "paired_top20_mean"), ("paired_top30", "paired_top30_mean")]:
        strat_names = list(split_results[0][key_in]["strategies"].keys())
        for st in strat_names:
            vals = [sr[key_in]["strategies"][st] for sr in split_results]
            summary[key_out][st] = {
                m: float(np.mean([v[m] for v in vals]))
                for m in ["hits_10_100", "hit_rate_10_100", "hits_8_128", "hit_rate_8_128", "toxic_fails_lt50", "toxic_rate_lt50", "median_true_SI"]
            }

    for t in ["Escherichia coli", "hc50"]:
        summary["mod_pairs_mean"][t] = {
            "n_pairs_mean": float(np.mean([sr["mod_pairs"][t]["n_pairs"] for sr in split_results])),
            "arms": {},
        }
        for arm in arms:
            vals = [sr["mod_pairs"][t]["arms"].get(arm) for sr in split_results if sr["mod_pairs"][t]["n_pairs"] > 0]
            if vals:
                summary["mod_pairs_mean"][t]["arms"][arm] = {
                    m: float(np.mean([v[m] for v in vals]))
                    for m in ["correct", "ties", "wrong", "directional_acc_ties_half"]
                }

    for n_sub in ["200", "500", "1000"]:
        summary["few_shot_mean"][n_sub] = {}
        for t in ["Escherichia coli", "hc50"]:
            summary["few_shot_mean"][n_sub][t] = {}
            for arm in ["ESM2-FiLM", "CorePhys92-XGB", "PhysChem-XGB", "Hybrid-PhysChem-ESM-XGB"]:
                vals = [sr["few_shot"][n_sub][t][arm] for sr in split_results]
                summary["few_shot_mean"][n_sub][t][arm] = {
                    m: float(np.nanmean([v[m] for v in vals])) for m in ["spearman", "pearson", "mae", "r2"]
                }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--reuse-valid", action="store_true")
    args = parser.parse_args()

    cache_path = MVP_DIR / "cache" / "qmap_amp_features.npz"
    raw = np.load(cache_path, allow_pickle=False)
    data = {k: raw[k] for k in raw.files}
    ds = DBAASPDataset()
    data["_samples_by_id"] = {int(s.id): s for s in ds}

    out_dir = MVP_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    split_results = []
    for sp in args.splits:
        sp_path = out_dir / f"split_{sp}_results.json"
        if args.reuse_valid and sp_path.exists():
            cached = json.loads(sp_path.read_text(encoding="utf-8"))
            if "CorePhys92-XGB" in cached.get("full_pool", {}) and "CorePhys92-XGB" in cached.get("few_shot", {}).get("200", {}).get("Escherichia coli", {}):
                print(f"Reusing valid cached {sp_path.name}", flush=True)
                split_results.append(cached)
                continue
        res = run_split(data, sp)
        split_results.append(res)
        sp_path.write_text(json.dumps(res, indent=2), encoding="utf-8")

    summary = aggregate_splits(split_results)
    (out_dir / "summary_mean.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n================ FULL POOL MEAN ACROSS SPLITS ================")
    for t in TASKS:
        print(f"\n--- Target: {t} ---")
        for arm, metrics_dict in summary["full_pool_mean"].items():
            m = metrics_dict[t]
            print(f"{arm:26s} | n={m['n']:6.1f} | Spearman={m['spearman']:+.4f} | Pearson={m['pearson']:+.4f} | MAE={m['mae']:.4f} | R2={m['r2']:+.4f}")

    print("\n================ CANONICAL UNMODIFIED LINEAR MEAN ================")
    for t in ["Escherichia coli", "hc50"]:
        print(f"\n--- Target: {t} ---")
        for arm, metrics_dict in summary["canonical_unmodified_mean"].items():
            m = metrics_dict[t]
            print(f"{arm:26s} | n={m['n']:6.1f} | Spearman={m['spearman']:+.4f} | Pearson={m['pearson']:+.4f} | MAE={m['mae']:.4f} | R2={m['r2']:+.4f}")

    print("\n================ PAIRED TOP-20 MULTI-OBJECTIVE ================")
    for st, m in summary["paired_top20_mean"].items():
        print(f"{st:42s} | Hit(10/100)={m['hit_rate_10_100']:.3f} ({m['hits_10_100']:.1f}/20) | Toxic(<50)={m['toxic_rate_lt50']:.3f} | MedSI={m['median_true_SI']:.1f}")

    print("\n================ MODIFICATION-PAIR DIRECTIONAL ACC ================")
    for t in ["Escherichia coli", "hc50"]:
        mp = summary["mod_pairs_mean"][t]
        print(f"\n--- {t} (mean n_pairs={mp['n_pairs_mean']:.1f}) ---")
        for arm, m in mp["arms"].items():
            print(f"{arm:26s} | acc(ties=0.5)={m['directional_acc_ties_half']:.3f} | correct={m['correct']:.1f} ties={m['ties']:.1f} wrong={m['wrong']:.1f}")

    print("\n================ FEW-SHOT SCARCITY TEST (SPEARMAN) ================")
    for n_sub, td in summary["few_shot_mean"].items():
        for t, ad in td.items():
            row = " | ".join(f"{arm}={ad[arm]['spearman']:+.4f}" for arm in ["ESM2-FiLM", "CorePhys92-XGB", "PhysChem-XGB", "Hybrid-PhysChem-ESM-XGB"])
            print(f"N={n_sub:4s} | {t:18s} | {row}")


if __name__ == "__main__":
    main()

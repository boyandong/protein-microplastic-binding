"""Inspect feature importances and concrete split-0 Top-20 peptide selection comparisons."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import xgboost as xgb

MVP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(MVP_DIR))

from evaluate_mvp import pareto_layers  # noqa: E402
from models import compute_ood_distance, fit_predict_film_ensemble, fit_predict_hybrid_xgb, impute_and_scale  # noqa: E402
from qmap import DBAASPDataset  # noqa: E402


def main() -> None:
    cache_path = MVP_DIR / "cache" / "qmap_amp_features.npz"
    raw = np.load(cache_path, allow_pickle=False)
    data = {k: raw[k] for k in raw.files}

    ds = DBAASPDataset()
    by_id = {int(s.id): s for s in ds}

    tmask = data["train_mask_0"]
    tidx = data["test_idx_0"]
    tr_idx = np.flatnonzero(tmask)

    X_phys = np.hstack([data["X_seq_phys"], data["X_rdkit"]])
    phys_names = list(data["seq_names"]) + list(data["rdkit_names"])
    X_esm = data["X_esm35m"]
    y = data["y_log10"]
    y_tr = y[tr_idx]
    y_te = y[tidx]

    # 1. XGBoost gain feature importance on E. coli MIC (task 0) and HC50 (task 3) using PhysChem only
    feat_imp = {}
    for t_i, t_name in [(0, "Escherichia coli"), (3, "hc50")]:
        valid = np.isfinite(y_tr[:, t_i])
        model = xgb.XGBRegressor(
            n_estimators=250,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.6,
            reg_lambda=3.0,
            min_child_weight=5,
            random_state=0,
            n_jobs=4,
        )
        model.fit(X_phys[tr_idx][valid], y_tr[valid, t_i], verbose=False)
        booster = model.get_booster()
        gain = booster.get_score(importance_type="gain")
        # Map f0..fn to names
        pairs = []
        for k, v in gain.items():
            idx = int(k[1:])
            pairs.append((phys_names[idx], float(v)))
        pairs.sort(key=lambda x: -x[1])
        feat_imp[t_name] = [{"feature": n, "gain": round(g, 3)} for n, g in pairs[:20]]

    # 2. Concrete paired Top-20 picks on split 0: ESM2-FiLM naive_SI vs Hybrid-XGB pareto_ood_safe
    p_esm = fit_predict_film_ensemble(X_esm[tr_idx], y_tr, X_esm[tidx], seeds=(0, 1, 2))
    p_hyb = fit_predict_hybrid_xgb(X_phys[tr_idx], X_esm[tr_idx], y_tr, X_phys[tidx], X_esm[tidx], seeds=(0, 1, 2))
    ood = compute_ood_distance(X_phys[tr_idx], X_phys[tidx])

    paired_idx = np.flatnonzero(np.isfinite(y_te[:, 0]) & np.isfinite(y_te[:, 3]))

    def format_rows(sel_sub: np.ndarray, p_mean: np.ndarray, p_std: np.ndarray):
        rows = []
        for pos in paired_idx[sel_sub]:
            pid = int(data["ids"][tidx[pos]])
            s = by_id[pid]
            ec_true = float(10.0 ** y_te[pos, 0])
            hc_true = float(10.0 ** y_te[pos, 3])
            ec_pred = float(10.0 ** p_mean[pos, 0])
            hc_pred = float(10.0 ** p_mean[pos, 3])
            rows.append({
                "id": pid,
                "sequence": s.sequence,
                "nterm": s.nterminal,
                "cterm": s.cterminal,
                "n_bonds": len(s.bonds),
                "true_EC_uM": round(ec_true, 2),
                "true_HC50_uM": round(hc_true, 2),
                "true_SI": round(hc_true / ec_true, 2),
                "pred_EC_uM": round(ec_pred, 2),
                "pred_HC50_uM": round(hc_pred, 2),
                "hc50_std_log10": round(float(p_std[pos, 3]), 3),
                "ood_dist": round(float(ood[pos]), 3),
                "is_hit_10_100": bool(ec_true <= 10.0 and hc_true >= 100.0),
                "is_toxic_lt50": bool(hc_true < 50.0),
            })
        return rows

    ec_e = p_esm.mean[paired_idx, 0]
    hc_e = p_esm.mean[paired_idx, 3]
    sel_esm_si = np.argsort(-(hc_e - ec_e))[:20]

    ec_h = p_hyb.mean[paired_idx, 0]
    hc_h = p_hyb.mean[paired_idx, 3]
    hc_hs = p_hyb.std[paired_idx, 3]
    ood_sub = ood[paired_idx]
    in_dom = ood_sub <= np.quantile(ood_sub, 0.85)
    hc_lcb = hc_h - 0.5 * hc_hs
    safe = in_dom & (hc_lcb >= np.log10(80.0))
    cand_pool = np.flatnonzero(safe) if safe.sum() >= 20 else np.flatnonzero(in_dom)
    layers = pareto_layers(ec_h[cand_pool], hc_lcb[cand_pool])
    si_lcb = hc_lcb[cand_pool] - ec_h[cand_pool]
    sel_hyb_pareto = cand_pool[np.lexsort((-si_lcb, layers))[:20]]

    out = {
        "top_physics_features_gain": feat_imp,
        "split0_top20_esm_film_naive_SI": format_rows(sel_esm_si, p_esm.mean, p_esm.std),
        "split0_top20_hybrid_xgb_pareto_safe": format_rows(sel_hyb_pareto, p_hyb.mean, p_hyb.std),
    }
    out_path = MVP_DIR / "results" / "split_0_insights.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()

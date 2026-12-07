"""Evaluate 5-Factor (P + S(P,E) + T + E + A) vs P-only under strict QMAP Split-0 homology isolation."""
from __future__ import annotations

import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from scipy.stats import pearsonr, spearmanr
import xgboost as xgb

RDLogger.DisableLog("rdApp.*")

EA_DIR = Path(__file__).resolve().parent
AMP_MVP_DIR = EA_DIR.parent
PROC_DIR = EA_DIR / "processed"
OUT_DIR = EA_DIR / "results"
sys.path.insert(0, str(AMP_MVP_DIR))

from features import extract_sequence_physics  # noqa: E402
import qmap._pwiden_engine as pe  # noqa: E402


def reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    yt, yp = y_true[m], y_pred[m]
    if len(yt) < 10:
        return {"n": int(len(yt)), "r2": float("nan"), "spearman": float("nan"), "pearson": float("nan"), "mae": float("nan"), "rmse": float("nan")}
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


def compute_peptide_feature_bank(df_pep: pd.DataFrame) -> tuple[np.ndarray, list[str], dict[str, int]]:
    """Build unified 86-dim P_phys bank (73 seq biophysics + 13 RDKit 2D) for every peptide_key."""
    rows = []
    names_seq: list[str] = []
    rd_names = [
        "has_smiles", "MolWt", "MolLogP", "TPSA", "HBD", "HBA", "RotBonds",
        "FractionCSP3", "Rings", "AromRings", "HeavyAtoms", "LabuteASA", "MolMR",
    ]
    pkey_to_idx: dict[str, int] = {}

    for i, r in df_pep.iterrows():
        pkey = str(r["peptide_key"])
        pkey_to_idx[pkey] = len(rows)
        seq = str(r["sequence"])
        nterm = "ACT" if "ACT" in str(r["nterm_mod"]).upper() else None
        cterm = "AMD" if "AMD" in str(r["cterm_mod"]).upper() else None
        bonds = []
        n_dsb = int(r["n_dsb_bonds"])
        n_amd = int(r["n_amd_bonds"])
        seq_len = max(1, len(seq))
        for _ in range(n_dsb):
            bonds.append(SimpleNamespace(bond_type="DSB", src=1, dst=seq_len))
        for _ in range(n_amd):
            bonds.append(SimpleNamespace(bond_type="AMD", src=1, dst=seq_len))
        sample = SimpleNamespace(sequence=seq, nterminal=nterm, cterminal=cterm, bonds=bonds)
        vec_seq, names_seq = extract_sequence_physics(sample)

        sm = str(r["smiles"] or "")
        mol = Chem.MolFromSmiles(sm) if sm else None
        if mol is not None:
            vec_rd = np.array([
                1.0,
                Descriptors.MolWt(mol),
                Descriptors.MolLogP(mol),
                rdMolDescriptors.CalcTPSA(mol),
                rdMolDescriptors.CalcNumHBD(mol),
                rdMolDescriptors.CalcNumHBA(mol),
                rdMolDescriptors.CalcNumRotatableBonds(mol),
                rdMolDescriptors.CalcFractionCSP3(mol),
                rdMolDescriptors.CalcNumRings(mol),
                rdMolDescriptors.CalcNumAromaticRings(mol),
                float(mol.GetNumHeavyAtoms()),
                rdMolDescriptors.CalcLabuteASA(mol),
                Descriptors.MolMR(mol),
            ], dtype=np.float32)
        else:
            vec_rd = np.full(len(rd_names), np.nan, dtype=np.float32)
            vec_rd[0] = 0.0
        rows.append(np.concatenate([vec_seq, vec_rd]))

    return np.vstack(rows).astype(np.float32), names_seq + rd_names, pkey_to_idx


def encode_measurement_features(df: pd.DataFrame, P_bank: np.ndarray, pkey_to_idx: dict[str, int]) -> dict[str, np.ndarray]:
    """Construct separated modular blocks: P, S(P,E), T, E, A (without batch_id)."""
    idx_arr = np.array([pkey_to_idx[k] for k in df["peptide_key"]], dtype=np.int64)
    X_P = P_bank[idx_arr]

    # S(P, E): dynamic environment-modulated state (explicit difference vs static q74)
    q74 = X_P[:, 15]
    q_eff = df["s_net_charge_eff"].to_numpy(dtype=np.float32)
    q_dens_eff = df["s_charge_density_eff"].to_numpy(dtype=np.float32)
    debye = df["s_debye_shielding"].to_numpy(dtype=np.float32)
    X_S = np.column_stack([
        q_eff,
        q_dens_eff,
        q_eff - q74,
        debye,
        q_eff / (1.0 + debye),
    ]).astype(np.float32)

    # T: physical target card (bacteria Gram+/- vs RBC species vs eukaryotic cell)
    t_cls = df["target_class"].astype(str).to_numpy()
    t_name = df["target_name_norm"].astype(str).to_numpy()
    X_T = np.column_stack([
        (df["target_domain"] == "bacteria").to_numpy(dtype=np.float32),
        (df["target_domain"] == "fungi").to_numpy(dtype=np.float32),
        (df["target_domain"] == "erythrocyte").to_numpy(dtype=np.float32),
        (df["target_domain"] == "mammalian_cell").to_numpy(dtype=np.float32),
        df["has_outer_lps"].to_numpy(dtype=np.float32),
        (t_cls == "gram_neg").astype(np.float32),
        (t_cls == "gram_pos").astype(np.float32),
        (t_cls == "rbc_human").astype(np.float32),
        (t_cls == "rbc_nonhuman_mammal").astype(np.float32),
        (t_cls == "rbc_nonmammal").astype(np.float32),
        (t_name == "Escherichia coli").astype(np.float32),
        (t_name == "Staphylococcus aureus").astype(np.float32),
        (t_name == "Pseudomonas aeruginosa").astype(np.float32),
        (t_name == "Klebsiella pneumoniae").astype(np.float32),
        (t_name == "Acinetobacter baumannii").astype(np.float32),
        (t_name == "Candida albicans").astype(np.float32),
        (t_name == "Human erythrocytes").astype(np.float32),
        (t_name == "Mouse erythrocytes").astype(np.float32),
        (t_name == "Sheep erythrocytes").astype(np.float32),
        (t_name == "Rabbit erythrocytes").astype(np.float32),
        (t_name == "Horse erythrocytes").astype(np.float32),
        (t_name == "Rat erythrocytes").astype(np.float32),
    ]).astype(np.float32)

    # E: environment + explicit observation masks (NaN preserved natively for XGBoost missing branches!)
    med = df["medium_norm"].astype(str).to_numpy()
    top_meds = ["MHB", "CAMHB", "LB", "TSB", "BHIB", "RPMI-1640", "NB", "FUNGI_BROTH", "PBS", "APEX_STD", "2xTY"]
    med_ohe = np.column_stack([(med == m).astype(np.float32) for m in top_meds])
    ph_val = np.where(df["ph_obs"].to_numpy(dtype=bool), df["ph_val"].to_numpy(dtype=np.float32), np.nan)
    nacl = np.where(df["salt_obs"].to_numpy(dtype=bool), df["nacl_mM"].to_numpy(dtype=np.float32), np.nan)
    divm = np.where(df["salt_obs"].to_numpy(dtype=bool), df["divalent_mM"].to_numpy(dtype=np.float32), np.nan)
    serp = np.where(df["serum_obs"].to_numpy(dtype=bool), df["serum_pct"].to_numpy(dtype=np.float32), np.nan)
    X_E = np.column_stack([
        df["medium_obs"].to_numpy(dtype=np.float32),
        df["is_cation_adjusted"].to_numpy(dtype=np.float32),
        ph_val,
        df["ph_obs"].to_numpy(dtype=np.float32),
        nacl,
        divm,
        df["salt_obs"].to_numpy(dtype=np.float32),
        (df["salt_type_norm"] == "NaCl").to_numpy(dtype=np.float32),
        np.isin(df["salt_type_norm"], ["MgCl2", "CaCl2", "MgCl2/CaCl2"]).astype(np.float32),
        serp,
        df["serum_obs"].to_numpy(dtype=np.float32),
        med_ohe,
    ]).astype(np.float32)

    # A_obs: purely pre-assay observable endpoints, thresholds, CFU, unit (ZERO censor or batch leakage!)
    ep = df["endpoint_norm"].astype(str).to_numpy()
    ep_list = ["MIC", "MBC", "IC50", "LC50", "EC50", "HC50", "HC10", "MHC", "PCT_THRESHOLD", "PCT_AT_CONC"]
    ep_ohe = np.column_stack([(ep == e).astype(np.float32) for e in ep_list])
    cfu = np.where(df["cfu_obs"].to_numpy(dtype=bool), df["cfu_log10"].to_numpy(dtype=np.float32), np.nan)
    u_raw = df["unit_raw"].astype(str).str.lower().to_numpy()
    is_um = np.array([("µm" in u or "um" in u or "mm" in u) for u in u_raw], dtype=np.float32)
    X_A_obs = np.column_stack([
        df["lysis_pct_thresh"].to_numpy(dtype=np.float32),
        cfu,
        df["cfu_obs"].to_numpy(dtype=np.float32),
        df["unit_obs"].to_numpy(dtype=np.float32),
        is_um,
        ep_ohe,
    ]).astype(np.float32)

    return {"P": X_P, "S": X_S, "T": X_T, "E": X_E, "A_obs": X_A_obs}


def fit_predict_xgb(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    groups_tr: np.ndarray | None = None,
    seeds: tuple[int, ...] = (0, 1, 2),
) -> np.ndarray:
    rng = np.random.default_rng(42)
    if groups_tr is not None:
        uniq = np.unique(groups_tr)
        val_g = set(rng.choice(uniq, size=max(1, int(0.15 * len(uniq))), replace=False))
        val_m = np.array([g in val_g for g in groups_tr], dtype=bool)
        if val_m.sum() < 20 or (~val_m).sum() < 50:
            val_m = rng.random(len(y_tr)) < 0.15
    else:
        val_m = rng.random(len(y_tr)) < 0.15

    preds = []
    for s in seeds:
        reg = xgb.XGBRegressor(
            n_estimators=600,
            max_depth=6,
            learning_rate=0.04,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_lambda=3.0,
            reg_alpha=0.5,
            min_child_weight=5,
            random_state=s,
            n_jobs=8,
            early_stopping_rounds=35,
            eval_metric="rmse",
        )
        reg.fit(X_tr[~val_m], y_tr[~val_m], eval_set=[(X_tr[val_m], y_tr[val_m])], verbose=False)
        preds.append(reg.predict(X_te))
    return np.mean(preds, axis=0).astype(np.float32)


def add_oof_batch_feature(
    batches_tr: np.ndarray,
    y_tr: np.ndarray,
    pred_tr_base: np.ndarray,
    batches_te: np.ndarray,
    prior_m: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute leak-free 5-fold OOF paper/batch residual b_assay(batch_id) on train residuals."""
    res_tr = y_tr - pred_tr_base
    rng = np.random.default_rng(123)
    folds = rng.integers(0, 5, size=len(y_tr))
    oof_b = np.zeros(len(y_tr), dtype=np.float32)
    for k in range(5):
        m_in = folds != k
        m_out = folds == k
        sums: dict[str, list[float]] = defaultdict(list)
        for b, r in zip(batches_tr[m_in], res_tr[m_in]):
            sums[str(b)].append(float(r))
        b_map = {b: float(np.sum(vs) / (len(vs) + prior_m)) for b, vs in sums.items()}
        oof_b[m_out] = [b_map.get(str(b), 0.0) for b in batches_tr[m_out]]

    # Full train batch map for inference (unseen batches cleanly map to 0.0)
    full_sums: dict[str, list[float]] = defaultdict(list)
    for b, r in zip(batches_tr, res_tr):
        full_sums[str(b)].append(float(r))
    full_map = {b: float(np.sum(vs) / (len(vs) + prior_m)) for b, vs in full_sums.items()}
    te_b = np.array([full_map.get(str(b), 0.0) for b in batches_te], dtype=np.float32)
    return oof_b, te_b


def main() -> None:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_pep = pd.read_parquet(PROC_DIR / "ea_peptides.parquet")
    df_meas = pd.read_parquet(PROC_DIR / "ea_measurements.parquet")
    qm = np.load(AMP_MVP_DIR / "cache" / "qmap_amp_features.npz", allow_pickle=False)

    # Homology firewall: exclude ANY external peptide >=60% identical to QMAP Split-0 test sequences
    te_seqs = [str(s) for s in df_pep.loc[df_pep["qmap_split0_role"] == "split0_test", "seq_upper"].unique()]
    ext_mask_pep = df_pep["qmap_split0_role"].isin(["external", "seq_overlap_split0_test"]).to_numpy()
    ext_seqs = df_pep.loc[ext_mask_pep, "seq_upper"].astype(str).tolist()
    blocked_ext = np.asarray(
        pe.compute_binary_mask(ext_seqs, te_seqs, threshold=0.6, matrix="blosum45", gap_open=5, gap_extension=1, use_cache=False, show_progress=False),
        dtype=bool,
    )
    blocked_pkeys = set(df_pep.loc[ext_mask_pep, "peptide_key"].to_numpy()[blocked_ext])
    print(f"External homology firewall vs Split-0 test: blocked {len(blocked_pkeys)}/{int(ext_mask_pep.sum())} external peptides", flush=True)

    P_bank, _, pkey_to_idx = compute_peptide_feature_bank(df_pep)
    print(f"Computed 86-dim P_phys bank for {len(df_pep):,} peptides in {time.monotonic()-t0:.1f}s", flush=True)

    df_meas = df_meas.copy()
    df_meas["is_ext_blocked"] = df_meas["peptide_key"].isin(blocked_pkeys)

    # =========================================================================
    # EXPERIMENT 1: HEMOLYSIS & CYTOTOXICITY (HC50/LC50/MHC) — Breaking R2~0.25
    # =========================================================================
    hm = df_meas[df_meas["task_family"].isin(["hemolysis", "cytotoxicity"]) & np.isfinite(df_meas["y_log10_uM"])].copy()
    hm_tr = hm[((hm["qmap_split0_role"] == "split0_train") | ((hm["qmap_split0_role"] == "external") & (~hm["is_ext_blocked"])))].reset_index(drop=True)
    hm_te = hm[(hm["qmap_split0_role"] == "split0_test")].reset_index(drop=True)

    b_tr = encode_measurement_features(hm_tr, P_bank, pkey_to_idx)
    b_te = encode_measurement_features(hm_te, P_bank, pkey_to_idx)
    y_hm_tr = hm_tr["y_log10_uM"].to_numpy(dtype=np.float32)
    y_hm_te = hm_te["y_log10_uM"].to_numpy(dtype=np.float32)
    g_hm_tr = hm_tr["peptide_key"].to_numpy()

    p_hm_only = fit_predict_xgb(b_tr["P"], y_hm_tr, b_te["P"], groups_tr=g_hm_tr)
    p_hm_pt = fit_predict_xgb(np.hstack([b_tr["P"], b_tr["T"]]), y_hm_tr, np.hstack([b_te["P"], b_te["T"]]), groups_tr=g_hm_tr)
    X_tea_tr = np.hstack([b_tr["P"], b_tr["S"], b_tr["T"], b_tr["E"], b_tr["A_obs"]])
    X_tea_te = np.hstack([b_te["P"], b_te["S"], b_te["T"], b_te["E"], b_te["A_obs"]])
    p_hm_tea = fit_predict_xgb(X_tea_tr, y_hm_tr, X_tea_te, groups_tr=g_hm_tr)

    # Batch offset diagnostic (OOF residual on train batches)
    p_hm_tea_tr_cv = fit_predict_xgb(X_tea_tr, y_hm_tr, X_tea_tr, groups_tr=g_hm_tr)
    oof_b_tr, te_b = add_oof_batch_feature(hm_tr["batch_id"].to_numpy(), y_hm_tr, p_hm_tea_tr_cv, hm_te["batch_id"].to_numpy())
    seen_batch_mask = hm_te["batch_id"].isin(set(hm_tr["batch_id"])).to_numpy()

    # Exact QMAP Split-0 Human HC50 per-peptide consensus check (n ~ 536 test peptides)
    qm_id_to_i = {int(pid): i for i, pid in enumerate(qm["ids"])}
    qm_hc_true_by_id = {int(qm["ids"][i]): float(qm["y_log10"][i, 3]) for i in qm["test_idx_0"] if np.isfinite(qm["y_log10"][i, 3])}
    rbc_te_mask = (hm_te["target_domain"] == "erythrocyte").to_numpy()

    # Also simulate predicting STANDARDIZED Human RBC + HC50 (setting T=Human RBC, A=HC50, = censor)
    X_std_te = X_tea_te.copy()
    # In T block: col 2 is erythrocyte, 7 is rbc_human, 16 is Human erythrocytes; reset others
    t_off = b_te["P"].shape[1] + b_te["S"].shape[1]
    X_std_te[:, t_off : t_off + b_te["T"].shape[1]] = 0.0
    X_std_te[:, t_off + 2] = 1.0
    X_std_te[:, t_off + 7] = 1.0
    X_std_te[:, t_off + 16] = 1.0
    # Aggregate per test peptide using condition-specific predictions vs standardized Human-HC50 prediction
    hm_te["pred_p_only"] = p_hm_only
    hm_te["pred_pt"] = p_hm_pt
    hm_te["pred_ptea"] = p_hm_tea
    p_hm_tea_batch = p_hm_tea + te_b

    # Filter QMAP test peptides that appear in hm_te RBC rows
    rbc_df = hm_te[rbc_te_mask].copy()
    by_pid = rbc_df.groupby("qmap_dbaasp_id").agg(
        y_mean=("y_log10_uM", "mean"),
        p_only=("pred_p_only", "mean"),
        p_pt=("pred_pt", "mean"),
        p_ptea=("pred_ptea", "mean"),
    )
    valid_q = [pid for pid in by_pid.index if pid in qm_hc_true_by_id]
    yq_true = np.array([qm_hc_true_by_id[pid] for pid in valid_q], dtype=np.float32)

    exact_te_mask = (hm_te["y_censor"] == "=").to_numpy()
    pure_thresh_mask = hm_te["endpoint_norm"].isin(["HC50", "LC50", "IC50", "EC50", "HD50", "HC10", "MHC"]).to_numpy()
    exp1 = {
        "n_train_rows": int(len(hm_tr)),
        "n_test_rows": int(len(hm_te)),
        "n_test_rbc_rows": int(rbc_te_mask.sum()),
        "n_test_exact_uncensored": int(exact_te_mask.sum()),
        "uncollapsed_all_test": {
            "P_only": reg_metrics(y_hm_te, p_hm_only),
            "P_plus_T": reg_metrics(y_hm_te, p_hm_pt),
            "P_plus_S_T_E_A_obs": reg_metrics(y_hm_te, p_hm_tea),
        },
        "pure_threshold_endpoints_only": {
            "P_only": reg_metrics(y_hm_te[pure_thresh_mask], p_hm_only[pure_thresh_mask]),
            "P_plus_T": reg_metrics(y_hm_te[pure_thresh_mask], p_hm_pt[pure_thresh_mask]),
            "P_plus_S_T_E_A_obs": reg_metrics(y_hm_te[pure_thresh_mask], p_hm_tea[pure_thresh_mask]),
        },
        "exact_uncensored_test_only": {
            "P_only": reg_metrics(y_hm_te[exact_te_mask], p_hm_only[exact_te_mask]),
            "P_plus_T": reg_metrics(y_hm_te[exact_te_mask], p_hm_pt[exact_te_mask]),
            "P_plus_S_T_E_A_obs": reg_metrics(y_hm_te[exact_te_mask], p_hm_tea[exact_te_mask]),
        },
        "uncollapsed_rbc_only": {
            "P_only": reg_metrics(y_hm_te[rbc_te_mask], p_hm_only[rbc_te_mask]),
            "P_plus_T": reg_metrics(y_hm_te[rbc_te_mask], p_hm_pt[rbc_te_mask]),
            "P_plus_S_T_E_A_obs": reg_metrics(y_hm_te[rbc_te_mask], p_hm_tea[rbc_te_mask]),
        },
        "per_peptide_qmap_hc50_comparison": {
            "n_peptides": len(valid_q),
            "P_only": reg_metrics(yq_true, by_pid.loc[valid_q, "p_only"].to_numpy()),
            "P_plus_T": reg_metrics(yq_true, by_pid.loc[valid_q, "p_pt"].to_numpy()),
            "P_plus_S_T_E_A_obs": reg_metrics(yq_true, by_pid.loc[valid_q, "p_ptea"].to_numpy()),
        },
    }
    print("\n=== EXP 1: HEMOLYSIS & CYTOTOXICITY ===", flush=True)
    print(json.dumps(exp1, indent=2), flush=True)

    # =========================================================================
    # EXPERIMENT 2: HEMOLYTIK 2.0 DOSE-RESPONSE (% HEMOLYSIS AT CONC C)
    # =========================================================================
    hpct = df_meas[(df_meas["task_family"] == "hemolysis_pct_at_conc") & np.isfinite(df_meas["conc_uM"]) & np.isfinite(df_meas["y_pct_hemolysis"])].copy()
    hpct = hpct[(hpct["y_pct_hemolysis"] >= 0.0) & (hpct["y_pct_hemolysis"] <= 105.0)].reset_index(drop=True)
    # Split external vs split0_test cleanly: train on non-split0-test external, test on split0_test_seq_overlap OR 20% unseen peptide keys
    hp_tr = hpct[(hpct["qmap_split0_role"] != "seq_overlap_split0_test") & (~hpct["is_ext_blocked"])].copy()
    hp_te = hpct[(hpct["qmap_split0_role"] == "seq_overlap_split0_test") | (hpct["is_ext_blocked"])].copy()
    if len(hp_te) >= 200:
        b_hp_tr = encode_measurement_features(hp_tr, P_bank, pkey_to_idx)
        b_hp_te = encode_measurement_features(hp_te, P_bank, pkey_to_idx)
        conc_tr = np.log10(hp_tr["conc_uM"].to_numpy(dtype=np.float32))[:, None]
        conc_te = np.log10(hp_te["conc_uM"].to_numpy(dtype=np.float32))[:, None]
        y_hp_tr = hp_tr["y_pct_hemolysis"].to_numpy(dtype=np.float32)
        y_hp_te = hp_te["y_pct_hemolysis"].to_numpy(dtype=np.float32)

        p_hp_pconc = fit_predict_xgb(np.hstack([b_hp_tr["P"], conc_tr]), y_hp_tr, np.hstack([b_hp_te["P"], conc_te]), groups_tr=hp_tr["peptide_key"].to_numpy())
        # Exclude col 0 of A_obs (lysis_pct_thresh) because in Hemolytik2 PCT_AT_CONC it equals the target y_pct_hemolysis!
        p_hp_full = fit_predict_xgb(
            np.hstack([b_hp_tr["P"], b_hp_tr["S"], b_hp_tr["T"], b_hp_tr["E"], b_hp_tr["A_obs"][:, 1:], conc_tr]),
            y_hp_tr,
            np.hstack([b_hp_te["P"], b_hp_te["S"], b_hp_te["T"], b_hp_te["E"], b_hp_te["A_obs"][:, 1:], conc_te]),
            groups_tr=hp_tr["peptide_key"].to_numpy(),
        )
        exp2 = {
            "n_train": int(len(hp_tr)),
            "n_test": int(len(hp_te)),
            "P_plus_conc": reg_metrics(y_hp_te, p_hp_pconc),
            "P_plus_S_T_E_A_conc": reg_metrics(y_hp_te, p_hp_full),
        }
    else:
        exp2 = {"skipped": True, "n_test": int(len(hp_te))}
    print("\n=== EXP 2: % HEMOLYSIS AT DOSE C ===", flush=True)
    print(json.dumps(exp2, indent=2), flush=True)

    # =========================================================================
    # EXPERIMENT 3: ANTIMICROBIAL MULTI-CONDITION + CONDITION-SHIFT PAIRS + APEX
    # =========================================================================
    am = df_meas[(df_meas["task_family"] == "antimicrobial") & np.isfinite(df_meas["y_log10_uM"])].copy()
    am_tr = am[((am["qmap_split0_role"] == "split0_train") | ((am["qmap_split0_role"] == "external") & (~am["is_ext_blocked"])))].reset_index(drop=True)
    am_te = am[(am["qmap_split0_role"] == "split0_test")].reset_index(drop=True)

    b_am_tr = encode_measurement_features(am_tr, P_bank, pkey_to_idx)
    b_am_te = encode_measurement_features(am_te, P_bank, pkey_to_idx)
    y_am_tr = am_tr["y_log10_uM"].to_numpy(dtype=np.float32)
    y_am_te = am_te["y_log10_uM"].to_numpy(dtype=np.float32)
    g_am_tr = am_tr["peptide_key"].to_numpy()

    p_am_pt = fit_predict_xgb(np.hstack([b_am_tr["P"], b_am_tr["T"]]), y_am_tr, np.hstack([b_am_te["P"], b_am_te["T"]]), groups_tr=g_am_tr)
    p_am_ptea = fit_predict_xgb(
        np.hstack([b_am_tr["P"], b_am_tr["S"], b_am_tr["T"], b_am_tr["E"], b_am_tr["A_obs"]]),
        y_am_tr,
        np.hstack([b_am_te["P"], b_am_te["S"], b_am_te["T"], b_am_te["E"], b_am_te["A_obs"]]),
        groups_tr=g_am_tr,
    )

    # Evaluate E/A-shift pairs inside Split-0 test where Peptide + Target are 100% identical!
    am_te["pred_pt"] = p_am_pt
    am_te["pred_ptea"] = p_am_ptea
    shift_stats = {"all_ea_shifts": [], "salt_shifts": [], "medium_shifts": [], "endpoint_shifts": []}

    for (_, _), g in am_te.groupby(["peptide_key", "target_name_norm"]):
        if len(g) < 2:
            continue
        idxs = g.index.to_numpy()
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                ia, ib = idxs[a], idxs[b]
                dy = float(am_te.loc[ib, "y_log10_uM"] - am_te.loc[ia, "y_log10_uM"])
                if abs(dy) < 0.30:
                    continue
                dp_pt = float(am_te.loc[ib, "pred_pt"] - am_te.loc[ia, "pred_pt"])
                dp_ptea = float(am_te.loc[ib, "pred_ptea"] - am_te.loc[ia, "pred_ptea"])
                rec = (dy, dp_pt, dp_ptea)
                shift_stats["all_ea_shifts"].append(rec)
                if am_te.loc[ib, "salt_obs"] != am_te.loc[ia, "salt_obs"] or am_te.loc[ib, "nacl_mM"] != am_te.loc[ia, "nacl_mM"]:
                    if am_te.loc[ib, "endpoint_norm"] == am_te.loc[ia, "endpoint_norm"]:
                        shift_stats["salt_shifts"].append(rec)
                if am_te.loc[ib, "medium_norm"] != am_te.loc[ia, "medium_norm"] and am_te.loc[ib, "endpoint_norm"] == am_te.loc[ia, "endpoint_norm"]:
                    shift_stats["medium_shifts"].append(rec)
                if am_te.loc[ib, "endpoint_norm"] != am_te.loc[ia, "endpoint_norm"]:
                    shift_stats["endpoint_shifts"].append(rec)

    def summarize_shifts(pairs: list[tuple[float, float, float]]) -> dict:
        if not pairs:
            return {"n_pairs": 0}
        res = {"n_pairs": len(pairs)}
        for name, col_i in [("P_plus_T", 1), ("P_plus_S_T_E_A_obs", 2)]:
            corr = sum(1 for p in pairs if abs(p[col_i]) >= 1e-4 and p[0] * p[col_i] > 0)
            ties = sum(1 for p in pairs if abs(p[col_i]) < 1e-4)
            wrong = len(pairs) - corr - ties
            res[name] = {
                "correct": corr,
                "ties": ties,
                "wrong": wrong,
                "acc_ties_half": round((corr + 0.5 * ties) / len(pairs), 4),
                "acc_excl_ties": round(corr / max(1, corr + wrong), 4),
            }
        return res

    # Cross-lab transfer: train purely on DBAASP -> test on APEXDB (excluding >=60% APEX homologs of Split0)
    db_only_tr = am[am["source_db"] == "dbaasp_v3"].reset_index(drop=True)
    ap_te = am[am["source_db"] == "apexdb"].reset_index(drop=True)
    ap_uniq = ap_te["seq_upper"].unique().tolist()
    db_seqs = db_only_tr["seq_upper"].unique().tolist()
    blk_db = np.asarray(pe.compute_binary_mask(db_seqs, ap_uniq, threshold=0.6, matrix="blosum45", gap_open=5, gap_extension=1, use_cache=False, show_progress=False), dtype=bool)
    blk_db_set = {db_seqs[i] for i, f in enumerate(blk_db) if f}
    db_only_clean = db_only_tr[~db_only_tr["seq_upper"].isin(blk_db_set)].reset_index(drop=True)

    b_db = encode_measurement_features(db_only_clean, P_bank, pkey_to_idx)
    ap_te_mapped = ap_te.copy()
    ap_te_mapped["medium_norm"] = "MHB"  # Match standardized MHB broth representation when transferring from DBAASP
    b_ap = encode_measurement_features(ap_te_mapped, P_bank, pkey_to_idx)
    y_db = db_only_clean["y_log10_uM"].to_numpy(dtype=np.float32)
    y_ap = ap_te["y_log10_uM"].to_numpy(dtype=np.float32)

    p_ap_pt = fit_predict_xgb(np.hstack([b_db["P"], b_db["T"]]), y_db, np.hstack([b_ap["P"], b_ap["T"]]), groups_tr=db_only_clean["peptide_key"].to_numpy())
    X_db_ea = np.hstack([b_db["P"], b_db["S"], b_db["T"], b_db["E"], b_db["A_obs"]])
    X_ap_ea = np.hstack([b_ap["P"], b_ap["S"], b_ap["T"], b_ap["E"], b_ap["A_obs"]])
    p_ap_ptea = fit_predict_xgb(X_db_ea, y_db, X_ap_ea, groups_tr=db_only_clean["peptide_key"].to_numpy())

    # Active-vs-Inactive AUROC on APEXDB + 100-peptide lab-offset b_assay(APEX) calibration on unseen peptides
    from sklearn.metrics import roc_auc_score
    ap_is_active = (ap_te["y_censor"] != "inactive").to_numpy()
    am_te_exact = (am_te["y_censor"] == "=").to_numpy()

    ap_pkeys = ap_te["peptide_key"].to_numpy()
    uniq_ap_peps = np.unique(ap_pkeys)
    cal_peps = set(np.random.default_rng(7).choice(uniq_ap_peps, size=min(100, len(uniq_ap_peps) // 4), replace=False))
    cal_m = np.array([k in cal_peps for k in ap_pkeys], dtype=bool)
    hold_m = ~cal_m
    b_apex_pt = float(np.median(y_ap[cal_m & ap_is_active] - p_ap_pt[cal_m & ap_is_active]))
    b_apex_ptea = float(np.median(y_ap[cal_m & ap_is_active] - p_ap_ptea[cal_m & ap_is_active]))

    exp3 = {
        "n_train_rows": int(len(am_tr)),
        "n_test_rows": int(len(am_te)),
        "split0_test_all_antimicrobial": {
            "P_plus_T": reg_metrics(y_am_te, p_am_pt),
            "P_plus_S_T_E_A_obs": reg_metrics(y_am_te, p_am_ptea),
            "exact_uncensored_P_plus_T": reg_metrics(y_am_te[am_te_exact], p_am_pt[am_te_exact]),
            "exact_uncensored_P_plus_S_T_E_A_obs": reg_metrics(y_am_te[am_te_exact], p_am_ptea[am_te_exact]),
        },
        "condition_shift_pairs_within_split0_test": {k: summarize_shifts(v) for k, v in shift_stats.items()},
        "cross_lab_dbaasp_to_apexdb": {
            "n_dbaasp_train_clean": int(len(db_only_clean)),
            "n_apex_test_cells": int(len(ap_te)),
            "active_vs_inactive_auc_P_plus_T": float(roc_auc_score(ap_is_active, -p_ap_pt)),
            "active_vs_inactive_auc_P_plus_S_T_E_A": float(roc_auc_score(ap_is_active, -p_ap_ptea)),
            "active_cells_only_P_plus_T": reg_metrics(y_ap[ap_is_active], p_ap_pt[ap_is_active]),
            "active_cells_only_P_plus_S_T_E_A": reg_metrics(y_ap[ap_is_active], p_ap_ptea[ap_is_active]),
            "b_assay_apex_offset_100pep_pt": b_apex_pt,
            "b_assay_apex_offset_100pep_ptea": b_apex_ptea,
            "calibrated_unseen_apex_active_P_plus_T": reg_metrics(y_ap[hold_m & ap_is_active], p_ap_pt[hold_m & ap_is_active] + b_apex_pt),
            "calibrated_unseen_apex_active_P_plus_S_T_E_A": reg_metrics(y_ap[hold_m & ap_is_active], p_ap_ptea[hold_m & ap_is_active] + b_apex_ptea),
        },
    }
    print("\n=== EXP 3: ANTIMICROBIAL E/A & CROSS-LAB ===", flush=True)
    print(json.dumps(exp3, indent=2), flush=True)

    full = {"exp1_hemolysis": exp1, "exp2_hemolysis_pct": exp2, "exp3_antimicrobial": exp3, "elapsed_s": round(time.monotonic() - t0, 1)}
    (OUT_DIR / "ea_v1_eval.json").write_text(json.dumps(full, indent=2), encoding="utf-8")
    print(f"\nSaved E/A V1 results to {OUT_DIR / 'ea_v1_eval.json'} ({full['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()

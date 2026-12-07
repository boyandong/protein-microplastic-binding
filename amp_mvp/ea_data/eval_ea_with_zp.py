"""Grand integration test: plug pretrained PeptideWorldEncoder (z_P) into 183k-row P-S(P,E)-T-E-A benchmarks."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

EA_DIR = Path(__file__).resolve().parent
AMP_MVP_DIR = EA_DIR.parent
PROC_DIR = EA_DIR / "processed"
OUT_DIR = EA_DIR / "results"
P_PRETRAIN_DIR = AMP_MVP_DIR / "p_pretrain"

sys.path.insert(0, str(EA_DIR))
sys.path.insert(0, str(P_PRETRAIN_DIR))

from eval_ea_v1 import (  # noqa: E402
    compute_peptide_feature_bank,
    encode_measurement_features,
    fit_predict_xgb,
    reg_metrics,
)
from model_residue_graph import PeptidePretrainModel, PeptideWorldEncoder  # noqa: E402
import qmap._pwiden_engine as pe  # noqa: E402
from schema_and_chem import CANONICAL_AA, encode_building_blocks  # noqa: E402

AA20_SET = set(CANONICAL_AA)


def _row_to_building_blocks(row: pd.Series) -> dict[str, np.ndarray]:
    seq_raw = str(row["sequence"])[:99]
    n_act = "ACT" in str(row["nterm_mod"]).upper()
    c_amd = "AMD" in str(row["cterm_mod"]).upper()
    res = []
    for i, ch in enumerate(seq_raw):
        aa = ch.upper()
        if aa not in (AA20_SET | {"O", "B"}):
            aa = "X"
        res.append({
            "aa": aa,
            "is_d": ch.islower(),
            "is_nme": False,
            "monomer_smiles": None,
            "nterm_act": (i == 0 and n_act),
            "cterm_amd": (i == len(seq_raw) - 1 and c_amd),
        })
    bonds = []
    L = len(res)
    if L >= 2:
        if int(row["n_dsb_bonds"]) > 0:
            # Approximate Cys disulfide positions when exact indices aren't stored in ea_peptides
            cys = [i + 1 for i, r in enumerate(res) if r["aa"] == "C"]
            for k in range(0, min(len(cys) - 1, 2 * int(row["n_dsb_bonds"])), 2):
                bonds.append((cys[k], cys[k + 1], "DSB"))
        if int(row["n_amd_bonds"]) > 0 or bool(row["is_cyclic"]):
            if not bonds:
                bonds.append((1, L, "AMD"))
    return encode_building_blocks(res, bonds, max_len=100)


@torch.no_grad()
def build_or_load_zp_bank(df_pep: pd.DataFrame) -> np.ndarray:
    cache_path = PROC_DIR / "ea_z_p.npz"
    if cache_path.exists():
        cached = np.load(cache_path, allow_pickle=False)
        if len(cached["Z_p"]) == len(df_pep):
            print(f"Loaded cached ea_z_p.npz shape={cached['Z_p'].shape}", flush=True)
            return cached["Z_p"].astype(np.float32)

    t0 = time.monotonic()
    dbaasp_zp = np.load(AMP_MVP_DIR / "cache" / "dbaasp_z_p.npz", allow_pickle=False)
    zp_arr = dbaasp_zp["Z_p"]
    zp_ids = dbaasp_zp["ids"]
    id_to_zp = {int(pid): zp_arr[i] for i, pid in enumerate(zp_ids)}
    del zp_arr, zp_ids, dbaasp_zp

    ckpt = torch.load(P_PRETRAIN_DIR / "checkpoints" / "p_encoder_best.pt", map_location="cpu", weights_only=False)
    encoder = PeptideWorldEncoder(vocab_size=28, d_mod=5, d_chem=12, d_model=256, n_layers=6, n_heads=8, z_dim=256, max_len=100, dropout=0.1)
    model = PeptidePretrainModel(encoder, vocab_size=28, d_chem=12, n_free_phys=16)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    torch.set_num_threads(8)

    Z_out = np.zeros((len(df_pep), 256), dtype=np.float32)
    need_rows = []
    need_indices = []
    check_indices = []

    for i, r in df_pep.iterrows():
        qid = int(r["qmap_dbaasp_id"])
        if qid >= 0 and qid in id_to_zp:
            Z_out[i] = id_to_zp[qid]
            if len(check_indices) < 12:
                check_indices.append((i, qid))
        else:
            need_indices.append(i)
            need_rows.append(r)

    # Sanity check CPU fp32 vs remote GPU bf16 on 12 overlapping DBAASP peptides
    def _encode_batch(tensors_list: list[dict[str, np.ndarray]]) -> np.ndarray:
        batch = {k: torch.from_numpy(np.stack([t[k] for t in tensors_list])) for k in tensors_list[0]}
        z_p, _ = model.encoder.encode_tokens(
            batch["monomer_ids"],
            batch["mod_flags"],
            batch["monomer_chem"],
            batch["pad_mask"],
            batch["dist_bucket"],
            batch["bond_type"],
            batch["chiral_pair"],
        )
        return z_p.numpy().astype(np.float32)

    if check_indices:
        tensors = [_row_to_building_blocks(df_pep.iloc[i]) for i, _ in check_indices]
        z_cpu = _encode_batch(tensors)
        sims = []
        for k_idx, (_, qid) in enumerate(check_indices):
            za, zb = z_cpu[k_idx], id_to_zp[qid]
            sims.append(float(np.dot(za, zb) / max(np.linalg.norm(za) * np.linalg.norm(zb), 1e-8)))
        print(f"CPU vs GPU checkpoint cosine sanity (n={len(sims)}): mean={np.mean(sims):.5f}, min={np.min(sims):.5f}", flush=True)

    # Compute Z_p on CPU for external Hemolytik2 / APEXDB / DRAMP peptides
    if need_rows:
        bs = 64
        for off in range(0, len(need_rows), bs):
            sub = need_rows[off : off + bs]
            sub_idx = need_indices[off : off + bs]
            tensors = [_row_to_building_blocks(r) for r in sub]
            Z_out[sub_idx] = _encode_batch(tensors)
            if (off // bs + 1) % 25 == 0 or (off + len(sub)) == len(need_rows):
                print(f"  CPU encoded external peptides {off + len(sub)}/{len(need_rows)} ({time.monotonic() - t0:.1f}s)", flush=True)

    np.savez_compressed(cache_path, Z_p=Z_out)
    print(f"Built & cached ea_z_p.npz shape={Z_out.shape} in {time.monotonic() - t0:.1f}s", flush=True)
    return Z_out


def pca_project_by_train(
    Z_all_tr: np.ndarray,
    Z_all_te: np.ndarray,
    tr_peps: np.ndarray,
    n_comp: int = 48,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit StandardScaler + PCA on unique training peptides cleanly (never oversampling repeated peptides)."""
    _, uniq_idx = np.unique(tr_peps, return_index=True)
    Z_u = Z_all_tr[uniq_idx]
    sc = StandardScaler().fit(Z_u)
    nc = min(n_comp, Z_u.shape[0] - 1, Z_u.shape[1])
    pca = PCA(n_components=nc, random_state=42).fit(sc.transform(Z_u))
    return pca.transform(sc.transform(Z_all_tr)).astype(np.float32), pca.transform(sc.transform(Z_all_te)).astype(np.float32)


def fit_predict_mlp_ea(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    groups_tr: np.ndarray,
    seeds: tuple[int, ...] = (0, 1, 2),
    epochs: int = 45,
) -> np.ndarray:
    """Compact residual MLP reading continuous z_P + S + T + E + A_obs (handles NaNs cleanly via median+mask)."""
    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0).astype(np.float32)
    miss_cols = np.where(np.isnan(X_tr).any(axis=0))[0]

    def prep(X: np.ndarray) -> np.ndarray:
        Xf = np.where(np.isfinite(X), X, med).astype(np.float32)
        if len(miss_cols):
            m_ind = np.isnan(X[:, miss_cols]).astype(np.float32)
            return np.hstack([Xf, m_ind])
        return Xf

    Xtr_p = prep(X_tr)
    Xte_p = prep(X_te)
    mean = Xtr_p.mean(axis=0)
    std = np.where(Xtr_p.std(axis=0) > 1e-6, Xtr_p.std(axis=0), 1.0).astype(np.float32)
    Xtr_s = (Xtr_p - mean) / std
    Xte_s = (Xte_p - mean) / std

    rng = np.random.default_rng(42)
    uniq = np.unique(groups_tr)
    val_g = set(rng.choice(uniq, size=max(1, int(0.15 * len(uniq))), replace=False))
    val_m = np.array([g in val_g for g in groups_tr], dtype=bool)
    if val_m.sum() < 20 or (~val_m).sum() < 50:
        val_m = rng.random(len(y_tr)) < 0.15

    X_t_tr = torch.from_numpy(Xtr_s[~val_m])
    y_t_tr = torch.from_numpy(y_tr[~val_m])
    X_t_va = torch.from_numpy(Xtr_s[val_m])
    y_t_va = torch.from_numpy(y_tr[val_m])
    X_t_te = torch.from_numpy(Xte_s)
    ym, ys = float(y_t_tr.mean()), max(float(y_t_tr.std()), 1e-3)

    preds_all = []
    for s in seeds:
        torch.manual_seed(s)
        net = torch.nn.Sequential(
            torch.nn.Linear(Xtr_s.shape[1], 192),
            torch.nn.LayerNorm(192),
            torch.nn.GELU(),
            torch.nn.Dropout(0.15),
            torch.nn.Linear(192, 96),
            torch.nn.LayerNorm(96),
            torch.nn.GELU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(96, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=2e-3)
        best_v = float("inf")
        best_st = None
        bs = 512 if len(X_t_tr) > 30000 else 256
        for ep in range(epochs):
            net.train()
            perm = torch.randperm(len(X_t_tr))
            for off in range(0, len(X_t_tr), bs):
                idx = perm[off : off + bs]
                pred = net(X_t_tr[idx]).squeeze(-1)
                loss = torch.nn.functional.smooth_l1_loss(pred, (y_t_tr[idx] - ym) / ys, beta=0.5)
                opt.zero_grad()
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                pv = net(X_t_va).squeeze(-1) * ys + ym
                vloss = float(torch.mean((pv - y_t_va) ** 2))
            if vloss < best_v:
                best_v = vloss
                best_st = {k: v.clone() for k, v in net.state_dict().items()}
        if best_st is not None:
            net.load_state_dict(best_st)
        net.eval()
        with torch.no_grad():
            preds_all.append((net(X_t_te).squeeze(-1) * ys + ym).numpy())
    return np.mean(preds_all, axis=0).astype(np.float32)


def main() -> None:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading E/A tables...", flush=True)
    df_pep = pd.read_parquet(PROC_DIR / "ea_peptides.parquet").reset_index(drop=True)
    df_meas = pd.read_parquet(PROC_DIR / "ea_measurements.parquet")

    # Homology firewall against Split-0 test
    te_seqs = [str(s) for s in df_pep.loc[df_pep["qmap_split0_role"] == "split0_test", "seq_upper"].unique()]
    ext_mask_pep = df_pep["qmap_split0_role"].isin(["external", "seq_overlap_split0_test"]).to_numpy()
    ext_seqs = df_pep.loc[ext_mask_pep, "seq_upper"].astype(str).tolist()
    blocked_ext = np.asarray(
        pe.compute_binary_mask(ext_seqs, te_seqs, threshold=0.6, matrix="blosum45", gap_open=5, gap_extension=1, use_cache=False, show_progress=False),
        dtype=bool,
    )
    blocked_pkeys = set(df_pep.loc[ext_mask_pep, "peptide_key"].to_numpy()[blocked_ext])
    print(f"Firewall done ({time.monotonic()-t0:.1f}s), blocked={len(blocked_pkeys)}", flush=True)

    p_cache = PROC_DIR / "ea_p_phys86.npz"
    if p_cache.exists():
        pc = np.load(p_cache, allow_pickle=False)
        if len(pc["P_bank"]) == len(df_pep):
            P_bank = pc["P_bank"].astype(np.float32)
            pkey_to_idx = {str(k): i for i, k in enumerate(df_pep["peptide_key"])}
            print(f"Loaded cached ea_p_phys86.npz shape={P_bank.shape}", flush=True)
        else:
            P_bank, _, pkey_to_idx = compute_peptide_feature_bank(df_pep)
            np.savez_compressed(p_cache, P_bank=P_bank)
    else:
        P_bank, _, pkey_to_idx = compute_peptide_feature_bank(df_pep)
        np.savez_compressed(p_cache, P_bank=P_bank)
    print(f"P_bank ready ({time.monotonic()-t0:.1f}s)", flush=True)
    Z_bank = build_or_load_zp_bank(df_pep)

    df_meas = df_meas.copy()
    df_meas["is_ext_blocked"] = df_meas["peptide_key"].isin(blocked_pkeys)

    def get_zp_for_df(sub_df: pd.DataFrame) -> np.ndarray:
        return Z_bank[np.array([pkey_to_idx[k] for k in sub_df["peptide_key"]], dtype=np.int64)]

    results: dict = {}

    # =========================================================================
    # EXP 1: HEMOLYSIS & CYTOTOXICITY (CorePhys vs z_P vs Hybrid + S/T/E/A)
    # =========================================================================
    hm = df_meas[df_meas["task_family"].isin(["hemolysis", "cytotoxicity"]) & np.isfinite(df_meas["y_log10_uM"])].copy()
    hm_tr = hm[((hm["qmap_split0_role"] == "split0_train") | ((hm["qmap_split0_role"] == "external") & (~hm["is_ext_blocked"])))].reset_index(drop=True)
    hm_te = hm[(hm["qmap_split0_role"] == "split0_test")].reset_index(drop=True)

    b_tr = encode_measurement_features(hm_tr, P_bank, pkey_to_idx)
    b_te = encode_measurement_features(hm_te, P_bank, pkey_to_idx)
    Z_tr, Z_te = get_zp_for_df(hm_tr), get_zp_for_df(hm_te)
    Zp_tr48, Zp_te48 = pca_project_by_train(Z_tr, Z_te, hm_tr["peptide_key"].to_numpy(), n_comp=48)
    y_hm_tr, y_hm_te = hm_tr["y_log10_uM"].to_numpy(dtype=np.float32), hm_te["y_log10_uM"].to_numpy(dtype=np.float32)
    g_hm_tr = hm_tr["peptide_key"].to_numpy()
    stea_tr = np.hstack([b_tr["S"], b_tr["T"], b_tr["E"], b_tr["A_obs"]])
    stea_te = np.hstack([b_te["S"], b_te["T"], b_te["E"], b_te["A_obs"]])

    arms_hm = {
        "CorePhys86_EA_XGB": fit_predict_xgb(np.hstack([b_tr["P"], stea_tr]), y_hm_tr, np.hstack([b_te["P"], stea_te]), groups_tr=g_hm_tr),
        "PWorld_zP48_EA_XGB": fit_predict_xgb(np.hstack([Zp_tr48, stea_tr]), y_hm_tr, np.hstack([Zp_te48, stea_te]), groups_tr=g_hm_tr),
        "Hybrid_zP48_CorePhys86_EA_XGB": fit_predict_xgb(np.hstack([b_tr["P"], Zp_tr48, stea_tr]), y_hm_tr, np.hstack([b_te["P"], Zp_te48, stea_te]), groups_tr=g_hm_tr),
        "PWorld_zP256_EA_MLP": fit_predict_mlp_ea(np.hstack([Z_tr, stea_tr]), y_hm_tr, np.hstack([Z_te, stea_te]), groups_tr=g_hm_tr),
        "Hybrid_zP256_CorePhys86_EA_MLP": fit_predict_mlp_ea(np.hstack([b_tr["P"], Z_tr, stea_tr]), y_hm_tr, np.hstack([b_te["P"], Z_te, stea_te]), groups_tr=g_hm_tr),
    }

    pure_m = hm_te["endpoint_norm"].isin(["HC50", "LC50", "IC50", "EC50", "HD50", "HC10", "MHC"]).to_numpy()
    rbc_m = (hm_te["target_domain"] == "erythrocyte").to_numpy()
    results["exp1_hemolysis"] = {
        "n_train": int(len(hm_tr)),
        "n_test": int(len(hm_te)),
        "all_test": {k: reg_metrics(y_hm_te, p) for k, p in arms_hm.items()},
        "pure_threshold_endpoints": {k: reg_metrics(y_hm_te[pure_m], p[pure_m]) for k, p in arms_hm.items()},
        "rbc_only": {k: reg_metrics(y_hm_te[rbc_m], p[rbc_m]) for k, p in arms_hm.items()},
    }
    print("\n=== EXP 1: HEMOLYSIS WITH z_P ===", json.dumps(results["exp1_hemolysis"]["pure_threshold_endpoints"], indent=2), flush=True)

    # =========================================================================
    # EXP 2: % HEMOLYSIS AT DOSE C (Hemolytik 2.0)
    # =========================================================================
    hpct = df_meas[(df_meas["task_family"] == "hemolysis_pct_at_conc") & np.isfinite(df_meas["conc_uM"]) & np.isfinite(df_meas["y_pct_hemolysis"])].copy()
    hpct = hpct[(hpct["y_pct_hemolysis"] >= 0.0) & (hpct["y_pct_hemolysis"] <= 105.0)].reset_index(drop=True)
    hp_tr = hpct[(hpct["qmap_split0_role"] != "seq_overlap_split0_test") & (~hpct["is_ext_blocked"])].reset_index(drop=True)
    hp_te = hpct[(hpct["qmap_split0_role"] == "seq_overlap_split0_test") | (hpct["is_ext_blocked"])].reset_index(drop=True)
    b_hp_tr = encode_measurement_features(hp_tr, P_bank, pkey_to_idx)
    b_hp_te = encode_measurement_features(hp_te, P_bank, pkey_to_idx)
    Z_hp_tr, Z_hp_te = get_zp_for_df(hp_tr), get_zp_for_df(hp_te)
    Z_hp_tr48, Z_hp_te48 = pca_project_by_train(Z_hp_tr, Z_hp_te, hp_tr["peptide_key"].to_numpy(), n_comp=48)
    c_tr = np.log10(hp_tr["conc_uM"].to_numpy(dtype=np.float32))[:, None]
    c_te = np.log10(hp_te["conc_uM"].to_numpy(dtype=np.float32))[:, None]
    y_hp_tr, y_hp_te = hp_tr["y_pct_hemolysis"].to_numpy(dtype=np.float32), hp_te["y_pct_hemolysis"].to_numpy(dtype=np.float32)
    stea_hp_tr = np.hstack([b_hp_tr["S"], b_hp_tr["T"], b_hp_tr["E"], b_hp_tr["A_obs"][:, 1:], c_tr])
    stea_hp_te = np.hstack([b_hp_te["S"], b_hp_te["T"], b_hp_te["E"], b_hp_te["A_obs"][:, 1:], c_te])

    results["exp2_hemolysis_pct"] = {
        "n_train": int(len(hp_tr)),
        "n_test": int(len(hp_te)),
        "CorePhys86_EA_XGB": reg_metrics(y_hp_te, fit_predict_xgb(np.hstack([b_hp_tr["P"], stea_hp_tr]), y_hp_tr, np.hstack([b_hp_te["P"], stea_hp_te]), groups_tr=hp_tr["peptide_key"].to_numpy())),
        "PWorld_zP48_EA_XGB": reg_metrics(y_hp_te, fit_predict_xgb(np.hstack([Z_hp_tr48, stea_hp_tr]), y_hp_tr, np.hstack([Z_hp_te48, stea_hp_te]), groups_tr=hp_tr["peptide_key"].to_numpy())),
        "Hybrid_zP48_CorePhys86_EA_XGB": reg_metrics(y_hp_te, fit_predict_xgb(np.hstack([b_hp_tr["P"], Z_hp_tr48, stea_hp_tr]), y_hp_tr, np.hstack([b_hp_te["P"], Z_hp_te48, stea_hp_te]), groups_tr=hp_tr["peptide_key"].to_numpy())),
    }
    print("\n=== EXP 2: % HEMOLYSIS AT DOSE C ===", json.dumps(results["exp2_hemolysis_pct"], indent=2), flush=True)

    # =========================================================================
    # EXP 3: ANTIMICROBIAL SPLIT-0 + E/A SHIFTS + CROSS-LAB APEXDB + FEW-SHOT
    # =========================================================================
    am = df_meas[(df_meas["task_family"] == "antimicrobial") & np.isfinite(df_meas["y_log10_uM"])].copy()
    am_tr = am[((am["qmap_split0_role"] == "split0_train") | ((am["qmap_split0_role"] == "external") & (~am["is_ext_blocked"])))].reset_index(drop=True)
    am_te = am[(am["qmap_split0_role"] == "split0_test")].reset_index(drop=True)

    b_am_tr = encode_measurement_features(am_tr, P_bank, pkey_to_idx)
    b_am_te = encode_measurement_features(am_te, P_bank, pkey_to_idx)
    Z_am_tr, Z_am_te = get_zp_for_df(am_tr), get_zp_for_df(am_te)
    Z_am_tr48, Z_am_te48 = pca_project_by_train(Z_am_tr, Z_am_te, am_tr["peptide_key"].to_numpy(), n_comp=48)
    y_am_tr, y_am_te = am_tr["y_log10_uM"].to_numpy(dtype=np.float32), am_te["y_log10_uM"].to_numpy(dtype=np.float32)
    g_am_tr = am_tr["peptide_key"].to_numpy()
    stea_am_tr = np.hstack([b_am_tr["S"], b_am_tr["T"], b_am_tr["E"], b_am_tr["A_obs"]])
    stea_am_te = np.hstack([b_am_te["S"], b_am_te["T"], b_am_te["E"], b_am_te["A_obs"]])

    arms_am = {
        "CorePhys86_EA_XGB": fit_predict_xgb(np.hstack([b_am_tr["P"], stea_am_tr]), y_am_tr, np.hstack([b_am_te["P"], stea_am_te]), groups_tr=g_am_tr),
        "PWorld_zP48_EA_XGB": fit_predict_xgb(np.hstack([Z_am_tr48, stea_am_tr]), y_am_tr, np.hstack([Z_am_te48, stea_am_te]), groups_tr=g_am_tr),
        "Hybrid_zP48_CorePhys86_EA_XGB": fit_predict_xgb(np.hstack([b_am_tr["P"], Z_am_tr48, stea_am_tr]), y_am_tr, np.hstack([b_am_te["P"], Z_am_te48, stea_am_te]), groups_tr=g_am_tr),
        "Hybrid_zP256_CorePhys86_EA_MLP": fit_predict_mlp_ea(np.hstack([b_am_tr["P"], Z_am_tr, stea_am_tr]), y_am_tr, np.hstack([b_am_te["P"], Z_am_te, stea_am_te]), groups_tr=g_am_tr, epochs=25),
    }
    print(f"  Exp 3 Split-0 main arms done ({time.monotonic()-t0:.1f}s)", flush=True)

    # Audit Modification Pairs WITH matched E/A inside Split-0 test (same seq_upper, same target, same medium/endpoint!)
    mod_pairs = []
    for (_, _, _, _), g in am_te.groupby(["seq_upper", "target_name_norm", "medium_norm", "endpoint_norm"]):
        if g["peptide_key"].nunique() < 2:
            continue
        idxs = g.index.to_numpy()
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                ia, ib = idxs[a], idxs[b]
                if am_te.loc[ia, "peptide_key"] == am_te.loc[ib, "peptide_key"]:
                    continue
                dy = float(am_te.loc[ib, "y_log10_uM"] - am_te.loc[ia, "y_log10_uM"])
                if abs(dy) >= 0.30:
                    mod_pairs.append((ia, ib, dy))

    mod_pair_res = {"n_matched_ea_mod_pairs": len(mod_pairs), "arms": {}}
    if mod_pairs:
        ia_a = np.array([p[0] for p in mod_pairs])
        ib_a = np.array([p[1] for p in mod_pairs])
        dy_a = np.array([p[2] for p in mod_pairs])
        for arm_name, pred in arms_am.items():
            dp = pred[ib_a] - pred[ia_a]
            tie_m = np.abs(dp) < 1e-4
            corr = int(np.sum((~tie_m) & ((dp * dy_a) > 0)))
            ties = int(np.sum(tie_m))
            wrong = int(len(mod_pairs) - corr - ties)
            mod_pair_res["arms"][arm_name] = {
                "correct": corr, "ties": ties, "wrong": wrong,
                "acc_ties_half": round((corr + 0.5 * ties) / len(mod_pairs), 4),
                "acc_excl_ties": round(corr / max(1, corr + wrong), 4),
            }

    # Few-shot small-data stress test WITH E/A (N=250 peptides and N=600 peptides sampled cleanly by peptide_key!)
    uniq_tr_peps = np.unique(g_am_tr)
    rng_fs = np.random.default_rng(100)
    few_shot_ea = {}
    for n_peps in [250, 600]:
        chosen_p = set(rng_fs.choice(uniq_tr_peps, size=min(n_peps, len(uniq_tr_peps)), replace=False))
        sub_m = np.array([k in chosen_p for k in g_am_tr], dtype=bool)
        z_sub48, z_te48_sub = pca_project_by_train(Z_am_tr[sub_m], Z_am_te, g_am_tr[sub_m], n_comp=48)
        few_shot_ea[f"{n_peps}_peptides_n_rows_{int(sub_m.sum())}"] = {
            "CorePhys86_EA_XGB": reg_metrics(y_am_te, fit_predict_xgb(np.hstack([b_am_tr["P"][sub_m], stea_am_tr[sub_m]]), y_am_tr[sub_m], np.hstack([b_am_te["P"], stea_am_te]), groups_tr=g_am_tr[sub_m])),
            "PWorld_zP48_EA_XGB": reg_metrics(y_am_te, fit_predict_xgb(np.hstack([z_sub48, stea_am_tr[sub_m]]), y_am_tr[sub_m], np.hstack([z_te48_sub, stea_am_te]), groups_tr=g_am_tr[sub_m])),
            "Hybrid_zP48_CorePhys86_EA_XGB": reg_metrics(y_am_te, fit_predict_xgb(np.hstack([b_am_tr["P"][sub_m], z_sub48, stea_am_tr[sub_m]]), y_am_tr[sub_m], np.hstack([b_am_te["P"], z_te48_sub, stea_am_te]), groups_tr=g_am_tr[sub_m])),
            "Hybrid_zP256_CorePhys86_EA_MLP": reg_metrics(y_am_te, fit_predict_mlp_ea(np.hstack([b_am_tr["P"][sub_m], Z_am_tr[sub_m], stea_am_tr[sub_m]]), y_am_tr[sub_m], np.hstack([b_am_te["P"], Z_am_te, stea_am_te]), groups_tr=g_am_tr[sub_m])),
        }
    print(f"  Exp 3 few-shot arms done ({time.monotonic()-t0:.1f}s)", flush=True)

    # Cross-lab DBAASP -> APEXDB transfer with z_P
    db_only_tr = am[am["source_db"] == "dbaasp_v3"].reset_index(drop=True)
    ap_te = am[am["source_db"] == "apexdb"].reset_index(drop=True)
    ap_uniq = ap_te["seq_upper"].unique().tolist()
    db_seqs = db_only_tr["seq_upper"].unique().tolist()
    blk_db = np.asarray(pe.compute_binary_mask(db_seqs, ap_uniq, threshold=0.6, matrix="blosum45", gap_open=5, gap_extension=1, use_cache=False, show_progress=False), dtype=bool)
    blk_db_set = {db_seqs[i] for i, f in enumerate(blk_db) if f}
    db_clean = db_only_tr[~db_only_tr["seq_upper"].isin(blk_db_set)].reset_index(drop=True)

    b_db = encode_measurement_features(db_clean, P_bank, pkey_to_idx)
    ap_te_mapped = ap_te.copy()
    ap_te_mapped["medium_norm"] = "MHB"
    b_ap = encode_measurement_features(ap_te_mapped, P_bank, pkey_to_idx)
    Z_db, Z_ap = get_zp_for_df(db_clean), get_zp_for_df(ap_te_mapped)
    Z_db48, Z_ap48 = pca_project_by_train(Z_db, Z_ap, db_clean["peptide_key"].to_numpy(), n_comp=48)
    y_db, y_ap = db_clean["y_log10_uM"].to_numpy(dtype=np.float32), ap_te["y_log10_uM"].to_numpy(dtype=np.float32)
    stea_db = np.hstack([b_db["S"], b_db["T"], b_db["E"], b_db["A_obs"]])
    stea_ap = np.hstack([b_ap["S"], b_ap["T"], b_ap["E"], b_ap["A_obs"]])
    g_db = db_clean["peptide_key"].to_numpy()

    apex_arms = {
        "CorePhys86_EA_XGB": fit_predict_xgb(np.hstack([b_db["P"], stea_db]), y_db, np.hstack([b_ap["P"], stea_ap]), groups_tr=g_db),
        "PWorld_zP48_EA_XGB": fit_predict_xgb(np.hstack([Z_db48, stea_db]), y_db, np.hstack([Z_ap48, stea_ap]), groups_tr=g_db),
        "Hybrid_zP48_CorePhys86_EA_XGB": fit_predict_xgb(np.hstack([b_db["P"], Z_db48, stea_db]), y_db, np.hstack([b_ap["P"], Z_ap48, stea_ap]), groups_tr=g_db),
        "Hybrid_zP256_CorePhys86_EA_MLP": fit_predict_mlp_ea(np.hstack([b_db["P"], Z_db, stea_db]), y_db, np.hstack([b_ap["P"], Z_ap, stea_ap]), groups_tr=g_db, epochs=25),
    }
    ap_is_active = (ap_te["y_censor"] != "inactive").to_numpy()
    ap_pkeys = ap_te["peptide_key"].to_numpy()
    uniq_ap_peps = np.unique(ap_pkeys)
    cal_peps = set(np.random.default_rng(7).choice(uniq_ap_peps, size=min(100, len(uniq_ap_peps) // 4), replace=False))
    cal_m = np.array([k in cal_peps for k in ap_pkeys], dtype=bool)
    hold_m = ~cal_m

    apex_res = {"n_train_dbaasp": int(len(db_clean)), "n_test_apex": int(len(ap_te)), "arms": {}}
    for k, pred in apex_arms.items():
        b_off = float(np.median(y_ap[cal_m & ap_is_active] - pred[cal_m & ap_is_active]))
        apex_res["arms"][k] = {
            "active_vs_inactive_auc": float(roc_auc_score(ap_is_active, -pred)),
            "calibrated_100pep_unseen_active": reg_metrics(y_ap[hold_m & ap_is_active], pred[hold_m & ap_is_active] + b_off),
            "b_assay_offset": round(b_off, 4),
        }

    am_exact = (am_te["y_censor"] == "=").to_numpy()
    results["exp3_antimicrobial"] = {
        "n_train": int(len(am_tr)),
        "n_test": int(len(am_te)),
        "all_test": {k: reg_metrics(y_am_te, p) for k, p in arms_am.items()},
        "exact_uncensored": {k: reg_metrics(y_am_te[am_exact], p[am_exact]) for k, p in arms_am.items()},
        "matched_ea_modification_pairs": mod_pair_res,
        "few_shot_with_ea": few_shot_ea,
        "cross_lab_dbaasp_to_apexdb": apex_res,
    }
    results["elapsed_s"] = round(time.monotonic() - t0, 1)

    out_path = OUT_DIR / "ea_with_zp_eval.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSAVED {out_path} in {results['elapsed_s']}s", flush=True)
    print("\n=== SUMMARY EXP 3 ANTIMICROBIAL ===", json.dumps(results["exp3_antimicrobial"], indent=2), flush=True)


if __name__ == "__main__":
    main()

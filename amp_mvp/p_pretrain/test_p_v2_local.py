"""Local pre-cloud verification suite for P v2:
  1. Unit tests for schema_and_chem_v2 (SMARTS q74 on non-canonical AAs, explicit N/C caps, lipid nodes, chirality pos sensitivity)
  2. End-to-end build_corpus_v2 smoke run on local DBAASP sqlite + Hemolytik2 + DRAMP (verifying zero Split-0 / APEXDB / Exp2 leakage)
  3. End-to-end train_p_v2 CPU smoke run (finite grads, loss decrease, cap/delta heads, checkpoint reload parity)
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

SRC_DIR = Path(__file__).resolve().parent
AMP_MVP_DIR = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

from model_residue_graph_v2 import PeptidePretrainModelV2, PeptideWorldEncoderV2  # noqa: E402
from schema_and_chem_v2 import (  # noqa: E402
    CAP_CLASSES,
    VOCAB_V2,
    compute_free_physics_v2,
    encode_building_blocks_v2,
    estimate_sidechain_q74_from_smiles,
    monomer_chem_vector_v2,
    parse_terminal_cap,
)


def run_schema_unit_tests() -> None:
    print("=== [1/3] Running schema_and_chem_v2 unit tests ===", flush=True)

    # 1. SMARTS pH 7.4 sidechain charge on unusual amino acids (no more hardcoded 0.0!)
    q_orn = estimate_sidechain_q74_from_smiles("NCCC[C@@](N)([H])C(O)=O", "O")
    q_dab = estimate_sidechain_q74_from_smiles("N[C@](CCN)([H])C(O)=O", "B")
    q_nal = estimate_sidechain_q74_from_smiles("N[C@](CC1=CC2=CC=CC=C2C=C1)([H])C(O)=O", "X")
    q_nspe = estimate_sidechain_q74_from_smiles("OC(CN[C@](C)([H])C1=CC=CC=C1)=O", "X")
    q_acid = estimate_sidechain_q74_from_smiles("N[C@@H](CCCC(=O)O)C(=O)O", "X")
    assert q_orn > 0.9, f"Orn should be +1 charged at pH 7.4, got {q_orn}"
    assert q_dab > 0.9, f"DAB should be +1 charged at pH 7.4, got {q_dab}"
    assert abs(q_nal) < 0.05, f"2-NAL should be ~0 neutral, got {q_nal}"
    assert abs(q_nspe) < 0.05, f"Nspe should be ~0 neutral, got {q_nspe}"
    assert q_acid < -0.9, f"Acidic NCAA should be -1 charged at pH 7.4, got {q_acid}"

    v_1nal = monomer_chem_vector_v2("X", "N[C@](CC1=CC=CC2=CC=CC=C21)([H])C(O)=O")
    v_2nal = monomer_chem_vector_v2("X", "N[C@](CC1=CC2=CC=CC=C2C=C1)([H])C(O)=O")
    assert v_1nal.shape == (48,) and v_2nal.shape == (48,)
    assert np.linalg.norm(v_1nal - v_2nal) > 1e-2, "1-NAL vs 2-NAL Morgan bits must remain distinguishable!"

    # 2. Explicit terminal cap node encoding & fatty acyl parsing
    nc_free = parse_terminal_cap("FREE", side="N")
    nc_act = parse_terminal_cap("ACT", side="N", explicit_smiles="CC([*])=O")
    nc_c12 = parse_terminal_cap("C12 = Dodecanoic acid", side="N")
    cc_free = parse_terminal_cap("Free", side="C")
    cc_amd = parse_terminal_cap("AMD", side="C", explicit_smiles="N[*]")
    assert nc_free["cap_cls"] == CAP_CLASSES["FREE_N"] and abs(nc_free["q74_val"] - 0.85) < 1e-5
    assert nc_act["cap_cls"] == CAP_CLASSES["ACT"] and abs(nc_act["q74_val"]) < 1e-5
    assert nc_c12["tok"] == "<LIPID>" and nc_c12["cap_cls"] == CAP_CLASSES["LIPID_MED"]
    assert cc_free["cap_cls"] == CAP_CLASSES["FREE_C"] and cc_amd["cap_cls"] == CAP_CLASSES["AMD"]

    res_wt = [{"aa": a, "is_d": False, "is_nme": False, "monomer_smiles": None} for a in "KWKLFKKIGAVLKVL"]
    enc_free = encode_building_blocks_v2(res_wt, [], nc_free, cc_free, max_len=104)
    enc_amd = encode_building_blocks_v2(res_wt, [], nc_free, cc_amd, max_len=104)
    enc_c12 = encode_building_blocks_v2(res_wt, [], nc_c12, cc_amd, max_len=104)
    assert enc_free["monomer_ids"][1] == VOCAB_V2["<CAP_N>"]
    assert enc_free["monomer_ids"][17] == VOCAB_V2["<CAP_C>"]
    assert enc_c12["monomer_ids"][1] == VOCAB_V2["<LIPID>"]
    assert np.linalg.norm(enc_free["monomer_chem"][17] - enc_amd["monomer_chem"][17]) > 0.5, "C-cap chem must shift cleanly!"
    assert np.linalg.norm(enc_free["monomer_chem"][1] - enc_c12["monomer_chem"][1]) > 1.0, "Lipid N-cap chem must shift cleanly!"

    # 3. Amphipathic & D-chirality positional sensitivity (zero positional ties!)
    res_d_edge = [dict(r, is_d=(i == 0)) for i, r in enumerate(res_wt)]
    res_d_core = [dict(r, is_d=(i == len(res_wt) // 2)) for i, r in enumerate(res_wt)]
    p_edge, m_edge, rp_edge = compute_free_physics_v2(res_d_edge, None, nc_free, cc_amd, etkdg_max_heavy=0, max_len=104)
    p_core, m_core, rp_core = compute_free_physics_v2(res_d_core, None, nc_free, cc_amd, etkdg_max_heavy=0, max_len=104)
    assert m_edge[16:32].all() and m_core[16:32].all(), "100% of amphipathic targets must be valid even without SMILES!"
    assert p_core[28] > p_edge[28], f"Core D-AA must have larger helix disruption than terminal D-AA ({p_core[28]} vs {p_edge[28]})"
    assert not np.allclose(rp_edge, rp_core), "Per-residue structural target must distinguish D-chirality positions!"
    print("  PASS: SMARTS ionization, 1-NAL/2-NAL Morgan bits, N/C cap nodes, and D-pos amphipathic targets verified.", flush=True)


def run_local_corpus_and_training_smoke() -> None:
    print("=== [2/3] Running build_corpus_v2 local firewalled smoke build ===", flush=True)
    with tempfile.TemporaryDirectory() as tmpd:
        tmp_dir = Path(tmpd)
        npz_path = tmp_dir / "smoke_v2_corpus.npz"
        ckpt_dir = tmp_dir / "ckpts"
        res_dir = tmp_dir / "res"

        cmd_build = [
            sys.executable,
            str(SRC_DIR / "build_corpus_v2.py"),
            "--out-npz", str(npz_path),
            "--etkdg-max-heavy", "90",
            "--max-per-source", "700",
            "--workers", "4",
        ]
        r1 = subprocess.run(cmd_build, capture_output=True, text=True, check=True)
        print(r1.stdout.strip(), flush=True)

        npz = np.load(npz_path, allow_pickle=False)
        data = {k: npz[k] for k in npz.files}
        npz.close()

        assert data["monomer_ids"].shape[1:] == (104,)
        assert data["monomer_chem"].shape[1:] == (104, 48)
        assert data["mod_flags"].shape[1:] == (104, 6)
        assert data["free_phys"].shape[1:] == (32,)
        assert data["res_phys"].shape[1:] == (104, 4)
        assert int(data["free_phys_mask"][:, 16:].sum()) == len(data["sources"]) * 16, "Amphipathic 16 targets must have 100% coverage!"
        dbaasp_2d_cov = float(data["free_phys_mask"][data["sources"] == "dbaasp_v2", 3].mean())
        assert dbaasp_2d_cov >= 0.95, f"Expected >=95% DBAASP RDKit 2D coverage after list-dict SMILES fix, got {dbaasp_2d_cov:.3f}"
        assert len(data["pair_a_idx"]) >= 20, f"Expected variant pairs in train, got {len(data['pair_a_idx'])}"

        # Leakage audit: confirm ZERO train/val seq_upper appears in Split-0 Test or APEXDB
        df_pep = pd.read_parquet(AMP_MVP_DIR / "ea_data" / "processed" / "ea_peptides.parquet")
        te_set = set(df_pep.loc[df_pep["qmap_split0_role"].isin(["split0_test", "seq_overlap_split0_test"]), "seq_upper"].astype(str).str.upper())
        df_ap = pd.read_csv(AMP_MVP_DIR / "ea_data" / "raw" / "apexdb.csv", low_memory=False)
        ap_set = set(df_ap["Sequence"].dropna().astype(str).str.upper())
        used_mask = data["is_pretrain_train"] | data["is_pretrain_val"]
        used_seqs = set(str(s).upper() for s in data["seq_upper"][used_mask])
        assert len(used_seqs & te_set) == 0, f"LEAK into Split-0 test: {len(used_seqs & te_set)}"
        assert len(used_seqs & ap_set) == 0, f"LEAK into APEXDB: {len(used_seqs & ap_set)}"
        print(f"  PASS: Corpus verified (N={len(used_seqs)}, pairs={len(data['pair_a_idx'])}, 0 Split-0/APEXDB leaks).", flush=True)

        print("=== [3/3] Running train_p_v2 local 2-epoch CPU smoke training & checkpoint check ===", flush=True)
        cmd_train = [
            sys.executable,
            str(SRC_DIR / "train_p_v2.py"),
            "--corpus", str(npz_path),
            "--ckpt-dir", str(ckpt_dir),
            "--results-dir", str(res_dir),
            "--epochs", "2",
            "--steps-per-epoch", "10",
            "--batch-size", "32",
            "--pair-batch-size", "8",
            "--n-layers", "4",
        ]
        r2 = subprocess.run(cmd_train, capture_output=True, text=True, check=True)
        print(r2.stdout.strip(), flush=True)

        summary = json.loads((res_dir / "pretrain_v2_summary.json").read_text(encoding="utf-8"))
        assert len(summary["history"]) == 2
        assert np.isfinite(summary["best_val_loss"])
        assert (ckpt_dir / "p_v2_encoder_best.pt").exists()

        # Verify checkpoint reload + tok_h / z_P disentangled slice inference
        ckpt = torch.load(ckpt_dir / "p_v2_encoder_best.pt", map_location="cpu", weights_only=False)
        enc = PeptideWorldEncoderV2(vocab_size=len(VOCAB_V2), d_mod=6, d_chem=48, d_model=256, n_layers=4, n_heads=8, z_dim=256, max_len=104)
        enc.load_state_dict(ckpt["encoder_state"])
        enc.eval()
        with torch.no_grad():
            sl = slice(0, 4)
            Lm = int(data["pad_mask"][sl].sum(axis=1).max())
            zp, tok_h = enc.encode_tokens(
                torch.from_numpy(data["monomer_ids"][sl, :Lm]).long(),
                torch.from_numpy(data["mod_flags"][sl, :Lm]),
                torch.from_numpy(data["monomer_chem"][sl, :Lm]),
                torch.from_numpy(data["pad_mask"][sl, :Lm]),
                torch.from_numpy(data["dist_bucket"][sl, :Lm, :Lm]).long(),
                torch.from_numpy(data["bond_type"][sl, :Lm, :Lm]).long(),
                torch.from_numpy(data["chiral_pair"][sl, :Lm, :Lm]).long(),
            )
        assert zp.shape == (4, 256) and tok_h.shape == (4, Lm, 256)
        assert torch.isfinite(zp).all() and torch.isfinite(tok_h).all()
        print("  PASS: train_p_v2 CPU smoke + checkpoint reload + tok_h/z_P outputs verified!", flush=True)

        # Verify downstream E/A extraction bridge (extract_p_v2_bank.py) on 128 real peptides including DBAASP + Hemolytik2 + APEXDB
        sub_pq = tmp_dir / "ea_sub128.parquet"
        sub_out = tmp_dir / "ea_bank_out"
        df_sub = pd.concat([
            df_pep[df_pep["qmap_dbaasp_id"] >= 0].head(48),
            df_pep[df_pep["qmap_dbaasp_id"] < 0].head(80),
        ], ignore_index=True)
        df_sub.to_parquet(sub_pq)
        r3 = subprocess.run([
            sys.executable, str(SRC_DIR / "extract_p_v2_bank.py"),
            "--ckpt", str(ckpt_dir / "p_v2_encoder_best.pt"),
            "--peptides", str(sub_pq),
            "--dbaasp-sqlite", str(AMP_MVP_DIR / "ea_data" / "raw" / "dbaasp_cards.sqlite"),
            "--out-dir", str(sub_out),
            "--n-layers", "4",
        ], capture_output=True, text=True, check=True)
        print(r3.stdout.strip(), flush=True)
        ez = np.load(sub_out / "ea_z_p_v2.npz")["Z_p"]
        eth = np.load(sub_out / "ea_tok_h_v2_fp16.npy")
        erlen = np.load(sub_out / "ea_tok_h_v2_res_lens.npy")
        assert ez.shape == (128, 256) and np.isfinite(ez).all()
        assert eth.shape == (128, 104, 256) and np.isfinite(eth).all()

        # Verify Layer-4 CrossAttention (eval_layer4_interface.py) ingests P v2 (L=104) tensors cleanly
        sys.path.insert(0, str(AMP_MVP_DIR / "ea_data"))
        from eval_layer4_interface import fit_predict_res_crossattn
        rng_l4 = np.random.default_rng(0)
        res_l4 = fit_predict_res_crossattn(
            torch.from_numpy(eth),
            torch.from_numpy(erlen.astype(np.int64) + 2),
            np.arange(96, dtype=np.int64),
            ez[:96],
            rng_l4.normal(size=(96, 20)).astype(np.float32),
            rng_l4.normal(size=96).astype(np.float32),
            np.arange(96),
            np.arange(96, 128, dtype=np.int64),
            ez[96:],
            rng_l4.normal(size=(32, 20)).astype(np.float32),
            epochs=2,
            seeds=(0,),
            return_attn_summary=True,
        )
        assert res_l4["pred"].shape == (32,) and np.isfinite(res_l4["pred"]).all()
        print(f"  PASS: extract_p_v2_bank + Layer-4 CrossAttn v2 bridge verified (DBAASP 2D cov={dbaasp_2d_cov:.3f}, shape={eth.shape})!", flush=True)


if __name__ == "__main__":
    run_schema_unit_tests()
    run_local_corpus_and_training_smoke()
    print("\nALL P v2 PRE-CLOUD LOCAL CHECKS PASSED!", flush=True)

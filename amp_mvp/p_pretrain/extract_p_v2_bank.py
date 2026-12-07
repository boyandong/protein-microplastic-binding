"""Extract downstream E/A z_P_v2 (N, 256) + length-bucketed tok_h_v2 (N, 104, 256) fp16 from PeptideWorldEncoderV2."""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

SRC_DIR = Path(__file__).resolve().parent
AMP_MVP_DIR = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

from model_residue_graph_v2 import PeptideWorldEncoderV2  # noqa: E402
from schema_and_chem_v2 import (  # noqa: E402
    CANONICAL_AA,
    VOCAB_V2,
    encode_building_blocks_v2,
    parse_terminal_cap,
)

AA20_SET = set(CANONICAL_AA)
MAX_RES = 100
MAX_LEN = 104


def _load_dbaasp_card_extras(sqlite_path: Path) -> dict[int, dict]:
    """Load exact unusual AA SMILES, terminal SMILES, and intrachain bonds per DBAASP card id."""
    if not sqlite_path.exists():
        return {}
    con = sqlite3.connect(str(sqlite_path))
    cur = con.cursor()
    extras: dict[int, dict] = {}
    for row_id, jb in cur.execute("SELECT id, json_zlib FROM cards WHERE ok=1"):
        d = json.loads(zlib.decompress(jb).decode("utf-8"))
        pid = int(d.get("id") or row_id)
        umap = {}
        for u in (d.get("unusualAminoAcids") or []):
            pos1 = u.get("position")
            if pos1 is None:
                continue
            mt = u.get("modificationType") or {}
            name = str(mt.get("name") or "")
            msm = str(mt.get("smiles") or "").strip() or None
            is_d = name.startswith("D-") or name.startswith("d")
            aa_sym = "O" if "Orn" in name else ("B" if "DAB" in name.upper() else "X")
            umap[int(pos1)] = (aa_sym, msm, is_d)
        nt = d.get("nTerminus") or {}
        ct = d.get("cTerminus") or {}
        bonds = []
        for b in (d.get("intrachainBonds") or []):
            p1, p2 = b.get("position1"), b.get("position2")
            if p1 is not None and p2 is not None:
                bname = ((b.get("type") or {}).get("name") or "").upper()
                bt = "DSB" if ("DSB" in bname or "DISUL" in bname) else "AMD"
                bonds.append((int(p1), int(p2), bt))
        extras[pid] = {
            "umap": umap,
            "n_sm": nt.get("smiles") if isinstance(nt, dict) else None,
            "c_sm": ct.get("smiles") if isinstance(ct, dict) else None,
            "bonds": sorted(set(bonds)),
        }
    con.close()
    return extras


def row_to_building_blocks_v2(row: pd.Series, dbaasp_extras: dict[int, dict] | None = None) -> dict[str, np.ndarray]:
    seq_raw = str(row["sequence"])[:MAX_RES]
    qid = int(row.get("qmap_dbaasp_id", -1))
    card = dbaasp_extras.get(qid) if (dbaasp_extras and qid >= 0) else None
    umap = card["umap"] if card else {}

    residues = []
    for idx_0, ch in enumerate(seq_raw):
        pos1 = idx_0 + 1
        if pos1 in umap:
            aa_sym, msm, is_d = umap[pos1]
            aa = aa_sym if aa_sym in (AA20_SET | {"O", "B"}) else "X"
        else:
            aa = ch.upper()
            if aa not in (AA20_SET | {"O", "B"}):
                aa = "X"
            msm = None
            is_d = ch.islower()
        residues.append({"aa": aa, "is_d": is_d, "is_nme": False, "monomer_smiles": msm})

    n_cap = parse_terminal_cap(row.get("nterm_mod"), side="N", explicit_smiles=(card["n_sm"] if card else None))
    c_cap = parse_terminal_cap(row.get("cterm_mod"), side="C", explicit_smiles=(card["c_sm"] if card else None))

    L_res = len(residues)
    if card and card["bonds"]:
        bonds = [(p1, p2, bt) for p1, p2, bt in card["bonds"] if 1 <= p1 <= L_res and 1 <= p2 <= L_res and p1 != p2]
    else:
        bonds = []
        if L_res >= 2:
            if int(row.get("n_dsb_bonds", 0)) > 0:
                cys = [i + 1 for i, r in enumerate(residues) if r["aa"] == "C"]
                for k in range(0, min(len(cys) - 1, 2 * int(row["n_dsb_bonds"])), 2):
                    bonds.append((cys[k], cys[k + 1], "DSB"))
            if (int(row.get("n_amd_bonds", 0)) > 0 or bool(row.get("is_cyclic", False))) and not bonds:
                bonds.append((1, L_res, "AMD"))

    return encode_building_blocks_v2(residues, bonds, n_cap, c_cap, max_len=MAX_LEN)


@torch.no_grad()
def extract_ea_bank_v2(
    ckpt_path: Path,
    peptides_pq: Path,
    dbaasp_sqlite: Path,
    out_dir: Path,
    n_layers: int = 8,
    batch_size: int = 64,
) -> tuple[Path, Path]:
    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(8)

    df_pep = pd.read_parquet(peptides_pq).reset_index(drop=True)
    extras = _load_dbaasp_card_extras(dbaasp_sqlite)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    ckpt_layers = int((ckpt.get("args") or {}).get("n_layers", n_layers))
    encoder = PeptideWorldEncoderV2(
        vocab_size=len(VOCAB_V2), d_mod=6, d_chem=48, d_model=256,
        n_layers=ckpt_layers, n_heads=8, z_dim=256, max_len=MAX_LEN, dropout=0.1,
    ).to(device)
    encoder.load_state_dict(ckpt["encoder_state"])
    encoder.eval()

    n = len(df_pep)
    # Graph node count per peptide: L_res residues (N-cap at 1, residues 2..L_res+1, C-cap at L_res+2)
    res_lens = np.array([max(1, min(MAX_RES, len(str(s)))) for s in df_pep["sequence"]], dtype=np.int32)
    order = np.argsort(res_lens)

    z_out = np.zeros((n, 256), dtype=np.float32)
    tok_out = np.zeros((n, MAX_LEN, 256), dtype=np.float16)

    for off in range(0, n, batch_size):
        idxs = order[off : off + batch_size]
        tens = [row_to_building_blocks_v2(df_pep.iloc[i], extras) for i in idxs]
        b = {k: torch.from_numpy(np.stack([t[k] for t in tens])).to(device) for k in tens[0] if k not in ("cap_ids", "n_res")}
        Lm = int(b["pad_mask"].sum(dim=1).max().item())
        zp, th = encoder.encode_tokens(
            b["monomer_ids"][:, :Lm],
            b["mod_flags"][:, :Lm],
            b["monomer_chem"][:, :Lm],
            b["pad_mask"][:, :Lm],
            b["dist_bucket"][:, :Lm, :Lm],
            b["bond_type"][:, :Lm, :Lm],
            b["chiral_pair"][:, :Lm, :Lm],
        )
        z_out[idxs] = zp.cpu().numpy().astype(np.float32)
        tok_out[idxs, :Lm, :] = th.cpu().numpy().astype(np.float16)

    out_dir.mkdir(parents=True, exist_ok=True)
    zp_path = out_dir / "ea_z_p_v2.npz"
    th_path = out_dir / "ea_tok_h_v2_fp16.npy"
    len_path = out_dir / "ea_tok_h_v2_res_lens.npy"
    np.savez_compressed(zp_path, Z_p=z_out)
    np.save(th_path, tok_out)
    np.save(len_path, res_lens)
    print(f"Extracted P v2 bank for {n} peptides (n_layers={ckpt_layers}) in {time.monotonic() - t0:.1f}s -> {out_dir}", flush=True)
    return zp_path, th_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(SRC_DIR / "checkpoints" / "p_v2_encoder_best.pt"))
    ap.add_argument("--peptides", default=str(AMP_MVP_DIR / "ea_data" / "processed" / "ea_peptides.parquet"))
    ap.add_argument("--dbaasp-sqlite", default=str(AMP_MVP_DIR / "ea_data" / "raw" / "dbaasp_cards.sqlite"))
    ap.add_argument("--out-dir", default=str(AMP_MVP_DIR / "ea_data" / "processed"))
    ap.add_argument("--n-layers", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()
    extract_ea_bank_v2(
        Path(args.ckpt), Path(args.peptides), Path(args.dbaasp_sqlite), Path(args.out_dir),
        n_layers=args.n_layers, batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()

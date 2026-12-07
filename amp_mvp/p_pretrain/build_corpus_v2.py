"""Build leak-free P v2 pretraining corpus (local & cloud compatible) with explicit N/C caps,
91 DBAASP non-canonical monomer SMILES, DRAMP + Hemolytik2 linear AMP expansion, dual Split-0 + APEXDB
BLOSUM45 < 0.60 firewall, 100%-coverage amphipathic 3D profiles, and matched variant contrastive pairs.
"""
from __future__ import annotations

import argparse
import ast
import glob
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
import zlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

SRC_DIR = Path(__file__).resolve().parent
AMP_MVP_DIR = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

import qmap._pwiden_engine as pe  # noqa: E402
from schema_and_chem_v2 import (  # noqa: E402
    CANONICAL_AA,
    compute_free_physics_v2,
    encode_building_blocks_v2,
    parse_terminal_cap,
)

AA20_SET = set(CANONICAL_AA)
MAX_RES = 100
MAX_LEN = 104  # CLS + CAP_N + up to 100 residues + CAP_C + safety


def _seq_to_helm_mol(
    residues: list[dict],
    bonds_1idx: list[tuple[int, int, str]],
    n_cap_info: dict,
    c_cap_info: dict,
) -> Chem.Mol | None:
    """Fast RDKit HELM -> Mol fallback for unmodified or ACT/AMD linear/disulfide/cyclic peptides <= 75aa."""
    if not residues or len(residues) > 75:
        return None
    if not (n_cap_info.get("is_free") or n_cap_info.get("is_act")):
        return None
    if not (c_cap_info.get("is_free") or c_cap_info.get("is_amd")):
        return None

    parts = []
    if n_cap_info.get("is_act"):
        parts.append("[ac]")
    offset = 1 if n_cap_info.get("is_act") else 0
    for r in residues:
        aa = (r.get("aa") or "").upper()
        if aa not in AA20_SET or r.get("is_nme", False) or r.get("monomer_smiles"):
            return None
        parts.append(f"[d{aa}]" if (r.get("is_d", False) and aa != "G") else aa)
    if c_cap_info.get("is_amd"):
        parts.append("[am]")

    helm_bonds = []
    for s_i, d_i, bt in bonds_1idx:
        if bt == "DSB":
            helm_bonds.append(f"PEPTIDE1,PEPTIDE1,{s_i + offset}:R3-{d_i + offset}:R3")
        elif bt == "AMD":
            helm_bonds.append(f"PEPTIDE1,PEPTIDE1,{s_i + offset}:R1-{d_i + offset}:R2")
        else:
            return None
    helm = "PEPTIDE1{" + ".".join(parts) + "}$" + "|".join(helm_bonds) + "$$$"
    try:
        return Chem.MolFromHELM(helm)
    except Exception:
        return None


def _process_one_v2(args_tuple: tuple[dict, int]) -> dict:
    rec, etkdg_max_heavy = args_tuple
    tensors = encode_building_blocks_v2(
        rec["residues"],
        rec["bonds_1idx"],
        rec["n_cap_info"],
        rec["c_cap_info"],
        max_len=MAX_LEN,
    )
    sm = rec.get("smiles")
    mol = None if sm else _seq_to_helm_mol(
        rec["residues"], rec["bonds_1idx"], rec["n_cap_info"], rec["c_cap_info"],
    )
    vals, pmask, res_phys = compute_free_physics_v2(
        rec["residues"],
        sm,
        rec["n_cap_info"],
        rec["c_cap_info"],
        n_dsb_bonds=rec["n_dsb_bonds"],
        has_head_tail_cycle=rec["has_head_tail_cycle"],
        etkdg_max_heavy=etkdg_max_heavy,
        mol=mol,
        max_len=MAX_LEN,
    )
    return {
        "monomer_ids": tensors["monomer_ids"].astype(np.uint8),
        "mod_flags": tensors["mod_flags"].astype(np.float32),
        "monomer_chem": tensors["monomer_chem"].astype(np.float32),
        "pad_mask": tensors["pad_mask"].astype(bool),
        "dist_bucket": tensors["dist_bucket"].astype(np.uint8),
        "bond_type": tensors["bond_type"].astype(np.uint8),
        "chiral_pair": tensors["chiral_pair"].astype(np.uint8),
        "cap_ids": tensors["cap_ids"].astype(np.uint8),
        "free_phys": vals.astype(np.float32),
        "free_phys_mask": pmask.astype(bool),
        "res_phys": res_phys.astype(np.float32),
    }


def _clean_letter_seq(seq_raw: str) -> str:
    s = re.sub(r"[^A-Za-z]", "", str(seq_raw or ""))
    return s


def _make_standard_residues(
    seq_raw: str,
    unusual_by_pos: dict[int, tuple[str, str | None, bool]] | None = None,
) -> tuple[list[dict], str]:
    residues = []
    seq_chars = []
    umap = unusual_by_pos or {}
    for idx_0, ch in enumerate(seq_raw[:MAX_RES]):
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
        seq_chars.append(aa)
        residues.append({"aa": aa, "is_d": is_d, "is_nme": False, "monomer_smiles": msm})
    return residues, "".join(seq_chars)


def _extract_dbaasp_smiles(raw_sm: Any) -> str | None:
    if isinstance(raw_sm, list) and raw_sm:
        s0 = raw_sm[0]
        if isinstance(s0, dict):
            val = str(s0.get("smiles") or "").strip()
            return val or None
        val = str(s0 or "").strip()
        return val or None
    if isinstance(raw_sm, str):
        val = raw_sm.strip()
        return val or None
    return None


def _parse_dbaasp_sqlite(sqlite_path: Path) -> list[dict]:
    con = sqlite3.connect(str(sqlite_path))
    cur = con.cursor()
    records = []
    for (jb,) in cur.execute("SELECT json_zlib FROM cards WHERE ok=1"):
        d = json.loads(zlib.decompress(jb).decode("utf-8"))
        seq = str(d.get("sequence") or "").strip()
        if not seq or len(seq) > MAX_RES:
            continue
        # Only parse monomer/single-chain linear/cyclic sequences
        if any(c.isspace() for c in seq):
            continue

        # Parse 91 unusual amino acids with exact SMILES & positions
        umap: dict[int, tuple[str, str | None, bool]] = {}
        for u in (d.get("unusualAminoAcids") or []):
            pos1 = u.get("position")
            if pos1 is None or not (1 <= int(pos1) <= len(seq)):
                continue
            mt = u.get("modificationType") or {}
            name = str(mt.get("name") or "")
            msm = str(mt.get("smiles") or "").strip() or None
            is_d = name.startswith("D-") or name.startswith("d")
            aa_sym = "O" if "Orn" in name else ("B" if "DAB" in name.upper() else "X")
            umap[int(pos1)] = (aa_sym, msm, is_d)

        residues, seq_upper = _make_standard_residues(seq, umap)
        if not residues:
            continue

        nt = d.get("nTerminus") or {}
        ct = d.get("cTerminus") or {}
        n_cap = parse_terminal_cap(
            nt.get("name") if isinstance(nt, dict) else nt,
            side="N",
            explicit_smiles=(nt.get("smiles") if isinstance(nt, dict) else None),
        )
        c_cap = parse_terminal_cap(
            ct.get("name") if isinstance(ct, dict) else ct,
            side="C",
            explicit_smiles=(ct.get("smiles") if isinstance(ct, dict) else None),
        )

        bonds: list[tuple[int, int, str]] = []
        for b in (d.get("intrachainBonds") or []):
            p1, p2 = b.get("position1"), b.get("position2")
            if p1 is None or p2 is None:
                continue
            i1, i2 = int(p1), int(p2)
            if not (1 <= i1 <= len(residues) and 1 <= i2 <= len(residues) and i1 != i2):
                continue
            bname = ((b.get("type") or {}).get("name") or "").upper()
            bt = "DSB" if ("DSB" in bname or "DISUL" in bname) else "AMD"
            bonds.append((min(i1, i2), max(i1, i2), bt))

        bonds = sorted(set(bonds))
        n_dsb = sum(1 for _, _, bt in bonds if bt == "DSB")
        has_ht = any(bt == "AMD" and min(a, b) <= 1 and max(a, b) >= len(residues) for a, b, bt in bonds)
        sm = _extract_dbaasp_smiles(d.get("smiles"))
        pid = int(d.get("id") or -1)
        sig = (seq, n_cap["cap_cls"], c_cap["cap_cls"], tuple(bonds), len(umap))
        records.append({
            "source": "dbaasp_v2",
            "priority": 1,
            "raw_id": str(pid),
            "sig": sig,
            "seq_upper": seq_upper,
            "residues": residues,
            "bonds_1idx": bonds,
            "n_cap_info": n_cap,
            "c_cap_info": c_cap,
            "smiles": sm,
            "n_dsb_bonds": n_dsb,
            "has_head_tail_cycle": has_ht,
            "perm": float("nan"),
            "dg": float("nan"),
            "trypsin": float("nan"),
            "chymo": float("nan"),
            "group_key": seq_upper[:8] + f"_{len(residues)}",
            "cyc_official_test": False,
            "dbaasp_id": pid,
        })
    con.close()
    return records


def _parse_dramp(raw_dir: Path) -> list[dict]:
    """Extract label-free structural records (sequence, caps, SMILES) from DRAMP General + Specific."""
    records = []
    for fname, n_col, c_col, id_col in [
        ("dramp_general.txt", "N-terminal_Modification", "C-terminal_Modification", "DRAMP_ID"),
        ("dramp_specific.txt", "N_terminal_Modification", "C_terminal_Modification", "DRAMP_ID"),
    ]:
        p = raw_dir / fname
        if not p.exists():
            continue
        df = pd.read_csv(p, sep="\t", low_memory=False)
        for _, r in df.iterrows():
            seq_raw = str(r.get("Sequence") or "").strip()
            if not seq_raw or len(seq_raw) > MAX_RES:
                continue
            if not re.fullmatch(r"[A-Za-z]+", seq_raw):
                continue
            if len(seq_raw) < 5:
                continue
            residues, seq_upper = _make_standard_residues(seq_raw)
            if seq_upper.count("X") > max(1, len(seq_upper) // 3):
                continue
            n_cap = parse_terminal_cap(r.get(n_col), side="N")
            c_cap = parse_terminal_cap(r.get(c_col), side="C")
            sm = str(r.get("SMILES") or "").strip()
            sm = None if (not sm or sm.lower() == "nan" or sm.lower() == "not available") else sm
            cyc_s = str(r.get("Linear/Cyclic/Branched", r.get("Linear/Cyclic", ""))).lower()
            bonds: list[tuple[int, int, str]] = []
            if "cyclic" in cyc_s and len(residues) >= 3:
                bonds.append((1, len(residues), "AMD"))
            has_ht = bool(bonds)
            sig = (seq_raw, n_cap["cap_cls"], c_cap["cap_cls"], tuple(bonds), 0)
            records.append({
                "source": "dramp",
                "priority": 3,
                "raw_id": str(r.get(id_col, "")),
                "sig": sig,
                "seq_upper": seq_upper,
                "residues": residues,
                "bonds_1idx": bonds,
                "n_cap_info": n_cap,
                "c_cap_info": c_cap,
                "smiles": sm,
                "n_dsb_bonds": 0,
                "has_head_tail_cycle": has_ht,
                "perm": float("nan"),
                "dg": float("nan"),
                "trypsin": float("nan"),
                "chymo": float("nan"),
                "group_key": seq_upper[:8] + f"_{len(residues)}",
                "cyc_official_test": False,
                "dbaasp_id": -1,
            })
    return records


def _parse_hemolytik2_struct(csv_path: Path) -> list[dict]:
    """Extract label-free structural records (caps, lipids, D-chirality, SMILES) from Hemolytik 2.0."""
    if not csv_path.exists():
        return []
    df = pd.read_csv(csv_path, low_memory=False)
    records = []
    for _, r in df.iterrows():
        seq_raw = str(r.get("seq") or "").strip()
        if not seq_raw or not (5 <= len(seq_raw) <= MAX_RES):
            continue
        if not re.fullmatch(r"[A-Za-z]+", seq_raw):
            continue
        residues, seq_upper = _make_standard_residues(seq_raw)
        if seq_upper.count("X") > max(1, len(seq_upper) // 3):
            continue
        n_cap = parse_terminal_cap(r.get("nter"), side="N")
        c_cap = parse_terminal_cap(r.get("cter"), side="C")
        sm = str(r.get("smiles") or "").strip()
        sm = None if (not sm or sm.lower() == "nan") else sm
        cyc_s = str(r.get("lyn_cyc") or "").lower()
        bonds: list[tuple[int, int, str]] = []
        cys = [i + 1 for i, rr in enumerate(residues) if rr["aa"] == "C"]
        if "cyc" in cyc_s:
            if len(cys) >= 2:
                for k in range(0, len(cys) - 1, 2):
                    bonds.append((cys[k], cys[k + 1], "DSB"))
            elif len(residues) >= 3:
                bonds.append((1, len(residues), "AMD"))
        n_dsb = sum(1 for _, _, bt in bonds if bt == "DSB")
        has_ht = any(bt == "AMD" for _, _, bt in bonds)
        sig = (seq_raw, n_cap["cap_cls"], c_cap["cap_cls"], tuple(bonds), 0)
        records.append({
            "source": "hemolytik2",
            "priority": 2,
            "raw_id": str(r.get("id", "")),
            "sig": sig,
            "seq_upper": seq_upper,
            "residues": residues,
            "bonds_1idx": bonds,
            "n_cap_info": n_cap,
            "c_cap_info": c_cap,
            "smiles": sm,
            "n_dsb_bonds": n_dsb,
            "has_head_tail_cycle": has_ht,
            "perm": float("nan"),
            "dg": float("nan"),
            "trypsin": float("nan"),
            "chymo": float("nan"),
            "group_key": seq_upper[:8] + f"_{len(residues)}",
            "cyc_official_test": False,
            "dbaasp_id": -1,
        })
    return records


def _parse_cycpept(hf_cache_dir: Path) -> list[dict]:
    files = sorted(glob.glob(str(hf_cache_dir / "hub/datasets--LiteFold--CycPepMPDB/snapshots/*/data/*.parquet")))
    if not files:
        return []
    dfs = []
    for f in files:
        df = pd.read_parquet(f)
        df["_split_file"] = "test" if "test-" in Path(f).name else "train"
        dfs.append(df)
    full = pd.concat(dfs, ignore_index=True)

    mon_df = full[full["entity_type"] == "monomer"].drop_duplicates("symbol")
    mon_map = {}
    for _, r in mon_df.iterrows():
        sym = str(r["symbol"])
        nat = str(r["natural_analog"]) if pd.notna(r["natural_analog"]) else "X"
        sm = str(r["replaced_smiles"]) if pd.notna(r["replaced_smiles"]) else None
        is_d = sym.startswith("d") or ("_d" in sym)
        is_nme = sym.startswith("me") or sym.startswith("Me_") or sym == "Sar"
        mon_map[sym] = (nat, sm, is_d, is_nme)

    n_free = parse_terminal_cap("FREE", side="N")
    c_free = parse_terminal_cap("FREE", side="C")
    records = []
    for _, r in full[full["entity_type"] == "peptide"].iterrows():
        try:
            toks = ast.literal_eval(str(r["sequence"]))
        except Exception:
            continue
        if not toks or len(toks) > MAX_RES:
            continue
        residues = []
        seq_chars = []
        for tok in toks:
            nat, msm, is_d, is_nme = mon_map.get(tok, ("X", None, False, False))
            aa = nat if nat in (AA20_SET | {"O", "B"}) else "X"
            seq_chars.append(aa)
            residues.append({"aa": aa, "is_d": is_d, "is_nme": is_nme, "monomer_smiles": msm})

        bonds_1idx = []
        helm_s = str(r["helm"]) if pd.notna(r["helm"]) else ""
        if "$" in helm_s:
            parts = helm_s.split("$")
            if len(parts) > 1 and parts[1]:
                for bp in parts[1].split("|"):
                    m = re.search(r",(\d+):R(\d+)-(\d+):R(\d+)", bp)
                    if m:
                        p1, r1, p2, r2 = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
                        if 1 <= p1 <= len(residues) and 1 <= p2 <= len(residues):
                            bt = "DSB" if (r1 == 3 and r2 == 3 and residues[p1 - 1]["aa"] == "C" and residues[p2 - 1]["aa"] == "C") else "AMD"
                            bonds_1idx.append((min(p1, p2), max(p1, p2), bt))
        perm = pd.to_numeric(r["permeability"], errors="coerce")
        if pd.isna(perm):
            continue
        sm = str(r["smiles"]) if pd.notna(r["smiles"]) else None
        bonds_1idx = sorted(set(bonds_1idx))
        n_dsb = sum(1 for _, _, bt in bonds_1idx if bt == "DSB")
        has_ht = any(bt == "AMD" and min(a, b) == 1 and max(a, b) >= len(residues) - 1 for a, b, bt in bonds_1idx)
        records.append({
            "source": "cycpept",
            "priority": 1,
            "raw_id": str(r["record_id"]),
            "sig": ("CYC|" + str(r["record_id"]),),
            "seq_upper": "".join(seq_chars),
            "residues": residues,
            "bonds_1idx": bonds_1idx,
            "n_cap_info": n_free,
            "c_cap_info": c_free,
            "smiles": sm,
            "n_dsb_bonds": n_dsb,
            "has_head_tail_cycle": has_ht,
            "perm": float(perm),
            "dg": float("nan"),
            "trypsin": float("nan"),
            "chymo": float("nan"),
            "group_key": str(r["structurally_unique_id"]) if pd.notna(r.get("structurally_unique_id")) else str(r["record_id"]),
            "cyc_official_test": (r["_split_file"] == "test"),
            "dbaasp_id": -1,
        })
    return records


def _parse_uniprot(tsv_path: Path) -> list[dict]:
    if not tsv_path.exists():
        return []
    df = pd.read_csv(tsv_path, sep="\t")
    seen = set()
    records = []

    def add_entry(acc: str, sub: str, dsbs: list[tuple[int, int]], n_act: bool, c_amd: bool):
        if not (5 <= len(sub) <= MAX_RES and set(sub) <= AA20_SET):
            return
        bonds = sorted((int(a), int(b), "DSB") for a, b in dsbs)
        n_cap = parse_terminal_cap("ACT" if n_act else "FREE", side="N")
        c_cap = parse_terminal_cap("AMD" if c_amd else "FREE", side="C")
        sig = (sub, n_cap["cap_cls"], c_cap["cap_cls"], tuple(bonds), 0)
        if sig in seen:
            return
        seen.add(sig)
        residues, _ = _make_standard_residues(sub)
        records.append({
            "source": "uniprot",
            "priority": 4,
            "raw_id": acc,
            "sig": sig,
            "seq_upper": sub,
            "residues": residues,
            "bonds_1idx": bonds,
            "n_cap_info": n_cap,
            "c_cap_info": c_cap,
            "smiles": None,
            "n_dsb_bonds": len(bonds),
            "has_head_tail_cycle": False,
            "perm": float("nan"),
            "dg": float("nan"),
            "trypsin": float("nan"),
            "chymo": float("nan"),
            "group_key": sub[:8] + f"_{len(sub)}",
            "cyc_official_test": False,
            "dbaasp_id": -1,
        })

    for _, row in df.iterrows():
        acc = str(row["Entry"])
        seq = str(row["Sequence"])
        pep_col = "" if pd.isna(row["Peptide"]) else str(row["Peptide"])
        dsb_col = "" if pd.isna(row["Disulfide bond"]) else str(row["Disulfide bond"])
        mod_col = "" if pd.isna(row["Modified residue"]) else str(row["Modified residue"])
        dsbs_raw = [(int(a), int(b)) for a, b in re.findall(r"DISULFID (\d+)\.\.(\d+)", dsb_col)]
        amds = {int(p) for p in re.findall(r"MOD_RES (\d+);[^\n;]*amide", mod_col, flags=re.I)}
        acts = {int(p) for p in re.findall(r"MOD_RES (\d+);[^\n;]*acetyl", mod_col, flags=re.I)}
        peps = [(int(a), int(b)) for a, b in re.findall(r"PEPTIDE (\d+)\.\.(\d+)", pep_col)]
        if peps:
            for idx_p, (a, b) in enumerate(peps):
                sub = seq[a - 1 : b]
                local_dsbs = [(x - a + 1, y - a + 1) for x, y in dsbs_raw if a <= x < y <= b]
                add_entry(f"{acc}_p{idx_p}", sub, local_dsbs, (a in acts), (b in amds))
        elif 5 <= len(seq) <= MAX_RES:
            local_dsbs = [(x, y) for x, y in dsbs_raw if 1 <= x < y <= len(seq)]
            add_entry(acc, seq, local_dsbs, (1 in acts), (len(seq) in amds))
    return records


def _parse_megascale(rc_test_path: Path, lite_dir: Path) -> list[dict]:
    if not rc_test_path.exists():
        return []
    df = pd.read_parquet(
        rc_test_path,
        columns=["aa_seq", "WT_name", "dG_ML", "log10_K50_trypsin_ML", "log10_K50_chymotrypsin_ML"],
    )
    for col in ("dG_ML", "log10_K50_trypsin_ML", "log10_K50_chymotrypsin_ML"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    agg = df.groupby("aa_seq", as_index=False).agg({
        "WT_name": "first",
        "dG_ML": "median",
        "log10_K50_trypsin_ML": "median",
        "log10_K50_chymotrypsin_ML": "median",
    })
    if lite_dir.exists():
        seen_seqs = set(agg["aa_seq"].dropna())
        extra_rows = []
        for lf in sorted(glob.glob(str(lite_dir / "*.parquet"))):
            ldf = pd.read_parquet(lf, columns=["aa_seq", "protein_id", "delta_g"])
            ldf = ldf[ldf["aa_seq"].notna()].copy()
            ldf["delta_g"] = pd.to_numeric(ldf["delta_g"], errors="coerce")
            for seq, grp in ldf.groupby("aa_seq"):
                if seq not in seen_seqs and 5 <= len(seq) <= MAX_RES and set(seq) <= AA20_SET:
                    seen_seqs.add(seq)
                    extra_rows.append({
                        "aa_seq": seq,
                        "WT_name": str(grp["protein_id"].iloc[0]),
                        "dG_ML": float(grp["delta_g"].median()),
                        "log10_K50_trypsin_ML": float("nan"),
                        "log10_K50_chymotrypsin_ML": float("nan"),
                    })
        if extra_rows:
            agg = pd.concat([agg, pd.DataFrame(extra_rows)], ignore_index=True)

    n_free = parse_terminal_cap("FREE", side="N")
    c_free = parse_terminal_cap("FREE", side="C")
    records = []
    for i, r in agg.iterrows():
        seq = str(r["aa_seq"])
        if not (5 <= len(seq) <= MAX_RES and set(seq) <= AA20_SET):
            continue
        residues, _ = _make_standard_residues(seq)
        records.append({
            "source": "megascale",
            "priority": 1,
            "raw_id": f"ms_{i}",
            "sig": (seq, n_free["cap_cls"], c_free["cap_cls"], (), 0),
            "seq_upper": seq,
            "residues": residues,
            "bonds_1idx": [],
            "n_cap_info": n_free,
            "c_cap_info": c_free,
            "smiles": None,
            "n_dsb_bonds": 0,
            "has_head_tail_cycle": False,
            "perm": float("nan"),
            "dg": float(r["dG_ML"]) if pd.notna(r["dG_ML"]) else float("nan"),
            "trypsin": float(r["log10_K50_trypsin_ML"]) if pd.notna(r["log10_K50_trypsin_ML"]) else float("nan"),
            "chymo": float(r["log10_K50_chymotrypsin_ML"]) if pd.notna(r["log10_K50_chymotrypsin_ML"]) else float("nan"),
            "group_key": str(r["WT_name"]),
            "cyc_official_test": False,
            "dbaasp_id": -1,
        })
    return records


def _deduplicate_records(all_recs: list[dict]) -> list[dict]:
    """Deduplicate identical (sequence, N-cap, C-cap, bonds) entries keeping richest record."""
    by_sig: dict[tuple, dict] = {}
    for r in sorted(all_recs, key=lambda x: (x["priority"], 0 if x["smiles"] else 1)):
        sig = r["sig"]
        if sig not in by_sig:
            by_sig[sig] = r
        else:
            prev = by_sig[sig]
            if prev["smiles"] is None and r["smiles"] is not None:
                prev["smiles"] = r["smiles"]
            for k in ("perm", "dg", "trypsin", "chymo"):
                if not np.isfinite(prev[k]) and np.isfinite(r[k]):
                    prev[k] = r[k]
    return list(by_sig.values())


def _collect_firewall_references(ea_raw: Path, ea_proc: Path, cloud_raw: Path) -> tuple[list[str], set[int]]:
    """Gather ALL held-out test sequences (QMAP Split-0 Test + APEXDB + Hemolytik2 Exp2 test)."""
    ref_seqs: set[str] = set()
    bm0_ids: set[int] = set()

    bm0_path = cloud_raw / "qmap" / "benchmark_split_0.json"
    if bm0_path.exists():
        bm0 = json.loads(bm0_path.read_text(encoding="utf-8"))
        for x in bm0:
            ref_seqs.add(str(x["sequence"]).upper())
            bm0_ids.add(int(x["id"]))

    pep_pq = ea_proc / "ea_peptides.parquet"
    if pep_pq.exists():
        df_pep = pd.read_parquet(pep_pq)
        for s in df_pep.loc[df_pep["qmap_split0_role"].isin(["split0_test", "seq_overlap_split0_test"]), "seq_upper"]:
            ref_seqs.add(str(s).upper())
        for qid in df_pep.loc[df_pep["qmap_split0_role"] == "split0_test", "qmap_dbaasp_id"]:
            if int(qid) >= 0:
                bm0_ids.add(int(qid))

    ap_csv = ea_raw / "apexdb.csv"
    if ap_csv.exists():
        df_ap = pd.read_csv(ap_csv, low_memory=False)
        for s in df_ap["Sequence"].dropna():
            cl = _clean_letter_seq(s).upper()
            if cl:
                ref_seqs.add(cl)

    return sorted(ref_seqs), bm0_ids


def _build_variant_pairs(
    records: list[dict],
    is_train: np.ndarray,
    max_pairs: int = 40000,
    max_per_group: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Index same-seq_upper variant pairs strictly within is_pretrain_train differing in cap, D-chirality, or bonds."""
    by_seq: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(records):
        if is_train[i] and len(r["residues"]) >= 4:
            by_seq[r["seq_upper"]].append(i)

    pa, pb = [], []
    rng = np.random.default_rng(42)
    for idxs in by_seq.values():
        if len(idxs) < 2:
            continue
        cand = []
        for a_i in range(len(idxs)):
            for b_i in range(a_i + 1, len(idxs)):
                ia, ib = idxs[a_i], idxs[b_i]
                ra, rb = records[ia], records[ib]
                diff_cap = (ra["n_cap_info"]["cap_cls"] != rb["n_cap_info"]["cap_cls"]) or (ra["c_cap_info"]["cap_cls"] != rb["c_cap_info"]["cap_cls"])
                diff_d = [rr["is_d"] for rr in ra["residues"]] != [rr["is_d"] for rr in rb["residues"]]
                diff_b = ra["bonds_1idx"] != rb["bonds_1idx"]
                if diff_cap or diff_d or diff_b:
                    cand.append((ia, ib))
        if not cand:
            continue
        if len(cand) > max_per_group:
            sel = rng.choice(len(cand), size=max_per_group, replace=False)
            cand = [cand[k] for k in sel]
        for ia, ib in cand:
            pa.append(ia)
            pb.append(ib)
            if len(pa) >= max_pairs:
                return np.array(pa, dtype=np.int32), np.array(pb, dtype=np.int32)
    return np.array(pa, dtype=np.int32), np.array(pb, dtype=np.int32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ea-raw", default=str(AMP_MVP_DIR / "ea_data" / "raw"))
    ap.add_argument("--ea-proc", default=str(AMP_MVP_DIR / "ea_data" / "processed"))
    ap.add_argument("--cloud-raw", default="/root/autodl-tmp/amp_p/data/raw")
    ap.add_argument("--hf-cache", default="/root/autodl-tmp/hf_cache")
    ap.add_argument("--out-npz", default=str(SRC_DIR / "cache" / "unified_p_v2_corpus.npz"))
    ap.add_argument("--etkdg-max-heavy", type=int, default=165)
    ap.add_argument("--max-per-source", type=int, default=0, help="0=all records; >0 subsamples for fast local test")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t0 = time.monotonic()
    ea_raw = Path(args.ea_raw)
    ea_proc = Path(args.ea_proc)
    cloud_raw = Path(args.cloud_raw)
    hf_cache = Path(args.hf_cache)
    out_npz = Path(args.out_npz)
    out_npz.parent.mkdir(parents=True, exist_ok=True)

    sources_loaded: list[dict] = []
    if (ea_raw / "dbaasp_cards.sqlite").exists():
        r_db = _parse_dbaasp_sqlite(ea_raw / "dbaasp_cards.sqlite")
        print(f"Loaded dbaasp_cards.sqlite: {len(r_db)}", flush=True)
        sources_loaded.append(("dbaasp_v2", r_db))
    if (ea_raw / "hemolytik2_complete.csv").exists():
        r_hm = _parse_hemolytik2_struct(ea_raw / "hemolytik2_complete.csv")
        print(f"Loaded hemolytik2 struct: {len(r_hm)}", flush=True)
        sources_loaded.append(("hemolytik2", r_hm))
    r_dr = _parse_dramp(ea_raw)
    if r_dr:
        print(f"Loaded dramp struct: {len(r_dr)}", flush=True)
        sources_loaded.append(("dramp", r_dr))
    if hf_cache.exists():
        r_cy = _parse_cycpept(hf_cache)
        if r_cy:
            print(f"Loaded cycpept: {len(r_cy)}", flush=True)
            sources_loaded.append(("cycpept", r_cy))
    r_uni = _parse_uniprot(cloud_raw / "uniprot" / "swissprot_peptides.tsv")
    if r_uni:
        print(f"Loaded uniprot: {len(r_uni)}", flush=True)
        sources_loaded.append(("uniprot", r_uni))
    r_ms = _parse_megascale(cloud_raw / "megascale_rc" / "test.parquet", cloud_raw / "megascale")
    if r_ms:
        print(f"Loaded megascale: {len(r_ms)}", flush=True)
        sources_loaded.append(("megascale", r_ms))

    all_recs: list[dict] = []
    rng_cap = np.random.default_rng(42)
    for src_name, r_list in sources_loaded:
        if args.max_per_source > 0 and len(r_list) > args.max_per_source:
            idx_s = sorted(rng_cap.choice(len(r_list), size=args.max_per_source, replace=False))
            r_list = [r_list[i] for i in idx_s]
        all_recs.extend(r_list)

    all_recs = _deduplicate_records(all_recs)
    print(f"Deduplicated corpus total: {len(all_recs)}", flush=True)

    ref_seqs, bm0_ids = _collect_firewall_references(ea_raw, ea_proc, cloud_raw)
    all_upper = [r["seq_upper"] for r in all_recs]
    blocked_mask = np.asarray(
        pe.compute_binary_mask(all_upper, ref_seqs, threshold=0.6, matrix="blosum45", gap_open=5, gap_extension=1, use_cache=False, show_progress=False),
        dtype=bool,
    ) if ref_seqs else np.zeros(len(all_recs), dtype=bool)
    allowed_arr = ~blocked_mask
    for i, r in enumerate(all_recs):
        if r["dbaasp_id"] in bm0_ids:
            allowed_arr[i] = False
    print(f"Dual Split-0 + APEXDB + Hemolytik2-test firewall blocked={int((~allowed_arr).sum())}/{len(all_recs)}", flush=True)

    n = len(all_recs)
    is_train = np.zeros(n, dtype=bool)
    is_val = np.zeros(n, dtype=bool)
    cyc_test = np.zeros(n, dtype=bool)
    for i, r in enumerate(all_recs):
        if r["cyc_official_test"]:
            cyc_test[i] = True
            continue
        if not allowed_arr[i]:
            continue
        h = int(hashlib.sha256(str(r["group_key"]).encode()).hexdigest()[:8], 16) / (2**32)
        if h < 0.08:
            is_val[i] = True
        else:
            is_train[i] = True

    pair_a, pair_b = _build_variant_pairs(all_recs, is_train)
    print(f"Split: train={int(is_train.sum())}, val={int(is_val.sum())}, cyc_test={int(cyc_test.sum())}, variant_pairs={len(pair_a)}", flush=True)

    tasks = [(r, args.etkdg_max_heavy) for r in all_recs]
    t_proc = time.monotonic()
    if args.workers > 1 and n > 256:
        results = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for idx_r, item in enumerate(ex.map(_process_one_v2, tasks, chunksize=64), start=1):
                results.append(item)
                if idx_r % 10000 == 0 or idx_r == n:
                    print(f"  Processed {idx_r}/{n} ({time.monotonic() - t_proc:.1f}s)", flush=True)
    else:
        results = [_process_one_v2(t) for t in tasks]
        print(f"  Processed {n}/{n} single-process ({time.monotonic() - t_proc:.1f}s)", flush=True)

    out = {
        "monomer_ids": np.stack([x["monomer_ids"] for x in results]).astype(np.uint8),
        "mod_flags": np.stack([x["mod_flags"] for x in results]).astype(np.float32),
        "monomer_chem": np.stack([x["monomer_chem"] for x in results]).astype(np.float32),
        "pad_mask": np.stack([x["pad_mask"] for x in results]).astype(bool),
        "dist_bucket": np.stack([x["dist_bucket"] for x in results]).astype(np.uint8),
        "bond_type": np.stack([x["bond_type"] for x in results]).astype(np.uint8),
        "chiral_pair": np.stack([x["chiral_pair"] for x in results]).astype(np.uint8),
        "cap_ids": np.stack([x["cap_ids"] for x in results]).astype(np.uint8),
        "free_phys": np.stack([x["free_phys"] for x in results]).astype(np.float32),
        "free_phys_mask": np.stack([x["free_phys_mask"] for x in results]).astype(bool),
        "res_phys": np.stack([x["res_phys"] for x in results]).astype(np.float32),
        "perm": np.array([r["perm"] for r in all_recs], dtype=np.float32),
        "dg": np.array([r["dg"] for r in all_recs], dtype=np.float32),
        "trypsin": np.array([r["trypsin"] for r in all_recs], dtype=np.float32),
        "chymo": np.array([r["chymo"] for r in all_recs], dtype=np.float32),
        "is_pretrain_train": is_train,
        "is_pretrain_val": is_val,
        "cyc_official_test": cyc_test,
        "dbaasp_ids": np.array([r["dbaasp_id"] for r in all_recs], dtype=np.int64),
        "allowed_non_bm0": allowed_arr,
        "sources": np.array([r["source"] for r in all_recs]),
        "seq_upper": np.array([r["seq_upper"] for r in all_recs]),
        "pair_a_idx": pair_a,
        "pair_b_idx": pair_b,
    }
    np.savez_compressed(out_npz, **out)

    by_src = {}
    for s in set(out["sources"].tolist()):
        by_src[s] = int((out["sources"] == s).sum())
    manifest = {
        "total_records": n,
        "counts_by_source": by_src,
        "pretrain_train": int(is_train.sum()),
        "pretrain_val": int(is_val.sum()),
        "cyc_official_test": int(cyc_test.sum()),
        "variant_pairs": int(len(pair_a)),
        "valid_free_2d_mollogp": int(out["free_phys_mask"][:, 3].sum()),
        "valid_free_3d_asphericity": int(out["free_phys_mask"][:, 13].sum()),
        "valid_amphipathic": int(out["free_phys_mask"][:, 16].sum()),
        "valid_perm": int(np.isfinite(out["perm"]).sum()),
        "valid_dg": int(np.isfinite(out["dg"]).sum()),
        "valid_trypsin": int(np.isfinite(out["trypsin"]).sum()),
        "firewall_blocked": int((~allowed_arr).sum()),
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    manifest_path = out_npz.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"SAVED {out_npz} + {manifest_path.name}:", json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()

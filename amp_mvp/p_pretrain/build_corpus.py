"""Build leak-free unified P pretraining & downstream evaluation corpus on the remote GPU server."""
from __future__ import annotations

import ast
import glob
import hashlib
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

from qmap import DBAASPDataset, QMAPBenchmark  # noqa: E402
import qmap._pwiden_engine as pe  # noqa: E402
from schema_and_chem import (  # noqa: E402
    CANONICAL_AA,
    compute_free_physics_targets,
    encode_building_blocks,
)

AA20_SET = set(CANONICAL_AA)
MAX_LEN = 100


def _seq_to_helm_mol(
    residues: list[dict],
    bonds_1idx: list[tuple[int, int, str]],
) -> Chem.Mol | None:
    """Fast C++ RDKit HELM -> Mol conversion (skips SMILES serialization roundtrip)."""
    if not residues or len(residues) > 80:
        return None
    parts = []
    if residues[0].get("nterm_act", False):
        parts.append("[ac]")
    offset = 1 if residues[0].get("nterm_act", False) else 0
    for r in residues:
        aa = (r.get("aa") or "").upper()
        if aa not in AA20_SET or r.get("is_nme", False):
            return None
        if r.get("is_d", False) and aa != "G":
            parts.append(f"[d{aa}]")
        else:
            parts.append(aa)
    if residues[-1].get("cterm_amd", False):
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


def _process_one(rec: dict) -> dict:
    tensors = encode_building_blocks(rec["residues"], rec["bonds_1idx"], max_len=MAX_LEN)
    sm = rec.get("smiles")
    mol = None if sm else _seq_to_helm_mol(rec["residues"], rec["bonds_1idx"])
    vals, pmask = compute_free_physics_targets(
        rec["seq_upper"],
        sm,
        has_nterm_act=rec["has_nterm_act"],
        has_cterm_amd=rec["has_cterm_amd"],
        n_dsb_bonds=rec["n_dsb_bonds"],
        has_head_tail_cycle=rec["has_head_tail_cycle"],
        compute_3d=(len(rec["residues"]) <= 11),
        mol=mol,
    )
    return {
        "monomer_ids": tensors["monomer_ids"].astype(np.uint8),
        "mod_flags": tensors["mod_flags"].astype(np.float32),
        "monomer_chem": tensors["monomer_chem"].astype(np.float32),
        "pad_mask": tensors["pad_mask"].astype(bool),
        "dist_bucket": tensors["dist_bucket"].astype(np.uint8),
        "bond_type": tensors["bond_type"].astype(np.uint8),
        "chiral_pair": tensors["chiral_pair"].astype(np.uint8),
        "free_phys": vals.astype(np.float32),
        "free_phys_mask": pmask.astype(bool),
    }


def _parse_cycpept(hf_cache_dir: Path) -> list[dict]:
    files = sorted(glob.glob(str(hf_cache_dir / "hub/datasets--LiteFold--CycPepMPDB/snapshots/*/data/*.parquet")))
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

    pep_df = full[full["entity_type"] == "peptide"]
    records = []
    for _, r in pep_df.iterrows():
        try:
            toks = ast.literal_eval(str(r["sequence"]))
        except Exception:
            continue
        if not toks or len(toks) > MAX_LEN - 1:
            continue
        residues = []
        seq_chars = []
        for tok in toks:
            nat, msm, is_d, is_nme = mon_map.get(tok, ("X", None, False, False))
            aa = nat if nat in (AA20_SET | {"O", "B"}) else "X"
            seq_chars.append(aa)
            residues.append({
                "aa": aa,
                "is_d": is_d,
                "is_nme": is_nme,
                "monomer_smiles": msm,
                "nterm_act": False,
                "cterm_amd": False,
            })

        bonds_1idx = []
        helm_s = str(r["helm"]) if pd.notna(r["helm"]) else ""
        if "$" in helm_s:
            parts = helm_s.split("$")
            if len(parts) > 1 and parts[1]:
                for bp in parts[1].split("|"):
                    m = re.search(r",(\d+):R(\d+)-(\d+):R(\d+)", bp)
                    if m:
                        p1, r1, p2, r2 = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
                        btype = "DSB" if (r1 == 3 and r2 == 3 and residues[p1 - 1]["aa"] == "C" and residues[p2 - 1]["aa"] == "C") else "AMD"
                        bonds_1idx.append((p1, p2, btype))

        perm = pd.to_numeric(r["permeability"], errors="coerce")
        if pd.isna(perm):
            continue
        sm = str(r["smiles"]) if pd.notna(r["smiles"]) else None
        n_dsb = sum(1 for _, _, bt in bonds_1idx if bt == "DSB")
        has_ht = any(bt == "AMD" and min(a, b) == 1 and max(a, b) >= len(residues) - 1 for a, b, bt in bonds_1idx)
        records.append({
            "source": "cycpept",
            "raw_id": str(r["record_id"]),
            "seq_upper": "".join(seq_chars),
            "residues": residues,
            "bonds_1idx": bonds_1idx,
            "smiles": sm,
            "has_nterm_act": False,
            "has_cterm_amd": False,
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
    df = pd.read_csv(tsv_path, sep="\t")
    seen = set()
    records = []

    def add_entry(acc: str, sub: str, dsbs: list[tuple[int, int]], n_act: bool, c_amd: bool):
        if not (5 <= len(sub) <= 80 and set(sub) <= AA20_SET):
            return
        bonds = sorted((int(a), int(b), "DSB") for a, b in dsbs)
        sig = (sub, n_act, c_amd, tuple(bonds))
        if sig in seen:
            return
        seen.add(sig)
        residues = [
            {
                "aa": aa,
                "is_d": False,
                "is_nme": False,
                "monomer_smiles": None,
                "nterm_act": (i == 0 and n_act),
                "cterm_amd": (i == len(sub) - 1 and c_amd),
            }
            for i, aa in enumerate(sub)
        ]
        records.append({
            "source": "uniprot",
            "raw_id": acc,
            "seq_upper": sub,
            "residues": residues,
            "bonds_1idx": bonds,
            "smiles": None,
            "has_nterm_act": n_act,
            "has_cterm_amd": c_amd,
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
        elif 5 <= len(seq) <= 80:
            local_dsbs = [(x, y) for x, y in dsbs_raw if 1 <= x < y <= len(seq)]
            add_entry(acc, seq, local_dsbs, (1 in acts), (len(seq) in amds))
    return records


def _parse_megascale(rc_test_path: Path, lite_dir: Path) -> list[dict]:
    df = pd.read_parquet(
        rc_test_path,
        columns=["aa_seq", "WT_name", "dG_ML", "log10_K50_trypsin_ML", "log10_K50_chymotrypsin_ML"],
    )
    for col in ("dG_ML", "log10_K50_trypsin_ML", "log10_K50_chymotrypsin_ML"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    agg = (
        df.groupby("aa_seq", as_index=False)
        .agg({
            "WT_name": "first",
            "dG_ML": "median",
            "log10_K50_trypsin_ML": "median",
            "log10_K50_chymotrypsin_ML": "median",
        })
    )
    # Also include LiteFold external_delta_g sequences not already in rc_test
    lite_files = sorted(glob.glob(str(lite_dir / "*.parquet")))
    extra_rows = []
    seen_seqs = set(agg["aa_seq"].dropna())
    for lf in lite_files:
        ldf = pd.read_parquet(lf, columns=["aa_seq", "protein_id", "delta_g"])
        ldf = ldf[ldf["aa_seq"].notna()].copy()
        ldf["delta_g"] = pd.to_numeric(ldf["delta_g"], errors="coerce")
        for seq, grp in ldf.groupby("aa_seq"):
            if seq not in seen_seqs and 5 <= len(seq) <= 95 and set(seq) <= AA20_SET:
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

    records = []
    for i, r in agg.iterrows():
        seq = str(r["aa_seq"])
        if not (5 <= len(seq) <= MAX_LEN - 1 and set(seq) <= AA20_SET):
            continue
        residues = [
            {"aa": aa, "is_d": False, "is_nme": False, "monomer_smiles": None, "nterm_act": False, "cterm_amd": False}
            for aa in seq
        ]
        records.append({
            "source": "megascale",
            "raw_id": f"ms_{i}",
            "seq_upper": seq,
            "residues": residues,
            "bonds_1idx": [],
            "smiles": None,
            "has_nterm_act": False,
            "has_cterm_amd": False,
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


def _parse_dbaasp(qmap_dir: Path) -> tuple[list[dict], list[str], set[int]]:
    raw = json.loads((qmap_dir / "dbaasp.json").read_text(encoding="utf-8"))
    bm0 = json.loads((qmap_dir / "benchmark_split_0.json").read_text(encoding="utf-8"))
    bm0_seqs = [x["sequence"] for x in bm0]
    bm0_ids = {int(x["id"]) for x in bm0}

    records = []
    for x in raw:
        seq = x["sequence"]
        if not seq or len(seq) > MAX_LEN - 1:
            continue
        n_act = x["nterminal"] == "ACT"
        c_amd = x["cterminal"] == "AMD"
        residues = []
        for idx_c, ch in enumerate(seq):
            aa = ch.upper()
            if aa not in (AA20_SET | {"O", "B"}):
                aa = "X"
            residues.append({
                "aa": aa,
                "is_d": ch.islower(),
                "is_nme": False,
                "monomer_smiles": None,
                "nterm_act": (idx_c == 0 and n_act),
                "cterm_amd": (idx_c == len(seq) - 1 and c_amd),
            })
        bonds = [(int(b[0]), int(b[1]), str(b[2])) for b in (x.get("bonds") or [])]
        n_dsb = sum(1 for _, _, bt in bonds if bt == "DSB")
        has_ht = any(bt == "AMD" and min(a, b) <= 1 and max(a, b) >= len(seq) for a, b, bt in bonds)
        sm = x["smiles"][0] if x.get("smiles") else None
        records.append({
            "source": "dbaasp",
            "raw_id": str(x["id"]),
            "seq_upper": seq.upper(),
            "residues": residues,
            "bonds_1idx": bonds,
            "smiles": sm,
            "has_nterm_act": n_act,
            "has_cterm_amd": c_amd,
            "n_dsb_bonds": n_dsb,
            "has_head_tail_cycle": has_ht,
            "perm": float("nan"),
            "dg": float("nan"),
            "trypsin": float("nan"),
            "chymo": float("nan"),
            "group_key": seq.upper()[:8] + f"_{len(seq)}",
            "cyc_official_test": False,
            "dbaasp_id": int(x["id"]),
        })
    return records, bm0_seqs, bm0_ids


def main() -> None:
    t0 = time.monotonic()
    base = Path("/root/autodl-tmp/amp_p")
    hf_cache = Path("/root/autodl-tmp/hf_cache")
    raw_dir = base / "data" / "raw"
    cache_dir = base / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    cyc_recs = _parse_cycpept(hf_cache)
    uni_recs = _parse_uniprot(raw_dir / "uniprot" / "swissprot_peptides.tsv")
    ms_recs = _parse_megascale(raw_dir / "megascale_rc" / "test.parquet", raw_dir / "megascale")
    db_recs, bm0_seqs, bm0_ids = _parse_dbaasp(raw_dir / "qmap")
    all_recs = cyc_recs + uni_recs + ms_recs + db_recs
    print(
        f"Parsed counts: cycpept={len(cyc_recs)}, uniprot={len(uni_recs)}, megascale={len(ms_recs)}, dbaasp={len(db_recs)}, total={len(all_recs)}",
        flush=True,
    )

    # Anti-leakage homology firewall against QMAP benchmark_split_0 (threshold=0.60, blosum45)
    all_upper = [r["seq_upper"] for r in all_recs]
    bm0_upper = [s.upper() for s in bm0_seqs]
    t_mask0 = time.monotonic()
    blocked_mask = np.asarray(
        pe.compute_binary_mask(all_upper, bm0_upper, threshold=0.6, matrix="blosum45", gap_open=5, gap_extension=1, use_cache=False, show_progress=False),
        dtype=bool,
    )
    allowed_non_bm0 = ~blocked_mask
    for i, r in enumerate(all_recs):
        if r["dbaasp_id"] in bm0_ids:
            allowed_non_bm0[i] = False
    print(f"QMAP Split-0 homology firewall done in {time.monotonic() - t_mask0:.1f}s; blocked={int((~allowed_non_bm0).sum())}/{len(all_recs)}", flush=True)

    # Assign train/val/test flags cleanly
    n = len(all_recs)
    is_pretrain_train = np.zeros(n, dtype=bool)
    is_pretrain_val = np.zeros(n, dtype=bool)
    cyc_official_test = np.zeros(n, dtype=bool)
    dbaasp_ids = np.full(n, -1, dtype=np.int64)
    allowed_arr = np.asarray(allowed_non_bm0, dtype=bool)

    for i, r in enumerate(all_recs):
        dbaasp_ids[i] = r["dbaasp_id"]
        if r["cyc_official_test"]:
            cyc_official_test[i] = True
            continue
        if not allowed_arr[i]:
            continue
        # Deterministic group hash for 92% train / 8% val inside pretraining
        h = int(hashlib.sha256(f"{r['source']}|{r['group_key']}".encode()).hexdigest()[:8], 16) / (2**32)
        if h < 0.08:
            is_pretrain_val[i] = True
        else:
            is_pretrain_train[i] = True

    print(
        f"Split counts: pretrain_train={int(is_pretrain_train.sum())}, pretrain_val={int(is_pretrain_val.sum())}, cyc_test={int(cyc_official_test.sum())}",
        flush=True,
    )

    # Parallel tensor + RDKit 2D/3D target computation
    t_proc = time.monotonic()
    n_workers = 16
    results = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for idx_r, item in enumerate(ex.map(_process_one, all_recs, chunksize=64), start=1):
            results.append(item)
            if idx_r % 15000 == 0 or idx_r == n:
                print(f"  Processed {idx_r}/{n} records ({time.monotonic() - t_proc:.1f}s)", flush=True)
    print(f"Processed all {n} records (building blocks + RDKit 2D/3D) with {n_workers} workers in {time.monotonic() - t_proc:.1f}s", flush=True)

    # Stack contiguous arrays (use uint8 for discrete ids/edge buckets to save disk & RAM)
    out = {
        "monomer_ids": np.stack([x["monomer_ids"] for x in results]).astype(np.uint8),
        "mod_flags": np.stack([x["mod_flags"] for x in results]).astype(np.float32),
        "monomer_chem": np.stack([x["monomer_chem"] for x in results]).astype(np.float32),
        "pad_mask": np.stack([x["pad_mask"] for x in results]).astype(bool),
        "dist_bucket": np.stack([x["dist_bucket"] for x in results]).astype(np.uint8),
        "bond_type": np.stack([x["bond_type"] for x in results]).astype(np.uint8),
        "chiral_pair": np.stack([x["chiral_pair"] for x in results]).astype(np.uint8),
        "free_phys": np.stack([x["free_phys"] for x in results]).astype(np.float32),
        "free_phys_mask": np.stack([x["free_phys_mask"] for x in results]).astype(bool),
        "perm": np.array([r["perm"] for r in all_recs], dtype=np.float32),
        "dg": np.array([r["dg"] for r in all_recs], dtype=np.float32),
        "trypsin": np.array([r["trypsin"] for r in all_recs], dtype=np.float32),
        "chymo": np.array([r["chymo"] for r in all_recs], dtype=np.float32),
        "is_pretrain_train": is_pretrain_train,
        "is_pretrain_val": is_pretrain_val,
        "cyc_official_test": cyc_official_test,
        "dbaasp_ids": dbaasp_ids,
        "allowed_non_bm0": allowed_arr,
        "sources": np.array([r["source"] for r in all_recs]),
    }

    npz_path = cache_dir / "unified_p_corpus.npz"
    np.savez_compressed(npz_path, **out)

    manifest = {
        "total_records": n,
        "counts_by_source": {
            s: int(sum(1 for r in all_recs if r["source"] == s))
            for s in ["cycpept", "uniprot", "megascale", "dbaasp"]
        },
        "pretrain_train": int(is_pretrain_train.sum()),
        "pretrain_val": int(is_pretrain_val.sum()),
        "cyc_official_test": int(cyc_official_test.sum()),
        "valid_free_2d_mollogp": int(out["free_phys_mask"][:, 3].sum()),
        "valid_free_3d_asphericity": int(out["free_phys_mask"][:, 13].sum()),
        "valid_perm": int(np.isfinite(out["perm"]).sum()),
        "valid_dg": int(np.isfinite(out["dg"]).sum()),
        "valid_trypsin": int(np.isfinite(out["trypsin"]).sum()),
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    (cache_dir / "corpus_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("MANIFEST:", json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()

"""Standardize DBAASP v3 cards, Hemolytik 2.0, APEXDB, and DRAMP into unified P-S(P,E)-T-E-A -> Y parquet tables."""
from __future__ import annotations

import csv
import json
import math
import re
import sqlite3
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog("rdApp.*")

EA_DIR = Path(__file__).resolve().parent
RAW_DIR = EA_DIR / "raw"
OUT_DIR = EA_DIR / "processed"
QMAP_NPZ = EA_DIR.parent / "cache" / "qmap_amp_features.npz"

# Monoisotopic / average residue masses (Da) for fallback MW calculation
AA_AVG_MASS = {
    "A": 71.0788, "C": 103.1388, "D": 115.0886, "E": 129.1155, "F": 147.1766,
    "G": 57.0519, "H": 137.1411, "I": 113.1594, "K": 128.1741, "L": 113.1594,
    "M": 131.1926, "N": 114.1038, "P": 97.1167, "Q": 128.1307, "R": 156.1875,
    "S": 87.0782, "T": 101.1051, "V": 99.1326, "W": 186.2132, "Y": 163.1760,
    "O": 114.1472, "B": 100.1200, "X": 115.0,
}
POS_PKA = {"K": 10.5, "R": 12.5, "H": 6.0, "O": 10.8, "B": 10.4}
NEG_PKA = {"D": 3.9, "E": 4.3, "C": 8.3, "Y": 10.1}

_MW_CACHE: dict[str, float] = {}


def estimate_mw(seq_upper: str, smiles: str | None = None, n_act: bool = False, c_amd: bool = False, n_dsb: int = 0) -> float:
    ck = f"{seq_upper}|{smiles or ''}|{int(n_act)}|{int(c_amd)}|{n_dsb}"
    if ck in _MW_CACHE:
        return _MW_CACHE[ck]
    if smiles:
        m = Chem.MolFromSmiles(smiles)
        if m is not None:
            mw = float(Descriptors.MolWt(m))
            _MW_CACHE[ck] = mw
            return mw
    mass = 18.01528 + sum(AA_AVG_MASS.get(ch, 115.0) for ch in seq_upper)
    if n_act:
        mass += 42.0367
    if c_amd:
        mass -= 0.9840
    mass -= 2.01588 * n_dsb
    mass = max(100.0, float(mass))
    _MW_CACHE[ck] = mass
    return mass


def net_charge_at_ph(seq_upper: str, ph: float, n_act: bool = False, c_amd: bool = False, n_dsb: int = 0, cyc_ht: bool = False) -> float:
    q = 0.0
    if not n_act and not cyc_ht:
        q += 1.0 / (1.0 + 10.0 ** (ph - 8.0))
    if not c_amd and not cyc_ht:
        q -= 1.0 / (1.0 + 10.0 ** (3.1 - ph))
    for aa, pka in POS_PKA.items():
        cnt = seq_upper.count(aa)
        if cnt:
            q += cnt / (1.0 + 10.0 ** (ph - pka))
    cys_free = max(0, seq_upper.count("C") - 2 * n_dsb)
    for aa, pka in NEG_PKA.items():
        cnt = cys_free if aa == "C" else seq_upper.count(aa)
        if cnt:
            q -= cnt / (1.0 + 10.0 ** (pka - ph))
    return float(q)


def parse_conc_text(raw: str | None) -> tuple[float, str]:
    """Parse concentration expressions like '0.5±0.2', '1-4', '>128', '<0.5', '~12.5'."""
    if raw is None:
        return float("nan"), "="
    s = str(raw).strip().replace(",", ".")
    if not s or s in ("-", "NA", "na", "None", "null"):
        return float("nan"), "="

    censor = "="
    if any(ch in s for ch in (">", "≥", "≧")):
        censor = ">"
    elif any(ch in s for ch in ("<", "≤", "≦")):
        censor = "<"

    # Strip uncertainty after ± or +/-
    s_main = re.split(r"±|\+/-", s)[0]
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", s_main)]
    if not nums:
        return float("nan"), censor
    # Handle range like "1-4" or "1.5 - 3.0"
    if ("-" in s_main or "to" in s_main.lower()) and len(nums) >= 2 and nums[0] > 0 and nums[1] > 0 and "e-" not in s_main.lower():
        val = math.sqrt(nums[0] * nums[1])
    else:
        val = nums[0]
    if val <= 0 or not math.isfinite(val):
        return float("nan"), censor
    return float(val), censor


def convert_to_uM(val: float, unit_raw: str | None, mw: float) -> float:
    if not math.isfinite(val) or val <= 0:
        return float("nan")
    u = (unit_raw or "").strip().lower().replace("μ", "µ").replace("u", "µ")
    if "µm" in u or "um" in u or "microm" in u:
        return float(val)
    if "mm" in u and "ml" not in u:
        return float(val * 1000.0)
    if "nm" in u:
        return float(val / 1000.0)
    if "µg/ml" in u or "ug/ml" in u or "mg/l" in u:
        return float(val * 1000.0 / max(mw, 100.0))
    if "mg/ml" in u or "g/l" in u:
        return float(val * 1_000_000.0 / max(mw, 100.0))
    return float("nan")


def classify_target(name_raw: str, domain_hint: str = "") -> tuple[str, str, str, int]:
    """Return (target_domain, target_name_norm, target_class, has_outer_lps)."""
    s = (name_raw or "").strip()
    sl = s.lower()

    if domain_hint == "erythrocyte" or any(k in sl for k in ("erythrocyte", "rbc", "red blood")):
        if "human" in sl:
            return "erythrocyte", "Human erythrocytes", "rbc_human", 0
        if "horse" in sl or "equine" in sl:
            return "erythrocyte", "Horse erythrocytes", "rbc_nonhuman_mammal", 0
        if "sheep" in sl or "ovine" in sl:
            return "erythrocyte", "Sheep erythrocytes", "rbc_nonhuman_mammal", 0
        if "rabbit" in sl:
            return "erythrocyte", "Rabbit erythrocytes", "rbc_nonhuman_mammal", 0
        if "mouse" in sl or "murine" in sl:
            return "erythrocyte", "Mouse erythrocytes", "rbc_nonhuman_mammal", 0
        if "rat" in sl:
            return "erythrocyte", "Rat erythrocytes", "rbc_nonhuman_mammal", 0
        if "pig" in sl or "porcine" in sl or "goat" in sl or "bovine" in sl or "cow" in sl or "dog" in sl or "monkey" in sl or "guinea" in sl:
            return "erythrocyte", s, "rbc_nonhuman_mammal", 0
        if "fish" in sl or "tilapia" in sl or "chicken" in sl or "avian" in sl:
            return "erythrocyte", s, "rbc_nonmammal", 0
        return "erythrocyte", s or "Unknown erythrocytes", "rbc_other", 0

    if domain_hint == "hemo_other_cell" or any(k in sl for k in ("zebrafish", "vero", "hek", "hacat", "hela", "fibroblast", "macrophage", "pbmc", "jurkat", "bhk", "mcf", "ht-", "caco", "dendritic", "microglial", "ovary", "cell")):
        return "mammalian_cell", s or "Other eukaryotic cell", "eukaryotic_cell", 0

    # Bacterial / fungal target species normalization
    if "escherichia coli" in sl or sl.startswith("e. coli"):
        return "bacteria", "Escherichia coli", "gram_neg", 1
    if "staphylococcus aureus" in sl or sl.startswith("s. aureus"):
        return "bacteria", "Staphylococcus aureus", "gram_pos", 0
    if "pseudomonas aeruginosa" in sl or sl.startswith("p. aeruginosa"):
        return "bacteria", "Pseudomonas aeruginosa", "gram_neg", 1
    if "klebsiella pneumoniae" in sl or sl.startswith("k. pneumoniae"):
        return "bacteria", "Klebsiella pneumoniae", "gram_neg", 1
    if "acinetobacter baumannii" in sl or sl.startswith("a. baumannii"):
        return "bacteria", "Acinetobacter baumannii", "gram_neg", 1
    if "enterococcus faecalis" in sl or sl.startswith("e. faecalis"):
        return "bacteria", "Enterococcus faecalis", "gram_pos", 0
    if "enterococcus faecium" in sl or sl.startswith("e. faecium"):
        return "bacteria", "Enterococcus faecium", "gram_pos", 0
    if "candida" in sl or "cryptococcus" in sl or "aspergillus" in sl or "fusarium" in sl or "saccharomyces" in sl:
        return "fungi", s.split()[0] + (" " + s.split()[1] if len(s.split()) > 1 else ""), "fungi", 0

    gram_neg_genera = ("salmonella", "shigella", "enterobacter", "vibrio", "helicobacter", "campylobacter", "neisseria", "haemophilus", "moraxella", "yersinia", "proteus", "serratia", "stenotrophomonas", "burkholderia", "bordetella", "aeromonas", "prevotella", "porphyromonas", "citrobacter")
    gram_pos_genera = ("bacillus", "listeria", "streptococcus", "staphylococcus", "enterococcus", "micrococcus", "clostridium", "lactobacillus", "mycobacterium", "propionibacterium", "cutibacterium", "corynebacterium", "staph")
    if any(g in sl for g in gram_neg_genera):
        return "bacteria", " ".join(s.split()[:2]) or s, "gram_neg", 1
    if any(g in sl for g in gram_pos_genera):
        return "bacteria", " ".join(s.split()[:2]) or s, "gram_pos", 0
    return "microbe_other", " ".join(s.split()[:2]) or s, "other_microbe", -1


def normalize_medium(med_raw: str | None) -> tuple[str, bool, int]:
    """Return (medium_norm, medium_obs, is_cation_adjusted)."""
    s = (med_raw or "").strip()
    if not s or s in ("-", "NA", "None"):
        return "UNKNOWN", False, -1
    su = s.upper()
    if "CAMHB" in su or "CA-MHB" in su or "CATION" in su:
        return "CAMHB", True, 1
    if "MHB" in su or "MUELLER" in su or "MHA" in su:
        return "MHB", True, 0
    if "TSB" in su or "TRYPTIC SOY" in su or "TSA" in su:
        return "TSB", True, 0
    if "LBB" in su or "LB" == su or "LURIA" in su or "LBA" in su:
        return "LB", True, 0
    if "BHIB" in su or "BHI" in su or "BRAIN HEART" in su:
        return "BHIB", True, 0
    if "RPMI" in su:
        return "RPMI-1640", True, 1
    if "PBS" in su or "PHOSPHATE" in su:
        return "PBS", True, 0
    if "NB" == su or "NUTRIENT BROTH" in su:
        return "NB", True, 0
    if "2XTY" in su or "TYE" in su or "YT" in su:
        return "2xTY", True, 0
    if "SDA" in su or "SDB" in su or "SABOURAUD" in su or "PDB" in su or "PDA" in su or "YPD" in su:
        return "FUNGI_BROTH", True, 0
    return s[:24], True, -1


def parse_env_salt_and_serum(salt_type: str | None, ionic_str: str | None, note: str | None, med_desc: str | None) -> dict:
    st_raw = (salt_type or "").strip()
    ist_raw = (ionic_str or "").strip()
    txt = f"{st_raw} {ist_raw} {note or ''} {med_desc or ''}".lower()

    salt_norm = "NONE_REPORTED"
    nacl_mM = float("nan")
    div_mM = float("nan")
    salt_obs = False

    def _extract_mM(s: str) -> float:
        m = re.search(r"(\d+(?:\.\d+)?)\s*(mm|m\b|%|µm|um)?", s.lower())
        if not m:
            return float("nan")
        v = float(m.group(1))
        unit = m.group(2) or "mm"
        if unit == "m":
            return v * 1000.0
        if unit in ("µm", "um"):
            return v / 1000.0
        if unit == "%":
            return v * 171.0  # approx NaCl % w/v -> mM
        return v

    if st_raw or ist_raw:
        stl = st_raw.lower()
        # Reject assay hematocrit / punctuation misfiled inside DBAASP saltType (e.g., '1E9 hRBC/ml', '.')
        is_junk = (
            not stl
            or stl in (".", "-", "--", "na", "none", "null")
            or any(k in stl for k in ("hrbc", "rbc", "cfu", "cell", "/ml", "eryth"))
        )
        if not is_junk:
            val_mM = _extract_mM(ist_raw)
            if "nacl" in stl or "sodium chloride" in stl:
                salt_norm = "NaCl"
                nacl_mM = val_mM
                salt_obs = True
            elif "mgcl" in stl or "mg2" in stl or "magnesium" in stl:
                salt_norm = "MgCl2"
                div_mM = val_mM
                salt_obs = True
            elif "cacl" in stl or "ca2" in stl or "calcium" in stl:
                salt_norm = "CaCl2"
                div_mM = val_mM
                salt_obs = True
            elif "kcl" in stl or "potassium chloride" in stl:
                salt_norm = "KCl"
                nacl_mM = val_mM
                salt_obs = True
            elif any(k in stl for k in ("nh4", "pbs", "phosphate", "tris", "hepes", "nahco3", "na2so4", "zn", "fe", "cu", "licl", "cscl")):
                salt_norm = st_raw[:16]
                nacl_mM = val_mM
                salt_obs = True
    else:
        # Check free text notes for explicit added salt
        m_nacl = re.search(r"(\d+(?:\.\d+)?)\s*m?m\s*nacl", txt)
        if m_nacl:
            salt_norm = "NaCl"
            nacl_mM = float(m_nacl.group(1))
            salt_obs = True
        m_mg = re.search(r"(\d+(?:\.\d+)?)\s*m?m\s*(?:mgcl2|mg2\+|cacl2|ca2\+)", txt)
        if m_mg:
            salt_norm = "MgCl2/CaCl2"
            div_mM = float(m_mg.group(1))
            salt_obs = True

    serum_pct = float("nan")
    serum_obs = False
    m_ser = re.search(r"(\d+(?:\.\d+)?)\s*%\s*(?:human\s*|fetal\s*bovine\s*|mouse\s*)?(?:serum|fbs|plasma)", txt)
    if m_ser:
        serum_pct = float(m_ser.group(1))
        serum_obs = True
    elif any(k in txt for k in ("human serum", "fbs", "fetal bovine serum", "plasma")):
        serum_obs = True

    ph_val = float("nan")
    ph_obs = False
    m_ph = re.search(r"\bph\s*[:=]?\s*(\d+(?:\.\d+)?)", txt)
    if m_ph:
        pv = float(m_ph.group(1))
        if 1.0 <= pv <= 13.0:
            ph_val = pv
            ph_obs = True

    return {
        "salt_type_norm": salt_norm,
        "nacl_mM": nacl_mM,
        "divalent_mM": div_mM,
        "salt_obs": salt_obs,
        "serum_pct": serum_pct,
        "serum_obs": serum_obs,
        "note_ph_val": ph_val,
        "note_ph_obs": ph_obs,
    }


def parse_cfu_log10(cfu_raw: str | None, cfu_group: str | None) -> tuple[float, bool]:
    txt = str(cfu_raw or cfu_group or "").strip().lower().replace("×", "x").replace("*", "x")
    if not txt or txt in ("-", "na", "none"):
        return float("nan"), False
    # Handle "1E5-5E5" or "10^5"
    m_sci = re.findall(r"(\d+(?:\.\d+)?)\s*(?:e|x\s*10\^?|\^)\s*([+-]?\d+)", txt)
    if m_sci:
        vals = [float(a) * (10.0 ** float(b)) for a, b in m_sci if float(a) > 0]
        if vals:
            geom = math.exp(sum(math.log(v) for v in vals) / len(vals))
            return float(math.log10(geom)), True
    m_pow = re.findall(r"10\^?(\d+)", txt)
    if m_pow:
        vals = [float(p) for p in m_pow]
        return float(sum(vals) / len(vals)), True
    return float("nan"), False


def _normalize_hemo_endpoint(meas_raw: str | None) -> tuple[str, float]:
    s = (meas_raw or "").strip()
    sl = s.lower()
    if "50%" in sl or "lc50" in sl or "ic50" in sl or "hc50" in sl or "ld50" in sl or "ec50" in sl or "50-60%" in sl:
        ep = "HC50" if ("hemol" in sl or "hc50" in sl) else ("IC50" if "ic50" in sl else ("LC50" if "lc50" in sl else "EC50"))
        return ep, 50.0
    if "10%" in sl or "hc10" in sl:
        return "HC10", 10.0
    if "mhc" in sl or "minimum hemolytic" in sl or "0%" in sl:
        return "MHC", 5.0
    m = re.search(r"(\d+(?:\.\d+)?)\s*%", sl)
    if m:
        return "PCT_THRESHOLD", float(m.group(1))
    return (s[:20] or "OTHER"), float("nan")


def extract_dbaasp_activity_uM(rec: dict, mw: float) -> tuple[float, str, str]:
    """Safely extract (val_uM, censor, unit_name) rejecting DBAASP 1111111.0 sentinels & typos."""
    unit_name = str((rec.get("unit") or {}).get("name") or "").strip()
    conc_raw, censor = parse_conc_text(rec.get("concentration"))
    val_uM = convert_to_uM(conc_raw, unit_name, mw)

    act_raw = rec.get("activity")
    is_sentinel = act_raw is not None and float(act_raw) >= 100000.0
    if not math.isfinite(val_uM) and unit_name and act_raw is not None and not is_sentinel:
        try:
            act_ug = float(act_raw)
            if 0.0 < act_ug < 100000.0:
                val_uM = act_ug * 1000.0 / max(mw, 100.0)
        except Exception:
            pass

    # Recover explicit "Not active up to X uM/ug/ml" bounds when DBAASP flagged 1111111.0 / NA
    if not math.isfinite(val_uM):
        nt = str(rec.get("note") or "")
        m_na = re.search(
            r"not\s+active\s+(?:up\s+to|at)\s+(\d+(?:\.\d+)?)\s*(µm|um|μm|µg/ml|ug/ml|μg/ml|micro\s*g/\s*ml|mg/l|mm)",
            nt,
            flags=re.I,
        )
        if m_na:
            u_note = m_na.group(2).replace("micro g/ ml", "µg/ml").replace(" ", "")
            val_uM = convert_to_uM(float(m_na.group(1)), u_note, mw)
            censor = "inactive"
            if not unit_name:
                unit_name = u_note

    if not math.isfinite(val_uM) or val_uM < 1e-4 or val_uM > 1e5:
        return float("nan"), censor, unit_name
    return float(val_uM), censor, unit_name


def main() -> None:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load QMAP Split 0 identity mapping
    qm = np.load(QMAP_NPZ, allow_pickle=False)
    qm_ids = qm["ids"].astype(int)
    te_set = {int(qm_ids[i]) for i in qm["test_idx_0"]}
    tr_set = {int(qm_ids[i]) for i in np.flatnonzero(qm["train_mask_0"])}
    all_qm_set = set(qm_ids.tolist())

    def qm_role(pid: int) -> str:
        if pid in te_set:
            return "split0_test"
        if pid in tr_set:
            return "split0_train"
        if pid in all_qm_set:
            return "split0_excluded_homolog"
        return "external"

    peptides: dict[str, dict] = {}
    rows: list[dict] = []

    def register_peptide(seq_raw: str, nterm: str, cterm: str, n_dsb: int, n_amd: int, smiles: str | None, ldmix: str, lyn_cyc: str, qmap_id: int = -1, src_tag: str = "") -> tuple[str, float]:
        seq_u = re.sub(r"[^A-Z]", "", (seq_raw or "").upper())
        if not seq_u:
            seq_u = (seq_raw or "").upper()
        has_d = any(c.islower() for c in (seq_raw or "")) or ("D" in ldmix or "Mix" in ldmix)
        n_act = "ACT" in (nterm or "").upper()
        c_amd = "AMD" in (cterm or "").upper()
        mw = estimate_mw(seq_u, smiles, n_act=n_act, c_amd=c_amd, n_dsb=n_dsb)
        pkey = f"{seq_raw}|{nterm}|{cterm}|dsb={n_dsb}|amd={n_amd}"
        if pkey not in peptides:
            peptides[pkey] = {
                "peptide_key": pkey,
                "source_tags": src_tag,
                "sequence": seq_raw,
                "seq_upper": seq_u,
                "length": len(seq_u),
                "smiles": smiles or "",
                "mw_g_mol": round(mw, 3),
                "nterm_mod": nterm,
                "cterm_mod": cterm,
                "has_d_aa": bool(has_d),
                "is_cyclic": bool(n_dsb > 0 or n_amd > 0 or "cyc" in (lyn_cyc or "").lower()),
                "n_dsb_bonds": int(n_dsb),
                "n_amd_bonds": int(n_amd),
                "qmap_dbaasp_id": int(qmap_id),
                "qmap_split0_role": qm_role(qmap_id) if qmap_id >= 0 else "external",
            }
        else:
            if src_tag and src_tag not in peptides[pkey]["source_tags"]:
                peptides[pkey]["source_tags"] += f"|{src_tag}"
            if qmap_id >= 0 and peptides[pkey]["qmap_dbaasp_id"] < 0:
                peptides[pkey]["qmap_dbaasp_id"] = int(qmap_id)
                peptides[pkey]["qmap_split0_role"] = qm_role(qmap_id)
        return pkey, peptides[pkey]["mw_g_mol"]

    # Track sequence-only fallback map to tag Hemolytik2/APEXDB against QMAP Split-0 leakage later
    seq_u_to_qmap_roles: dict[str, set[str]] = defaultdict(set)

    # 1. Parse DBAASP SQLite cards
    db_path = RAW_DIR / "dbaasp_cards.sqlite"
    n_dbaasp_cards = 0
    if db_path.exists():
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        for pid, bz in conn.execute("SELECT id, json_zlib FROM cards WHERE ok = 1").fetchall():
            n_dbaasp_cards += 1
            d = json.loads(zlib.decompress(bz))
            seq_raw = str(d.get("sequence") or "")
            if not seq_raw:
                continue
            nt_obj = d.get("nTerminus") or d.get("NTerminus")
            ct_obj = d.get("cTerminus") or d.get("CTerminus")
            nterm = str((nt_obj or {}).get("name") or "NONE")
            cterm = str((ct_obj or {}).get("name") or "NONE")
            bonds = d.get("intrachainBonds") or []
            n_dsb = sum(1 for b in bonds if ((b.get("type") or {}).get("name") == "DSB") or "disulfide" in str(b).lower())
            n_amd = max(0, len(bonds) - n_dsb)
            cyc_ht = any(((b.get("cycleType") or {}).get("name") == "NCB") for b in bonds) or (n_amd > 0)
            sm_list = d.get("smiles") or []
            sm = sm_list[0].get("smiles") if (isinstance(sm_list, list) and sm_list and isinstance(sm_list[0], dict)) else (sm_list[0] if isinstance(sm_list, list) and sm_list else None)

            pkey, mw = register_peptide(
                seq_raw, nterm, cterm, n_dsb, n_amd, sm,
                "D/L" if any(c.islower() for c in seq_raw) else "L",
                "Cyclic" if (n_dsb + n_amd) > 0 else "Linear",
                qmap_id=int(pid),
                src_tag=f"dbaasp:{pid}",
            )
            seq_u = peptides[pkey]["seq_upper"]
            role = peptides[pkey]["qmap_split0_role"]
            seq_u_to_qmap_roles[seq_u].add(role)
            n_act = "ACT" in nterm.upper()
            c_amd = "AMD" in cterm.upper()

            arts = d.get("articles") or []
            art_by_ref = {str(idx + 1): str(a.get("id") or "") for idx, a in enumerate(arts)}
            default_art = str(arts[0].get("id")) if arts else "unknown"
            default_year = int(arts[0].get("year")) if (arts and str(arts[0].get("year") or "").isdigit()) else -1

            # 1a. Target Antimicrobial Activities
            for r in d.get("targetActivities") or []:
                val_uM, censor, unit_name = extract_dbaasp_activity_uM(r, mw)
                if not math.isfinite(val_uM):
                    continue

                t_raw = (r.get("targetSpecies") or {}).get("name") or ""
                dom, t_norm, t_cls, lps = classify_target(t_raw)
                med_obj = r.get("medium") or {}
                med_norm, med_obs, cat_adj = normalize_medium(med_obj.get("name"))
                env = parse_env_salt_and_serum(r.get("saltType"), r.get("ionicStrength"), r.get("note"), med_obj.get("description"))
                if env["divalent_mM"] > 0:
                    cat_adj = 1

                ph_s = str(r.get("ph") or "").strip()
                if ph_s:
                    try:
                        ph_val, ph_obs = float(ph_s), True
                    except Exception:
                        ph_val, ph_obs = env["note_ph_val"], env["note_ph_obs"]
                else:
                    ph_val, ph_obs = env["note_ph_val"], env["note_ph_obs"]

                cfu_log10, cfu_obs = parse_cfu_log10(r.get("cfu"), (r.get("cfuGroup") or {}).get("name"))
                meas_raw = str(r.get("activityMeasureValue") or (r.get("activityMeasureGroup") or {}).get("name") or "").strip()
                ep = meas_raw if meas_raw in ("MIC", "IC50", "MBC", "LC50", "EC50", "LD50") else (meas_raw[:16] or "MIC")
                ref_k = str(r.get("reference") or "1")
                batch = "dbaasp_art:" + (art_by_ref.get(ref_k) or default_art)

                eff_ph = ph_val if ph_obs else 7.4
                q_eff = net_charge_at_ph(seq_u, eff_ph, n_act, c_amd, n_dsb, cyc_ht)
                ion_mM = (env["nacl_mM"] if math.isfinite(env["nacl_mM"]) else 0.0) + 3.0 * (env["divalent_mM"] if math.isfinite(env["divalent_mM"]) else 0.0)
                if not env["salt_obs"] and med_norm in ("CAMHB", "MHB", "TSB", "LB", "PBS"):
                    ion_mM = 150.0
                debye_s = float(math.sqrt(max(ion_mM, 0.0) / 150.0))

                rows.append({
                    "peptide_key": pkey,
                    "seq_upper": seq_u,
                    "source_db": "dbaasp_v3",
                    "source_record_id": f"{pid}_act_{r.get('id')}",
                    "qmap_dbaasp_id": int(pid),
                    "qmap_split0_role": role,
                    "target_domain": dom,
                    "target_name_raw": t_raw,
                    "target_name_norm": t_norm,
                    "target_class": t_cls,
                    "has_outer_lps": lps,
                    "medium_raw": str(med_obj.get("name") or ""),
                    "medium_norm": med_norm,
                    "medium_obs": med_obs,
                    "is_cation_adjusted": cat_adj,
                    "ph_val": ph_val,
                    "ph_obs": ph_obs,
                    "salt_type_norm": env["salt_type_norm"],
                    "nacl_mM": env["nacl_mM"],
                    "divalent_mM": env["divalent_mM"],
                    "salt_obs": env["salt_obs"],
                    "serum_pct": env["serum_pct"],
                    "serum_obs": env["serum_obs"],
                    "task_family": "antimicrobial",
                    "endpoint_norm": ep,
                    "lysis_pct_thresh": float("nan"),
                    "cfu_log10": cfu_log10,
                    "cfu_obs": cfu_obs,
                    "unit_raw": str(unit_name or ""),
                    "unit_obs": bool(unit_name),
                    "assay_method": "BROTH_DILUTION_DBAASP",
                    "batch_id": batch,
                    "pub_year": default_year,
                    "s_net_charge_eff": q_eff,
                    "s_charge_density_eff": q_eff / max(1, len(seq_u)),
                    "s_debye_shielding": debye_s,
                    "y_val_uM": float(val_uM),
                    "y_log10_uM": float(math.log10(val_uM)),
                    "y_censor": censor,
                    "conc_uM": float("nan"),
                    "y_pct_hemolysis": float("nan"),
                    "y_half_life_min": float("nan"),
                })

            # 1b. Hemolytic / Cytotoxic Activities
            for h in d.get("hemoliticCytotoxicActivities") or []:
                val_uM, censor, unit_name = extract_dbaasp_activity_uM(h, mw)
                if not math.isfinite(val_uM):
                    continue

                t_raw = (h.get("targetCell") or {}).get("name") or ""
                hint = "erythrocyte" if ("erythrocyte" in t_raw.lower() or "rbc" in t_raw.lower() or "blood" in t_raw.lower()) else "hemo_other_cell"
                dom, t_norm, t_cls, lps = classify_target(t_raw, domain_hint=hint)
                ep_h, lpct = _normalize_hemo_endpoint(h.get("activityMeasureForLysisValue") or (h.get("activityMeasureForLysisGroup") or {}).get("name"))
                env = parse_env_salt_and_serum(h.get("saltType"), h.get("ionicStrength"), h.get("note"), None)
                ph_s = str(h.get("ph") or "").strip()
                ph_val, ph_obs = (float(ph_s), True) if ph_s and re.match(r"^\d", ph_s) else (env["note_ph_val"], env["note_ph_obs"])
                eff_ph = ph_val if ph_obs else 7.4
                q_eff = net_charge_at_ph(seq_u, eff_ph, n_act, c_amd, n_dsb, cyc_ht)
                ref_k = str(h.get("reference") or "1")
                batch = "dbaasp_art:" + (art_by_ref.get(ref_k) or default_art)

                rows.append({
                    "peptide_key": pkey,
                    "seq_upper": seq_u,
                    "source_db": "dbaasp_v3",
                    "source_record_id": f"{pid}_hemo_{h.get('id')}",
                    "qmap_dbaasp_id": int(pid),
                    "qmap_split0_role": role,
                    "target_domain": dom,
                    "target_name_raw": t_raw,
                    "target_name_norm": t_norm,
                    "target_class": t_cls,
                    "has_outer_lps": lps,
                    "medium_raw": "",
                    "medium_norm": "PBS_RBC" if dom == "erythrocyte" else "CELL_MEDIA",
                    "medium_obs": False,
                    "is_cation_adjusted": -1,
                    "ph_val": ph_val,
                    "ph_obs": ph_obs,
                    "salt_type_norm": env["salt_type_norm"],
                    "nacl_mM": env["nacl_mM"],
                    "divalent_mM": env["divalent_mM"],
                    "salt_obs": env["salt_obs"],
                    "serum_pct": env["serum_pct"],
                    "serum_obs": env["serum_obs"],
                    "task_family": "hemolysis" if dom == "erythrocyte" else "cytotoxicity",
                    "endpoint_norm": ep_h,
                    "lysis_pct_thresh": lpct,
                    "cfu_log10": float("nan"),
                    "cfu_obs": False,
                    "unit_raw": str(unit_name or ""),
                    "unit_obs": bool(unit_name),
                    "assay_method": "HEMOLYSIS_OR_CYTOTOX_DBAASP",
                    "batch_id": batch,
                    "pub_year": default_year,
                    "s_net_charge_eff": q_eff,
                    "s_charge_density_eff": q_eff / max(1, len(seq_u)),
                    "s_debye_shielding": 1.0,
                    "y_val_uM": float(val_uM),
                    "y_log10_uM": float(math.log10(val_uM)),
                    "y_censor": censor,
                    "conc_uM": float(val_uM) if ep_h == "PCT_THRESHOLD" else float("nan"),
                    "y_pct_hemolysis": lpct,
                    "y_half_life_min": float("nan"),
                })
        conn.close()

    # 2. Parse Hemolytik 2.0 (13,215 rows)
    hemo_csv = RAW_DIR / "hemolytik2_complete.csv"
    n_hemo_parsed = 0
    if hemo_csv.exists():
        with hemo_csv.open(encoding="utf-8", errors="replace") as f:
            for r in csv.DictReader(f):
                seq_raw = str(r.get("seq") or "").strip()
                if not seq_raw:
                    continue
                nterm = "ACT" if "acet" in (r.get("nter") or "").lower() else ("FREE" if (r.get("nter") or "").lower() == "free" else str(r.get("nter") or "OTHER"))
                cterm = "AMD" if "amid" in (r.get("cter") or "").lower() else ("FREE" if (r.get("cter") or "").lower() == "free" else str(r.get("cter") or "OTHER"))
                sm = str(r.get("smiles") or "")
                if sm in ("NA", "None"):
                    sm = ""
                pkey, mw = register_peptide(
                    seq_raw, nterm, cterm, 0, 0, sm, str(r.get("ldmix") or ""), str(r.get("lyn_cyc") or ""), src_tag=f"hemo:{r.get('id')}"
                )
                seq_u = peptides[pkey]["seq_upper"]
                act_s = str(r.get("activity") or "").strip()
                env = parse_env_salt_and_serum(None, None, act_s, None)

                # Pattern A: "X % Hemolysis at Y unit" vs Pattern B: "LC50/IC50/HC50/MHC (= or at) Y unit"
                m_pct = re.search(r"([<>≥≤~]?\s*\d+(?:\.\d+)?(?:\s*±\s*\d+(?:\.\d+)?)?)\s*%\s*hemoly\w*\s+at\s+([<>≥≤~]?\s*\d+(?:\.\d+)?(?:\s*±\s*\d+(?:\.\d+)?)?)\s*([^\s(]+)", act_s, flags=re.I)
                m_ic = re.search(r"(lc50|ld50|hc50|hd50|hc10|ec50|ic50|mhc|mh50)\s*(?:[=<>≥≤~]+|at)\s*([<>≥≤~]?\s*\d+(?:\.\d+)?(?:\s*±\s*\d+(?:\.\d+)?)?)\s*([^\s(]+)", act_s, flags=re.I)

                task_fam = "hemolysis"
                ep_norm = "OTHER"
                lpct = float("nan")
                y_uM = float("nan")
                conc_uM = float("nan")
                censor = "="
                unit_raw = ""

                if m_pct:
                    pct_v, _ = parse_conc_text(m_pct.group(1))
                    c_v, censor = parse_conc_text(m_pct.group(2))
                    unit_raw = m_pct.group(3)
                    conc_uM = convert_to_uM(c_v, unit_raw, mw)
                    lpct = pct_v
                    ep_norm = "PCT_AT_CONC"
                    task_fam = "hemolysis_pct_at_conc"
                    # Derive conservative censored HC50 bound ONLY when unambiguous (>=50% -> HC50 <= conc; <=10% -> HC50 > conc)
                    if math.isfinite(conc_uM) and conc_uM > 0:
                        if pct_v >= 50.0:
                            y_uM = conc_uM
                            censor = "<"
                        elif pct_v <= 10.0:
                            y_uM = conc_uM
                            censor = ">"
                elif m_ic:
                    ep_raw = m_ic.group(1).upper()
                    c_v, censor = parse_conc_text(m_ic.group(2))
                    if ">" in m_ic.group(0):
                        censor = ">"
                    elif "<" in m_ic.group(0):
                        censor = "<"
                    unit_raw = m_ic.group(3)
                    y_uM = convert_to_uM(c_v, unit_raw, mw)
                    ep_norm = ep_raw
                    lpct = 50.0 if "50" in ep_raw else (10.0 if "10" in ep_raw else 5.0)
                    task_fam = "hemolysis"
                else:
                    continue

                if not math.isfinite(conc_uM) and not math.isfinite(y_uM):
                    continue

                n_hemo_parsed += 1
                t_raw = str(r.get("source") or "Human") + " erythrocytes"
                dom, t_norm, t_cls, lps = classify_target(t_raw, domain_hint="erythrocyte")
                eff_ph = env["note_ph_val"] if env["note_ph_obs"] else 7.4
                q_eff = net_charge_at_ph(seq_u, eff_ph, "ACT" in nterm, "AMD" in cterm, 0, False)
                yr = int(r["year"]) if str(r.get("year") or "").isdigit() else -1
                pmid = str(r.get("pmid") or "").strip()

                rows.append({
                    "peptide_key": pkey,
                    "seq_upper": seq_u,
                    "source_db": "hemolytik2",
                    "source_record_id": f"hemo_{r.get('id')}",
                    "qmap_dbaasp_id": -1,
                    "qmap_split0_role": "to_tag_by_seq",
                    "target_domain": dom,
                    "target_name_raw": t_raw,
                    "target_name_norm": t_norm,
                    "target_class": t_cls,
                    "has_outer_lps": lps,
                    "medium_raw": "",
                    "medium_norm": "PBS_RBC",
                    "medium_obs": False,
                    "is_cation_adjusted": -1,
                    "ph_val": env["note_ph_val"],
                    "ph_obs": env["note_ph_obs"],
                    "salt_type_norm": env["salt_type_norm"],
                    "nacl_mM": env["nacl_mM"],
                    "divalent_mM": env["divalent_mM"],
                    "salt_obs": env["salt_obs"],
                    "serum_pct": env["serum_pct"],
                    "serum_obs": env["serum_obs"],
                    "task_family": task_fam,
                    "endpoint_norm": ep_norm,
                    "lysis_pct_thresh": lpct,
                    "cfu_log10": float("nan"),
                    "cfu_obs": False,
                    "unit_raw": unit_raw,
                    "unit_obs": bool(unit_raw),
                    "assay_method": f"HEMOLYTIK_{ep_norm}",
                    "batch_id": f"pmid:{pmid}" if pmid else "hemo_unknown",
                    "pub_year": yr,
                    "s_net_charge_eff": q_eff,
                    "s_charge_density_eff": q_eff / max(1, len(seq_u)),
                    "s_debye_shielding": 1.0,
                    "y_val_uM": float(y_uM) if math.isfinite(y_uM) else float("nan"),
                    "y_log10_uM": float(math.log10(y_uM)) if (math.isfinite(y_uM) and y_uM > 0) else float("nan"),
                    "y_censor": censor,
                    "conc_uM": float(conc_uM) if math.isfinite(conc_uM) else float("nan"),
                    "y_pct_hemolysis": float(lpct) if math.isfinite(lpct) else float("nan"),
                    "y_half_life_min": float("nan"),
                })

    # 3. Parse APEXDB.csv (1,736 x 11 uniform standardized lab protocol!)
    apex_csv = RAW_DIR / "apexdb.csv"
    n_apex_rows = 0
    if apex_csv.exists():
        with apex_csv.open(encoding="utf-8") as f:
            arows = list(csv.DictReader(f))
        strain_cols = [c for c in arows[0].keys() if any(g in c for g in ("ATCC", "PAO1", "PA14", "AIC"))]
        for r in arows:
            seq_raw = str(r.get("Sequence") or "").strip()
            if not seq_raw:
                continue
            pkey, mw = register_peptide(seq_raw, "NONE", "NONE", 0, 0, None, "L", "Linear", src_tag=f"apex:{r.get('ID')}")
            seq_u = peptides[pkey]["seq_upper"]
            q_eff = net_charge_at_ph(seq_u, 7.4, False, False, 0, False)
            for sc in strain_cols:
                raw_v = (r.get(sc) or "").strip()
                if not raw_v or raw_v == "not tested":
                    continue
                if raw_v == "inactive":
                    y_uM, censor = 128.0, "inactive"
                else:
                    try:
                        y_uM, censor = float(raw_v), "="
                    except Exception:
                        continue
                if y_uM <= 0:
                    continue
                n_apex_rows += 1
                dom, t_norm, t_cls, lps = classify_target(sc)
                rows.append({
                    "peptide_key": pkey,
                    "seq_upper": seq_u,
                    "source_db": "apexdb",
                    "source_record_id": f"apex_{r.get('ID')}_{sc[:12]}",
                    "qmap_dbaasp_id": -1,
                    "qmap_split0_role": "to_tag_by_seq",
                    "target_domain": dom,
                    "target_name_raw": sc,
                    "target_name_norm": t_norm,
                    "target_class": t_cls,
                    "has_outer_lps": lps,
                    "medium_raw": "APEX_STD_BROTH",
                    "medium_norm": "APEX_STD",
                    "medium_obs": True,
                    "is_cation_adjusted": 1,
                    "ph_val": 7.4,
                    "ph_obs": True,
                    "salt_type_norm": "NONE_REPORTED",
                    "nacl_mM": float("nan"),
                    "divalent_mM": float("nan"),
                    "salt_obs": False,
                    "serum_pct": float("nan"),
                    "serum_obs": False,
                    "task_family": "antimicrobial",
                    "endpoint_norm": "MIC",
                    "lysis_pct_thresh": float("nan"),
                    "cfu_log10": 5.7,
                    "cfu_obs": True,
                    "unit_raw": "µM",
                    "unit_obs": True,
                    "assay_method": "APEX_HT_UNIFORM",
                    "batch_id": "apex_natbme_2024",
                    "pub_year": 2024,
                    "s_net_charge_eff": q_eff,
                    "s_charge_density_eff": q_eff / max(1, len(seq_u)),
                    "s_debye_shielding": 1.0,
                    "y_val_uM": float(y_uM),
                    "y_log10_uM": float(math.log10(y_uM)),
                    "y_censor": censor,
                    "conc_uM": float("nan"),
                    "y_pct_hemolysis": float("nan"),
                    "y_half_life_min": float("nan"),
                })

    # 4. Parse DRAMP stability_amps.txt (serum / protease half-life & assay protocol)
    stab_txt = RAW_DIR / "dramp_stability.txt"
    n_stab_rows = 0
    if stab_txt.exists():
        with stab_txt.open(encoding="utf-8", errors="replace") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                rc = {k.strip('"'): (v.strip('"') if v is not None else "") for k, v in r.items()}
                seq_raw = rc.get("Sequence", "").strip()
                if not seq_raw:
                    continue
                nterm = "ACT" if "acet" in rc.get("N-terminal_Modification", "").lower() else "NONE"
                cterm = "AMD" if "amid" in rc.get("C-terminal_Modification", "").lower() else "NONE"
                pkey, _ = register_peptide(
                    seq_raw, nterm, cterm, 0, 0, None,
                    rc.get("Stereochemistry", "L"), rc.get("Linear/Cyclic/Branched", "Linear"),
                    src_tag=f"dramp:{rc.get('DRAMP_ID','')}",
                )
                seq_u = peptides[pkey]["seq_upper"]
                hl_txt = rc.get("half_life", "")
                hl_min = float("nan")
                hl_censor = "="
                m_hl = re.search(r"(?:(<|>|less than|more than|about|∼|~)\s*)?(\d+(?:\.\d+)?)\s*(min|h|hr|hour)", hl_txt, flags=re.I)
                if m_hl and "intact" not in hl_txt.lower():
                    val_t = float(m_hl.group(2))
                    if m_hl.group(3).lower().startswith("h"):
                        val_t *= 60.0
                    hl_min = val_t
                    hint_c = (m_hl.group(1) or "").lower()
                    if "<" in hint_c or "less" in hint_c:
                        hl_censor = "<"
                    elif ">" in hint_c or "more" in hint_c:
                        hl_censor = ">"
                stype = rc.get("Type", "")
                t_cls = "protease" if any(k in stype.lower() for k in ("trypsin", "chymotrypsin", "pepsin")) else "fluid_serum"
                q_eff = net_charge_at_ph(seq_u, 7.4, nterm == "ACT", cterm == "AMD", 0, False)
                n_stab_rows += 1
                rows.append({
                    "peptide_key": pkey,
                    "seq_upper": seq_u,
                    "source_db": "dramp_stability",
                    "source_record_id": rc.get("DRAMP_ID", f"stab_{n_stab_rows}"),
                    "qmap_dbaasp_id": -1,
                    "qmap_split0_role": "to_tag_by_seq",
                    "target_domain": "stability_serum" if t_cls == "fluid_serum" else "stability_protease",
                    "target_name_raw": stype,
                    "target_name_norm": stype[:32] or "Serum/Protease",
                    "target_class": t_cls,
                    "has_outer_lps": -1,
                    "medium_raw": stype,
                    "medium_norm": "SERUM" if t_cls == "fluid_serum" else "PROTEASE_BUF",
                    "medium_obs": True,
                    "is_cation_adjusted": -1,
                    "ph_val": 7.4,
                    "ph_obs": False,
                    "salt_type_norm": "NONE_REPORTED",
                    "nacl_mM": float("nan"),
                    "divalent_mM": float("nan"),
                    "salt_obs": False,
                    "serum_pct": 100.0 if "serum" in stype.lower() or "plasma" in stype.lower() else float("nan"),
                    "serum_obs": "serum" in stype.lower() or "plasma" in stype.lower(),
                    "task_family": "stability_half_life",
                    "endpoint_norm": "HALF_LIFE_MIN",
                    "lysis_pct_thresh": float("nan"),
                    "cfu_log10": float("nan"),
                    "cfu_obs": False,
                    "unit_raw": "min",
                    "unit_obs": True,
                    "assay_method": rc.get("Assay", "UNKNOWN")[:32],
                    "batch_id": f"pmid:{rc.get('Pubmed_ID', '')}" if rc.get("Pubmed_ID") else "dramp_stab",
                    "pub_year": -1,
                    "s_net_charge_eff": q_eff,
                    "s_charge_density_eff": q_eff / max(1, len(seq_u)),
                    "s_debye_shielding": 1.0,
                    "y_val_uM": float("nan"),
                    "y_log10_uM": float("nan"),
                    "y_censor": hl_censor,
                    "conc_uM": float("nan"),
                    "y_pct_hemolysis": float("nan"),
                    "y_half_life_min": hl_min,
                })

    # Tag any Hemolytik2 / APEXDB / DRAMP sequences whose uppercase sequence matches QMAP Split-0 test
    te_seqs_u = {str(x["seq_upper"]) for x in peptides.values() if x["qmap_split0_role"] == "split0_test"}
    for r in rows:
        if r["qmap_split0_role"] == "to_tag_by_seq":
            if r["seq_upper"] in te_seqs_u:
                r["qmap_split0_role"] = "seq_overlap_split0_test"
            else:
                r["qmap_split0_role"] = "external"

    df_pep = pd.DataFrame(list(peptides.values()))
    df_meas = pd.DataFrame(rows)
    df_pep.to_parquet(OUT_DIR / "ea_peptides.parquet", index=False)
    df_meas.to_parquet(OUT_DIR / "ea_measurements.parquet", index=False)

    manifest = {
        "elapsed_s": round(time.monotonic() - t0, 1),
        "n_dbaasp_cards_parsed": n_dbaasp_cards,
        "n_hemolytik2_rows_parsed": n_hemo_parsed,
        "n_apexdb_cells_parsed": n_apex_rows,
        "n_dramp_stability_rows": n_stab_rows,
        "unique_peptides": int(len(df_pep)),
        "total_measurements": int(len(df_meas)),
        "by_source": df_meas["source_db"].value_counts().to_dict(),
        "by_task_family": df_meas["task_family"].value_counts().to_dict(),
        "e_coverage": {
            "medium_obs": int(df_meas["medium_obs"].sum()),
            "cation_adj_known": int((df_meas["is_cation_adjusted"] >= 0).sum()),
            "ph_obs": int(df_meas["ph_obs"].sum()),
            "salt_obs": int(df_meas["salt_obs"].sum()),
            "serum_obs": int(df_meas["serum_obs"].sum()),
        },
        "a_coverage": {
            "cfu_obs": int(df_meas["cfu_obs"].sum()),
            "unit_obs": int(df_meas["unit_obs"].sum()),
            "unique_batches": int(df_meas["batch_id"].nunique()),
        },
        "target_classes": df_meas["target_class"].value_counts().to_dict(),
    }
    (OUT_DIR / "ea_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("EA_BUILD_DONE:", json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()

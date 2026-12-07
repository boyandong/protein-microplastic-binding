"""Excel, CSV, FASTA, and plain-sequence parsing with smart sheet/header/peptide detection and Excel export."""
from __future__ import annotations

import csv
from io import BytesIO, StringIO
from itertools import islice
import math
import re
from typing import Any

from openpyxl import Workbook, load_workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from .llm_detector import detect_table_with_deepseek, resolve_deepseek_config

CANONICAL_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")
MAX_ENCODE_LEN = 1022
MAX_ROWS = 100000
SCAN_PREVIEW_ROWS = 80
RAW_PREVIEW_MAX_ROWS = 22
RAW_PREVIEW_MAX_COLS = 24
EXTRACTED_PREVIEW_MAX_ROWS = 40

SEQ_HEADER_EXACT = {
    "sequence", "seq", "peptide", "peptide_sequence", "peptide sequence", "aa_sequence",
    "strippedsequence", "stripped.sequence", "stripped_sequence", "bare_sequence",
    "序列", "多肽序列", "肽段序列", "氨基酸序列", "肽段", "裸肽序列",
}
SEQ_HEADER_STRONG_SUBSTR = (
    "strippedsequence", "stripped.sequence", "peptide_sequence", "peptide sequence",
    "aa_sequence", "氨基酸序列", "肽段序列", "多肽序列", "裸肽", "sequence", "序列",
)
SEQ_HEADER_WEAK_SUBSTR = ("peptide", "肽段", "seq")
SEQ_HEADER_NEGATIVE = (
    "id", "编号", "count", "num", "number", "数", "长度", "length", "len",
    "mol", "mass", "mw", "分子量", "charge", "价态", "precursor", "前体",
    "gene", "基因", "description", "desc", "描述", "解释", "notes", "note", "备注",
    "url", "link", "链接", "http", "date", "time", "时间", "日期", "version", "版本",
    "score", "q-value", "fdr", "lma", "intensity", "定量", "group", "蛋白组",
)
ID_HEADER_HINTS = (
    "peptide_id", "pep_id", "肽段编号", "protein_id", "protein id", "蛋白 id", "原protein id",
    "protein_ids", "protein_groups", "genes", "gene", "基因", "accession", "slot",
    "id", "name", "编号", "名称", "蛋白",
)
COMMON_NON_PEPTIDE_WORDS = {
    "stats", "peptides", "proteins", "readme", "sheet", "data", "name", "type",
    "class", "test", "train", "valid", "pass", "fail", "true", "false", "list",
    "table", "file", "acid", "salt", "none", "null", "head", "tail", "line",
    "page", "date", "time", "yes", "no", "high", "low", "ok", "na", "lma",
    "sample", "group", "groups", "ready", "absent", "present",
}
MOD_TAG_RE = re.compile(r"\[[^\]]*\]|\([^)]*\)|\{[^}]*\}")
FLANK_PREFIX_RE = re.compile(r"^[A-Za-z_\-\*]\.")
FLANK_SUFFIX_RE = re.compile(r"\.[A-Za-z_\-\*]$")
CHARGE_SUFFIX_RE = re.compile(r"^([A-Za-z]{5,})[1-9]$")


def decode_text(raw: bytes) -> str:
    """Decode text payloads supporting UTF-8 BOM, UTF-8, and GB18030."""
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("无法识别文本编码，请另存为 UTF-8 或标准 Excel (.xlsx)")


def normalize_sequence(value: Any) -> str:
    """Strip whitespace and normalize amino-acid characters to uppercase."""
    if value is None:
        return ""
    return re.sub(r"\s+", "", str(value)).upper()


def clean_modified_peptide(value: Any) -> str:
    """Clean MS proteomics formatting (flanks, bracketed mods, trailing charge) when requested."""
    if value is None:
        return ""
    raw = str(value).strip()
    if not raw:
        return ""
    has_ms_markup = bool(
        MOD_TAG_RE.search(raw)
        or FLANK_PREFIX_RE.search(raw)
        or FLANK_SUFFIX_RE.search(raw)
        or raw.startswith("_")
        or raw.endswith("_")
    )
    cleaned = MOD_TAG_RE.sub("", raw)
    cleaned = FLANK_PREFIX_RE.sub("", cleaned)
    cleaned = FLANK_SUFFIX_RE.sub("", cleaned)
    cleaned = re.sub(r"[\s_\-\*]+", "", cleaned)
    if has_ms_markup or CHARGE_SUFFIX_RE.fullmatch(cleaned):
        match = CHARGE_SUFFIX_RE.fullmatch(cleaned)
        if match:
            cleaned = match.group(1)
    return cleaned.upper()


def extract_sequence(value: Any, extraction_mode: str = "direct") -> str:
    """Extract sequence string according to direct or modification-stripping mode."""
    if extraction_mode == "strip_modifications":
        return clean_modified_peptide(value)
    return normalize_sequence(value)


def is_canonical(seq: str) -> bool:
    """Return True if sequence is non-empty, <= ESM max length, and canonical 20 AA."""
    return bool(seq) and len(seq) <= MAX_ENCODE_LEN and bool(CANONICAL_RE.fullmatch(seq))


def _cell_str(cell: Any) -> str:
    if cell is None:
        return ""
    return str(cell).strip()


def _dedupe_headers(raw_headers: list[Any], fallback_headers: list[Any] | None = None) -> list[str]:
    seen: dict[str, int] = {}
    headers: list[str] = []
    for idx, cell in enumerate(raw_headers):
        text = _cell_str(cell)
        if not text and fallback_headers and idx < len(fallback_headers):
            text = _cell_str(fallback_headers[idx])
        base = text if text else f"列_{idx + 1}"
        count = seen.get(base, 0) + 1
        seen[base] = count
        headers.append(base if count == 1 else f"{base}_{count}")
    return headers


def _header_seq_score(header_text: str, subheader_text: str = "") -> float:
    """Compute heuristic score for how strongly a column header names a peptide/protein sequence."""
    combined = f"{header_text} {subheader_text}".strip().lower()
    if not combined:
        return 0.0
    score = 0.0
    for token in (header_text.strip().lower(), subheader_text.strip().lower()):
        if token in SEQ_HEADER_EXACT:
            score += 48.0
    for hint in SEQ_HEADER_STRONG_SUBSTR:
        if hint in combined:
            score += 34.0
            break
    else:
        for hint in SEQ_HEADER_WEAK_SUBSTR:
            if hint in combined:
                score += 18.0
                break
    for neg in SEQ_HEADER_NEGATIVE:
        if neg in combined:
            score -= 28.0
    return score


def _header_id_score(header_text: str, subheader_text: str = "") -> float:
    combined = f"{header_text} {subheader_text}".strip().lower()
    if not combined:
        return 0.0
    for idx, hint in enumerate(ID_HEADER_HINTS):
        if combined == hint or hint in combined:
            return 40.0 - idx * 1.2
    return 0.0


def _peptide_cell_confidence(raw_text: str, cleaned: str) -> float:
    """Return [0, 1] likelihood that a cell holds an actual peptide/protein sequence rather than prose."""
    if not is_canonical(cleaned):
        return 0.0
    low = raw_text.strip().lower()
    if low in COMMON_NON_PEPTIDE_WORDS:
        return 0.05
    if len(cleaned) < 2:
        return 0.0
    if len(cleaned) <= 4 and not raw_text.isupper():
        return 0.15
    unique_aa = len(set(cleaned))
    if len(cleaned) >= 5 and unique_aa < 2:
        return 0.2
    conf = 0.72
    if raw_text.strip().isupper():
        conf += 0.18
    if len(cleaned) >= 6 and unique_aa >= 3:
        conf += 0.10
    return min(1.0, conf)


def _is_bilingual_subheader(row1: list[str], row2: list[str]) -> bool:
    """Detect whether row2 is a secondary language header (e.g., Protein ID / Sequence below Chinese header)."""
    non_empty_1 = [i for i, v in enumerate(row1) if v]
    non_empty_2 = [i for i, v in enumerate(row2) if v]
    if len(non_empty_1) < 2 or len(non_empty_2) < 2:
        return False
    overlap = len(set(non_empty_1) & set(non_empty_2))
    if overlap < max(2, int(len(non_empty_1) * 0.6)):
        return False
    header_like_hits = 0
    for val in row2:
        if not val:
            continue
        if len(val) > 55:
            return False
        if re.fullmatch(r"-?\d+(\.\d+)?", val):
            return False
        # Sample identifiers like P1, Pep_01, A0SVK0 mean row2 is already data.
        if re.fullmatch(r"[A-Za-z]{1,4}[_-]?\d+", val) or re.fullmatch(r"[OPQ][0-9][A-Z0-9]{3}[0-9]", val):
            return False
        norm = normalize_sequence(val)
        low = val.strip().lower()
        is_known_word = (
            low in COMMON_NON_PEPTIDE_WORDS
            or _header_seq_score(val) > 0
            or _header_id_score(val) > 0
            or any(k in low for k in SEQ_HEADER_NEGATIVE)
        )
        if is_canonical(norm) and len(norm) >= 6 and not is_known_word:
            return False
        if is_known_word:
            header_like_hits += 1
    return header_like_hits >= max(2, int(len(non_empty_2) * 0.45))


def _pad_grid(raw_rows: list[tuple[Any, ...] | list[Any]]) -> list[list[str]]:
    max_cols = max((len(r) for r in raw_rows), default=0)
    grid: list[list[str]] = []
    for row in raw_rows:
        cells = [_cell_str(row[i]) if i < len(row) else "" for i in range(max_cols)]
        grid.append(cells)
    # Trim completely trailing empty columns
    last_non_empty_col = -1
    for cells in grid:
        for idx, val in enumerate(cells):
            if val:
                last_non_empty_col = max(last_non_empty_col, idx)
    if last_non_empty_col >= 0:
        grid = [row[: last_non_empty_col + 1] for row in grid]
    return grid


def _profile_sheet_grid(sheet_name: str, grid: list[list[str]], *, explicit_header_row: int | None = None) -> dict[str, Any]:
    """Score candidate header rows and columns on a single sheet's leading rows."""
    if not grid:
        return {"sheet_name": sheet_name, "score": -1e9, "valid_sample_count": 0}

    max_cols = max((len(r) for r in grid), default=0)
    if max_cols == 0:
        return {"sheet_name": sheet_name, "score": -1e9, "valid_sample_count": 0}

    non_empty_counts = [sum(1 for c in r if c) for r in grid]
    max_row_width = max(non_empty_counts, default=0)

    if explicit_header_row is not None and 0 <= explicit_header_row < len(grid) - 1:
        candidates = [explicit_header_row]
    else:
        candidates = []
        limit = min(24, max(1, len(grid) - 1))
        for r_idx in range(limit):
            cnt = non_empty_counts[r_idx]
            if cnt == 0:
                continue
            # Skip single-cell title banners when the sheet clearly has multi-column tables below.
            if max_row_width >= 3 and cnt < 2:
                continue
            # Skip rows made of very long prose paragraphs.
            avg_cell_len = sum(len(c) for c in grid[r_idx] if c) / max(1, cnt)
            if max_row_width >= 3 and cnt <= 2 and avg_cell_len > 45:
                continue
            candidates.append(r_idx)
        if not candidates:
            for r_idx, cnt in enumerate(non_empty_counts):
                if cnt > 0 and r_idx < len(grid) - 1:
                    candidates.append(r_idx)
                    break

    best: dict[str, Any] | None = None
    sheet_low = sheet_name.lower()
    sheet_bonus = 0.0
    if any(k in sheet_low for k in ("peptide", "肽", "seq", "序列")):
        sheet_bonus += 14.0
    elif any(k in sheet_low for k in ("readme", "summary", "说明", "stats", "统计")):
        sheet_bonus -= 18.0

    for h_idx in candidates:
        row_h = grid[h_idx]
        sub_row = grid[h_idx + 1] if h_idx + 1 < len(grid) else []
        bilingual = h_idx + 2 < len(grid) and _is_bilingual_subheader(row_h, sub_row)
        data_start = h_idx + 2 if bilingual else h_idx + 1
        data_slice = [r for r in grid[data_start:] if any(c for c in r)]
        if not data_slice:
            continue

        headers = _dedupe_headers(row_h, sub_row if bilingual else None)
        sample_rows = data_slice[:60]

        best_col_info: dict[str, Any] | None = None
        for c_idx, h_name in enumerate(headers):
            sub_name = sub_row[c_idx] if bilingual and c_idx < len(sub_row) else ""
            raw_vals = [r[c_idx] if c_idx < len(r) else "" for r in sample_rows]
            non_empty_vals = [v for v in raw_vals if v]
            if not non_empty_vals:
                continue

            h_score = _header_seq_score(h_name, sub_name)

            # Evaluate direct canonical mode
            direct_seqs = [normalize_sequence(v) for v in non_empty_vals]
            direct_confs = [_peptide_cell_confidence(v, s) for v, s in zip(non_empty_vals, direct_seqs)]
            direct_valid = [s for s, cf in zip(direct_seqs, direct_confs) if cf >= 0.45]
            direct_ratio = len(direct_valid) / len(non_empty_vals)
            direct_uniq = len(set(direct_valid))

            # Evaluate modification-stripped mode
            clean_seqs = [clean_modified_peptide(v) for v in non_empty_vals]
            clean_confs = [_peptide_cell_confidence(v, s) for v, s in zip(non_empty_vals, clean_seqs)]
            clean_valid = [s for s, cf in zip(clean_seqs, clean_confs) if cf >= 0.45]
            clean_ratio = len(clean_valid) / len(non_empty_vals)
            clean_uniq = len(set(clean_valid))

            use_cleaned = (
                direct_ratio < 0.35
                and clean_ratio >= 0.55
                and (clean_uniq >= 2 or (len(clean_valid) == 1 and len(clean_valid[0]) >= 5))
            )
            mode = "strip_modifications" if use_cleaned else "direct"
            active_ratio = clean_ratio if use_cleaned else direct_ratio
            active_valid = clean_valid if use_cleaned else direct_valid
            active_confs = clean_confs if use_cleaned else direct_confs
            active_uniq = clean_uniq if use_cleaned else direct_uniq
            avg_conf = sum(active_confs) / len(active_confs)

            # Penalize columns whose non-empty sample has only tiny stopwords like "stats"/"peptides"
            mean_len = (sum(len(s) for s in active_valid) / len(active_valid)) if active_valid else 0.0
            diversity_bonus = min(20.0, math.log1p(active_uniq) * 6.0)
            len_bonus = min(14.0, mean_len * 0.8) if active_valid else 0.0
            header_density_bonus = min(10.0, non_empty_counts[h_idx] * 1.1)

            total_score = (
                active_ratio * 100.0
                + avg_conf * 35.0
                + h_score
                + diversity_bonus
                + len_bonus
                + header_density_bonus
                + sheet_bonus
            )
            # Prefer peptide-length columns mildly over very long protein columns only if both score well,
            # while still keeping protein columns strongly positive when no peptide column exists.
            if active_valid and mean_len <= 40:
                total_score += 4.0

            if best_col_info is None or total_score > best_col_info["score"]:
                best_col_info = {
                    "score": total_score,
                    "seq_col_idx": c_idx,
                    "seq_col": h_name,
                    "mode": mode,
                    "valid_ratio": active_ratio,
                    "valid_sample_count": len(active_valid),
                    "unique_sample_count": active_uniq,
                }

        if best_col_info is None:
            continue

        # Detect best ID column for this header row
        best_id_idx: int | None = None
        best_id_score = 0.0
        for c_idx, h_name in enumerate(headers):
            if c_idx == best_col_info["seq_col_idx"]:
                continue
            sub_name = sub_row[c_idx] if bilingual and c_idx < len(sub_row) else ""
            sc = _header_id_score(h_name, sub_name)
            if sc > best_id_score:
                best_id_score = sc
                best_id_idx = c_idx

        cand_result = {
            "sheet_name": sheet_name,
            "header_row": h_idx,
            "data_start_row": data_start,
            "bilingual_subheader": bilingual,
            "headers": headers,
            "seq_col_idx": best_col_info["seq_col_idx"],
            "seq_col": best_col_info["seq_col"],
            "id_col_idx": best_id_idx,
            "id_col": headers[best_id_idx] if best_id_idx is not None else "",
            "extraction_mode": best_col_info["mode"],
            "valid_sample_count": best_col_info["valid_sample_count"],
            "valid_ratio": best_col_info["valid_ratio"],
            "score": best_col_info["score"],
        }
        if best is None or cand_result["score"] > best["score"]:
            best = cand_result

    if best is None:
        # Fallback to first non-empty row if nothing scored cleanly
        first_idx = next((i for i, c in enumerate(non_empty_counts) if c > 0), 0)
        headers = _dedupe_headers(grid[first_idx])
        return {
            "sheet_name": sheet_name,
            "header_row": first_idx,
            "data_start_row": min(first_idx + 1, len(grid)),
            "bilingual_subheader": False,
            "headers": headers,
            "seq_col_idx": 0,
            "seq_col": headers[0] if headers else "列_1",
            "id_col_idx": None,
            "id_col": "",
            "extraction_mode": "direct",
            "valid_sample_count": 0,
            "valid_ratio": 0.0,
            "score": -100.0,
        }
    return best


def detect_columns(headers: list[str], rows: list[dict[str, Any]]) -> tuple[str, str]:
    """Guess the sequence column and identifier column from headers and sample values."""
    best_seq = ""
    best_score = -1e9
    sample = rows[:50]
    for h in headers:
        h_score = _header_seq_score(h)
        vals = [_cell_str(r.get(h, "")) for r in sample if _cell_str(r.get(h, ""))]
        if vals:
            seqs = [normalize_sequence(v) for v in vals]
            confs = [_peptide_cell_confidence(v, s) for v, s in zip(vals, seqs)]
            valid = [s for s, cf in zip(seqs, confs) if cf >= 0.45]
            ratio = len(valid) / len(vals)
            avg_conf = sum(confs) / len(confs)
            score = ratio * 100.0 + avg_conf * 35.0 + h_score + min(15.0, len(set(valid)) * 2.0)
        else:
            score = h_score - 20.0
        if score > best_score:
            best_score = score
            best_seq = h
    if not best_seq and headers:
        best_seq = headers[0]

    best_id = ""
    best_id_score = 0.0
    for h in headers:
        if h == best_seq:
            continue
        sc = _header_id_score(h)
        if sc > best_id_score:
            best_id_score = sc
            best_id = h
    return best_seq, best_id


def parse_fasta_or_lines(text: str) -> tuple[list[str], list[dict[str, Any]], str, str]:
    """Parse FASTA entries or raw newline-separated sequences."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("输入内容为空")

    records: list[dict[str, Any]] = []
    if any(line.startswith(">") for line in lines):
        current_id = ""
        seq_parts: list[str] = []
        for line in lines:
            if line.startswith(">"):
                if seq_parts:
                    records.append({"id": current_id or f"Seq_{len(records) + 1}", "sequence": "".join(seq_parts)})
                    seq_parts = []
                current_id = line[1:].strip().split()[0] if line[1:].strip() else f"Seq_{len(records) + 1}"
            else:
                seq_parts.append(line)
        if seq_parts:
            records.append({"id": current_id or f"Seq_{len(records) + 1}", "sequence": "".join(seq_parts)})
    else:
        for idx, line in enumerate(lines, 1):
            parts = re.split(r"[\t,;]+", line)
            if len(parts) >= 2 and is_canonical(normalize_sequence(parts[1])) and not is_canonical(normalize_sequence(parts[0])):
                records.append({"id": parts[0].strip(), "sequence": parts[1].strip()})
            else:
                records.append({"id": f"Row_{idx}", "sequence": parts[0].strip()})

    if len(records) > MAX_ROWS:
        raise ValueError(f"单次最多处理 {MAX_ROWS} 行序列，当前为 {len(records)} 行")
    return ["id", "sequence"], records, "sequence", "id"


def _build_raw_preview(
    grid: list[list[str]],
    *,
    header_row: int,
    data_start_row: int,
    seq_col_idx: int,
    id_col_idx: int | None,
) -> dict[str, Any]:
    """Build a bounded Excel-style raw grid snapshot for side-by-side confirmation."""
    if not grid:
        return {
            "header_row": 0,
            "data_start_row": 1,
            "total_cols": 0,
            "col_letters": [],
            "rows": [],
        }
    total_cols = max((len(r) for r in grid), default=0)
    visible_cols = min(
        total_cols,
        max(
            RAW_PREVIEW_MAX_COLS,
            seq_col_idx + 2,
            (id_col_idx + 2) if id_col_idx is not None else 0,
        ),
    )
    visible_cols = min(visible_cols, 36)
    visible_rows_end = min(len(grid), max(16, data_start_row + 12), RAW_PREVIEW_MAX_ROWS)
    preview_rows = []
    for r_idx in range(visible_rows_end):
        row_cells = grid[r_idx]
        padded = [row_cells[c] if c < len(row_cells) else "" for c in range(visible_cols)]
        preview_rows.append({
            "row_index": r_idx,
            "excel_row": r_idx + 1,
            "cells": padded,
        })
    return {
        "header_row": header_row,
        "data_start_row": data_start_row,
        "total_cols": total_cols,
        "truncated_cols": max(0, total_cols - visible_cols),
        "col_letters": [get_column_letter(i + 1) for i in range(visible_cols)],
        "rows": preview_rows,
    }


def _snapshot_for_llm(sheet_name: str, grid: list[list[str]]) -> dict[str, Any]:
    sample_rows = []
    for r_idx, row in enumerate(grid[:20]):
        if any(row):
            sample_rows.append({"row_0based": r_idx, "cells": row})
        if len(sample_rows) >= 14:
            break
    return {"sheet_name": sheet_name, "sample_rows": sample_rows}


def _apply_deepseek_choice(
    llm_res: dict[str, Any],
    grids_by_sheet: dict[str, list[list[str]]],
    heuristic_profile: dict[str, Any],
) -> dict[str, Any] | None:
    """Verify DeepSeek's sheet/row/column proposal against actual cells before adopting it."""
    if not llm_res.get("ok"):
        return None
    if not llm_res.get("found", True):
        # If heuristic clearly found genuine sequences, keep heuristic instead of dropping valid peptides.
        if heuristic_profile.get("valid_sample_count", 0) >= 2 and heuristic_profile.get("valid_ratio", 0) >= 0.4:
            return None
        return {
            **heuristic_profile,
            "detection_source": "deepseek",
            "detection_reason": llm_res.get("reason_zh") or "DeepSeek 未在表格中发现可识别的氨基酸序列列",
            "detection_reason_en": llm_res.get("reason_en") or "DeepSeek found no peptide sequence column in this file",
        }

    sname = llm_res.get("sheet_name") or heuristic_profile["sheet_name"]
    if sname not in grids_by_sheet:
        return None
    grid = grids_by_sheet[sname]
    h_row = llm_res.get("header_row_0based")
    d_row = llm_res.get("data_start_row_0based")
    s_col = llm_res.get("sequence_col_0based")
    i_col = llm_res.get("id_col_0based")
    if not isinstance(h_row, int) or not (0 <= h_row < len(grid)):
        return None
    if not isinstance(d_row, int) or d_row <= h_row or d_row >= len(grid):
        d_row = h_row + 1
    if not isinstance(s_col, int) or s_col < 0:
        return None

    sub_row = grid[h_row + 1] if d_row > h_row + 1 and h_row + 1 < len(grid) else None
    headers = _dedupe_headers(grid[h_row], sub_row)
    if s_col >= len(headers):
        return None

    mode = llm_res.get("extraction_mode", "direct")
    sample_vals = [r[s_col] if s_col < len(r) else "" for r in grid[d_row : d_row + 60]]
    non_empty = [v for v in sample_vals if v]
    if not non_empty:
        return None
    valid_cnt = sum(1 for v in non_empty if _peptide_cell_confidence(v, extract_sequence(v, mode)) >= 0.45)
    # Guard against LLM hallucinating a non-sequence column when heuristic already found real sequences.
    if valid_cnt == 0 and heuristic_profile.get("valid_sample_count", 0) >= 2:
        return None

    id_col = headers[i_col] if isinstance(i_col, int) and 0 <= i_col < len(headers) and i_col != s_col else ""
    return {
        "sheet_name": sname,
        "header_row": h_row,
        "data_start_row": d_row,
        "bilingual_subheader": d_row > h_row + 1,
        "headers": headers,
        "seq_col_idx": s_col,
        "seq_col": headers[s_col],
        "id_col_idx": i_col if id_col else None,
        "id_col": id_col,
        "extraction_mode": mode,
        "valid_sample_count": valid_cnt,
        "valid_ratio": valid_cnt / max(1, len(non_empty)),
        "detection_source": "deepseek",
        "detection_reason": llm_res.get("reason_zh") or f"DeepSeek AI 定位到「{sname}」工作表第 {h_row + 1} 行表头的「{headers[s_col]}」列",
        "detection_reason_en": llm_res.get("reason_en") or f"DeepSeek AI selected column '{headers[s_col]}' on sheet '{sname}'",
    }


def _heuristic_reason(profile: dict[str, Any], *, is_en: bool = False) -> str:
    col = profile["seq_col"]
    sheet = profile["sheet_name"]
    h_row_1 = profile["header_row"] + 1
    d_row_1 = profile["data_start_row"] + 1
    valid_cnt = profile.get("valid_sample_count", 0)
    if valid_cnt == 0:
        if is_en:
            return f"No valid canonical amino-acid column was auto-detected in {sheet or 'this file'}; click any column in the table below to assign it."
        return f"未在「{sheet or '当前文件'}」中自动识别到标准氨基酸序列列，可在下方原表中直接点击对应列或切换工作表。"
    mode_note = "（已自动去除修饰/电荷标记）" if profile.get("extraction_mode") == "strip_modifications" else ""
    mode_note_en = " (auto-cleaned modifications/charge)" if profile.get("extraction_mode") == "strip_modifications" else ""
    if is_en:
        loc = f"sheet '{sheet}', " if sheet else ""
        return f"Auto-detected header row {h_row_1} (data from row {d_row_1}) in {loc}column '{col}'{mode_note_en}."
    loc = f"工作表「{sheet}」" if sheet else "当前表格"
    return f"已定位{loc}第 {h_row_1} 行为表头（数据自第 {d_row_1} 行起），识别肽段列为「{col}」{mode_note}。"


def parse_tabular_bytes(
    raw: bytes,
    filename: str,
    sheet_name: str | None = None,
    *,
    header_row: int | None = None,
    extraction_mode: str | None = None,
    use_deepseek: bool = True,
    deepseek_api_key: str | None = None,
    deepseek_base_url: str | None = None,
    deepseek_model: str | None = None,
) -> dict[str, Any]:
    """Parse .xlsx/.xlsm/.csv/.tsv/.fasta/.txt into normalized table metadata, raw grid, and rows."""
    suffix = ("." + filename.rsplit(".", 1)[-1].lower()) if "." in filename else ""
    sheets: list[str] = []
    selected_sheet = ""
    raw_preview: dict[str, Any]
    row_numbers: list[int] = []

    llm_meta: dict[str, Any] = {"status": "skipped", "error": ""}

    if suffix in {".xlsx", ".xlsm"}:
        book = load_workbook(BytesIO(raw), read_only=True, data_only=True)
        try:
            sheets = list(book.sheetnames)
            if not sheets:
                raise ValueError("Excel 文件中没有工作表")

            scan_sheets = sheets if sheet_name is None else [sheet_name if sheet_name in sheets else sheets[0]]
            grids_by_sheet: dict[str, list[list[str]]] = {}
            profiles_by_sheet: dict[str, dict[str, Any]] = {}
            snapshots: list[dict[str, Any]] = []

            for sname in scan_sheets[:24]:
                ws = book[sname]
                leading = list(islice(ws.iter_rows(values_only=True), SCAN_PREVIEW_ROWS))
                grid = _pad_grid(leading)
                if not grid or not any(any(c for c in r) for r in grid):
                    continue
                grids_by_sheet[sname] = grid
                profiles_by_sheet[sname] = _profile_sheet_grid(
                    sname,
                    grid,
                    explicit_header_row=header_row if (sheet_name == sname or len(scan_sheets) == 1) else None,
                )
                snapshots.append(_snapshot_for_llm(sname, grid))

            if not profiles_by_sheet:
                raise ValueError("工作表内容为空或缺少数据行")

            if sheet_name in profiles_by_sheet:
                chosen = profiles_by_sheet[sheet_name]
            else:
                chosen = max(profiles_by_sheet.values(), key=lambda p: p["score"])

            detection_source = "heuristic"
            detection_reason = _heuristic_reason(chosen, is_en=False)
            detection_reason_en = _heuristic_reason(chosen, is_en=True)

            if use_deepseek and sheet_name is None and header_row is None:
                cfg = resolve_deepseek_config(
                    api_key=deepseek_api_key,
                    base_url=deepseek_base_url,
                    model=deepseek_model,
                )
                if cfg["api_key"]:
                    llm_res = detect_table_with_deepseek(
                        snapshots,
                        api_key=cfg["api_key"],
                        base_url=cfg["base_url"],
                        model=cfg["model"],
                    )
                    llm_meta = {
                        "status": llm_res.get("status", "error"),
                        "error": llm_res.get("error", ""),
                        "model": llm_res.get("model", cfg["model"]),
                    }
                    adopted = _apply_deepseek_choice(llm_res, grids_by_sheet, chosen)
                    if adopted is not None:
                        chosen = adopted
                        detection_source = adopted["detection_source"]
                        detection_reason = adopted["detection_reason"]
                        detection_reason_en = adopted["detection_reason_en"]
                else:
                    llm_meta = {"status": "not_configured", "error": ""}

            selected_sheet = chosen["sheet_name"]
            active_grid = grids_by_sheet[selected_sheet]
            active_header_row = chosen["header_row"]
            active_data_start = chosen["data_start_row"]
            headers = chosen["headers"]
            seq_col = chosen["seq_col"]
            id_col = chosen["id_col"]
            active_mode = extraction_mode or chosen["extraction_mode"]

            # Stream full rows from the chosen sheet starting at active_data_start
            ws_full = book[selected_sheet]
            rows: list[dict[str, Any]] = []
            for r_idx, raw_row in enumerate(ws_full.iter_rows(values_only=True)):
                if r_idx < active_data_start:
                    continue
                if not any(c is not None and str(c).strip() != "" for c in raw_row):
                    continue
                if len(rows) >= MAX_ROWS:
                    raise ValueError(f"单次最多导入 {MAX_ROWS} 行，当前工作表超过限制")
                row_dict = {
                    headers[i]: ("" if i >= len(raw_row) or raw_row[i] is None else str(raw_row[i]).strip())
                    for i in range(len(headers))
                }
                rows.append(row_dict)
                row_numbers.append(r_idx + 1)

            if not rows:
                raise ValueError("当前工作表缺少数据行")

            raw_preview = _build_raw_preview(
                active_grid,
                header_row=active_header_row,
                data_start_row=active_data_start,
                seq_col_idx=headers.index(seq_col) if seq_col in headers else 0,
                id_col_idx=headers.index(id_col) if id_col in headers else None,
            )
        finally:
            book.close()

    elif suffix in {".csv", ".tsv"}:
        text = decode_text(raw)
        delimiter = "\t" if suffix == ".tsv" else ","
        if suffix == ".csv":
            try:
                dialect = csv.Sniffer().sniff(text[:4096], delimiters=",\t;")
                delimiter = dialect.delimiter
            except csv.Error:
                delimiter = ","
        reader = csv.reader(StringIO(text), delimiter=delimiter)
        raw_rows = list(islice(reader, MAX_ROWS + 30))
        non_empty_rows = [r for r in raw_rows if any(c.strip() for c in r)]
        if len(non_empty_rows) < 2:
            raise ValueError("表格文件为空或缺少数据行")

        grid = _pad_grid(raw_rows[:SCAN_PREVIEW_ROWS])
        chosen = _profile_sheet_grid("", grid, explicit_header_row=header_row)
        detection_source = "heuristic"
        detection_reason = _heuristic_reason(chosen, is_en=False)
        detection_reason_en = _heuristic_reason(chosen, is_en=True)

        if use_deepseek and header_row is None:
            cfg = resolve_deepseek_config(
                api_key=deepseek_api_key,
                base_url=deepseek_base_url,
                model=deepseek_model,
            )
            if cfg["api_key"]:
                snaps = [_snapshot_for_llm("CSV", grid)]
                llm_res = detect_table_with_deepseek(
                    snaps,
                    api_key=cfg["api_key"],
                    base_url=cfg["base_url"],
                    model=cfg["model"],
                )
                llm_meta = {
                    "status": llm_res.get("status", "error"),
                    "error": llm_res.get("error", ""),
                    "model": llm_res.get("model", cfg["model"]),
                }
                adopted = _apply_deepseek_choice(llm_res, {"CSV": grid}, chosen)
                if adopted is not None:
                    chosen = {**adopted, "sheet_name": ""}
                    detection_source = adopted["detection_source"]
                    detection_reason = adopted["detection_reason"]
                    detection_reason_en = adopted["detection_reason_en"]
            else:
                llm_meta = {"status": "not_configured", "error": ""}

        active_header_row = chosen["header_row"]
        active_data_start = chosen["data_start_row"]
        headers = chosen["headers"]
        seq_col = chosen["seq_col"]
        id_col = chosen["id_col"]
        active_mode = extraction_mode or chosen["extraction_mode"]

        rows = []
        for r_idx, raw_row in enumerate(raw_rows):
            if r_idx < active_data_start:
                continue
            if not any(c.strip() for c in raw_row):
                continue
            if len(rows) >= MAX_ROWS:
                raise ValueError(f"单次最多导入 {MAX_ROWS} 行，当前文件超过限制")
            rows.append({
                headers[i]: (raw_row[i].strip() if i < len(raw_row) else "")
                for i in range(len(headers))
            })
            row_numbers.append(r_idx + 1)
        if not rows:
            raise ValueError("表格文件缺少数据行")

        raw_preview = _build_raw_preview(
            grid,
            header_row=active_header_row,
            data_start_row=active_data_start,
            seq_col_idx=headers.index(seq_col) if seq_col in headers else 0,
            id_col_idx=headers.index(id_col) if id_col in headers else None,
        )

    elif suffix in {".fasta", ".fa", ".pep", ".txt", ""}:
        text = decode_text(raw)
        headers, rows, seq_col, id_col = parse_fasta_or_lines(text)
        active_header_row = 0
        active_data_start = 1
        active_mode = extraction_mode or "direct"
        row_numbers = list(range(1, len(rows) + 1))
        grid = [headers] + [[r["id"], r["sequence"]] for r in rows[: RAW_PREVIEW_MAX_ROWS - 1]]
        raw_preview = _build_raw_preview(
            grid,
            header_row=0,
            data_start_row=1,
            seq_col_idx=1,
            id_col_idx=0,
        )
        detection_source = "fasta"
        detection_reason = "已解析 FASTA / 纯序列文本为标准双列表格。"
        detection_reason_en = "Parsed FASTA / plain sequences into a two-column table."
    else:
        raise ValueError(f"不支持的文件格式：{suffix}（请使用 .xlsx / .csv / .tsv / .fasta）")

    return inspect_rows(
        filename=filename,
        sheets=sheets,
        selected_sheet=selected_sheet,
        headers=headers,
        rows=rows,
        seq_col=seq_col,
        id_col=id_col,
        row_numbers=row_numbers,
        header_row=active_header_row,
        data_start_row=active_data_start,
        extraction_mode=active_mode,
        raw_preview=raw_preview,
        detection_source=detection_source,
        detection_reason=detection_reason,
        detection_reason_en=detection_reason_en,
        llm_meta=llm_meta,
    )


def inspect_rows(
    *,
    filename: str,
    sheets: list[str],
    selected_sheet: str,
    headers: list[str],
    rows: list[dict[str, Any]],
    seq_col: str,
    id_col: str,
    row_numbers: list[int] | None = None,
    header_row: int = 0,
    data_start_row: int = 1,
    extraction_mode: str = "direct",
    raw_preview: dict[str, Any] | None = None,
    detection_source: str = "heuristic",
    detection_reason: str = "",
    detection_reason_en: str = "",
    llm_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute sequence validity, deduplication counts, and side-by-side preview."""
    if seq_col not in headers:
        seq_col = headers[0]
    if id_col not in headers:
        id_col = ""
    if row_numbers is None or len(row_numbers) != len(rows):
        row_numbers = list(range(1, len(rows) + 1))

    seq_col_idx = headers.index(seq_col)
    id_col_idx = headers.index(id_col) if id_col else None

    if raw_preview is None:
        grid = [headers] + [
            [str(r.get(h, "")) for h in headers]
            for r in rows[: RAW_PREVIEW_MAX_ROWS - 1]
        ]
        raw_preview = _build_raw_preview(
            grid,
            header_row=0,
            data_start_row=1,
            seq_col_idx=seq_col_idx,
            id_col_idx=id_col_idx,
        )

    valid_count = 0
    invalid_samples: list[dict[str, Any]] = []
    unique_valid: list[str] = []
    seen_valid: set[str] = set()
    extracted_preview: list[dict[str, Any]] = []

    for idx, row in enumerate(rows):
        excel_row = row_numbers[idx]
        raw_val = _cell_str(row.get(seq_col, ""))
        seq = extract_sequence(raw_val, extraction_mode)
        valid = is_canonical(seq)
        reason = ""
        if valid:
            valid_count += 1
            if seq not in seen_valid:
                seen_valid.add(seq)
                unique_valid.append(seq)
        else:
            reason = "空值" if not seq else (
                f"长度超过 {MAX_ENCODE_LEN} aa" if len(seq) > MAX_ENCODE_LEN else "含非标准氨基酸字符"
            )
            if len(invalid_samples) < 10:
                invalid_samples.append({"row": excel_row, "value": raw_val[:32], "reason": reason})

        if len(extracted_preview) < EXTRACTED_PREVIEW_MAX_ROWS:
            row_id = _cell_str(row.get(id_col, "")) if id_col else ""
            extracted_preview.append({
                "excel_row": excel_row,
                "id": row_id or f"Row_{idx + 1}",
                "raw_value": raw_val,
                "sequence": seq,
                "length": len(seq) if valid else 0,
                "valid": valid,
                "reason": reason,
                "cleaned": bool(valid and raw_val.upper() != seq),
            })

    return {
        "filename": filename,
        "sheets": sheets,
        "selected_sheet": selected_sheet,
        "headers": headers,
        "sequence_col": seq_col,
        "sequence_col_idx": seq_col_idx,
        "id_col": id_col,
        "id_col_idx": id_col_idx,
        "header_row": header_row,
        "data_start_row": data_start_row,
        "extraction_mode": extraction_mode,
        "detection_source": detection_source,
        "detection_reason": detection_reason,
        "detection_reason_en": detection_reason_en,
        "llm": llm_meta or {"status": "skipped", "error": ""},
        "total_rows": len(rows),
        "valid_rows": valid_count,
        "unique_valid_sequences": len(unique_valid),
        "unique_valid_list": unique_valid,
        "invalid_rows": len(rows) - valid_count,
        "invalid_samples": invalid_samples,
        "preview": rows[:8],
        "raw_preview": raw_preview,
        "extracted_preview": extracted_preview,
        "row_numbers": row_numbers,
        "rows": rows,
    }


def export_ranking_xlsx(
    ranked_rows: list[dict[str, Any]],
    endpoint_columns: list[dict[str, Any]],
    catalog_directions: list[dict[str, Any]],
    meta: dict[str, Any],
) -> bytes:
    """Generate a cleanly formatted, streaming-fast Excel workbook for up to 100k rows."""
    lang = "en" if meta.get("lang") == "en" else "zh"
    en = lang == "en"
    wb = Workbook(write_only=True)
    ws = wb.create_sheet("Capability Ranking" if en else "能力排序")
    ws.views.sheetView[0].showGridLines = True
    ws.freeze_panes = "A2"

    has_edits = any("edit_label" in r for r in ranked_rows[:5])
    headers = (
        ["Rank", "ID / Edit" if has_edits else "ID / Name", "Sequence", "Length (aa)", "Applicability"]
        if en
        else ["排名", "编辑操作" if has_edits else "编号/名称", "氨基酸序列", "长度(aa)", "综合适用性"]
    )
    if meta.get("sort_by") == "composite":
        headers.append("Composite Percentile (0-100)" if en else "联合平均分位(0-100)")
    for ep in endpoint_columns:
        ep_label = ep.get("label_en", ep["label"]) if en else ep["label"]
        dir_label = ep.get("direction_label_en", ep["direction_label"]) if en else ep["direction_label"]
        headers.append(f"{ep_label} ({dir_label})" if has_edits else f"{ep['module_id']} {ep_label} ({dir_label})")
        headers.append(f"{ep_label} {'Status' if en else '状态'}" if has_edits else f"{ep['module_id']} {'Status' if en else '状态'}")
    headers.append("Benchmark Hits" if en else "基准数据集命中")

    header_fill = PatternFill(start_color="F5F5F7", end_color="F5F5F7", fill_type="solid")
    font_name = "Segoe UI" if en else "Microsoft YaHei UI"
    header_font = Font(name=font_name, size=10, bold=True, color="1D1D1F")

    col_widths = [max(len(h) + 4, 10) for h in headers]
    if len(col_widths) >= 3:
        col_widths[2] = 28

    header_cells = []
    for idx, text in enumerate(headers):
        cell = WriteOnlyCell(ws, value=text)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center" if idx != 2 else "left", vertical="center")
        header_cells.append(cell)
    ws.append(header_cells)

    ready_text = "Ready" if en else "适用"
    not_run_text = "Not run" if en else "未运行"
    is_composite = meta.get("sort_by") == "composite"

    for row_num, row in enumerate(ranked_rows):
        overall = row.get("overall_status_label_en", row["overall_status_label"]) if en else row["overall_status_label"]
        values: list[Any] = [
            row["rank"] if row["rank"] is not None else "-",
            row["display_id"],
            row["sequence"],
            row["length"],
            overall,
        ]
        if is_composite:
            values.append(round(row["composite_score"], 2) if row.get("composite_score") is not None else None)
        for ep in endpoint_columns:
            cell_data = row["scores"].get(ep["key"])
            if cell_data and cell_data["value"] is not None:
                values.append(round(float(cell_data["value"]), 4))
                values.append(ready_text)
            else:
                values.append(None)
                if cell_data:
                    values.append(cell_data.get("status_label_en", cell_data["status_label"]) if en else cell_data["status_label"])
                else:
                    values.append(not_run_text)
        hits = "; ".join(
            f"{h['module_id']}:{(h.get('label_en', h['label']) if en else h['label'])}"
            for h in row.get("benchmark_matches", [])
        )
        values.append(hits)
        if row_num < 200:
            for c_idx, val in enumerate(values):
                if val is not None:
                    col_widths[c_idx] = min(max(col_widths[c_idx], len(str(val)) + 3), 48)
        ws.append(values)

    for c_idx, width in enumerate(col_widths, 1):
        ws.column_dimensions[get_column_letter(c_idx)].width = width

    ws_meta = wb.create_sheet("Models & Scope" if en else "模型说明与边界")
    meta_headers = (
        ["ID", "Direction", "Model ID", "Length (aa)", "Ranking Rule", "Test AUROC", "Scope & Notes"]
        if en
        else ["方向编号", "名称", "模型 ID", "适用长度(aa)", "分值方向", "测试集 AUROC", "说明与边界"]
    )
    meta_header_cells = []
    for text in meta_headers:
        cell = WriteOnlyCell(ws_meta, value=text)
        cell.fill = header_fill
        cell.font = header_font
        meta_header_cells.append(cell)
    ws_meta.append(meta_header_cells)

    selected_ids = set(meta.get("selected_modules", []))
    for d in catalog_directions:
        if selected_ids and d["id"] not in selected_ids:
            continue
        auroc_text = ", ".join(
            f"{(ep.get('label_en', ep['label']) if en else ep['label'])}:{ep['auroc']:.3f}"
            if ep.get("auroc") is not None
            else ("Simulation proxy" if en else "模拟代理分值")
            for ep in d["endpoints"]
        )
        low, high = d["training_length"]
        ws_meta.append([
            d["id"],
            d.get("title_en", d["title"]) if en else d["title"],
            d["model_id"],
            f"{low}" if low == high else f"{low}-{high}",
            d.get("direction_label_en", d["direction_label"]) if en else d["direction_label"],
            auroc_text,
            d.get("note_en", d["note"]) if en else d["note"],
        ])
    ws_meta.append([])
    ws_meta.append([
        "Notice" if en else "导出说明",
        (
            "Classification scores are uncalibrated; F24 is a PS simulation proxy score, not measured adsorption."
            if en
            else "所有分类分值未经概率校准；F24 为 PS 模拟代理分值，不等于实测吸附量或去除率。"
        ),
    ])
    for c_idx, width in enumerate((10, 22, 26, 14, 18, 28, 56), 1):
        ws_meta.column_dimensions[get_column_letter(c_idx)].width = width

    buf = BytesIO()
    wb.save(buf)
    return buf.getvalue()


def template_xlsx_bytes(lang: str = "zh") -> bytes:
    """Build a clean standard Excel template with example rows and format instructions."""
    en = lang == "en"
    wb = Workbook()
    ws = wb.active
    ws.title = "peptides"
    ws.append(["id", "sequence"])
    ws.append(["Pep_01", "AEKLLYYKAWKL"])
    ws.append(["Pep_02", "MTWNVWPR"])
    ws.append(["Pep_03", "FRMLWKVLKPFL"])
    ws.column_dimensions["A"].width = 16
    ws.column_dimensions["B"].width = 32

    guide = wb.create_sheet("Format Guide" if en else "格式说明")
    if en:
        guide.append(["Column", "Required", "Accepted Names / Format"])
        guide.append(["sequence", "Yes", "Canonical 20 amino acids (A-Y, excluding B/J/O/U/X/Z), 1–1022 aa; whitespace ignored"])
        guide.append(["id", "Optional", "Any unique ID, gene name, or protein accession (e.g. id / gene / name)"])
        guide.append(["Capacity", "-", "Up to 100,000 rows per upload (.xlsx / .csv / .tsv / .fasta); duplicate sequences are encoded once"])
    else:
        guide.append(["列名", "是否必填", "格式说明"])
        guide.append(["sequence（或 序列）", "必填", "标准 20 种氨基酸字母（1–1022 aa），自动忽略空格与换行"])
        guide.append(["id（或 编号 / 名称）", "可选", "任意样本编号、基因名或蛋白 ID；不填将自动按行号编号"])
        guide.append(["容量说明", "-", "单次支持最高 100,000 行（.xlsx / .csv / .tsv / .fasta），重复序列自动去重编码"])
    guide.column_dimensions["A"].width = 24
    guide.column_dimensions["B"].width = 12
    guide.column_dimensions["C"].width = 72

    buf = BytesIO()
    wb.save(buf)
    return buf.getvalue()


def export_ranking_csv(
    ranked_rows: list[dict[str, Any]],
    endpoint_columns: list[dict[str, Any]],
    meta: dict[str, Any],
) -> bytes:
    """Generate a UTF-8-SIG CSV file for ranked peptide capabilities."""
    buf = StringIO()
    writer = csv.writer(buf)
    has_edits = any("edit_label" in r for r in ranked_rows[:5])
    headers = ["rank", "edit" if has_edits else "id", "sequence", "length", "status"]
    if meta.get("sort_by") == "composite":
        headers.append("composite_percentile_rank")
    for ep in endpoint_columns:
        headers.append(ep["endpoint"] if has_edits else f"{ep['module_id']}_{ep['endpoint']}")
        headers.append(f"{ep['endpoint']}_status" if has_edits else f"{ep['module_id']}_status")
    headers.append("benchmark_matches")
    writer.writerow(headers)

    for row in ranked_rows:
        values: list[Any] = [
            row["rank"] if row["rank"] is not None else "",
            row["display_id"],
            row["sequence"],
            row["length"],
            row["overall_status_label"],
        ]
        if meta.get("sort_by") == "composite":
            values.append(round(row["composite_score"], 2) if row.get("composite_score") is not None else "")
        for ep in endpoint_columns:
            cell_data = row["scores"].get(ep["key"])
            if cell_data and cell_data["value"] is not None:
                values.append(f"{cell_data['value']:.6f}")
                values.append("ready")
            else:
                values.append("")
                values.append(cell_data["status"] if cell_data else "not_run")
        hits = ";".join(f"{h['module_id']}:{h['label']}" for h in row.get("benchmark_matches", []))
        values.append(hits)
        writer.writerow(values)
    return buf.getvalue().encode("utf-8-sig")


def sample_as_xlsx_bytes(headers: list[str], rows: list[dict[str, Any]]) -> bytes:
    """Convert sample tabular records into an .xlsx file for quick download/testing."""
    wb = Workbook()
    ws = wb.active
    ws.title = "peptides"
    ws.append(headers)
    for row in rows:
        ws.append([row.get(h, "") for h in headers])
    buf = BytesIO()
    wb.save(buf)
    return buf.getvalue()

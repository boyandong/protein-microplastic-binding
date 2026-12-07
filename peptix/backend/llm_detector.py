"""Optional DeepSeek API integration for locating peptide sequence columns in complex Excel workbooks."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import httpx

from . import PEPTIX_ROOT


def _load_dotenv_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    try:
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            values[key.strip()] = val.strip().strip("\"'")
    except OSError:
        return values
    return values


def resolve_deepseek_config(
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
) -> dict[str, str]:
    """Resolve DeepSeek credentials from explicit overrides, environment, or peptix/.env."""
    dotenv = _load_dotenv_file(PEPTIX_ROOT / ".env")
    resolved_key = (
        (api_key or "").strip()
        or os.getenv("DEEPSEEK_API_KEY", "").strip()
        or dotenv.get("DEEPSEEK_API_KEY", "").strip()
    )
    resolved_base = (
        (base_url or "").strip()
        or os.getenv("DEEPSEEK_BASE_URL", "").strip()
        or dotenv.get("DEEPSEEK_BASE_URL", "").strip()
        or "https://api.deepseek.com"
    )
    resolved_model = (
        (model or "").strip()
        or os.getenv("DEEPSEEK_MODEL", "").strip()
        or dotenv.get("DEEPSEEK_MODEL", "").strip()
        or "deepseek-chat"
    )
    return {
        "api_key": resolved_key,
        "base_url": resolved_base,
        "model": resolved_model,
    }


def _completions_url(base_url: str) -> str:
    cleaned = base_url.rstrip("/")
    if cleaned.endswith("/chat/completions"):
        return cleaned
    return f"{cleaned}/chat/completions"


def _compact_snapshots_for_llm(snapshots: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Serialize compact truncated sheet previews (max 14 rows x 20 cols) for LLM inspection."""
    compact: list[dict[str, Any]] = []
    for snap in snapshots[:8]:
        rows_out = []
        for row_entry in snap.get("sample_rows", [])[:14]:
            cells = [
                (str(c)[:38] + "…") if len(str(c)) > 38 else str(c)
                for c in row_entry.get("cells", [])[:20]
            ]
            rows_out.append({
                "row_0based": row_entry["row_0based"],
                "cells": cells,
            })
        compact.append({
            "sheet_name": snap["sheet_name"],
            "rows": rows_out,
        })
    return compact


SYSTEM_PROMPT = (
    "You inspect parsed spreadsheet previews to find the peptide or amino-acid sequence column "
    "for bioinformatics scoring. Workbooks may have cover/readme sheets, merged title banners at top rows, "
    "blank rows, bilingual 2-row headers (e.g. Chinese row + English subheader row), modified peptide strings "
    "(e.g. K.PEPTIDE.R or PEPTIDE(UniMod:4)2), or protein sequences.\n"
    "Rules:\n"
    "1. Prefer a peptide-sequence sheet over a protein-summary or readme sheet if both exist; if only a protein sequence column exists, select it.\n"
    "2. Identify the true column header row (`header_row_0based`) and the first real data row (`data_start_row_0based`, skipping bilingual subheaders).\n"
    "3. Select the exact 0-based column index (`sequence_col_0based`) containing amino-acid sequences, NOT peptide counts, IDs, precursor charges, or protein descriptions.\n"
    "4. Select the best identifier/name column (`id_col_0based`, or null if none).\n"
    "5. Set `extraction_mode` to `strip_modifications` ONLY if sequences contain UniMod/bracket modifications, flanking dots (X.SEQ.X), or trailing charge digits; otherwise `direct`.\n"
    "6. If no amino-acid sequence column exists anywhere in the workbook, set `found` to false.\n"
    "Return ONLY valid JSON with keys: found (bool), sheet_name (str), header_row_0based (int), "
    "data_start_row_0based (int), sequence_col_0based (int|null), id_col_0based (int|null), "
    "extraction_mode ('direct'|'strip_modifications'), reason_zh (str), reason_en (str)."
)


def detect_table_with_deepseek(
    snapshots: list[dict[str, Any]],
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    timeout: float = 12.0,
) -> dict[str, Any]:
    """Ask DeepSeek API to locate the sheet, header row, and peptide column from compact previews."""
    cfg = resolve_deepseek_config(api_key=api_key, base_url=base_url, model=model)
    if not cfg["api_key"]:
        return {"ok": False, "status": "not_configured", "error": "未配置 DeepSeek API Key"}

    compact = _compact_snapshots_for_llm(snapshots)
    if not compact:
        return {"ok": False, "status": "empty", "error": "无可供识别的表格预览"}

    user_content = json.dumps({"sheets": compact}, ensure_ascii=False)
    url = _completions_url(cfg["base_url"])
    headers = {
        "Authorization": f"Bearer {cfg['api_key']}",
        "Content-Type": "application/json",
    }
    body = {
        "model": cfg["model"],
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
    }

    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.post(url, headers=headers, json=body)
        if resp.status_code == 401:
            return {"ok": False, "status": "auth_error", "error": "DeepSeek API Key 无效或未授权 (401)"}
        if resp.status_code >= 400:
            return {"ok": False, "status": "api_error", "error": f"DeepSeek API 请求失败 ({resp.status_code})"}
        data = resp.json()
        raw_text = data["choices"][0]["message"]["content"]
        parsed = json.loads(raw_text)
        return {
            "ok": True,
            "status": "detected",
            "model": cfg["model"],
            "found": bool(parsed.get("found", True)),
            "sheet_name": str(parsed.get("sheet_name") or ""),
            "header_row_0based": parsed.get("header_row_0based"),
            "data_start_row_0based": parsed.get("data_start_row_0based"),
            "sequence_col_0based": parsed.get("sequence_col_0based"),
            "id_col_0based": parsed.get("id_col_0based"),
            "extraction_mode": (
                "strip_modifications"
                if parsed.get("extraction_mode") == "strip_modifications"
                else "direct"
            ),
            "reason_zh": str(parsed.get("reason_zh") or "").strip(),
            "reason_en": str(parsed.get("reason_en") or "").strip(),
        }
    except httpx.TimeoutException:
        return {"ok": False, "status": "timeout", "error": "DeepSeek API 请求超时，已切换本地智能识别"}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "status": "error", "error": f"DeepSeek 识别失败：{exc}"}

"""Loopback HTTP server for Peptix batch Excel ranking and single-sequence scoring."""
from __future__ import annotations

import argparse
import base64
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import mimetypes
import os
from pathlib import Path
import socket
import subprocess
import threading
import time
from urllib.parse import parse_qs, unquote, urlparse
import uuid
import webbrowser

from . import DEFAULT_ENCODER_DIR, PEPTIX_ROOT
from .catalog import read_sample_rows
from .excel_io import (
    export_ranking_csv,
    export_ranking_xlsx,
    inspect_rows,
    parse_tabular_bytes,
    sample_as_xlsx_bytes,
    template_xlsx_bytes,
)
from .inference import JobCancelledError, PeptixEngine
from .llm_detector import resolve_deepseek_config
from .optimizer import (
    MAX_OPTIMIZE_VARIANTS,
    OPTIMIZE_MODES,
    generate_multi_neighborhood_records,
    preview_neighborhood,
)
from .ranking import rank_results

MAX_UPLOAD_BYTES = 64 * 1024 * 1024
DIST_DIR = PEPTIX_ROOT / "frontend" / "dist"

MIME_OVERRIDES = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".webmanifest": "application/manifest+json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
}


class TableStore:
    """Ephemeral in-memory store for uploaded tables so 100k-row sheets stay server-side."""

    def __init__(self, max_tables: int = 8) -> None:
        self._lock = threading.Lock()
        self._tables: dict[str, dict] = {}
        self._max_tables = max_tables

    def save(self, raw_bytes: bytes | None, parsed: dict) -> str:
        table_id = uuid.uuid4().hex[:12]
        with self._lock:
            if len(self._tables) >= self._max_tables:
                oldest = min(self._tables, key=lambda k: self._tables[k]["created_at"])
                self._tables.pop(oldest, None)
            self._tables[table_id] = {
                "table_id": table_id,
                "raw_bytes": raw_bytes,
                "parsed": parsed,
                "created_at": time.time(),
            }
        return table_id

    def get(self, table_id: str) -> dict | None:
        with self._lock:
            entry = self._tables.get(table_id)
            return dict(entry) if entry else None

    def update(self, table_id: str, parsed: dict) -> None:
        with self._lock:
            if table_id in self._tables:
                self._tables[table_id]["parsed"] = parsed


def table_summary(table_id: str, parsed: dict, engine: PeptixEngine | None = None) -> dict:
    """Return table metadata, raw grid preview, and per-direction compatibility without full rows."""
    compat = (
        engine.compatibility_for_sequences(
            parsed.get("unique_valid_list", []),
            parsed.get("sequence_col", ""),
        )
        if engine is not None
        else {}
    )
    return {
        "table_id": table_id,
        "filename": parsed["filename"],
        "sheets": parsed["sheets"],
        "selected_sheet": parsed["selected_sheet"],
        "headers": parsed["headers"],
        "sequence_col": parsed["sequence_col"],
        "sequence_col_idx": parsed.get("sequence_col_idx", 0),
        "id_col": parsed["id_col"],
        "id_col_idx": parsed.get("id_col_idx"),
        "header_row": parsed.get("header_row", 0),
        "data_start_row": parsed.get("data_start_row", 1),
        "extraction_mode": parsed.get("extraction_mode", "direct"),
        "detection_source": parsed.get("detection_source", "heuristic"),
        "detection_reason": parsed.get("detection_reason", ""),
        "detection_reason_en": parsed.get("detection_reason_en", ""),
        "llm": parsed.get("llm", {"status": "skipped", "error": ""}),
        "total_rows": parsed["total_rows"],
        "valid_rows": parsed["valid_rows"],
        "unique_valid_sequences": parsed["unique_valid_sequences"],
        "invalid_rows": parsed["invalid_rows"],
        "invalid_samples": parsed["invalid_samples"],
        "preview": parsed["preview"],
        "raw_preview": parsed.get("raw_preview"),
        "extracted_preview": parsed.get("extracted_preview", []),
        "module_compatibility": compat,
    }


class QueueFullError(RuntimeError):
    """Raised when the inference queue reaches its configured concurrent capacity."""


@dataclass
class ServerConfig:
    """Runtime security and quota limits for local vs public tunnel hosting."""

    public_mode: bool = False
    max_opt_variants: int = MAX_OPTIMIZE_VARIANTS
    max_batch_sequences: int = 0
    max_queued_jobs: int = 24
    max_deepseek_per_hour: int = 0


class HourlyRateLimiter:
    """Thread-safe rolling 1-hour call budget."""

    def __init__(self, max_per_hour: int) -> None:
        self._lock = threading.Lock()
        self._max = max(0, int(max_per_hour))
        self._hits: deque[float] = deque()

    def allow(self) -> bool:
        if self._max <= 0:
            return True
        now = time.time()
        cutoff = now - 3600.0
        with self._lock:
            while self._hits and self._hits[0] < cutoff:
                self._hits.popleft()
            if len(self._hits) >= self._max:
                return False
            self._hits.append(now)
            return True


class JobStore:
    """Thread-safe ephemeral job state in memory (no persistence to disk)."""

    def __init__(self, max_jobs: int = 40) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict] = {}
        self._max_jobs = max_jobs

    def active_count(self) -> int:
        with self._lock:
            return sum(1 for j in self._jobs.values() if j["status"] in {"queued", "running"})

    def create(self, total_rows: int, *, initial_status: str = "running", max_active: int = 0) -> str:
        job_id = uuid.uuid4().hex[:12]
        with self._lock:
            active_jobs = [j for j in self._jobs.values() if j["status"] in {"queued", "running"}]
            if max_active > 0 and len(active_jobs) >= max_active:
                raise QueueFullError(f"当前计算队列已满（最多排队 {max_active} 个任务），请稍候几秒再试")
            if len(self._jobs) >= self._max_jobs:
                done_keys = [k for k, v in self._jobs.items() if v["status"] not in {"queued", "running"}]
                pool = done_keys or list(self._jobs.keys())
                oldest = min(pool, key=lambda k: self._jobs[k]["created_at"])
                self._jobs.pop(oldest, None)
            now = time.time()
            self._jobs[job_id] = {
                "job_id": job_id,
                "status": initial_status,
                "stage": "queued" if initial_status == "queued" else "preparing",
                "completed": 0,
                "total": total_rows,
                "percent": 0,
                "queue_position": len(active_jobs) if initial_status == "queued" else 0,
                "error": None,
                "cancelled": False,
                "result": None,
                "created_at": now,
            }
        return job_id

    def mark_running(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job or job.get("cancelled"):
                if job and job.get("cancelled"):
                    job.update({"status": "cancelled", "stage": "cancelled", "queue_position": 0})
                return False
            job.update({"status": "running", "stage": "preparing", "queue_position": 0})
            return True

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job or job["status"] not in {"queued", "running"}:
                return False
            job["cancelled"] = True
            if job["status"] == "queued":
                job.update({"status": "cancelled", "stage": "cancelled", "queue_position": 0})
            return True

    def is_cancelled(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            return bool(job and job.get("cancelled"))

    def mark_cancelled(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job:
                job.update({"status": "cancelled", "stage": "cancelled", "queue_position": 0})

    def update(self, job_id: str, *, stage: str, completed: int, total: int) -> None:
        pct = int(round((completed / total) * 100)) if total else 0
        if stage == "encoding":
            pct = min(85, int(round((completed / max(1, total)) * 85)))
        elif stage == "scoring":
            pct = 85 + min(14, int(round((completed / max(1, total)) * 14)))
        with self._lock:
            job = self._jobs.get(job_id)
            if job and not job.get("cancelled"):
                job.update({"stage": stage, "completed": completed, "total": total, "percent": pct})

    def finish(self, job_id: str, result: dict) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job and not job.get("cancelled"):
                job.update(
                    {
                        "status": "completed",
                        "stage": "done",
                        "percent": 100,
                        "queue_position": 0,
                        "result": result,
                    }
                )

    def fail(self, job_id: str, message: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job and not job.get("cancelled"):
                job.update({"status": "failed", "queue_position": 0, "error": message})

    def get(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return None
            copy = dict(job)
            if copy["status"] == "queued":
                ahead = sum(
                    1
                    for other in self._jobs.values()
                    if other["status"] in {"queued", "running"} and other["created_at"] < copy["created_at"]
                )
                copy["queue_position"] = ahead + 1
            else:
                copy["queue_position"] = 0
            return copy


class LocalThreadingServer(ThreadingHTTPServer):
    daemon_threads = True

    def server_bind(self) -> None:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.allow_reuse_address = False
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def make_handler(
    engine: PeptixEngine,
    jobs: JobStore,
    tables: TableStore,
    static_dir: Path,
    config: ServerConfig | None = None,
):
    """Build the HTTP handler bound to engine, job store, table store, and static folder."""
    cfg = config or ServerConfig()
    worker_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="peptix-worker")
    deepseek_limiter = HourlyRateLimiter(cfg.max_deepseek_per_hour)

    class PeptixHandler(BaseHTTPRequestHandler):
        def log_message(self, *_args) -> None:
            # Never log sequence inputs or customer data.
            pass

        def _allowed_origin(self) -> str | None:
            origin = self.headers.get("Origin")
            if not origin:
                return "*" if cfg.public_mode else None
            if not cfg.public_mode:
                port = self.server.server_port
                allowed = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}
                return origin if origin in allowed else None

            low = origin.lower()
            if low in {"https://localhost", "http://localhost", "capacitor://localhost"}:
                return origin
            if low.startswith("http://localhost:") or low.startswith("http://127.0.0.1:") or low.startswith("https://localhost:"):
                return origin
            if low.endswith(".trycloudflare.com") and low.startswith("https://"):
                return origin
            host = self.headers.get("X-Forwarded-Host") or self.headers.get("Host") or ""
            if host and (low == f"https://{host}".lower() or low == f"http://{host}".lower()):
                return origin
            return None

        def _is_trusted(self) -> bool:
            if not cfg.public_mode:
                port = self.server.server_port
                host = self.headers.get("Host", "")
                origin = self.headers.get("Origin")
                allowed = {f"127.0.0.1:{port}", f"localhost:{port}"}
                if host not in allowed:
                    return False
                return origin is None or origin in {f"http://{h}" for h in allowed}
            origin = self.headers.get("Origin")
            if origin is None:
                return True
            return self._allowed_origin() is not None

        def _send(self, status: int, body: bytes, content_type: str, extra_headers: dict[str, str] | None = None) -> None:
            self.send_response(status)
            if content_type:
                self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            if cfg.public_mode:
                allow_origin = self._allowed_origin()
                if allow_origin:
                    self.send_header("Access-Control-Allow-Origin", allow_origin)
                    self.send_header("Vary", "Origin")
                    self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                    self.send_header(
                        "Access-Control-Allow-Headers",
                        "Content-Type, X-Filename, X-Sheet-Name, X-Use-DeepSeek, X-DeepSeek-Key, X-DeepSeek-Base-Url, X-DeepSeek-Model",
                    )
                    self.send_header("Access-Control-Expose-Headers", "Content-Disposition")
            if extra_headers:
                for key, val in extra_headers.items():
                    self.send_header(key, val)
            self.end_headers()
            if body:
                self.wfile.write(body)

        def do_OPTIONS(self) -> None:
            if not self._is_trusted():
                return self._send_json(403, {"error": "未授权来源"})
            self._send(204, b"", "")

        def _send_json(self, status: int, payload: dict) -> None:
            data = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self._send(status, data, "application/json; charset=utf-8")

        def _read_body_bytes(self) -> bytes:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError as exc:
                raise ValueError("请求长度无效") from exc
            if not 0 < length <= MAX_UPLOAD_BYTES:
                raise ValueError("PAYLOAD_TOO_LARGE")
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise ValueError("请求体不完整")
            return raw

        def _read_json(self) -> dict:
            if self.headers.get_content_type() != "application/json":
                raise ValueError("UNSUPPORTED_MEDIA")
            raw = self._read_body_bytes()
            return json.loads(raw.decode("utf-8"))

        def _serve_static(self, rel_path: str) -> None:
            if not static_dir.exists():
                self._send_json(503, {"error": "前端未构建，请先在 frontend 目录运行 npm run build"})
                return
            clean = rel_path.lstrip("/") or "index.html"
            target = (static_dir / clean).resolve()
            if not str(target).startswith(str(static_dir.resolve())) or not target.is_file():
                target = static_dir / "index.html"
            if not target.is_file():
                self._send_json(404, {"error": "页面不存在"})
                return
            ctype = MIME_OVERRIDES.get(target.suffix.lower()) or mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            self._send(200, target.read_bytes(), ctype)

        def do_GET(self) -> None:
            if not self._is_trusted():
                return self._send_json(403, {"error": "仅允许本机地址访问"})
            parsed = urlparse(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)

            if path == "/api/health":
                ds = resolve_deepseek_config()
                return self._send_json(
                    200,
                    {
                        **engine.health(),
                        "public_mode": cfg.public_mode,
                        "max_optimize_variants": cfg.max_opt_variants,
                        "max_batch_sequences": cfg.max_batch_sequences,
                        "max_queued_jobs": cfg.max_queued_jobs,
                        "queue_depth": jobs.active_count(),
                        "deepseek_env_configured": bool(ds["api_key"]),
                        "deepseek_default_model": ds["model"],
                        "deepseek_default_base_url": ds["base_url"],
                    },
                )
            if path == "/api/catalog":
                return self._send_json(200, engine.catalog())
            if path == "/api/template.xlsx":
                lang = query.get("lang", ["zh"])[0]
                raw = template_xlsx_bytes(lang=lang)
                return self._send(
                    200,
                    raw,
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    {"Content-Disposition": 'attachment; filename="peptix-template.xlsx"'},
                )
            if path.startswith("/api/samples/"):
                tail = path[len("/api/samples/"):]
                as_xlsx = tail.endswith(".xlsx")
                sample_id = tail[:-5] if as_xlsx else tail
                try:
                    fname, headers, rows, seq_col, id_col = read_sample_rows(sample_id)
                except (ValueError, FileNotFoundError) as exc:
                    return self._send_json(404, {"error": str(exc)})
                if as_xlsx:
                    raw = sample_as_xlsx_bytes(headers, rows)
                    return self._send(
                        200,
                        raw,
                        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        {"Content-Disposition": f'attachment; filename="{sample_id}.xlsx"'},
                    )
                parsed_sample = inspect_rows(
                    filename=fname,
                    sheets=[],
                    selected_sheet="",
                    headers=headers,
                    rows=rows,
                    seq_col=seq_col,
                    id_col=id_col,
                )
                table_id = tables.save(None, parsed_sample)
                return self._send_json(200, table_summary(table_id, parsed_sample, engine))

            if path.startswith("/api/jobs/"):
                parts = [p for p in path[len("/api/jobs/"):].split("/") if p]
                if not parts:
                    return self._send_json(404, {"error": "任务不存在"})
                job_id = parts[0]
                job = jobs.get(job_id)
                if not job:
                    return self._send_json(404, {"error": "任务不存在或已清理"})
                if len(parts) == 1:
                    if job["status"] != "completed":
                        return self._send_json(200, job)
                    seed_row = job["result"].get("seed_row")
                    ranked = rank_results(
                        job["result"]["rows"],
                        job["result"]["endpoint_columns"],
                        sort_by=query.get("sort_by", [None])[0],
                        sort_order=query.get("sort_order", [None])[0],
                        applicable_only=query.get("applicable_only", ["0"])[0] == "1",
                        exclude_cp=query.get("exclude_cp", ["0"])[0] == "1",
                        improved_only=query.get("improved_only", ["0"])[0] == "1",
                        edit_kind=query.get("edit_kind", [""])[0],
                        seed_scores=seed_row["scores"] if seed_row else None,
                        search=query.get("search", [""])[0],
                    )
                    try:
                        page = max(1, int(query.get("page", ["1"])[0]))
                    except ValueError:
                        page = 1
                    try:
                        page_size = max(1, min(500, int(query.get("page_size", ["100"])[0])))
                    except ValueError:
                        page_size = 100
                    total_filtered = ranked["filtered_count"]
                    total_pages = max(1, math.ceil(total_filtered / page_size))
                    page = min(page, total_pages)
                    start = (page - 1) * page_size
                    paged_rows = ranked["rows"][start : start + page_size]

                    return self._send_json(
                        200,
                        {
                            **job,
                            "result": {
                                "selected_modules": job["result"]["selected_modules"],
                                "endpoint_columns": job["result"]["endpoint_columns"],
                                "unique_valid_count": job["result"]["unique_valid_count"],
                                "total_row_count": job["result"]["total_row_count"],
                                "sort_by": ranked["sort_by"],
                                "sort_order": ranked["sort_order"],
                                "total_count": ranked["total_count"],
                                "filtered_count": total_filtered,
                                "applicable_count": ranked["applicable_count"],
                                "improved_count": ranked["improved_count"],
                                "seed_composite_score": ranked["seed_composite_score"],
                                "seed_row": seed_row,
                                "mode": job["result"].get("mode"),
                                "modes": job["result"].get("modes"),
                                "page": page,
                                "page_size": page_size,
                                "total_pages": total_pages,
                                "rows": paged_rows,
                            },
                        },
                    )

                if len(parts) == 2 and parts[1] in {"export.xlsx", "export.csv"}:
                    if job["status"] != "completed":
                        return self._send_json(409, {"error": "任务尚未完成"})
                    seed_row = job["result"].get("seed_row")
                    ranked = rank_results(
                        job["result"]["rows"],
                        job["result"]["endpoint_columns"],
                        sort_by=query.get("sort_by", [None])[0],
                        sort_order=query.get("sort_order", [None])[0],
                        applicable_only=query.get("applicable_only", ["0"])[0] == "1",
                        exclude_cp=query.get("exclude_cp", ["0"])[0] == "1",
                        improved_only=query.get("improved_only", ["0"])[0] == "1",
                        edit_kind=query.get("edit_kind", [""])[0],
                        seed_scores=seed_row["scores"] if seed_row else None,
                        search=query.get("search", [""])[0],
                    )
                    meta = {
                        "sort_by": ranked["sort_by"],
                        "selected_modules": job["result"]["selected_modules"],
                        "lang": query.get("lang", ["zh"])[0],
                    }
                    if parts[1] == "export.xlsx":
                        raw = export_ranking_xlsx(
                            ranked["rows"],
                            job["result"]["endpoint_columns"],
                            engine.catalog()["directions"],
                            meta,
                        )
                        return self._send(
                            200,
                            raw,
                            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                            {"Content-Disposition": 'attachment; filename="peptix-ranking.xlsx"'},
                        )
                    raw_csv = export_ranking_csv(
                        ranked["rows"],
                        job["result"]["endpoint_columns"],
                        meta,
                    )
                    return self._send(
                        200,
                        raw_csv,
                        "text/csv; charset=utf-8",
                        {"Content-Disposition": 'attachment; filename="peptix-ranking.csv"'},
                    )
                return self._send_json(404, {"error": "接口不存在"})

            if path.startswith("/api/"):
                return self._send_json(404, {"error": "接口不存在"})
            return self._serve_static(path)

        def do_POST(self) -> None:
            if not self._is_trusted():
                return self._send_json(403, {"error": "仅允许本机地址访问"})
            path = urlparse(self.path).path

            # Raw binary upload avoids JSON/base64 bloat on tens of thousands of Excel rows.
            if path == "/api/upload":
                try:
                    raw = self._read_body_bytes()
                    filename = unquote(self.headers.get("X-Filename", "upload.xlsx"))
                    sheet = unquote(self.headers.get("X-Sheet-Name", "")) or None
                    use_ds = self.headers.get("X-Use-DeepSeek", "1") != "0"
                    if use_ds and cfg.public_mode and not deepseek_limiter.allow():
                        use_ds = False
                    ds_key = unquote(self.headers.get("X-DeepSeek-Key", "")) or None
                    ds_base = unquote(self.headers.get("X-DeepSeek-Base-Url", "")) or None
                    ds_model = unquote(self.headers.get("X-DeepSeek-Model", "")) or None
                    parsed_table = parse_tabular_bytes(
                        raw,
                        filename,
                        sheet_name=sheet,
                        use_deepseek=use_ds,
                        deepseek_api_key=ds_key,
                        deepseek_base_url=ds_base,
                        deepseek_model=ds_model,
                    )
                    table_id = tables.save(raw, parsed_table)
                    return self._send_json(200, table_summary(table_id, parsed_table, engine))
                except ValueError as exc:
                    msg = str(exc)
                    if msg == "PAYLOAD_TOO_LARGE":
                        return self._send_json(413, {"error": "上传文件超过 64 MiB 限制"})
                    return self._send_json(400, {"error": msg})
                except Exception as exc:  # noqa: BLE001
                    return self._send_json(400, {"error": str(exc)})

            try:
                payload = self._read_json()
            except ValueError as exc:
                msg = str(exc)
                if msg == "UNSUPPORTED_MEDIA":
                    return self._send_json(415, {"error": "请使用 application/json"})
                if msg == "PAYLOAD_TOO_LARGE":
                    return self._send_json(413, {"error": "请求体积超过 64 MiB 限制"})
                return self._send_json(400, {"error": msg})
            except (UnicodeDecodeError, json.JSONDecodeError):
                return self._send_json(400, {"error": "JSON 格式错误"})

            if path.startswith("/api/tables/") and path.endswith("/ai-detect"):
                parts = [p for p in path[len("/api/tables/"):].split("/") if p]
                if len(parts) != 2:
                    return self._send_json(404, {"error": "表格不存在"})
                entry = tables.get(parts[0])
                if not entry or entry["raw_bytes"] is None:
                    return self._send_json(404, {"error": "表格缓存已过期或不支持重新解析，请重新拖入文件"})
                ds_key = str(payload.get("api_key") or "").strip() or unquote(self.headers.get("X-DeepSeek-Key", "")) or None
                ds_base = str(payload.get("base_url") or "").strip() or unquote(self.headers.get("X-DeepSeek-Base-Url", "")) or None
                ds_model = str(payload.get("model") or "").strip() or unquote(self.headers.get("X-DeepSeek-Model", "")) or None
                ds_cfg = resolve_deepseek_config(api_key=ds_key, base_url=ds_base, model=ds_model)
                if not ds_cfg["api_key"]:
                    return self._send_json(400, {"error": "请先配置 DeepSeek API Key"})
                try:
                    updated = parse_tabular_bytes(
                        entry["raw_bytes"],
                        entry["parsed"]["filename"],
                        use_deepseek=True,
                        deepseek_api_key=ds_cfg["api_key"],
                        deepseek_base_url=ds_cfg["base_url"],
                        deepseek_model=ds_cfg["model"],
                    )
                    tables.update(parts[0], updated)
                    return self._send_json(200, table_summary(parts[0], updated, engine))
                except Exception as exc:  # noqa: BLE001
                    return self._send_json(400, {"error": str(exc)})

            if path.startswith("/api/tables/") and path.endswith("/inspect"):
                parts = [p for p in path[len("/api/tables/"):].split("/") if p]
                if len(parts) != 2:
                    return self._send_json(404, {"error": "表格不存在"})
                entry = tables.get(parts[0])
                if not entry:
                    return self._send_json(404, {"error": "表格缓存已过期，请重新导入"})
                try:
                    current = entry["parsed"]
                    sheet = payload.get("sheet_name")
                    req_header_row = payload.get("header_row")
                    req_mode = payload.get("extraction_mode")
                    sheet_changed = bool(sheet and sheet != current["selected_sheet"])
                    header_changed = req_header_row is not None and req_header_row != current.get("header_row")

                    if (sheet_changed or header_changed) and entry["raw_bytes"] is not None:
                        target_sheet = sheet or current["selected_sheet"] or None
                        current = parse_tabular_bytes(
                            entry["raw_bytes"],
                            current["filename"],
                            sheet_name=target_sheet,
                            header_row=int(req_header_row) if header_changed else None,
                            extraction_mode=req_mode or None,
                            use_deepseek=False,
                        )
                        seq_col = payload.get("sequence_col") if (not sheet_changed and not header_changed) else current["sequence_col"]
                        id_col = payload.get("id_col") if (not sheet_changed and not header_changed and payload.get("id_col") is not None) else current["id_col"]
                        if not seq_col:
                            seq_col = current["sequence_col"]
                    else:
                        seq_col = payload.get("sequence_col") or current["sequence_col"]
                        id_col = payload.get("id_col") if payload.get("id_col") is not None else current["id_col"]

                    mode = req_mode or current.get("extraction_mode", "direct")
                    manual_col = bool(payload.get("sequence_col") and payload.get("sequence_col") != current["sequence_col"])
                    reason_zh = current.get("detection_reason", "")
                    reason_en = current.get("detection_reason_en", "")
                    source = current.get("detection_source", "heuristic")
                    if manual_col:
                        source = "manual"
                        reason_zh = f"已手动指定肽段列「{seq_col}」。"
                        reason_en = f"Manually selected column '{seq_col}'."

                    updated = inspect_rows(
                        filename=current["filename"],
                        sheets=current["sheets"],
                        selected_sheet=current["selected_sheet"],
                        headers=current["headers"],
                        rows=current["rows"],
                        seq_col=seq_col,
                        id_col=id_col,
                        row_numbers=current.get("row_numbers"),
                        header_row=current.get("header_row", 0),
                        data_start_row=current.get("data_start_row", 1),
                        extraction_mode=mode,
                        raw_preview=current.get("raw_preview"),
                        detection_source=source,
                        detection_reason=reason_zh,
                        detection_reason_en=reason_en,
                        llm_meta=current.get("llm"),
                    )
                    tables.update(parts[0], updated)
                    return self._send_json(200, table_summary(parts[0], updated, engine))
                except Exception as exc:  # noqa: BLE001
                    return self._send_json(400, {"error": str(exc)})

            if path == "/api/parse-file":
                try:
                    if "text" in payload and payload["text"] is not None:
                        raw = str(payload["text"]).encode("utf-8")
                        filename = str(payload.get("filename") or "pasted.txt")
                    elif "content_base64" in payload and payload["content_base64"]:
                        raw = base64.b64decode(payload["content_base64"], validate=True)
                        filename = str(payload.get("filename") or "upload.xlsx")
                    else:
                        return self._send_json(400, {"error": "请提供上传文件或序列文本"})
                    parsed_table = parse_tabular_bytes(
                        raw,
                        filename,
                        sheet_name=payload.get("sheet_name"),
                        use_deepseek=False,
                    )
                    if payload.get("sequence_col") or payload.get("id_col") is not None:
                        parsed_table = inspect_rows(
                            filename=parsed_table["filename"],
                            sheets=parsed_table["sheets"],
                            selected_sheet=parsed_table["selected_sheet"],
                            headers=parsed_table["headers"],
                            rows=parsed_table["rows"],
                            seq_col=payload.get("sequence_col") or parsed_table["sequence_col"],
                            id_col=payload.get("id_col") if payload.get("id_col") is not None else parsed_table["id_col"],
                            row_numbers=parsed_table.get("row_numbers"),
                            header_row=parsed_table.get("header_row", 0),
                            data_start_row=parsed_table.get("data_start_row", 1),
                            extraction_mode=parsed_table.get("extraction_mode", "direct"),
                            raw_preview=parsed_table.get("raw_preview"),
                            detection_source=parsed_table.get("detection_source", "heuristic"),
                            detection_reason=parsed_table.get("detection_reason", ""),
                            detection_reason_en=parsed_table.get("detection_reason_en", ""),
                        )
                    table_id = tables.save(raw, parsed_table)
                    return self._send_json(200, table_summary(table_id, parsed_table, engine))
                except Exception as exc:  # noqa: BLE001
                    return self._send_json(400, {"error": str(exc)})

            if path == "/api/jobs":
                modules = payload.get("modules")
                if not isinstance(modules, list) or not modules:
                    return self._send_json(400, {"error": "请至少选择一个能力方向"})
                table_id = payload.get("table_id")
                extraction_mode = payload.get("extraction_mode") or "direct"
                row_numbers = None
                if table_id:
                    entry = tables.get(str(table_id))
                    if not entry:
                        return self._send_json(404, {"error": "导入表格缓存已失效，请重新导入"})
                    rows = entry["parsed"]["rows"]
                    seq_col = payload.get("sequence_col") or entry["parsed"]["sequence_col"]
                    id_col = payload.get("id_col") if payload.get("id_col") is not None else entry["parsed"]["id_col"]
                    extraction_mode = payload.get("extraction_mode") or entry["parsed"].get("extraction_mode", "direct")
                    row_numbers = entry["parsed"].get("row_numbers")
                else:
                    rows = payload.get("rows")
                    seq_col = payload.get("sequence_col") or "sequence"
                    id_col = payload.get("id_col") or ""
                if not isinstance(rows, list) or not rows:
                    return self._send_json(400, {"error": "请先导入至少一行肽段数据"})
                unique_cnt = entry["parsed"]["unique_valid_sequences"] if table_id else len(rows)
                if cfg.max_batch_sequences > 0 and unique_cnt > cfg.max_batch_sequences:
                    return self._send_json(
                        400,
                        {
                            "error": f"公开演示模式单次最多处理 {cfg.max_batch_sequences:,} 条去重序列（当前 {unique_cnt:,} 条），请分批上传"
                        },
                    )
                try:
                    job_id = jobs.create(len(rows), initial_status="queued", max_active=cfg.max_queued_jobs)
                except QueueFullError as exc:
                    return self._send_json(429, {"error": str(exc)})

                def run_job() -> None:
                    if not jobs.mark_running(job_id):
                        return
                    try:
                        res = engine.score_records(
                            rows,
                            modules,
                            sequence_col=seq_col,
                            id_col=id_col,
                            extraction_mode=extraction_mode,
                            row_numbers=row_numbers,
                            progress_cb=lambda stage, done, total: jobs.update(
                                job_id, stage=stage, completed=done, total=total
                            ),
                            cancel_check=lambda: jobs.is_cancelled(job_id),
                        )
                        jobs.finish(job_id, res)
                    except JobCancelledError:
                        jobs.mark_cancelled(job_id)
                    except Exception as exc:  # noqa: BLE001
                        jobs.fail(job_id, str(exc))

                worker_pool.submit(run_job)
                return self._send_json(202, {"job_id": job_id})

            if path.startswith("/api/jobs/") and path.endswith("/cancel"):
                parts = [p for p in path[len("/api/jobs/"):].split("/") if p]
                if len(parts) == 2:
                    jobs.cancel(parts[0])
                    return self._send_json(200, {"status": "cancelling"})
                return self._send_json(404, {"error": "任务不存在"})

            if path == "/api/optimize/preview":
                sequence = str(payload.get("sequence") or "").strip()
                modules = payload.get("modules") or []
                if not sequence:
                    return self._send_json(400, {"error": "请输入氨基酸序列"})
                try:
                    info = preview_neighborhood(
                        sequence,
                        list(modules),
                        engine._direction_map,
                        encoder_configured=engine.health()["encoder_configured"],
                        max_variants=cfg.max_opt_variants,
                    )
                    return self._send_json(200, info)
                except Exception as exc:  # noqa: BLE001
                    return self._send_json(400, {"error": str(exc)})

            if path == "/api/optimize":
                sequence = str(payload.get("sequence") or "").strip()
                raw_modes = payload.get("modes")
                if isinstance(raw_modes, list) and raw_modes:
                    req_modes = [m for m in OPTIMIZE_MODES if m in set(str(x) for x in raw_modes)]
                else:
                    single_mode = str(payload.get("mode") or "sub1")
                    req_modes = [single_mode] if single_mode in OPTIMIZE_MODES else []
                modules = payload.get("modules")
                if not sequence:
                    return self._send_json(400, {"error": "请输入氨基酸序列"})
                if not req_modes:
                    return self._send_json(400, {"error": "请至少选择一个有效编辑范围"})
                if not isinstance(modules, list) or not modules:
                    return self._send_json(400, {"error": "请至少选择一个优化目标"})
                try:
                    preview = preview_neighborhood(
                        sequence,
                        list(modules),
                        engine._direction_map,
                        encoder_configured=engine.health()["encoder_configured"],
                        max_variants=cfg.max_opt_variants,
                    )
                    for rm in req_modes:
                        mode_info = preview["modes"].get(rm)
                        if not mode_info or not mode_info["runnable"]:
                            return self._send_json(
                                400,
                                {"error": mode_info["reason_zh"] if mode_info else "不支持的优化模式"},
                            )
                    variants = generate_multi_neighborhood_records(
                        preview["sequence"],
                        req_modes,
                        list(modules),
                        engine._direction_map,
                    )
                except Exception as exc:  # noqa: BLE001
                    return self._send_json(400, {"error": str(exc)})

                if not variants:
                    return self._send_json(400, {"error": "当前条件下没有可穷举的候选序列"})
                if len(variants) > cfg.max_opt_variants:
                    return self._send_json(
                        400,
                        {
                            "error": f"所选范围联合共 {len(variants):,} 条候选，超过单次 {cfg.max_opt_variants:,} 条上限"
                        },
                    )

                seed_seq = preview["sequence"]
                try:
                    job_id = jobs.create(len(variants), initial_status="queued", max_active=cfg.max_queued_jobs)
                except QueueFullError as exc:
                    return self._send_json(429, {"error": str(exc)})
                primary_mode = req_modes[0] if len(req_modes) == 1 else "multi"

                def run_opt_job() -> None:
                    if not jobs.mark_running(job_id):
                        return
                    try:
                        seed_res = engine.score_records(
                            [{"id": "原始序列", "sequence": seed_seq}],
                            list(modules),
                            sequence_col="sequence",
                            id_col="id",
                            cancel_check=lambda: jobs.is_cancelled(job_id),
                        )
                        res = engine.score_records(
                            variants,
                            list(modules),
                            sequence_col="sequence",
                            id_col="id",
                            progress_cb=lambda stage, done, total: jobs.update(
                                job_id, stage=stage, completed=done, total=total
                            ),
                            cancel_check=lambda: jobs.is_cancelled(job_id),
                        )
                        res["seed_row"] = seed_res["rows"][0]
                        res["mode"] = primary_mode
                        res["modes"] = req_modes
                        res["seed_sequence"] = seed_seq
                        jobs.finish(job_id, res)
                    except JobCancelledError:
                        jobs.mark_cancelled(job_id)
                    except Exception as exc:  # noqa: BLE001
                        jobs.fail(job_id, str(exc))

                worker_pool.submit(run_opt_job)
                return self._send_json(202, {"job_id": job_id, "variant_count": len(variants)})

            if path == "/api/analyze-one":
                sequence = str(payload.get("sequence") or "").strip()
                modules = payload.get("modules") or [d["id"] for d in engine.catalog()["directions"]]
                if not sequence:
                    return self._send_json(400, {"error": "请输入氨基酸序列"})
                try:
                    res = engine.score_records(
                        [{"id": "Query", "sequence": sequence}],
                        modules,
                        sequence_col="sequence",
                        id_col="id",
                    )
                    return self._send_json(
                        200,
                        {
                            "row": res["rows"][0],
                            "endpoint_columns": res["endpoint_columns"],
                            "selected_modules": res["selected_modules"],
                        },
                    )
                except Exception as exc:  # noqa: BLE001
                    return self._send_json(400, {"error": str(exc)})

            return self._send_json(404, {"error": "接口不存在"})

    return PeptixHandler


def _open_app_window(url: str) -> None:
    """Open URL in a standalone Edge/Chrome app window on Windows, falling back to browser."""
    candidates: list[str] = []
    for base in (
        os.environ.get("ProgramFiles(x86)", ""),
        os.environ.get("ProgramFiles", ""),
        os.environ.get("LocalAppData", ""),
    ):
        if not base:
            continue
        candidates.append(str(Path(base) / "Microsoft" / "Edge" / "Application" / "msedge.exe"))
        candidates.append(str(Path(base) / "Google" / "Chrome" / "Application" / "chrome.exe"))

    for exe in candidates:
        if Path(exe).is_file():
            try:
                subprocess.Popen(
                    [exe, f"--app={url}", "--window-size=1240,860"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return
            except OSError:
                continue
    try:
        webbrowser.open(url)
    except OSError:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the Peptix web & mobile API service.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8768)
    parser.add_argument("--encoder-dir", type=Path, default=DEFAULT_ENCODER_DIR)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--static-dir", type=Path, default=DIST_DIR)
    parser.add_argument("--open-browser", action="store_true")
    parser.add_argument("--app-window", action="store_true")
    parser.add_argument("--auto-port", action="store_true")
    parser.add_argument("--public", action="store_true", help="Enable public tunnel CORS, worker queue limits, and caps")
    parser.add_argument("--max-opt-variants", type=int, default=None)
    parser.add_argument("--max-batch-sequences", type=int, default=None)
    parser.add_argument("--max-queued", type=int, default=None)
    args = parser.parse_args()

    public_mode = bool(args.public or os.environ.get("PEPTIX_PUBLIC") == "1")
    max_opt = args.max_opt_variants if args.max_opt_variants is not None else (20000 if public_mode else MAX_OPTIMIZE_VARIANTS)
    max_batch = args.max_batch_sequences if args.max_batch_sequences is not None else (1500 if public_mode else 0)
    max_queued = args.max_queued if args.max_queued is not None else (8 if public_mode else 24)

    cfg = ServerConfig(
        public_mode=public_mode,
        max_opt_variants=max_opt,
        max_batch_sequences=max_batch,
        max_queued_jobs=max_queued,
        max_deepseek_per_hour=30 if public_mode else 0,
    )

    engine = PeptixEngine(encoder_dir=args.encoder_dir, device=args.device)
    jobs = JobStore()
    tables = TableStore()
    handler = make_handler(engine, jobs, tables, args.static_dir, config=cfg)

    try:
        server = LocalThreadingServer((args.host, args.port), handler)
    except OSError:
        if not (args.auto_port or args.open_browser or args.app_window):
            raise
        server = LocalThreadingServer((args.host, 0), handler)
        print(f"提示：端口 {args.port} 已被占用，已自动改用端口 {server.server_port}。", flush=True)

    with server:
        url = f"http://{args.host}:{server.server_port}/"
        print(f"Peptix 已启动：{url}", flush=True)
        if cfg.public_mode:
            print(
                f"公开匿名队列模式已启用：单次穷举上限 {cfg.max_opt_variants:,} 条，批量上限 {cfg.max_batch_sequences:,} 条，最多排队 {cfg.max_queued_jobs} 个任务。",
                flush=True,
            )
        else:
            print("仅本机回环访问；输入与 Excel 文件仅在内存中处理，不会保存或上传。", flush=True)
        if args.app_window and not cfg.public_mode:
            threading.Timer(0.4, _open_app_window, args=(url,)).start()
        elif args.open_browser and not cfg.public_mode:
            try:
                webbrowser.open(url)
            except OSError:
                pass
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()

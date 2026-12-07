"""Unit and integration tests for Peptix Excel parsing, batch inference, ranking, and HTTP endpoints."""
from __future__ import annotations

import base64
from io import BytesIO
import json
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from openpyxl import Workbook, load_workbook

PEPTIX_ROOT = Path(__file__).resolve().parents[1]
PLATFORM_ROOT = PEPTIX_ROOT.parent / "deliverables" / "peptide-platform-phase1"
sys.path.insert(0, str(PEPTIX_ROOT))
sys.path.insert(0, str(PLATFORM_ROOT))

from backend import DEFAULT_ENCODER_DIR  # noqa: E402
from backend.catalog import ACTIVE_ORDER, build_catalog, read_sample_rows  # noqa: E402
from backend.excel_io import export_ranking_csv, export_ranking_xlsx, parse_tabular_bytes  # noqa: E402
from backend.inference import PeptixEngine  # noqa: E402
from backend.optimizer import (  # noqa: E402
    generate_multi_neighborhood_records,
    generate_neighborhood_records,
    preview_neighborhood,
)
from backend.ranking import rank_results  # noqa: E402
from backend.server import (  # noqa: E402
    JobStore,
    QueueFullError,
    ServerConfig,
    TableStore,
    make_handler,
)


def _make_xlsx_bytes(headers: list[str], rows: list[list[str]]) -> bytes:
    wb = Workbook()
    ws = wb.active
    ws.append(headers)
    for row in rows:
        ws.append(row)
    buf = BytesIO()
    wb.save(buf)
    return buf.getvalue()


class TestPeptixBackend(unittest.TestCase):
    def test_catalog_has_13_equal_directions(self) -> None:
        cat = build_catalog()
        self.assertEqual(cat["active_count"], 13)
        self.assertEqual([d["id"] for d in cat["directions"]], ACTIVE_ORDER)
        self.assertEqual(cat["total_catalog_count"], 29)

    def test_excel_parsing_and_detection(self) -> None:
        raw = _make_xlsx_bytes(
            ["编号", "多肽序列", "备注"],
            [
                ["P1", "aekllyykawkl", "ok"],
                ["P2", "MTWNVWPR", "ok"],
                ["P3", "AEKLLYYKAWKL", "dup"],
                ["P4", "BAD*SEQ", "invalid"],
            ],
        )
        parsed = parse_tabular_bytes(raw, "demo.xlsx")
        self.assertEqual(parsed["sequence_col"], "多肽序列")
        self.assertEqual(parsed["id_col"], "编号")
        self.assertEqual(parsed["total_rows"], 4)
        self.assertEqual(parsed["valid_rows"], 3)
        self.assertEqual(parsed["unique_valid_sequences"], 2)
        self.assertEqual(parsed["invalid_rows"], 1)

    def test_ranking_single_and_composite(self) -> None:
        cols = [
            {"key": "F01:antibacterial_activity", "module_id": "F01", "endpoint": "antibacterial_activity", "label": "抗细菌信号", "direction": "desc", "direction_label": "越高越强"},
            {"key": "S01:hemolytic_activity", "module_id": "S01", "endpoint": "hemolytic_activity", "label": "溶血风险信号", "direction": "asc", "direction_label": "越低越安全"},
        ]
        rows = [
            {
                "original_row": 1, "display_id": "A", "sequence": "AAAAAAA", "length": 7, "contains_cp": False,
                "overall_status_label": "全部适用",
                "scores": {
                    "F01:antibacterial_activity": {"value": 0.90, "status": "ready", "status_label": "适用"},
                    "S01:hemolytic_activity": {"value": 0.80, "status": "ready", "status_label": "适用"},
                },
                "benchmark_matches": [],
            },
            {
                "original_row": 2, "display_id": "B", "sequence": "BBBBBBB", "length": 7, "contains_cp": False,
                "overall_status_label": "全部适用",
                "scores": {
                    "F01:antibacterial_activity": {"value": 0.80, "status": "ready", "status_label": "适用"},
                    "S01:hemolytic_activity": {"value": 0.10, "status": "ready", "status_label": "适用"},
                },
                "benchmark_matches": [],
            },
        ]
        # Single F01 desc -> A first
        r_f01 = rank_results(rows, cols, sort_by="F01:antibacterial_activity")
        self.assertEqual([r["display_id"] for r in r_f01["rows"]], ["A", "B"])
        # Single S01 asc (lower safer) -> B first
        r_s01 = rank_results(rows, cols, sort_by="S01:hemolytic_activity")
        self.assertEqual([r["display_id"] for r in r_s01["rows"]], ["B", "A"])
        # Composite -> both tie at 50th percentile average (100+0)/2; sequence alphabetical tie-break
        r_comp = rank_results(rows, cols, sort_by="composite")
        self.assertEqual(r_comp["rows"][0]["composite_score"], 50.0)

    def test_inference_parity_with_reference_and_excel_export(self) -> None:
        if not DEFAULT_ENCODER_DIR.exists():
            self.skipTest("Local ESM-2 snapshot missing")
        import analyze

        engine = PeptixEngine(encoder_dir=DEFAULT_ENCODER_DIR, device="cpu")
        records = [
            {"id": "Test12", "sequence": "AEKLLYYKAWKL"},
            {"id": "TopPep", "sequence": "MTWNVWPR"},
            {"id": "Dup12", "sequence": "aekllyykawkl"},
            {"id": "Bad", "sequence": "A*"},
        ]
        batch = engine.score_records(records, ACTIVE_ORDER, sequence_col="sequence", id_col="id")
        self.assertEqual(batch["unique_valid_count"], 2)

        ref = analyze.analyze("AEKLLYYKAWKL", ACTIVE_ORDER, "PS", DEFAULT_ENCODER_DIR)
        ref_map = {
            f"{m['module_id']}:{p['endpoint']}": p["value"]
            for m in ref["modules"]
            for p in m["predictions"]
        }
        row0 = batch["rows"][0]
        for ep_key, expected_val in ref_map.items():
            self.assertIn(ep_key, row0["scores"])
            self.assertAlmostEqual(row0["scores"][ep_key]["value"], expected_val, places=5)

        row_mtw = batch["rows"][1]
        self.assertEqual(row_mtw["scores"]["F24:adsorption_simulation_score"]["status"], "outside_training_domain")
        self.assertIsNotNone(row_mtw["scores"]["F01:antibacterial_activity"]["value"])

        ranked = rank_results(batch["rows"], batch["endpoint_columns"], sort_by="F01:antibacterial_activity")
        xlsx_bytes = export_ranking_xlsx(
            ranked["rows"], batch["endpoint_columns"], engine.catalog()["directions"],
            {"sort_by": ranked["sort_by"], "selected_modules": batch["selected_modules"]},
        )
        wb = load_workbook(BytesIO(xlsx_bytes), read_only=True)
        self.assertIn("能力排序", wb.sheetnames)
        self.assertIn("模型说明与边界", wb.sheetnames)
        wb.close()

        csv_bytes = export_ranking_csv(
            ranked["rows"], batch["endpoint_columns"], {"sort_by": ranked["sort_by"]}
        )
        self.assertIn(b"AEKLLYYKAWKL", csv_bytes)

    def test_http_endpoints_and_large_scale(self) -> None:
        engine = PeptixEngine(encoder_dir=DEFAULT_ENCODER_DIR if DEFAULT_ENCODER_DIR.exists() else None, device="cpu")
        jobs = JobStore()
        tables = TableStore()
        handler_cls = make_handler(engine, jobs, tables, PEPTIX_ROOT / "frontend" / "dist")

        def call(
            method: str,
            path: str,
            payload: dict | bytes | None = None,
            host: str = "127.0.0.1:8768",
            extra_headers: dict[str, str] | None = None,
        ):
            if isinstance(payload, bytes):
                body = payload
                ctype = "application/octet-stream"
            elif payload is not None:
                body = json.dumps(payload).encode("utf-8")
                ctype = "application/json"
            else:
                body = b""
                ctype = ""
            headers = [f"{method} {path} HTTP/1.1", f"Host: {host}", "Connection: close"]
            if payload is not None:
                headers.extend([f"Content-Type: {ctype}", f"Content-Length: {len(body)}"])
            if extra_headers:
                for k, v in extra_headers.items():
                    headers.append(f"{k}: {v}")
            stream = BytesIO(("\r\n".join(headers) + "\r\n\r\n").encode("utf-8") + body)
            out = bytearray()
            sock = SimpleNamespace(makefile=lambda *_args: stream, sendall=out.extend)
            with patch.object(handler_cls, "log_message"):
                handler_cls(sock, ("127.0.0.1", 55555), SimpleNamespace(server_port=8768))
            head, data = bytes(out).split(b"\r\n\r\n", 1)
            return int(head.split()[1]), data

        code, body = call("GET", "/api/catalog")
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body)["active_count"], 13)

        code, tpl_bytes = call("GET", "/api/template.xlsx?lang=en")
        self.assertEqual(code, 200)
        wb_tpl = load_workbook(BytesIO(tpl_bytes), read_only=True)
        self.assertIn("peptides", wb_tpl.sheetnames)
        self.assertIn("Format Guide", wb_tpl.sheetnames)
        wb_tpl.close()

        code, page = call("GET", "/")
        self.assertEqual(code, 200)
        self.assertIn(b"Peptix", page)

        code, manifest = call("GET", "/manifest.webmanifest")
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(manifest)["short_name"], "Peptix")

        code, icon = call("GET", "/icon.svg")
        self.assertEqual(code, 200)
        self.assertIn(b"<svg", icon)

        code, _ = call("GET", "/api/catalog", host="evil.example:8768")
        self.assertEqual(code, 403)

        # Verify 10,000-row binary CSV upload scales cleanly via TableStore without JSON row bloat.
        big_csv = ("id,sequence\n" + "".join(f"P{i},AEKLLYYKAWKL\n" for i in range(10000))).encode("utf-8")
        code, up_body = call(
            "POST",
            "/api/upload",
            big_csv,
            extra_headers={"X-Filename": "big10k.csv", "X-Use-DeepSeek": "0"},
        )
        self.assertEqual(code, 200)
        up = json.loads(up_body)
        self.assertEqual(up["total_rows"], 10000)
        self.assertEqual(up["unique_valid_sequences"], 1)
        self.assertNotIn("rows", up)
        self.assertIn("raw_preview", up)
        self.assertIn("extracted_preview", up)
        self.assertIn("module_compatibility", up)
        self.assertTrue(up["module_compatibility"]["F01"]["runnable"])

        # Verify complex multi-sheet Excel with banner rows and bilingual subheader + compatibility diagnostics.
        wb_complex = Workbook()
        ws_readme = wb_complex.active
        ws_readme.title = "readme"
        ws_readme.append(["Sheet", "Note"])
        ws_readme.append(["stats", "Summary"])
        ws_pep = wb_complex.create_sheet("peptides")
        ws_pep.append(["实验肽段汇总表"])
        ws_pep.append(["说明：导出自质谱结果"])
        ws_pep.append([])
        ws_pep.append(["编号", "氨基酸序列", "强度"])
        ws_pep.append(["ID", "Sequence", "Intensity"])
        ws_pep.append(["P01", "A" * 105, "1000"])
        ws_pep.append(["P02", "M" * 120, "2000"])
        buf_cx = BytesIO()
        wb_complex.save(buf_cx)
        code, cx_body = call(
            "POST",
            "/api/upload",
            buf_cx.getvalue(),
            extra_headers={"X-Filename": "complex.xlsx", "X-Use-DeepSeek": "0"},
        )
        self.assertEqual(code, 200)
        cx = json.loads(cx_body)
        self.assertEqual(cx["selected_sheet"], "peptides")
        self.assertEqual(cx["header_row"], 3)
        self.assertEqual(cx["data_start_row"], 5)
        self.assertEqual(cx["sequence_col"], "氨基酸序列")
        self.assertEqual(cx["valid_rows"], 2)
        self.assertFalse(cx["module_compatibility"]["F01"]["runnable"])
        self.assertIn("5–100 aa", cx["module_compatibility"]["F01"]["reason_zh"])
        self.assertFalse(cx["module_compatibility"]["F24"]["runnable"])

        # Verify DeepSeek /ai-detect endpoint with mocked LLM response.
        with patch("backend.excel_io.detect_table_with_deepseek") as mock_ds:
            mock_ds.return_value = {
                "ok": True,
                "status": "detected",
                "model": "deepseek-chat",
                "found": True,
                "sheet_name": "peptides",
                "header_row_0based": 3,
                "data_start_row_0based": 5,
                "sequence_col_0based": 1,
                "id_col_0based": 0,
                "extraction_mode": "direct",
                "reason_zh": "Mocked DeepSeek match",
                "reason_en": "Mocked DeepSeek match",
            }
            code, ai_body = call(
                "POST",
                f"/api/tables/{cx['table_id']}/ai-detect",
                {"api_key": "sk-test-mock"},
            )
            self.assertEqual(code, 200)
            ai_res = json.loads(ai_body)
            self.assertEqual(ai_res["detection_source"], "deepseek")
            self.assertEqual(ai_res["sequence_col"], "氨基酸序列")

        code, insp_body = call("POST", f"/api/tables/{up['table_id']}/inspect", {"sequence_col": "sequence", "id_col": "id"})
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(insp_body)["valid_rows"], 10000)

        code, sample_body = call("GET", "/api/samples/ps_12mer_panel")
        self.assertEqual(code, 200)
        sample_parsed = json.loads(sample_body)
        self.assertEqual(sample_parsed["total_rows"], 8)

        if DEFAULT_ENCODER_DIR.exists():
            code, one_body = call("POST", "/api/analyze-one", {"sequence": "AEKLLYYKAWKL", "modules": ["F01", "F24", "S01"]})
            self.assertEqual(code, 200)
            one = json.loads(one_body)
            self.assertEqual(len(one["endpoint_columns"]), 3)

            code, job_body = call("POST", "/api/jobs", {
                "table_id": sample_parsed["table_id"],
                "modules": ["F01", "F24"],
                "sequence_col": sample_parsed["sequence_col"],
                "id_col": sample_parsed["id_col"],
            })
            self.assertEqual(code, 202)
            job_id = json.loads(job_body)["job_id"]
            for _ in range(80):
                code, st_body = call("GET", f"/api/jobs/{job_id}?sort_by=F01:antibacterial_activity&page=2&page_size=3")
                st = json.loads(st_body)
                if st["status"] == "completed":
                    break
                time.sleep(0.1)
            self.assertEqual(st["status"], "completed")
            self.assertEqual(st["result"]["page"], 2)
            self.assertEqual(st["result"]["total_pages"], 3)
            self.assertEqual(len(st["result"]["rows"]), 3)

            code, x_bytes = call("GET", f"/api/jobs/{job_id}/export.xlsx?sort_by=F01:antibacterial_activity")
            self.assertEqual(code, 200)
            self.assertTrue(x_bytes.startswith(b"PK"))

            code, x_en_bytes = call("GET", f"/api/jobs/{job_id}/export.xlsx?sort_by=F01:antibacterial_activity&lang=en")
            self.assertEqual(code, 200)
            wb_en = load_workbook(BytesIO(x_en_bytes), read_only=True)
            self.assertIn("Capability Ranking", wb_en.sheetnames)
            self.assertIn("Models & Scope", wb_en.sheetnames)
            wb_en.close()

            # Verify local optimization preview + full sub1 job + improved_only filtering.
            code, prev_body = call("POST", "/api/optimize/preview", {"sequence": "AEKLLYYKAWKL", "modules": ["F24"]})
            self.assertEqual(code, 200)
            prev = json.loads(prev_body)
            self.assertTrue(prev["modes"]["sub1"]["runnable"])
            self.assertEqual(prev["modes"]["sub1"]["variant_count"], 17 * 12)
            self.assertFalse(prev["modes"]["indel1"]["runnable"])
            self.assertFalse(prev["modes"]["indel1_sub1"]["runnable"])

            code, opt_body = call("POST", "/api/optimize", {"sequence": "AEKLLYYKAWKL", "mode": "sub1", "modules": ["F01"]})
            self.assertEqual(code, 202)
            opt_job_id = json.loads(opt_body)["job_id"]
            for _ in range(120):
                code, ost_body = call("GET", f"/api/jobs/{opt_job_id}?sort_by=F01:antibacterial_activity&page=1&page_size=20")
                ost = json.loads(ost_body)
                if ost["status"] == "completed":
                    break
                time.sleep(0.1)
            self.assertEqual(ost["status"], "completed")
            self.assertEqual(ost["result"]["total_count"], 228)
            self.assertIsNotNone(ost["result"]["seed_row"])
            self.assertIn("deltas", ost["result"]["rows"][0])
            self.assertIn("edit_ops", ost["result"]["rows"][0])

            # Multi-mode POST /api/optimize
            code, mopt_body = call(
                "POST",
                "/api/optimize",
                {"sequence": "MTWNVWPR", "modes": ["sub1", "indel1"], "modules": ["F01"]},
            )
            self.assertEqual(code, 202)
            self.assertEqual(json.loads(mopt_body)["variant_count"], 152 + 180)
            mopt_id = json.loads(mopt_body)["job_id"]
            for _ in range(120):
                code, mst_body = call("GET", f"/api/jobs/{mopt_id}?page=1&page_size=20")
                mst = json.loads(mst_body)
                if mst["status"] == "completed":
                    break
                time.sleep(0.1)
            self.assertEqual(mst["status"], "completed")
            self.assertEqual(mst["result"]["total_count"], 332)
            self.assertEqual(mst["result"]["modes"], ["sub1", "indel1"])

            # Sample check
            fname, headers, srows, scol, icol = read_sample_rows("ps_12mer_panel")
            self.assertEqual(len(srows), 8)
            code, sbody = call("GET", "/api/samples/ps_12mer_panel.xlsx")
            self.assertEqual(code, 200)
            self.assertTrue(sbody.startswith(b"PK"))

    def test_neighborhood_optimizer_modes_and_domain_pruning(self) -> None:
        cat = build_catalog()
        dmap = {d["id"]: d for d in cat["directions"]}
        sub1 = generate_neighborhood_records("MTWNVWPR", "sub1", ["F01"], dmap)
        self.assertEqual(len(sub1), 152)
        indel1 = generate_neighborhood_records("MTWNVWPR", "indel1", ["F01"], dmap)
        self.assertEqual(len(indel1), 180)
        both = generate_neighborhood_records("ACDE", "indel1_sub1", ["F09"], dmap)
        self.assertGreater(len(both), 500)
        self.assertTrue(all(len(r["sequence"]) in (3, 5) for r in both))
        # Ensure 1-step edits are excluded from indel1_sub1
        one_step = {r["sequence"] for r in generate_neighborhood_records("ACDE", "sub1", ["F09"], dmap)} | {
            r["sequence"] for r in generate_neighborhood_records("ACDE", "indel1", ["F09"], dmap)
        } | {"ACDE"}
        self.assertTrue(all(r["sequence"] not in one_step for r in both))

        # Combined multi-mode helper deduplicates cleanly across sub1 + indel1
        combined = generate_multi_neighborhood_records("MTWNVWPR", ["sub1", "indel1"], ["F01"], dmap)
        self.assertEqual(len(combined), 152 + 180)
        self.assertEqual({r["edit_kind"] for r in combined}, {"sub", "ins", "del"})

        # 13-mer targeting F24 (12 aa, no C/P) only keeps del1 / del_sub 12-mers
        prev13 = preview_neighborhood("AAEKLLYYKAWKL", ["F24"], dmap, encoder_configured=True)
        self.assertFalse(prev13["modes"]["sub1"]["runnable"])
        self.assertTrue(prev13["modes"]["indel1"]["runnable"])
        self.assertTrue(prev13["modes"]["indel1_sub1"]["runnable"])
        self.assertEqual(prev13["modes"]["indel1"]["variant_count"], 10)

    def test_public_mode_cors_queue_and_caps(self) -> None:
        from http.server import ThreadingHTTPServer
        import threading
        import urllib.request
        import urllib.error

        # Unit check for JobStore queue capacity and queued cancellation
        store = JobStore()
        jid1 = store.create(10, initial_status="queued", max_active=1)
        self.assertEqual(store.get(jid1)["queue_position"], 1)
        with self.assertRaises(QueueFullError):
            store.create(10, initial_status="queued", max_active=1)
        self.assertTrue(store.cancel(jid1))
        self.assertEqual(store.get(jid1)["status"], "cancelled")
        self.assertEqual(store.active_count(), 0)

        fake_engine = PeptixEngine(encoder_dir=PEPTIX_ROOT / "__missing_encoder__")
        cfg = ServerConfig(
            public_mode=True,
            max_opt_variants=100,
            max_batch_sequences=2,
            max_queued_jobs=2,
            max_deepseek_per_hour=5,
        )
        handler_cls = make_handler(fake_engine, JobStore(), TableStore(), PEPTIX_ROOT / "frontend" / "dist", config=cfg)
        srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        port = srv.server_port
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            # OPTIONS preflight from Capacitor Android origin
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/health",
                method="OPTIONS",
                headers={"Origin": "https://localhost"},
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                self.assertEqual(resp.status, 204)
                self.assertEqual(resp.headers.get("Access-Control-Allow-Origin"), "https://localhost")

            # Untrusted CSRF origin is blocked
            req_bad = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/health",
                method="GET",
                headers={"Origin": "https://untrusted.example.com"},
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(req_bad, timeout=5)
            self.assertEqual(ctx.exception.code, 403)

            # Public health exposes limits
            req_ok = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/health",
                headers={"Origin": "https://demo.trycloudflare.com", "Host": "demo.trycloudflare.com"},
            )
            with urllib.request.urlopen(req_ok, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                health = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(health["public_mode"])
                self.assertEqual(health["max_optimize_variants"], 100)
                self.assertEqual(health["max_batch_sequences"], 2)

            # Optimization preview enforces max_opt_variants=100
            with patch.object(fake_engine, "health", return_value={"encoder_configured": True}):
                prev_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/optimize/preview",
                    method="POST",
                    data=json.dumps({"sequence": "MTWNVWPR", "modules": ["F01"]}).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Origin": "https://localhost"},
                )
                with urllib.request.urlopen(prev_req, timeout=5) as resp:
                    pdata = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(pdata["max_variants"], 100)
                    self.assertFalse(pdata["modes"]["sub1"]["runnable"])
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)

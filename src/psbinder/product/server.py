"""Loopback-only server with bounded requests and no input persistence."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
import json
from urllib.parse import urlparse

from .core import catalog, recommend

MAX_BODY = 65536


class CustomerHandler(BaseHTTPRequestHandler):
    server_version = "MaterialTestingAssistant/1"

    def log_message(self, *_args) -> None:
        # Do not retain sequences, names or URLs in request logs.
        pass

    def trusted_request(self) -> bool:
        port = self.server.server_address[1]
        if self.headers.get("Host", "") not in {f"127.0.0.1:{port}", f"localhost:{port}"}:
            return False
        origin = self.headers.get("Origin")
        return origin is None or origin in {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}

    def respond(self, status: int, body, content_type: str = "application/json; charset=utf-8") -> None:
        encoded = body.encode("utf-8") if isinstance(body, str) else json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self) -> None:
        if not self.trusted_request():
            return self.respond(403, {"error": "仅接受本机来源"})
        path = urlparse(self.path).path
        if path == "/":
            return self.respond(200, files(__package__).joinpath("web", "index.html").read_text(encoding="utf-8"), "text/html; charset=utf-8")
        if path == "/api/catalog":
            return self.respond(200, catalog())
        if path == "/health":
            return self.respond(200, {"status": "ok", "storage": "none", "network_retrieval": False})
        self.respond(404, {"error": "页面不存在"})

    def do_POST(self) -> None:
        if not self.trusted_request():
            return self.respond(403, {"error": "仅接受本机来源"})
        if urlparse(self.path).path != "/api/recommend":
            return self.respond(404, {"error": "接口不存在"})
        if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
            return self.respond(415, {"error": "请提交 JSON"})
        if self.headers.get("Transfer-Encoding"):
            return self.respond(400, {"error": "不支持分块请求"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return self.respond(400, {"error": "请求长度无效"})
        if not 0 < length <= MAX_BODY:
            return self.respond(413, {"error": "请求需小于 64 KiB"})
        self.connection.settimeout(10)
        try:
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise ValueError("请求不完整")
            def reject_constant(_value):
                raise ValueError("JSON 不允许 NaN 或 Infinity")
            payload = json.loads(raw.decode("utf-8"), parse_constant=reject_constant)
            result = recommend(payload)
        except (ValueError, UnicodeDecodeError, TimeoutError) as exc:
            return self.respond(400, {"error": str(exc)})
        self.respond(200, result)


def create_server(port: int = 8765) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", port), CustomerHandler)
    server.daemon_threads = True
    return server


def serve(port: int = 8765) -> None:
    with create_server(port) as server:
        print(f"材料测试助手：http://127.0.0.1:{server.server_address[1]}", flush=True)
        print("仅本机访问；输入不上传、不自动保存。Ctrl+C 停止。", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass

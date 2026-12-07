"""Serve the local peptide analyzer interface and JSON endpoints."""
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import socket
import webbrowser

from analyze import ROOT, analyze, model_catalog

MAX_BODY = 16384


class LocalHTTPServer(HTTPServer):
    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.allow_reuse_address = False
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def request_analysis(payload, encoder_dir):
    if not isinstance(payload, dict) or set(payload) - {"sequence", "modules", "material"}:
        raise ValueError("Expected sequence, optional modules, and optional material")
    sequence = payload.get("sequence")
    if not isinstance(sequence, str) or not 1 <= len(sequence.strip()) <= 512:
        raise ValueError("Sequence must contain 1 to 512 residues")
    selected = payload.get("modules")
    if selected is not None and (not isinstance(selected, list) or not 1 <= len(selected) <= 29
                                 or not all(isinstance(item, str) for item in selected)):
        raise ValueError("Modules must be a non-empty list of module IDs")
    material = payload.get("material")
    if material is not None and not isinstance(material, str):
        raise ValueError("Material must be a string")
    return analyze(sequence, selected, material, encoder_dir)


def handler_for(encoder_dir):
    class Handler(BaseHTTPRequestHandler):
        def respond(self, status, body, content_type="application/json"):
            data = (json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
                    if content_type == "application/json" else body)
            self.send_response(status)
            self.send_header("Content-Type", content_type + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def local_origin(self):
            local = {f"{host}:{self.server.server_port}" for host in ("127.0.0.1", "localhost")}
            host = self.headers.get("Host")
            origin = self.headers.get("Origin")
            return host in local and (origin is None or origin == f"http://{host}")

        def do_GET(self):
            if not self.local_origin():
                self.respond(403, {"error": "Use the local analyzer address"})
            elif self.path == "/":
                self.respond(200, (ROOT / "analyzer.html").read_bytes(), "text/html")
            elif self.path == "/api/modules":
                self.respond(200, {**model_catalog(), "encoder_configured": encoder_dir is not None})
            else:
                self.respond(404, {"error": "Route not found"})

        def do_POST(self):
            if not self.local_origin():
                self.respond(403, {"error": "Use the local analyzer address"})
                return
            if self.path != "/api/analyze":
                self.respond(404, {"error": "Route not found"})
                return
            if self.headers.get_content_type() != "application/json":
                self.respond(415, {"error": "Expected application/json"})
                return
            try:
                length = int(self.headers.get("Content-Length", ""))
                if not 0 < length <= MAX_BODY:
                    self.respond(413, {"error": "Request body size is out of range"})
                    return
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                result = request_analysis(payload, encoder_dir)
            except (ValueError, RecursionError) as exc:
                self.respond(400, {"error": str(exc)})
                return
            except (OSError, RuntimeError, ImportError):
                self.log_error("Could not load the local model runtime or artifacts")
                self.respond(503, {"error": "Local model runtime or artifacts are unavailable"})
                return
            self.respond(200, result)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--encoder-dir", type=Path)
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args()
    try:
        server = LocalHTTPServer(("127.0.0.1", args.port), handler_for(args.encoder_dir))
    except OSError as exc:
        if not args.open_browser or getattr(exc, "winerror", exc.errno) not in (98, 10013, 10048):
            parser.exit(1, f"Could not start the local server on port {args.port}: {exc}\n")
        server = LocalHTTPServer(("127.0.0.1", 0), handler_for(args.encoder_dir))
    with server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"AI Molinga is running at {url}", flush=True)
        print("Leave this window open while using the analyzer.", flush=True)
        if args.open_browser:
            try:
                opened = webbrowser.open(url)
            except (OSError, webbrowser.Error):
                opened = False
            if not opened:
                print("Open the address above in Chrome or Edge.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()

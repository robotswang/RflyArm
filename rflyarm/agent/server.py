"""Loopback-only static assets and authenticated control endpoints."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import secrets

from rflyarm.agent.session import Session

STATIC = Path(__file__).with_name("static")
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/console.js": ("console.js", "text/javascript"),
    "/prediction.mjs": ("prediction.mjs", "text/javascript"),
    "/console.css": ("console.css", "text/css"),
}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 8

    def log_message(self, fmt, *args):
        # Never log tokens, requests, experiment text or camera frames.
        pass

    def send(self, code, data=b"", kind="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' blob:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        )
        self.end_headers()
        if data:
            self.wfile.write(data)

    def authorized(self):
        origin = self.headers.get("Origin", self.server.origin)
        return (
            origin == self.server.origin
            and self.headers.get("Host") == self.server.address
            and secrets.compare_digest(
                self.headers.get("Authorization", "").encode(), self.server.auth
            )
        )

    def reject(self, code=403):
        self.close_connection = True
        self.send(code)

    def do_GET(self):
        if self.path == "/favicon.ico":
            return self.send(204)
        if self.path in ASSETS and self.headers.get("Host") == self.server.address:
            name, mime = ASSETS[self.path]
            return self.send(200, (STATIC / name).read_bytes(), mime)
        if not self.authorized():
            return self.reject()
        if self.path == "/api/state":
            return self.send(200, json.dumps(self.server.session.state(), allow_nan=False).encode())
        if self.path == "/api/frame":
            frame = self.server.session.frame()
            return self.send(200, frame, "image/jpeg") if frame else self.send(204)
        self.reject(404)

    def do_POST(self):
        if not self.authorized() or self.headers.get_content_type() != "application/json":
            return self.reject()
        session = self.server.session
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 12000 or self.headers.get("Transfer-Encoding"):
                return self.reject(400)
            obj = json.loads(self.rfile.read(length))
            if not isinstance(obj, dict):
                raise ValueError()
            if self.path == "/api/chat" and obj.keys() == {"text"}:
                session.chat(obj["text"])
            elif self.path in ("/api/confirm", "/api/discard") and obj.keys() == {"id"}:
                session.decide(obj["id"], execute=self.path == "/api/confirm")
            elif self.path == "/api/clear" and not obj:
                session.clear()
            elif self.path == "/api/start" and not obj:
                session.start()
            elif self.path == "/api/stop" and not obj:
                session.stop()
            else:
                return self.reject(400)
        except (json.JSONDecodeError, UnicodeError, RecursionError):
            return self.reject(400)
        except ValueError as exc:
            return self.send(409, json.dumps({"error": str(exc) or "无效请求"}).encode())
        self.send(204)


class ConsoleServer(ThreadingHTTPServer):
    def __init__(self, port, api_key=None):
        super().__init__(("127.0.0.1", port), Handler)
        self.session = Session(api_key)
        self.address = f"127.0.0.1:{self.server_port}"
        self.origin = f"http://{self.address}"
        token = secrets.token_urlsafe(32)
        self.auth = f"Bearer {token}".encode()
        self.url = f"{self.origin}/#{token}"

    def handle_error(self, request, client_address):
        # Browsers regularly cancel image requests during navigation.
        import sys

        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)

    def server_close(self):
        if hasattr(self, "session"):
            self.session.close()
        super().server_close()

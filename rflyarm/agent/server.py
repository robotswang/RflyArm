"""Loopback-only static assets and authenticated control endpoints."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import secrets

from rflyarm.agent import deepseek, projects
from rflyarm.agent.session import Session

STATIC = Path(__file__).with_name("static")
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/console.js": ("console.js", "text/javascript"),
    "/prediction.mjs": ("prediction.mjs", "text/javascript"),
    "/workspace.mjs": ("workspace.mjs", "text/javascript"),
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
        data = None
        try:
            length = int(self.headers.get("Content-Length", 0))
            # JSON escaping can expand one byte into six characters.
            limit = {
                "/api/save_experiment": 52000, "/api/save_project": 1600000,
                "/api/suggest_code": 420000, "/api/project_chat": 680000,
            }.get(self.path, 12000)
            if not 0 < length <= limit or self.headers.get("Transfer-Encoding"):
                return self.reject(400)
            obj = json.loads(self.rfile.read(length))
            if not isinstance(obj, dict):
                raise ValueError()
            if self.path == "/api/chat" and obj.keys() == {"text"}:
                session.chat(obj["text"])
            elif self.path == "/api/dialogue" and obj.keys() == {"text"}:
                session.chat(obj["text"], dialogue=True)
            elif self.path == "/api/clear_dialogue" and not obj:
                session.clear(dialogue=True)
            elif self.path in ("/api/confirm", "/api/discard") and obj.keys() == {"id"}:
                session.decide(obj["id"], execute=self.path == "/api/confirm")
            elif self.path == "/api/clear" and not obj:
                session.clear()
            elif self.path == "/api/start" and not obj:
                session.start()
            elif self.path == "/api/stop" and not obj:
                session.stop()
            elif self.path == "/api/experiments" and not obj:
                data = {"experiments": session.experiments.names()}
            elif self.path == "/api/create_experiment" and obj.keys() == {"name"}:
                with session.lock:
                    data = session.experiments.create(obj["name"])
            elif self.path == "/api/create_experiment" and obj.keys() == {"name", "template"}:
                files = projects.template_files(obj["template"])
                with session.lock:
                    data = session.experiments.create_project(obj["name"], files)
            elif self.path == "/api/save_project" and obj.keys() == {"name", "files", "revision"}:
                with session.lock:
                    data = session.experiments.save_project(**obj)
            elif self.path == "/api/run_project" and obj.keys() == {"name", "revision"}:
                session.run_project(**obj)
            elif self.path == "/api/stop_project" and obj.keys() == {"name"}:
                session.stop_project(obj["name"])
            elif self.path == "/api/suggest_code" and obj.keys() == {"name", "path", "source", "instruction"}:
                data = session.suggest_code(**obj)
            elif self.path == "/api/project_chat" and obj.keys() == {"name", "revision", "instruction", "history"}:
                data = session.project_chat(**obj)
            elif self.path == "/api/artifact" and obj.keys() == {"name", "id", "file"}:
                blob = session.experiments.read_artifact(obj["name"], obj["id"], obj["file"])
                suffix = Path(obj["file"]).suffix.lower()
                kinds = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}
                return self.send(200, blob, kinds.get(suffix, "application/octet-stream"))
            elif self.path == "/api/open_experiment" and obj.keys() == {"name"}:
                data = session.experiments.open(obj["name"])
            elif self.path == "/api/save_experiment" and obj.keys() == {"name", "script", "revision"}:
                data = session.save_experiment(**obj)
            elif self.path == "/api/preview_experiment" and obj.keys() == {"name", "revision"}:
                session.preview_experiment(**obj)
                data = {"ok": True}
            elif self.path == "/api/experiment_result" and obj.keys() == {"name", "id"}:
                data = session.experiments.read_result(obj["name"], obj["id"])
            else:
                return self.reject(400)
        except (json.JSONDecodeError, UnicodeError, RecursionError):
            return self.reject(400)
        except (ValueError, deepseek.ModelError) as exc:
            return self.send(409, json.dumps({"error": str(exc) or "无效请求"}).encode())
        except OSError:
            return self.send(500, json.dumps({"error": "无法读写实验目录，请检查权限和磁盘空间"}).encode())
        if data is not None:
            return self.send(200, json.dumps(data, allow_nan=False).encode())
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
